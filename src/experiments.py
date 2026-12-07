"""Every remaining experiment, both tracks, in one list (Dec 1).

Usage (from the repo root, on the Mac):
    python src/experiments.py status                 # each step: done, ready, running, or waiting (on what)
    python src/experiments.py run fixnorm            # run a group's ready steps that are not done, in order
    python src/experiments.py run fixnorm --dry-run  # print the commands only
    python src/experiments.py sync                   # copy cluster results back (fine-tuning runs, embeddings)

Groups, in order:
    fixnorm    RQ1, RQ2 and image-only reruns with the fixed ResNet-50 and DINOv3
               embeddings (the Nov 30 normalization fix), plus paired gaps
    frozen     cross-fitted one-column score from frozen embeddings (the fine-tuning baseline)
    finetune   cluster: learning-rate sweep, extra seeds, fold runs (cross-fitting)
    combine    fold runs -> one out-of-fold score per tile (crossfit.py)
    fusion_ft  image-only and XGBoost fusion with the frozen vs fine-tuned one-column scores
    rq3        the same models on split_random, with paired gaps on the random split
    vintage    image-only AUPRC within each NAIP year
    tabpfn     cluster: records-only TabPFN with and without location controls, then scored here
    analysis   error analysis: AUPRC and image gaps by urban/rural and county
    seeds      seeds 477 and 478 for every tree model in report Tables 1 to 3 (seed 476 is the original run)
    seeds_ftt  the same for FT-Transformer (slow; run in parallel with seeds)
    seeds_ftt_cluster  cluster: the FT-Transformer seed runs in FTT_CLUSTER, then scored here
    seeds_tabpfn  cluster: the same for every TabPFN run, then scored here

A step is done when its output exists: a row with its name in results/scores.csv
(models and gaps), its file in results/scores_by_vintage.csv, a DONE file
(fine-tuning runs, checked here and on the cluster), or its embeddings parquet.
Rerunning a group never repeats a finished step, so scores.csv gets no
duplicate rows. A step is ready when every file it needs exists.

Cluster steps are submitted from the Mac with ssh (the code in src/ and slurm/
is copied to ~/rgv first), and `sync` brings their results back without the
checkpoints. The learning rate for the seed and fold runs is the sweep run with
the best val AUPRC, picked automatically once the whole sweep is DONE.
"""
import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import parse_args as finetune_args  # noqa: E402
from tile_dataset import REPO_ROOT  # noqa: E402

PY = sys.executable
CLUSTER, CLUSTER_DIR = "cradle", "rgv"
SCORES = REPO_ROOT / "results" / "scores.csv"
VINTAGE = REPO_ROOT / "results" / "scores_by_vintage.csv"
FT = REPO_ROOT / "results" / "finetune"
DATA = REPO_ROOT / "data"

# Reference models (rows already in scores.csv).
E1 = "results/e1_xgboost_records_only_trauma_distance/test_preds.csv"   # E1 records-only, 0.090
NOROAD = "results/rq2_no_roadway_fields_v2/test_preds.csv"             # RQ2 no roadway, 0.076

ENCODERS = {"resnet50": "ResNet-50", "dinov3_sat": "DINOv3-SAT", "satlas_aerial": "Satlas"}
SWEEP = {"resnet50": {"lrs": (3e-5, 1e-4, 3e-4), "extra": []},
         "dinov3_sat": {"lrs": (1e-5, 3e-5), "extra": ["--train-blocks", "4"]}}
SEEDS = (1, 2)
N_FOLDS = 5
GROUPS = ["fixnorm", "frozen", "finetune", "combine", "fusion_ft", "rq3", "vintage", "tabpfn", "analysis",
          "seeds", "seeds_ftt", "seeds_ftt_cluster", "seeds_tabpfn"]
MODEL_SEEDS = (477, 478)  # extra seeds for the report (the template asks for mean +/- std over 3 seeds)
# FT-Transformer seed runs done on cluster GPUs instead of the Mac (Dec 7, to finish sooner).
FTT_CLUSTER = {"FT-Transformer no location"}
# TabPFN settings, fixed after reading the model's pre-training row limit (train_tabpfn.py).
TABPFN = {"version": "3.5", "max_train": None}
TABPFN_RUNS = [("TabPFN records-only", []), ("TabPFN no location", ["--no-location"]),
               ("TabPFN + ResNet-50 fine-tuned score", ["--embeddings", "resnet50_ft_oof"]),
               ("TabPFN + DINOv3-SAT fine-tuned score", ["--embeddings", "dinov3_sat_ft_oof"]),
               ("TabPFN no roadway", ["--drop-groups", "roadway"]),
               ("TabPFN no roadway + ResNet-50 fine-tuned score", ["--drop-groups", "roadway", "--embeddings", "resnet50_ft_oof"]),
               ("TabPFN no roadway + DINOv3-SAT fine-tuned score", ["--drop-groups", "roadway", "--embeddings", "dinov3_sat_ft_oof"])]
NO_RECORDS = ["--drop-groups", "roadway", "area", "conditions", "crash", "--no-location"]


@dataclass
class Step:
    name: str
    group: str
    cmd: list
    needs: list = field(default_factory=list)   # repo-relative paths
    where: str = "mac"                          # mac or cluster
    done_kind: str = "score"                    # score, vintage, file, finetune
    done_path: str = ""                         # file, vintage: the path; finetune: the run name
    note: str = ""


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def gbdt(group, name, *flags, split_col="split_spatial", embeddings=None, model="xgb"):
    cmd = [PY, "src/train_gbdt.py", "--model", model, "--name", name, *flags]
    needs = []
    if embeddings:
        cmd += ["--embeddings", embeddings]
        needs.append(f"data/embeddings_{embeddings}.parquet")
    if split_col != "split_spatial":
        cmd += ["--split-col", split_col]
    return Step(name, group, cmd, needs)


def score(group, name, preds, notes=""):
    return Step(name, group, [PY, "src/evaluate.py", preds, "--name", name, "--notes", notes,
                              "--out", "results/scores.csv"], [preds])


def gap(group, name, preds, ref, split_col="split_spatial"):
    cmd = [PY, "src/evaluate.py", preds, "--compare", ref, "--split-col", split_col,
           "--name", name, "--out", "results/scores.csv"]
    return Step(name, group, cmd, [preds, ref])


def preds_of(name):
    return f"results/{slug(name)}/test_preds.csv"


def finetune_run(group, argv, needs=()):
    run = finetune_args(argv).run
    cmd = ["sbatch", "-J", run, "slurm/finetune.sbatch", *argv]
    return Step(f"finetune {run}", group, cmd, list(needs), "cluster", "finetune", run)


def done_file(run):
    return f"results/finetune/{run}/DONE"


def best_lr(enc):
    """The sweep LR with the best val AUPRC, or None until every sweep run is DONE here."""
    best = None
    for lr in SWEEP[enc]["lrs"]:
        run = finetune_args(["--encoder", enc, "--lr", str(lr), *SWEEP[enc]["extra"]]).run
        ep = FT / run / "epochs.csv"
        if not (FT / run / "DONE").exists() or not ep.exists():
            return None
        auprc = pd.read_csv(ep).val_auprc.max()
        if best is None or auprc > best[0]:
            best = (auprc, lr)
    return best[1]


def seed_configs():
    """(name of the seed-476 run, model, flags, embeddings, split column) for every row of report Tables 1 to 3."""
    road = ["--drop-groups", "roadway"]
    c = [("E1 XGBoost records-only + trauma distance", "xgb", [], None, "split_spatial"),
         ("E1 no location controls", "xgb", ["--no-location"], None, "split_spatial"),
         ("RQ2 no roadway fields (v2)", "xgb", road, None, "split_spatial"),
         ("E1 no manner of collision (v2)", "xgb", ["--drop-groups", "crash"], None, "split_spatial")]
    for m, label in (("lgbm", "LightGBM"), ("catboost", "CatBoost"), ("ftt", "FT-Transformer")):
        c += [(f"{label} records-only", m, [], None, "split_spatial"),
              (f"{label} no location", m, ["--no-location"], None, "split_spatial")]
    pca_names = {"resnet50": ("RQ1 XGBoost + ResNet-50 fixed norm", "RQ2 no roadway + ResNet-50 fixed norm",
                              "Image-only XGBoost + ResNet-50 fixed norm"),
                 "dinov3_sat": ("RQ1 XGBoost + DINOv3-SAT fixed norm", "RQ2 no roadway + DINOv3-SAT fixed norm",
                                "Image-only XGBoost + DINOv3-SAT fixed norm"),
                 "satlas_aerial": ("RQ1 XGBoost + Satlas", "RQ2 no roadway + Satlas", "Image-only XGBoost + Satlas")}
    for enc, (rq1, rq2, io) in pca_names.items():
        c += [(rq1, "xgb", [], enc, "split_spatial"), (rq2, "xgb", road, enc, "split_spatial"),
              (io, "xgb", NO_RECORDS, enc, "split_spatial")]
    for enc in SWEEP:
        for kind, emb in (("frozen", f"{enc}_frozen_oof"), ("fine-tuned", f"{enc}_ft_oof")):
            c += [(f"RQ1 XGBoost + {ENCODERS[enc]} {kind} score", "xgb", ["--pca", "0"], emb, "split_spatial"),
                  (f"RQ2 no roadway + {ENCODERS[enc]} {kind} score", "xgb", road + ["--pca", "0"], emb,
                   "split_spatial")]
    r = "split_random"
    c += [("RQ3 random: E1 records-only", "xgb", [], None, r), ("RQ3 random: no roadway", "xgb", road, None, r)]
    for enc, label in ENCODERS.items():
        c += [(f"RQ3 random: RQ1 + {label}", "xgb", [], enc, r),
              (f"RQ3 random: RQ2 no roadway + {label}", "xgb", road, enc, r),
              (f"RQ3 random: image-only {label}", "xgb", NO_RECORDS, enc, r)]
    return c


def steps():
    s = []
    # fixnorm: RQ1/RQ2/image-only reruns with the fixed embeddings, and their paired gaps.
    for enc in ("resnet50", "dinov3_sat"):
        label = ENCODERS[enc]
        rq1 = f"RQ1 XGBoost + {label} fixed norm"
        rq2 = f"RQ2 no roadway + {label} fixed norm"
        s += [gbdt("fixnorm", rq1, embeddings=enc),
              gbdt("fixnorm", rq2, "--drop-groups", "roadway", embeddings=enc),
              gap("fixnorm", f"RQ1 gap: {label} fixed norm vs E1", preds_of(rq1), E1),
              gap("fixnorm", f"RQ2 gap: {label} fixed norm vs no roadway", preds_of(rq2), NOROAD)]
    s.append(gbdt("fixnorm", "Image-only XGBoost + DINOv3-SAT fixed norm", *NO_RECORDS, embeddings="dinov3_sat"))

    # frozen: cross-fitted one-column score from frozen embeddings.
    for enc in ("resnet50", "dinov3_sat"):
        s.append(Step(f"frozen OOF score {enc}", "frozen", [PY, "src/frozen_oof.py", "--embeddings", enc],
                      [f"data/embeddings_{enc}.parquet"], done_kind="file",
                      done_path=f"data/embeddings_{enc}_frozen_oof.parquet"))

    # finetune (cluster): sweep, then seeds and folds at the best sweep LR.
    for enc, cfg in SWEEP.items():
        for lr in cfg["lrs"]:
            s.append(finetune_run("finetune", ["--encoder", enc, "--lr", str(lr), "--seed", "0",
                                               "--save-embeddings", *cfg["extra"]]))
        lr = best_lr(enc)
        if lr is None:
            s.append(Step(f"finetune {enc} seeds and folds", "finetune", [], where="cluster",
                          done_kind="never", note=f"waits for the whole {enc} sweep to be DONE and synced"))
            continue
        for seed in SEEDS:
            s.append(finetune_run("finetune", ["--encoder", enc, "--lr", str(lr), "--seed", str(seed),
                                               *cfg["extra"]]))
        folds = [finetune_run("finetune", ["--encoder", enc, "--lr", str(lr), "--seed", "0",
                                           "--fold", str(k), "--n-folds", str(N_FOLDS), *cfg["extra"]])
                 for k in range(N_FOLDS)]
        s += folds
        # combine: the fold runs -> data/embeddings_<enc>_ft_oof.parquet
        runs = [f"results/finetune/{f.done_path}" for f in folds]
        s.append(Step(f"combine {enc}_ft_oof", "combine",
                      [PY, "src/crossfit.py", "--runs", *runs, "--name", f"{enc}_ft_oof"],
                      [done_file(f.done_path) for f in folds], done_kind="file",
                      done_path=f"data/embeddings_{enc}_ft_oof.parquet"))
        # fusion_ft: the fine-tuned model itself, image-only, one row per seed.
        for seed in (0, *SEEDS):
            run = finetune_args(["--encoder", enc, "--lr", str(lr), "--seed", str(seed), *cfg["extra"]]).run
            s.append(score("fusion_ft", f"Image-only {ENCODERS[enc]} fine-tuned (seed {seed})",
                           f"results/finetune/{run}/test_preds.csv", f"finetune.py run {run}"))

    # fusion_ft: frozen vs fine-tuned one-column score, image-only and in XGBoost fusion.
    for enc in SWEEP:
        label = ENCODERS[enc]
        for kind, emb in (("frozen", f"{enc}_frozen_oof"), ("fine-tuned", f"{enc}_ft_oof")):
            s.append(score("fusion_ft", f"Image-only {label} {kind} OOF score",
                           f"results/finetune/{emb}/test_preds.csv", f"cross-fitted one-column score {emb}"))
            rq1 = f"RQ1 XGBoost + {label} {kind} score"
            rq2 = f"RQ2 no roadway + {label} {kind} score"
            s += [gbdt("fusion_ft", rq1, "--pca", "0", embeddings=emb),
                  gbdt("fusion_ft", rq2, "--drop-groups", "roadway", "--pca", "0", embeddings=emb),
                  gap("fusion_ft", f"RQ1 gap: {label} {kind} score vs E1", preds_of(rq1), E1),
                  gap("fusion_ft", f"RQ2 gap: {label} {kind} score vs no roadway", preds_of(rq2), NOROAD)]
        for rq, ref in (("RQ1 XGBoost", "E1"), ("RQ2 no roadway", "no roadway")):
            s.append(gap("fusion_ft", f"{rq.split()[0]} gap: {label} fine-tuned vs frozen score",
                         preds_of(f"{rq} + {label} fine-tuned score"), preds_of(f"{rq} + {label} frozen score")))

    # rq3: the same models on split_random; gaps are paired within the random split.
    r = "split_random"
    e1r, nrr = "RQ3 random: E1 records-only", "RQ3 random: no roadway"
    s += [gbdt("rq3", e1r, split_col=r), gbdt("rq3", nrr, "--drop-groups", "roadway", split_col=r)]
    for enc, label in ENCODERS.items():
        rq1, rq2 = f"RQ3 random: RQ1 + {label}", f"RQ3 random: RQ2 no roadway + {label}"
        s += [gbdt("rq3", rq1, embeddings=enc, split_col=r),
              gbdt("rq3", rq2, "--drop-groups", "roadway", embeddings=enc, split_col=r),
              gbdt("rq3", f"RQ3 random: image-only {label}", *NO_RECORDS, embeddings=enc, split_col=r),
              gap("rq3", f"RQ3 random gap: RQ1 {label} vs E1", preds_of(rq1), preds_of(e1r), r),
              gap("rq3", f"RQ3 random gap: RQ2 {label} vs no roadway", preds_of(rq2), preds_of(nrr), r)]

    # vintage: image-only AUPRC within each NAIP year.
    vint = [preds_of("Image-only XGBoost + DINOv3-SAT fixed norm")]
    for enc in SWEEP:
        vint += [f"results/finetune/{enc}_frozen_oof/test_preds.csv", f"results/finetune/{enc}_ft_oof/test_preds.csv"]
    for p in vint:
        s.append(Step(f"by vintage {p}", "vintage", [PY, "src/score_by_vintage.py", p], [p],
                      done_kind="vintage", done_path=p))
    # tabpfn: cluster runs (predictions only), then scored here through evaluate.py.
    for name, flags in TABPFN_RUNS:
        run = slug(name)
        extra = ["--version", TABPFN["version"]] + (["--max-train", str(TABPFN["max_train"])] if TABPFN["max_train"] else [])
        s.append(Step(f"tabpfn {run}", "tabpfn", ["sbatch", "-J", f"tabpfn_{run}", "slurm/tabpfn.sbatch",
                                                 "--name", f"'{name}'", *flags, *extra],
                      ["data/features.parquet"] + [f"data/embeddings_{f}.parquet" for f in flags if f.endswith("_oof")],
                      "cluster", "tabpfn", run))
        cfg = REPO_ROOT / "results" / "tabpfn" / run / "config.json"
        notes = ""
        if cfg.exists():
            c = json.loads(cfg.read_text())
            image = f"records + image score ({c['embeddings']})" if c.get("embeddings") else "records-only"
            notes = (f"TabPFN {c['version']} {image}; features={c['features']}; "
                     f"dropped={'+'.join(c['dropped']) or 'none'}; budget=none (in-context, no tuning); "
                     f"train rows {c['train_rows']:,} of {c['train_rows_available']:,}; val_auprc={c['val_auprc']:.4f}")
        st = score("tabpfn", name, f"results/tabpfn/{run}/test_preds.csv", notes)
        st.needs.append(f"results/tabpfn/{run}/DONE")
        s.append(st)
    s.append(gap("tabpfn", "Records gap: TabPFN vs E1 XGBoost", "results/tabpfn/tabpfn_records_only/test_preds.csv", E1))
    for enc, label in (("resnet_50", "ResNet-50"), ("dinov3_sat", "DINOv3-SAT")):
        s.append(gap("tabpfn", f"RQ1 gap: TabPFN + {label} fine-tuned score vs TabPFN",
                     f"results/tabpfn/tabpfn_{enc}_fine_tuned_score/test_preds.csv",
                     "results/tabpfn/tabpfn_records_only/test_preds.csv"))
        s.append(gap("tabpfn", f"RQ2 gap: TabPFN no roadway + {label} fine-tuned score vs TabPFN no roadway",
                     f"results/tabpfn/tabpfn_no_roadway_{enc}_fine_tuned_score/test_preds.csv",
                     "results/tabpfn/tabpfn_no_roadway/test_preds.csv"))
    s.append(gap("tabpfn", "RQ2 gap: TabPFN vs TabPFN no roadway", "results/tabpfn/tabpfn_records_only/test_preds.csv",
                 "results/tabpfn/tabpfn_no_roadway/test_preds.csv"))


    # seeds: every model in report Tables 1 to 3 again with seeds 477 and 478 (476 is the original run).
    # Same names plus " (seed N)"; image inputs stay fixed, only the model's search and training seed vary.
    # The manner-of-collision ablation was first run before dist_trauma_km existed; v2 redoes it, seed 476 included.
    s.append(gbdt("seeds", "E1 no manner of collision (v2)", "--drop-groups", "crash"))
    for cfg in seed_configs():
        for sd in MODEL_SEEDS:
            name, kind, flags, emb, split_col = cfg
            seeded = f"{name} (seed {sd})"
            if kind == "ftt" and name in FTT_CLUSTER:
                run = slug(seeded)
                s.append(Step(f"ftt {run}", "seeds_ftt_cluster",
                              ["sbatch", "-J", f"ftt_{run}", "slurm/ftt.sbatch", "--name", f"'{seeded}'",
                               *flags, "--seed", str(sd)], ["data/features.parquet"], "cluster", "ftt", run))
                notes = REPO_ROOT / "results" / "ftt" / run / "notes.txt"
                st = score("seeds_ftt_cluster", seeded, f"results/ftt/{run}/test_preds.csv",
                           notes.read_text() if notes.exists() else "")
                st.needs.append(f"results/ftt/{run}/DONE")
                s.append(st)
            elif kind == "ftt":
                s.append(Step(seeded, "seeds_ftt", [PY, "src/train_ftt.py", "--name", seeded, *flags,
                                                    "--seed", str(sd)], ["data/features.parquet"]))
            else:
                s.append(gbdt("seeds", seeded, *flags, "--seed", str(sd), split_col=split_col,
                              embeddings=emb, model=kind))
    for name, flags in TABPFN_RUNS:
        for sd in MODEL_SEEDS:
            seeded = f"{name} (seed {sd})"
            run = slug(seeded)
            extra = ["--version", TABPFN["version"], "--seed", str(sd)]
            s.append(Step(f"tabpfn {run}", "seeds_tabpfn",
                          ["sbatch", "-J", f"tabpfn_{run}", "slurm/tabpfn.sbatch", "--name", f"'{seeded}'",
                           *flags, *extra],
                          ["data/features.parquet"] + [f"data/embeddings_{f}.parquet" for f in flags
                                                       if f.endswith("_oof")], "cluster", "tabpfn", run))
            st = score("seeds_tabpfn", seeded, f"results/tabpfn/{run}/test_preds.csv",
                       f"TabPFN {TABPFN['version']}; budget=none (in-context, no tuning); seed={sd}")
            st.needs.append(f"results/tabpfn/{run}/DONE")
            s.append(st)

    # analysis: subgroups (urban/rural, county) for the records, fusion and image-only models.
    from error_analysis import MODELS
    s.append(Step("error analysis by urban/rural and county", "analysis", [PY, "src/error_analysis.py"],
                  sorted({m[2] for m in MODELS} | {m[3] for m in MODELS if m[3]}), done_kind="file",
                  done_path="results/error_analysis/subgroups.csv"))
    names = [x.name for x in s]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        sys.exit(f"duplicate step names: {dup}")
    return s


def cluster_state():
    """(finished run names, queued or running job names) on the cluster, or (None, None) if unreachable."""
    cmd = (f"cd {CLUSTER_DIR} && ls -d results/finetune/*/DONE results/tabpfn/*/DONE results/ftt/*/DONE 2>/dev/null; echo ===; "
           "squeue -h -u $USER -o %j")
    try:
        out = subprocess.run(["ssh", "-o", "ConnectTimeout=10", CLUSTER, cmd], capture_output=True,
                             text=True, timeout=60, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return None, None
    done, queued = out.split("===")
    return ({"/".join(line.split("/")[1:3]) for line in done.split()}, set(queued.split()))


def state(step, ctx):
    scored = ctx["scored"]
    if step.done_kind == "score" and step.name in scored:
        return "done", ""
    if step.done_kind == "vintage" and step.done_path in ctx["vintage"]:
        return "done", ""
    if step.done_kind == "file" and (REPO_ROOT / step.done_path).exists():
        return "done", ""
    if step.done_kind == "finetune":
        if (FT / step.done_path / "DONE").exists():
            return "done", ""
        if ctx["remote_done"] is not None and f"finetune/{step.done_path}" in ctx["remote_done"]:
            return "done on cluster", "run sync"
        if ctx["queued"] is not None and step.done_path in ctx["queued"]:
            return "queued/running", ""
    if step.done_kind in ("tabpfn", "ftt"):  # results/<kind>/<run>/DONE, job name <kind>_<run>
        k = step.done_kind
        if (REPO_ROOT / "results" / k / step.done_path / "DONE").exists():
            return "done", ""
        if ctx["remote_done"] is not None and f"{k}/{step.done_path}" in ctx["remote_done"]:
            return "done on cluster", "run sync"
        if ctx["queued"] is not None and f"{k}_{step.done_path}" in ctx["queued"]:
            return "queued/running", ""
    if step.done_kind == "never":
        return "waiting", step.note
    missing = [p for p in step.needs if not (REPO_ROOT / p).exists()]
    if missing:
        return "waiting", "needs " + ", ".join(missing)
    return "ready", ""


def context(with_cluster=True):
    scored = set(pd.read_csv(SCORES).name) if SCORES.exists() else set()
    vintage = set(pd.read_csv(VINTAGE).pred_file) if VINTAGE.exists() else set()
    remote_done, queued = cluster_state() if with_cluster else (None, None)
    return {"scored": scored, "vintage": vintage, "remote_done": remote_done, "queued": queued}


def status(args):
    ctx = context(not args.no_cluster)
    if ctx["remote_done"] is None and not args.no_cluster:
        print("(cluster not reachable: cluster steps show local state only)\n")
    order = GROUPS
    group = None
    for st in sorted(steps(), key=lambda st: order.index(st.group)):  # stable: keeps order within a group
        if args.group and st.group != args.group:
            continue
        if st.group != group:
            group = st.group
            print(f"\n[{group}]")
        s, why = state(st, ctx)
        print(f"  {s:15s} {st.name}{'   (' + why + ')' if why else ''}")


def push_code():
    subprocess.run(["rsync", "-a", "--exclude", "__pycache__", "src", "slurm", f"{CLUSTER}:{CLUSTER_DIR}/"],
                   cwd=REPO_ROOT, check=True)


def run(args):
    """Run the group's ready steps one at a time, re-checking after each, so a step
    whose inputs another step just made (a gap after its model) runs in the same call."""
    cluster = any(st.where == "cluster" for st in steps() if st.group == args.group)
    ctx = context(cluster)
    if cluster and ctx["remote_done"] is None:
        sys.exit("cluster not reachable; not submitting")
    if cluster and not args.dry_run:
        push_code()
    tried = set()
    while True:
        st = next((st for st in steps() if st.group == args.group and st.name not in tried
                   and state(st, ctx)[0] == "ready"), None)
        if st is None:
            break
        tried.add(st.name)
        if st.where == "cluster":
            cmd = ["ssh", CLUSTER, f"cd {CLUSTER_DIR} && " + " ".join(st.cmd)]
        else:
            cmd = st.cmd
        print(f"\n== {st.name}\n   {' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        rc = subprocess.run(cmd, cwd=REPO_ROOT).returncode
        if rc != 0:
            sys.exit(f"step failed (exit {rc}): {st.name}")
        ctx = context(cluster)
    if not tried:
        print(f"nothing ready to run in {args.group}; see `python src/experiments.py status`")


def sync(args):
    """Fine-tuning results without checkpoints or per-run embeddings, and new frozen embeddings.

    Unfinished runs come back too (their epochs.csv shows progress) but count as
    done only once their DONE file is here. Frozen embeddings are copied only when
    no embedding job is queued or running, so a half-written file is never copied.
    """
    remote_done, queued = cluster_state()
    if remote_done is None:
        sys.exit("cluster not reachable")
    subprocess.run(["rsync", "-a", "--exclude", "*.pt", "--exclude", "*.tmp", "--exclude", "embeddings.parquet",
                    f"{CLUSTER}:{CLUSTER_DIR}/results/finetune/", str(FT) + "/"], check=True)
    for kind in ("tabpfn", "ftt"):  # no check: results/<kind> may not exist on the cluster yet
        subprocess.run(["rsync", "-a", f"{CLUSTER}:{CLUSTER_DIR}/results/{kind}", str(REPO_ROOT / "results") + "/"])
    print(f"synced results/finetune, results/tabpfn and results/ftt ({len(remote_done)} finished runs on the cluster)")
    if any(j.startswith("embed") for j in queued):
        print("an embedding job is still queued or running; not copying embeddings yet")
        return
    for enc in ENCODERS:
        name = f"embeddings_{enc}.parquet"
        # macOS rsync (openrsync) has no --ignore-missing-args, so check the file exists first.
        there = subprocess.run(["ssh", CLUSTER, f"test -f {CLUSTER_DIR}/data/{name}"]).returncode == 0
        if there and not (DATA / name).exists():
            subprocess.run(["rsync", "-a", f"{CLUSTER}:{CLUSTER_DIR}/data/{name}", str(DATA) + "/"], check=True)
            print(f"copied data/{name}")
    # Rows the cluster appended to embedding_runs.csv that are not here yet.
    runs_csv = REPO_ROOT / "results" / "embeddings" / "embedding_runs.csv"
    remote = subprocess.run(["ssh", CLUSTER, f"cat {CLUSTER_DIR}/results/embeddings/embedding_runs.csv"],
                            capture_output=True, text=True).stdout
    if remote.strip():
        from io import StringIO
        r, here = pd.read_csv(StringIO(remote)), pd.read_csv(runs_csv)
        key = ["date", "encoder", "norm", "file"]
        new = r.merge(here[key], on=key, how="left", indicator=True).query("_merge == 'left_only'")[r.columns]
        if len(new):
            new.to_csv(runs_csv, mode="a", header=False, index=False)
            print(f"added {len(new)} row(s) from the cluster to {runs_csv.relative_to(REPO_ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("status")
    p.add_argument("group", nargs="?")
    p.add_argument("--no-cluster", action="store_true", help="skip the ssh check")
    p = sub.add_parser("run")
    p.add_argument("group", choices=GROUPS)
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("sync")
    args = ap.parse_args()
    {"status": status, "run": run, "sync": sync}[args.cmd](args)


if __name__ == "__main__":
    main()
