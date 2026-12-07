"""Mean +/- std over 3 seeds for every model and paired gap in report Tables 1 to 3.

Usage (from the repo root, after experiments.py groups seeds, seeds_ftt and seeds_tabpfn):
    python src/seed_summary.py          # -> results/seeds/models.csv, results/seeds/gaps.csv
    python src/seed_summary.py --check  # also re-derive one CI with evaluate.py and compare

Why: the report template asks for results as mean +/- standard deviation over at
least three seeds. Each model was trained with seeds 476 (the original run), 477
and 478. The seed changes the random search and the model's own randomness; the
features, image inputs and splits stay fixed.

For every model: test AUPRC per seed, mean and std (ddof 1), and a 95% CI for
the seed mean from the same cell bootstrap as evaluate.py (2,000 resamples of
grid cells, seed 0, percentile interval). Recall at 10% precision and ROC AUC
are seed means of the rows in results/scores.csv.

For every gap (model minus reference): the per-seed paired gaps (seed s of the
model against seed s of the reference), their mean and std, and the 95% CI and
share of resamples at or below 0 for the gap of the seed means, with both
models scored on the same resamples (paired), as in evaluate.py --compare.

Models with one run only (the frozen cross-fitted scores, which are
deterministic) have n_seeds 1 and no std.

Subgroups (report Table 5, error analysis): the same statistics within urban,
rural and county groups of the test set (error_analysis.subgroups()), each with
its own cell bootstrap over the subgroup's cells -> results/seeds/subgroups.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from experiments import ENCODERS, MODEL_SEEDS, SWEEP, TABPFN_RUNS, seed_configs  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "results" / "seeds"
SCORES = REPO_ROOT / "results" / "scores.csv"
FT_SEEDS = (0, 1, 2)  # fine-tuned image models: three full-training-set seeds


def model_list():
    """label -> (split_col, [score-row names, one per seed])."""
    m = {}
    for name, _, _, _, split_col in seed_configs():
        m[name] = (split_col, [name] + [f"{name} (seed {s})" for s in MODEL_SEEDS])
    for name, _ in TABPFN_RUNS:
        m[name] = ("split_spatial", [name] + [f"{name} (seed {s})" for s in MODEL_SEEDS])
    for enc in SWEEP:
        label = ENCODERS[enc]
        m[f"Image-only {label} fine-tuned"] = ("split_spatial",
                                               [f"Image-only {label} fine-tuned (seed {s})" for s in FT_SEEDS])
        m[f"Image-only {label} frozen OOF score"] = ("split_spatial", [f"Image-only {label} frozen OOF score"])
        m[f"Image-only {label} fine-tuned OOF score"] = ("split_spatial",
                                                         [f"Image-only {label} fine-tuned OOF score"])
    return m


def gap_list():
    """(gap label, model label, reference label)."""
    E1, NR = "E1 XGBoost records-only + trauma distance", "RQ2 no roadway fields (v2)"
    g = [("Records: TabPFN vs E1", "TabPFN records-only", E1),
         ("Location controls: E1 vs E1 no location", E1, "E1 no location controls"),
         ("Manner of collision: E1 vs E1 without it", E1, "E1 no manner of collision (v2)"),
         ("Roadway value: E1 vs no roadway", E1, NR),
         ("Roadway value: TabPFN vs TabPFN no roadway", "TabPFN records-only", "TabPFN no roadway")]
    pca = {"ResNet-50": ("RQ1 XGBoost + ResNet-50 fixed norm", "RQ2 no roadway + ResNet-50 fixed norm"),
           "DINOv3-SAT": ("RQ1 XGBoost + DINOv3-SAT fixed norm", "RQ2 no roadway + DINOv3-SAT fixed norm"),
           "Satlas": ("RQ1 XGBoost + Satlas", "RQ2 no roadway + Satlas")}
    for label, (rq1, rq2) in pca.items():
        g += [(f"RQ1: {label} 64 PCA", rq1, E1), (f"RQ2: {label} 64 PCA", rq2, NR)]
    for enc in SWEEP:
        label = ENCODERS[enc]
        for kind in ("frozen", "fine-tuned"):
            g += [(f"RQ1: {label} {kind} score", f"RQ1 XGBoost + {label} {kind} score", E1),
                  (f"RQ2: {label} {kind} score", f"RQ2 no roadway + {label} {kind} score", NR)]
        g += [(f"RQ1 TabPFN: {label} fine-tuned score", f"TabPFN + {label} fine-tuned score", "TabPFN records-only"),
              (f"RQ2 TabPFN: {label} fine-tuned score", f"TabPFN no roadway + {label} fine-tuned score",
               "TabPFN no roadway")]
    for label in ENCODERS.values():
        g += [(f"RQ3 random, RQ1: {label}", f"RQ3 random: RQ1 + {label}", "RQ3 random: E1 records-only"),
              (f"RQ3 random, RQ2: {label}", f"RQ3 random: RQ2 no roadway + {label}", "RQ3 random: no roadway")]
    return g


class Bootstrap:
    """The evaluate.py cell bootstrap for one split, with every resample kept as a
    weight matrix, so each prediction file is scored on identical resamples."""

    def __init__(self, split_col, n_boot=ev.N_BOOT, seed=ev.SEED, ids=None):
        _, rows = ev.load_split(split_col, "test")
        if ids is not None:  # a subgroup: resample only its own cells
            rows = rows[rows["Crash ID"].isin(set(ids))]
        self.rows = rows[["Crash ID", "y_ka", "cell"]].reset_index(drop=True)
        codes, uniq = pd.factorize(self.rows["cell"].to_numpy())
        rng = np.random.default_rng(seed)
        W = np.empty((n_boot, len(codes)), dtype=np.float32)
        for b in range(n_boot):  # same draws, in the same order, as evaluate.evaluate
            counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
            W[b] = counts[codes]
        self.W, self.y = W, self.rows["y_ka"].to_numpy().astype(np.float32)
        self.cache = {}

    def scores(self, pred_file):
        p = pd.read_csv(REPO_ROOT / pred_file, dtype={"Crash ID": str})
        p["Crash ID"] = p["Crash ID"].str.strip()
        s = self.rows[["Crash ID"]].merge(p, on="Crash ID", how="left")["score"].to_numpy()
        if np.isnan(s).any():
            sys.exit(f"{pred_file}: {np.isnan(s).sum()} test crashes without a score")
        return s

    def auprc(self, pred_file):
        """(point AUPRC, AUPRC on each resample)."""
        if pred_file not in self.cache:
            s = self.scores(pred_file)
            order = np.argsort(-s, kind="stable")
            ss, y = s[order], self.y[order]
            last = np.r_[np.diff(ss) != 0, True]  # end of each run of tied scores (one threshold)
            out = np.empty(len(self.W))
            for i in range(0, len(self.W), 250):
                w = self.W[i:i + 250, order]
                tp = np.cumsum(w * y, axis=1)[:, last]
                fp = np.cumsum(w * (1 - y), axis=1)[:, last]
                prec = np.divide(tp, tp + fp, out=np.ones_like(tp), where=(tp + fp) > 0)
                rec = tp / tp[:, -1:]
                out[i:i + 250] = (np.diff(np.c_[np.zeros(len(rec)), rec], axis=1) * prec).sum(axis=1)
            self.cache[pred_file] = (float(average_precision_score(self.y, s)), out)
        return self.cache[pred_file]


SUB_MODELS = ["E1 XGBoost records-only + trauma distance", "RQ2 no roadway fields (v2)",
              "RQ1 XGBoost + ResNet-50 fixed norm", "RQ1 XGBoost + DINOv3-SAT fine-tuned score",
              "RQ2 no roadway + ResNet-50 fine-tuned score", "Image-only ResNet-50 fine-tuned"]
SUB_GAPS = [("RQ1: ResNet-50 64 PCA", "RQ1 XGBoost + ResNet-50 fixed norm", SUB_MODELS[0]),
            ("RQ1: DINOv3-SAT fine-tuned score", "RQ1 XGBoost + DINOv3-SAT fine-tuned score", SUB_MODELS[0]),
            ("RQ2: ResNet-50 fine-tuned score", "RQ2 no roadway + ResNet-50 fine-tuned score", SUB_MODELS[1])]


def subgroup_table(s):
    """Seed mean +/- std, CI and lift of SUB_MODELS and SUB_GAPS within each subgroup."""
    from error_analysis import subgroups
    models = model_list()
    out = []
    for var, name, ids in subgroups():
        bs = Bootstrap("split_spatial", ids=None if var == "all" else ids)
        base = float(bs.y.mean())
        res = {}
        for m in SUB_MODELS:
            pts, bv = zip(*(bs.auprc(s.loc[n, "pred_file"]) for n in models[m][1]))
            res[m] = (np.array(pts), np.mean(bv, axis=0))
        common = {"subgroup_var": var, "subgroup": name, "n": len(bs.y), "n_pos": int(bs.y.sum()),
                  "n_cells": int(bs.rows["cell"].nunique()), "base_rate": base}
        for m in SUB_MODELS:
            pts, bm = res[m]
            lo, hi = np.percentile(bm, [2.5, 97.5])
            out.append({**common, "kind": "model", "label": m, "mean": pts.mean(), "std": pts.std(ddof=1),
                        "lo": lo, "hi": hi, "lift": pts.mean() / base, "le0_share": np.nan})
        for label, m, ref in SUB_GAPS:
            d, db = res[m][0] - res[ref][0], res[m][1] - res[ref][1]
            lo, hi = np.percentile(db, [2.5, 97.5])
            out.append({**common, "kind": "gap", "label": label, "mean": d.mean(), "std": d.std(ddof=1),
                        "lo": lo, "hi": hi, "lift": np.nan, "le0_share": float(np.mean(db <= 0))})
        print(f"  subgroup {name}: n {len(bs.y):,}, K+A {int(bs.y.sum())}", flush=True)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare one CI with evaluate.py")
    args = ap.parse_args()
    s = pd.read_csv(SCORES).drop_duplicates("name", keep="last").set_index("name")
    models, boots = model_list(), {}
    missing = [n for _, names in models.values() for n in names if n not in s.index]
    if missing:
        sys.exit(f"{len(missing)} score rows missing, e.g. {missing[:5]}; run the seeds groups first")

    rows, per_model = [], {}
    for label, (split_col, names) in models.items():
        bs = boots.setdefault(split_col, Bootstrap(split_col))
        pts, bvecs = zip(*(bs.auprc(s.loc[n, "pred_file"]) for n in names))
        mean_boot = np.mean(bvecs, axis=0)
        per_model[label] = (split_col, np.array(pts), mean_boot)
        lo, hi = np.percentile(mean_boot, [2.5, 97.5])
        r = s.loc[list(names)]
        rows.append({"model": label, "split_col": split_col, "n_seeds": len(names),
                     "auprc_seeds": " ".join(f"{v:.6f}" for v in pts), "auprc_mean": np.mean(pts),
                     "auprc_std": np.std(pts, ddof=1) if len(pts) > 1 else np.nan, "auprc_lo": lo, "auprc_hi": hi,
                     "recall_at_p10_mean": r.recall_at_p10.mean(),
                     "recall_at_p10_std": r.recall_at_p10.std(ddof=1) if len(r) > 1 else np.nan,
                     "roc_auc_mean": r.roc_auc.mean(), "roc_auc_std": r.roc_auc.std(ddof=1) if len(r) > 1 else np.nan,
                     "base_rate": float(bs.y.mean()), "score_rows": " | ".join(names)})
        print(f"{label:52s} {np.mean(pts):.4f} +/- {rows[-1]['auprc_std']:.4f} [{lo:.4f}, {hi:.4f}]", flush=True)

    grows = []
    for label, m, ref in gap_list():
        (sc_m, pm, bm), (sc_r, pr, br) = per_model[m], per_model[ref]
        if sc_m != sc_r or len(pm) != len(pr):
            sys.exit(f"{label}: models are not comparable (split or seed count differs)")
        d, db = pm - pr, bm - br
        lo, hi = np.percentile(db, [2.5, 97.5])
        grows.append({"gap": label, "model": m, "reference": ref, "split_col": sc_m,
                      "gap_seeds": " ".join(f"{v:+.6f}" for v in d), "gap_mean": d.mean(),
                      "gap_std": d.std(ddof=1), "gap_lo": lo, "gap_hi": hi, "le0_share": float(np.mean(db <= 0)),
                      "model_mean": pm.mean(), "reference_mean": pr.mean()})
        print(f"{label:52s} {d.mean():+.4f} +/- {d.std(ddof=1):.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(6).to_csv(OUT / "models.csv", index=False)
    pd.DataFrame(grows).round(6).to_csv(OUT / "gaps.csv", index=False)
    print(f"Wrote {OUT / 'models.csv'} ({len(rows)} models) and {OUT / 'gaps.csv'} ({len(grows)} gaps)")

    sub = subgroup_table(s)
    sub.round(6).to_csv(OUT / "subgroups.csv", index=False)
    print(f"Wrote {OUT / 'subgroups.csv'} ({len(sub)} rows)")

    if args.check:  # one seed's CI must equal evaluate.py's, which shows the resamples are the same
        name = "E1 XGBoost records-only + trauma distance"
        bs = boots["split_spatial"]
        _, bv = bs.auprc(s.loc[name, "pred_file"])
        lo, hi = np.percentile(bv, [2.5, 97.5])
        print(f"check {name}: here [{lo:.6f}, {hi:.6f}], scores.csv [{s.loc[name, 'auprc_lo']:.6f}, "
              f"{s.loc[name, 'auprc_hi']:.6f}]")


if __name__ == "__main__":
    main()
