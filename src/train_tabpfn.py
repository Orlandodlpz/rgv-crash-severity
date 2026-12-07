"""Records-only TabPFN (state-of-the-art tabular foundation model), on the cradle cluster GPU.

Usage (on the cluster, from ~/rgv; submitted by experiments.py, group tabpfn):
    sbatch -J tabpfn slurm/tabpfn.sbatch --name "TabPFN records-only"
    sbatch -J tabpfn_noloc slurm/tabpfn.sbatch --name "TabPFN no location" --no-location

TabPFN learns in context: it is given the training rows at prediction time and
has no hyperparameters to search, so there is no tuning budget. The results row
says so instead of claiming the 30-trial budget of the other models. Features
are the same as train_gbdt.py (select_features); categorical columns are passed
as integer codes with their indices, and missing stays its own level (code -1),
as in the other models.

Model: the tabpfn package default (--version 3.5), or --version 2.5 for the
version named in SOTA_BASELINES.md. Each version was pre-trained up to a maximum
number of training rows (2.5: 50,000; later versions store theirs in the
checkpoint). With --max-train N the split_spatial train set (90,977 crashes) is
subsampled to N rows, stratified by K+A, seed 476; the count is in the notes.

RQ2 with TabPFN: --drop-groups roadway removes the roadway fields, as in train_gbdt.py.

Image score (RQ1 and RQ2 with TabPFN): --embeddings <name> adds the one-column cross-fitted
image score data/embeddings_<name>.parquet (crossfit.py, for example resnet50_ft_oof)
as one numeric feature, joined by tile_key. Train tiles carry the score from the
fold model that did not see them, so no label leaks in.

Writes results/tabpfn/<run-slug>/: val_preds.csv, test_preds.csv (Crash ID, score),
config.json, DONE. Scoring into results/scores.csv happens on the Mac with
evaluate.py (experiments.py), like every other model.

Weights are gated: accept the license on huggingface.co (Prior-Labs/tabpfn_3_5 or
tabpfn_2_5) and the Prior Labs license (token in ~/.cache/tabpfn/auth_token),
then run once on the login node to download (--download-only).
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_gbdt import FEATURES, select_features  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "results" / "tabpfn"
SEED = 476


def make_model(version, ignore_limits, n_estimators, cat_idx=None, seed=SEED):
    import torch
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    kw = dict(device="cuda" if torch.cuda.is_available() else "cpu", random_state=seed,
              ignore_pretraining_limits=ignore_limits, categorical_features_indices=cat_idx)
    if n_estimators:
        kw["n_estimators"] = n_estimators
    versions = {"2.5": ModelVersion.V2_5, "3.5": ModelVersion.V3_5}
    return TabPFNClassifier.create_default_for_version(versions[version], **kw)


def encode(X):
    """Categoricals to integer codes (missing = -1, its own level); returns X, categorical indices."""
    X = X.copy()
    cat_idx = []
    for i, c in enumerate(X.columns):
        if isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == object or pd.api.types.is_string_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes.astype("float32")
            cat_idx.append(i)
    return X.to_numpy(np.float32), cat_idx


def add_image_score(df, X, name):
    """Append the one-column image score (emb_0 of data/embeddings_<name>.parquet) by tile_key."""
    path = REPO_ROOT / "data" / f"embeddings_{name}.parquet"
    if not path.exists():
        sys.exit(f"{path} not found")
    emb = pd.read_parquet(path)
    if [c for c in emb.columns if c.startswith("emb_")] != ["emb_0"]:
        sys.exit(f"{path} is not a one-column score (expected only emb_0)")
    pos = pd.Index(emb.tile_key.astype(str)).get_indexer(df["tile_key"].astype(str))
    if (pos < 0).any():
        sys.exit(f"{path}: {(pos < 0).sum():,} crashes have no score for their tile")
    X = X.copy()
    X["img_score"] = emb.emb_0.to_numpy(np.float32)[pos]
    if not np.isfinite(X["img_score"]).all():
        sys.exit(f"{path}: non-finite scores")
    return X


def stratified_subsample(y, n, seed=SEED):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pos = round(n * len(pos) / len(y))
    keep = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n - n_pos, replace=False)])
    return np.sort(keep)


def predict(model, X, batch):
    return np.concatenate([model.predict_proba(X[i:i + batch])[:, 1] for i in range(0, len(X), batch)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", help='e.g. "TabPFN records-only"')
    ap.add_argument("--no-location", action="store_true", help="remove is_urban, dist_trauma_km")
    ap.add_argument("--drop-groups", nargs="*", default=[], help="feature groups to remove (RQ2: roadway)")
    ap.add_argument("--version", choices=["3.5", "2.5"], default="3.5")
    ap.add_argument("--embeddings", default=None, help="one-column image score, e.g. resnet50_ft_oof")
    ap.add_argument("--max-train", type=int, default=None, help="stratified subsample of train rows")
    ap.add_argument("--ignore-limits", action="store_true", help="allow more rows than pre-training")
    ap.add_argument("--n-estimators", type=int, default=None, help="default: the package's")
    ap.add_argument("--batch", type=int, default=10_000, help="prediction batch size")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: N train and N val/test rows")
    ap.add_argument("--download-only", action="store_true", help="download the weights (login node)")
    ap.add_argument("--seed", type=int, default=SEED, help="TabPFN random_state (default 476)")
    args = ap.parse_args()

    if args.download_only:
        m = make_model(args.version, False, None)
        rng = np.random.default_rng(0)
        m.fit(rng.normal(size=(64, 3)).astype(np.float32), np.r_[np.zeros(32), np.ones(32)])
        print(f"TabPFN {args.version} weights are available")
        return
    if not args.name:
        ap.error("--name is required")

    df = pd.read_parquet(FEATURES)
    df["Crash ID"] = df["Crash ID"].astype(str)
    X, cols, dropped = select_features(df, args.drop_groups, args.no_location)
    if args.embeddings:
        X = add_image_score(df, X, args.embeddings)
        cols = list(X.columns)
    X, cat_idx = encode(X)
    y = df["y_ka"].to_numpy().astype(int)
    split = df["split_spatial"].to_numpy()
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
    if args.limit:
        rng = np.random.default_rng(0)
        tr, va, te = (np.sort(rng.choice(ix, min(args.limit, len(ix)), replace=False)) for ix in (tr, va, te))
    n_all_train = len(tr)
    if args.max_train and args.max_train < len(tr):
        tr = tr[stratified_subsample(y[tr], args.max_train)]
    print(f"{args.name}: TabPFN {args.version}, {len(cols)} features ({len(cat_idx)} categorical), "
          f"train {len(tr):,} of {n_all_train:,} (K+A {y[tr].sum()}), val {len(va):,}, test {len(te):,}; "
          f"dropped {dropped or 'none'}; image {args.embeddings or 'none'}", flush=True)

    slug = re.sub(r"[^a-z0-9]+", "_", args.name.lower()).strip("_") + ("_limit" if args.limit else "")
    out = OUT_ROOT / slug
    if (out / "DONE").exists():
        print(f"{out} is already finished (DONE exists); nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = make_model(args.version, args.ignore_limits, args.n_estimators, cat_idx, args.seed)
    model.fit(X[tr], y[tr])
    fit_s = time.time() - t0
    preds = {}
    for name, ix in (("val", va), ("test", te)):
        t1 = time.time()
        preds[name] = predict(model, X[ix], args.batch)
        print(f"  {name}: AUPRC {average_precision_score(y[ix], preds[name]):.4f} "
              f"({time.time() - t1:.0f} s)", flush=True)
        pd.DataFrame({"Crash ID": df["Crash ID"].to_numpy()[ix], "score": preds[name]}) \
            .to_csv(out / f"{name}_preds.csv", index=False)
    cfg = {"name": args.name, "version": args.version, "features": len(cols), "categorical": len(cat_idx),
           "dropped": dropped, "embeddings": args.embeddings, "train_rows": int(len(tr)), "train_rows_available": int(n_all_train),
           "max_train": args.max_train, "ignore_limits": args.ignore_limits, "n_estimators": args.n_estimators,
           "limit": args.limit, "fit_seconds": round(fit_s), "total_seconds": round(time.time() - t0),
           "val_auprc": float(average_precision_score(y[va], preds["val"])), "seed": args.seed,
           "finished": datetime.now().isoformat(timespec="seconds")}
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out / "DONE").write_text(f"val AUPRC {cfg['val_auprc']:.5f}, {cfg['finished']}\n")
    print(f"Wrote {out} in {cfg['total_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
