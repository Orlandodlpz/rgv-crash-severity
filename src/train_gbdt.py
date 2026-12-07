"""Records-only gradient-boosted trees: XGBoost, LightGBM or CatBoost, with the
same tuning budget and the same split rules for all three.

Usage (from the repo root):
    python src/train_gbdt.py --model lgbm --name "LightGBM records-only"
    python src/train_gbdt.py --model catboost --name "CatBoost records-only"
    python src/train_gbdt.py --model lgbm --name "LightGBM no location" --no-location
    python src/train_gbdt.py --model xgb --name "..." --drop-groups roadway

Tuning: random search with a fixed budget (--trials, default 30). Every trial
trains on split_spatial train only, with early stopping on val; the trial
with the best val AUPRC is kept and scores test exactly once. The budget is
written into the results row, because every model in the project must get
the same one (CLAUDE.md). src/train_xgb.py is this script with --model xgb.

Writes, under results/<run-slug>/:
    test_preds.csv, val_preds.csv   Crash ID, score
    trials.csv                      every trial's params and val AUPRC
and appends one row to results/scores.csv through evaluate.py.

Features: all columns of features.parquet except keys and labels. --drop-groups
removes groups from build_features.FEATURE_GROUPS (roadway, area,
conditions, crash); --no-location removes is_urban and dist_trauma_km.
Categorical columns stay categorical: XGBoost and LightGBM use them natively,
CatBoost gets them as cat_features.

Split: --split-col split_spatial (default, every result) or split_random (RQ3
only: the same model on a random split, to measure how much it overstates).
Tuning, early stopping, PCA fitting and scoring all follow the chosen column.

Image embeddings (RQ1 and RQ2 fusion): --embeddings resnet50|dinov3_sat|
satlas_aerial (or a path) joins data/embeddings_<name>.parquet onto the crashes
by tile_key. The embedding is reduced with PCA to --pca components (default
64; 0 keeps every dimension), fitted on the train split's tiles only, and
added as columns img_0 ... img_K. Every crash must have its tile in the file.
    python src/train_gbdt.py --model xgb --name "RQ1 XGBoost + ResNet-50" --embeddings resnet50
    python src/train_gbdt.py --model xgb --name "RQ2 no roadway + ResNet-50" \
        --embeddings resnet50 --drop-groups roadway
"""
import argparse
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from build_features import FEATURE_GROUPS, KEYS, LOCATION_CONTROLS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES = REPO_ROOT / "data" / "features.parquet"
RESULTS = REPO_ROOT / "results"
SEED = 476        # default model seed; --seed changes it (3-seed reruns: 476, 477, 478)
PCA_SEED = 476    # image PCA stays fixed across model seeds, so only the model varies
MAX_TREES = 2000
PATIENCE = 100

# Search spaces. pos_weight: "none" = no reweighting, "sqrt" = sqrt(neg/pos).
SPACES = {
    "xgb": {
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.02, 0.05, 0.1],
        "min_child_weight": [1, 5, 20, 50],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.5, 0.7, 1.0],
        "reg_lambda": [0.5, 1, 5, 20],
        "gamma": [0, 0.5, 2],
        "max_cat_to_onehot": [1, 8],
        "pos_weight": ["none", "sqrt"],
    },
    "lgbm": {
        "num_leaves": [7, 15, 31, 63, 127],
        "learning_rate": [0.02, 0.05, 0.1],
        "min_child_samples": [5, 20, 50, 100],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.5, 0.7, 1.0],
        "reg_lambda": [0.5, 1, 5, 20],
        "min_split_gain": [0, 0.5, 2],
        "cat_smooth": [1, 10, 50],
        "pos_weight": ["none", "sqrt"],
    },
    "catboost": {
        "depth": [4, 5, 6, 8],
        "learning_rate": [0.02, 0.05, 0.1],
        "l2_leaf_reg": [1, 3, 10, 30],
        "random_strength": [0.5, 1, 2],
        "bagging_temperature": [0, 0.5, 1],
        "one_hot_max_size": [2, 8],
        "pos_weight": ["none", "sqrt"],
    },
}
LABELS = {"xgb": "XGBoost", "lgbm": "LightGBM", "catboost": "CatBoost"}


def select_features(df, drop_groups, no_location):
    cols = [c for c in df.columns if c not in KEYS]
    dropped = []
    for g in drop_groups:
        if g not in FEATURE_GROUPS:
            sys.exit(f"Unknown group {g}; choose from {list(FEATURE_GROUPS)}")
        dropped += [c for c in FEATURE_GROUPS[g] if c in cols]
    if no_location:
        dropped += [c for c in LOCATION_CONTROLS if c in cols]
    cols = [c for c in cols if c not in dropped]
    X = df[cols].copy()
    for c in cols:  # nullable ints (flags) -> float so missing is NaN
        if isinstance(X[c].dtype, pd.api.extensions.ExtensionDtype) and not isinstance(
                X[c].dtype, pd.CategoricalDtype):
            X[c] = X[c].astype("float64")
    return X, cols, dropped


def add_embeddings(df, X, tr, name, n_pca):
    """Append image-embedding columns to X. PCA is fitted on train-split tiles only."""
    from sklearn.decomposition import PCA
    path = Path(name) if name.endswith(".parquet") else REPO_ROOT / "data" / f"embeddings_{name}.parquet"
    if not path.exists():
        sys.exit(f"{path} not found. Copy it from the shared folder into data/.")
    emb = pd.read_parquet(path)
    if "tile_key" not in emb.columns:
        sys.exit(f"{path} has no tile_key column")
    emb_cols = [c for c in emb.columns if c.startswith("emb_")]
    keys = pd.Index(emb["tile_key"].astype(str))
    if keys.has_duplicates:
        sys.exit(f"{path}: duplicate tile_key values")
    pos = keys.get_indexer(df["tile_key"].astype(str))
    if (pos < 0).any():
        sys.exit(f"{path}: {(pos < 0).sum():,} crashes have no embedding for their tile_key")
    E = emb[emb_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(E).all():
        sys.exit(f"{path}: non-finite values")
    train_tiles = np.unique(pos[tr])
    if n_pca and n_pca < E.shape[1]:
        pca = PCA(n_components=n_pca, random_state=PCA_SEED).fit(E[train_tiles])
        Z = pca.transform(E).astype(np.float32)
        kept = f"PCA {n_pca} of {E.shape[1]} dims, {pca.explained_variance_ratio_.sum():.0%} of train variance"
    else:
        Z = E
        kept = f"all {E.shape[1]} dims"
    img = pd.DataFrame(Z[pos], columns=[f"img_{i}" for i in range(Z.shape[1])], index=X.index)
    print(f"  embeddings: {path.name}, {len(keys):,} tiles, {kept} "
          f"(fitted on {len(train_tiles):,} train tiles)")
    return pd.concat([X, img], axis=1), f"{path.stem.replace('embeddings_', '')}+{kept.split(',')[0]}"


def sample_params(rng, space):
    return {k: v[rng.integers(len(v))] for k, v in space.items()}


class Fitted:
    """Uniform wrapper: predict(X) -> K+A score, n_trees, importance (gain)."""

    def __init__(self, predict, n_trees, importance):
        self.predict, self.n_trees, self.importance = predict, n_trees, importance


def fit_xgb(p, Xtr, ytr, Xva, yva, spw, n_jobs):
    import xgboost as xgb
    m = xgb.XGBClassifier(
        n_estimators=MAX_TREES, early_stopping_rounds=PATIENCE, eval_metric="aucpr",
        tree_method="hist", enable_categorical=True, scale_pos_weight=spw,
        random_state=SEED, n_jobs=n_jobs, **p)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    imp = pd.Series(m.get_booster().get_score(importance_type="gain"))
    return Fitted(lambda X: m.predict_proba(X)[:, 1], m.best_iteration + 1, imp)


def fit_lgbm(p, Xtr, ytr, Xva, yva, spw, n_jobs):
    import warnings
    import lightgbm as lgb
    warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
    m = lgb.LGBMClassifier(
        n_estimators=MAX_TREES, subsample_freq=1, scale_pos_weight=spw,
        random_state=SEED, n_jobs=n_jobs, verbose=-1, **p)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(PATIENCE, first_metric_only=True, verbose=False)])
    imp = pd.Series(m.booster_.feature_importance("gain"), index=m.booster_.feature_name())
    best = m.best_iteration_ or MAX_TREES
    return Fitted(lambda X: m.predict_proba(X, num_iteration=best)[:, 1], best, imp)


def fit_catboost(p, Xtr, ytr, Xva, yva, spw, n_jobs):
    from catboost import CatBoostClassifier, Pool
    cats = [c for c in Xtr.columns if isinstance(Xtr[c].dtype, pd.CategoricalDtype)]

    def pool(X, y=None):
        X = X.copy()
        for c in cats:
            X[c] = X[c].astype(str)
        return Pool(X, y, cat_features=cats)

    m = CatBoostClassifier(
        iterations=MAX_TREES, od_type="Iter", od_wait=PATIENCE, eval_metric="PRAUC",
        use_best_model=True, scale_pos_weight=spw, random_seed=SEED,
        thread_count=n_jobs, allow_writing_files=False, verbose=False, **p)
    m.fit(pool(Xtr, ytr), eval_set=pool(Xva, yva))
    imp = pd.Series(m.get_feature_importance(), index=Xtr.columns)
    return Fitted(lambda X: m.predict_proba(pool(X))[:, 1], m.get_best_iteration() + 1, imp)


FITTERS = {"xgb": fit_xgb, "lgbm": fit_lgbm, "catboost": fit_catboost}


def fit(model, params, Xtr, ytr, Xva, yva, ratio, n_jobs):
    p = dict(params)
    spw = float(np.sqrt(ratio)) if p.pop("pos_weight") == "sqrt" else 1.0
    return FITTERS[model](p, Xtr, ytr, Xva, yva, spw, n_jobs)


def main(default_model=None):
    global SEED
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    if default_model:
        ap.set_defaults(model=default_model)
    else:
        ap.add_argument("--model", required=True, choices=list(FITTERS))
    ap.add_argument("--name", required=True, help='e.g. "LightGBM records-only"')
    ap.add_argument("--trials", type=int, default=30, help="tuning budget (default 30)")
    ap.add_argument("--drop-groups", nargs="*", default=[], help="feature groups to remove")
    ap.add_argument("--no-location", action="store_true", help="remove is_urban, dist_trauma_km")
    ap.add_argument("--embeddings", help="resnet50, dinov3_sat, satlas_aerial, or a .parquet path")
    ap.add_argument("--pca", type=int, default=64, help="PCA components for embeddings (0 = all)")
    ap.add_argument("--split-col", default="split_spatial", choices=["split_spatial", "split_random"],
                    help="split_spatial for every result; split_random only for RQ3")
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--scores", default=None, help="default <results-dir>/scores.csv")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=SEED, help="random search and model seed (default 476)")
    ap.add_argument("--clean", default=str(ev.CLEAN), help=argparse.SUPPRESS)
    args = ap.parse_args()
    SEED = args.seed  # read by the fit_* functions
    model_name = args.model

    df = pd.read_parquet(args.features)
    df["Crash ID"] = df["Crash ID"].astype(str)
    X, cols, dropped = select_features(df, args.drop_groups, args.no_location)
    image_note = None
    if args.embeddings:
        X, image_note = add_embeddings(df, X, df[args.split_col].to_numpy() == "train",
                                       args.embeddings, args.pca)
        cols = list(X.columns)
    y = df["y_ka"].to_numpy()
    split = df[args.split_col].to_numpy()
    tr, va, te = split == "train", split == "val", split == "test"
    ratio = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
    print(f"{args.name} [{LABELS[model_name]}]: {len(cols)} features, train {tr.sum():,} / "
          f"val {va.sum():,} / test {te.sum():,} ({args.split_col})")
    print(f"  dropped: {dropped or 'none'}")
    missing_loc = [c for c in LOCATION_CONTROLS if c not in df.columns]
    if missing_loc and not args.no_location:
        print(f"  note: {missing_loc} not in features.parquet yet")

    rng = np.random.default_rng(SEED)
    trials, best = [], None
    t0 = time.time()
    for i in range(args.trials):
        params = sample_params(rng, SPACES[model_name])
        m = fit(model_name, params, X[tr], y[tr], X[va], y[va], ratio, args.n_jobs)
        val_ap = average_precision_score(y[va], m.predict(X[va]))
        trials.append({"trial": i, **params, "n_trees": m.n_trees, "val_auprc": round(val_ap, 6)})
        if best is None or val_ap > best[0]:
            best = (val_ap, i, m)
        print(f"  trial {i + 1:3d}/{args.trials}  val AUPRC {val_ap:.4f}"
              f"{'  *' if best[1] == i else ''}")
    minutes = (time.time() - t0) / 60
    val_ap, best_i, m = best
    print(f"Best trial {best_i} (val AUPRC {val_ap:.4f}), {minutes:.1f} min tuning")

    slug = re.sub(r"[^a-z0-9]+", "_", args.name.lower()).strip("_")
    out = Path(args.results_dir) / slug
    scores = args.scores or str(Path(args.results_dir) / "scores.csv")
    out.mkdir(parents=True, exist_ok=True)
    ids = df["Crash ID"].to_numpy()
    for name, mask in [("val", va), ("test", te)]:
        pd.DataFrame({"Crash ID": ids[mask], "score": m.predict(X[mask])}) \
            .to_csv(out / f"{name}_preds.csv", index=False)
    pd.DataFrame(trials).to_csv(out / "trials.csv", index=False)

    imp = m.importance.sort_values(ascending=False)
    print("\nTop features by importance:")
    print("\n".join(f"  {k:22s} {v:8.1f}" for k, v in imp.head(10).items()))

    groups = args.drop_groups + (["location"] if args.no_location else [])
    kind = f"records + image ({image_note})" if image_note else "records-only"
    notes = (f"{LABELS[model_name]} {kind}; features={len(cols)}; dropped={'+'.join(groups) or 'none'}; "
             f"budget={args.trials} random-search trials, early stopping on val; "
             f"best trial {best_i} val_auprc={val_ap:.4f}; seed={SEED}")
    if args.split_col != "split_spatial":
        notes += f"; split={args.split_col} (RQ3 only)"
    test_file = out / "test_preds.csv"
    res = ev.evaluate(pd.read_csv(test_file), split_col=args.split_col, clean_path=args.clean)
    print(f"\n{args.name}")
    print(ev.report(res, ev.PRECISIONS))
    pred_path = test_file.resolve().relative_to(REPO_ROOT) if test_file.resolve().is_relative_to(REPO_ROOT) \
        else test_file
    ev.append_row(scores, res, SimpleNamespace(name=args.name, preds=str(pred_path),
                                               compare=None, notes=notes))
    print(f"\nSaved predictions in {out}; appended to {scores}")


if __name__ == "__main__":
    main()
