"""Records-only XGBoost (E1, and the RQ2 ablations) on data/features.parquet.

Usage (from the repo root):
    python src/train_xgb.py --name "E1 XGBoost records-only"
    python src/train_xgb.py --name "E1 no location" --no-location
    python src/train_xgb.py --name "RQ2 no roadway" --drop-groups roadway

Tuning: random search with a fixed budget (--trials, default 30). Every model
is trained on split_spatial train only, with early stopping on val, and the
trial with the best val AUPRC is kept. Test is touched exactly once, by the
chosen model. The budget is written into the results row, because every
model in the project must get the same one (CLAUDE.md).

Writes, under results/<run-slug>/:
    test_preds.csv, val_preds.csv   Crash ID, score
    trials.csv                      every trial's params and val AUPRC
and appends one row to results/scores.csv through evaluate.py.

Features: all columns of features.parquet except keys and labels. --drop-groups
removes groups from build_features.FEATURE_GROUPS (roadway, area,
conditions, crash); --no-location removes is_urban and dist_trauma_km.
"""
import argparse
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from build_features import FEATURE_GROUPS, KEYS, LOCATION_CONTROLS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURES = REPO_ROOT / "data" / "features.parquet"
RESULTS = REPO_ROOT / "results"
SEED = 476

SPACE = {
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.02, 0.05, 0.1],
    "min_child_weight": [1, 5, 20, 50],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.5, 0.7, 1.0],
    "reg_lambda": [0.5, 1, 5, 20],
    "gamma": [0, 0.5, 2],
    "max_cat_to_onehot": [1, 8],
    "pos_weight": ["none", "sqrt"],  # scale_pos_weight 1, or sqrt(neg/pos)
}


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
    for c in cols:  # nullable ints (flags) -> float so XGBoost sees NaN
        if isinstance(X[c].dtype, pd.api.extensions.ExtensionDtype) and not isinstance(
                X[c].dtype, pd.CategoricalDtype):
            X[c] = X[c].astype("float64")
    return X, cols, dropped


def sample_params(rng):
    return {k: v[rng.integers(len(v))] for k, v in SPACE.items()}


def fit(params, Xtr, ytr, Xva, yva, ratio, n_jobs):
    p = dict(params)
    spw = np.sqrt(ratio) if p.pop("pos_weight") == "sqrt" else 1.0
    model = xgb.XGBClassifier(
        n_estimators=2000, early_stopping_rounds=100, eval_metric="aucpr",
        tree_method="hist", enable_categorical=True, scale_pos_weight=spw,
        random_state=SEED, n_jobs=n_jobs, **p)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, help='e.g. "E1 XGBoost records-only"')
    ap.add_argument("--trials", type=int, default=30, help="tuning budget (default 30)")
    ap.add_argument("--drop-groups", nargs="*", default=[], help="feature groups to remove")
    ap.add_argument("--no-location", action="store_true", help="remove is_urban, dist_trauma_km")
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--scores", default=None, help="default <results-dir>/scores.csv")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--clean", default=str(ev.CLEAN), help=argparse.SUPPRESS)
    args = ap.parse_args()

    df = pd.read_parquet(args.features)
    df["Crash ID"] = df["Crash ID"].astype(str)
    X, cols, dropped = select_features(df, args.drop_groups, args.no_location)
    y = df["y_ka"].to_numpy()
    split = df["split_spatial"].to_numpy()
    tr, va, te = split == "train", split == "val", split == "test"
    ratio = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)
    print(f"{args.name}: {len(cols)} features, train {tr.sum():,} / val {va.sum():,} / "
          f"test {te.sum():,}")
    print(f"  dropped: {dropped or 'none'}")
    missing_loc = [c for c in LOCATION_CONTROLS if c not in df.columns]
    if missing_loc and not args.no_location:
        print(f"  note: {missing_loc} not in features.parquet yet")

    rng = np.random.default_rng(SEED)
    trials, best = [], None
    t0 = time.time()
    for i in range(args.trials):
        params = sample_params(rng)
        model = fit(params, X[tr], y[tr], X[va], y[va], ratio, args.n_jobs)
        val_ap = average_precision_score(y[va], model.predict_proba(X[va])[:, 1])
        trials.append({"trial": i, **params, "n_trees": model.best_iteration + 1,
                       "val_auprc": round(val_ap, 6)})
        if best is None or val_ap > best[0]:
            best = (val_ap, i, model)
        print(f"  trial {i + 1:3d}/{args.trials}  val AUPRC {val_ap:.4f}"
              f"{'  *' if best[1] == i else ''}")
    minutes = (time.time() - t0) / 60
    val_ap, best_i, model = best
    print(f"Best trial {best_i} (val AUPRC {val_ap:.4f}), {minutes:.1f} min tuning")

    slug = re.sub(r"[^a-z0-9]+", "_", args.name.lower()).strip("_")
    out = Path(args.results_dir) / slug
    scores = args.scores or str(Path(args.results_dir) / "scores.csv")
    out.mkdir(parents=True, exist_ok=True)
    ids = df["Crash ID"].to_numpy()
    for name, mask in [("val", va), ("test", te)]:
        pd.DataFrame({"Crash ID": ids[mask], "score": model.predict_proba(X[mask])[:, 1]}) \
            .to_csv(out / f"{name}_preds.csv", index=False)
    pd.DataFrame(trials).to_csv(out / "trials.csv", index=False)

    imp = pd.Series(model.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    print("\nTop features by gain:")
    print("\n".join(f"  {k:22s} {v:8.1f}" for k, v in imp.head(10).items()))

    notes = (f"xgboost records-only; features={len(cols)}; dropped={'+'.join(args.drop_groups + (['location'] if args.no_location else [])) or 'none'}; "
             f"budget={args.trials} random-search trials, early stopping on val; "
             f"best trial {best_i} val_auprc={val_ap:.4f}")
    test_file = str(out / "test_preds.csv")
    res = ev.evaluate(pd.read_csv(test_file), clean_path=args.clean)
    print(f"\n{args.name}")
    print(ev.report(res, ev.PRECISIONS))
    row_args = SimpleNamespace(name=args.name, preds=str(Path(test_file).relative_to(REPO_ROOT))
                               if Path(test_file).is_relative_to(REPO_ROOT) else test_file,
                               compare=None, notes=notes)
    ev.append_row(scores, res, row_args)
    print(f"\nSaved predictions in {out}; appended to {scores}")


if __name__ == "__main__":
    main()
