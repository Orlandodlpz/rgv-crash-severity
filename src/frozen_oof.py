"""Cross-fitted one-column image score from FROZEN embeddings, the baseline for fine-tuning.

Usage (from the repo root, on the Mac; minutes, no GPU):
    python src/frozen_oof.py --embeddings resnet50          # -> data/embeddings_resnet50_frozen_oof.parquet

Fusion with fine-tuned models uses one cross-fitted image score per tile
(crossfit.py), while RQ1 used 64 PCA dimensions of the frozen embeddings. To
compare frozen with fine-tuned changing one thing only, this script builds the
same one-column score from the frozen embeddings:

  per fold k of the same grid-cell folds as finetune.py (assign_folds):
    standardize and PCA 64 (fit on the fold's training tiles), then a logistic
    regression with the same label and weights as finetune.py (K+A share,
    weighted by crash count; fit as a K+A row with weight ka and a non-K+A row
    with weight n - ka per tile). C is chosen per fold on val crash AUPRC, the
    way finetune.py picks its epoch on val.

Each fold is written as a run folder like finetune.py's (config.json,
tile_scores.parquet, DONE) under results/finetune/<embeddings>_frozen_lr_fold<k>of5/,
then crossfit.py's combine and write_outputs give
data/embeddings_<embeddings>_frozen_oof.parquet and val/test predictions.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossfit import OUT_ROOT, combine, write_outputs  # noqa: E402
from finetune import FOLD_SEED, assign_folds, crash_metrics, load_tables  # noqa: E402
from tile_dataset import REPO_ROOT  # noqa: E402

C_GRID = (1e-3, 1e-2, 1e-1, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", required=True, help="resnet50, dinov3_sat, satlas_aerial")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--pca", type=int, default=64)
    args = ap.parse_args()

    tiles, crashes = load_tables()
    emb = pd.read_parquet(REPO_ROOT / "data" / f"embeddings_{args.embeddings}.parquet")
    pos = pd.Index(emb.tile_key).get_indexer(tiles.tile_key)
    if (pos < 0).any():
        sys.exit(f"{(pos < 0).sum():,} tiles have no embedding")
    E = emb[[c for c in emb.columns if c.startswith("emb_")]].to_numpy(np.float32)[pos]
    fold = assign_folds(tiles, args.n_folds)
    split = tiles.split_spatial.to_numpy()
    n, ka = tiles.n.to_numpy(float), tiles.ka.to_numpy(float)
    val_rows = np.flatnonzero(split == "val")
    val_crashes = crashes[crashes["row"].isin(val_rows)]

    run_dirs = []
    for k in range(args.n_folds):
        tr = np.flatnonzero((split == "train") & (fold != k))
        scaler = StandardScaler().fit(E[tr])
        pca = PCA(n_components=args.pca, random_state=0).fit(scaler.transform(E[tr]))
        Z = pca.transform(scaler.transform(E)).astype(np.float32)
        # Each tile as a K+A row (weight ka) and a non-K+A row (weight n - ka).
        X = np.concatenate([Z[tr], Z[tr]])
        y = np.concatenate([np.ones(len(tr)), np.zeros(len(tr))])
        w = np.concatenate([ka[tr], n[tr] - ka[tr]])
        keep = w > 0
        best = None
        for C in C_GRID:
            clf = LogisticRegression(C=C, max_iter=5000).fit(X[keep], y[keep], sample_weight=w[keep])
            logit = clf.decision_function(Z).astype(np.float32)
            auprc, roc = crash_metrics(logit, val_crashes)
            print(f"fold {k}  C {C:g}  val AUPRC {auprc:.4f}  ROC {roc:.3f}")
            if best is None or auprc > best[0]:
                best = (auprc, C, logit)
        auprc, C, logit = best
        out = OUT_ROOT / f"{args.embeddings}_frozen_lr_fold{k}of{args.n_folds}"
        out.mkdir(parents=True, exist_ok=True)
        cfg = {"encoder": args.embeddings, "model": "frozen PCA + logistic regression", "pca": args.pca,
               "C": C, "val_auprc": auprc, "fold": k, "n_folds": args.n_folds, "fold_seed": FOLD_SEED,
               "norm": None, "lr": None, "seed": 0, "train_blocks": None, "smoke": False,
               "explained_variance": float(pca.explained_variance_ratio_.sum())}
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        pq.write_table(pa.table({"tile_key": tiles.tile_key.to_numpy(), "split": split, "fold": fold,
                                 "logit": logit}), out / "tile_scores.parquet")
        (out / "DONE").write_text(f"C {C:g}, val AUPRC {auprc:.5f}, {datetime.now().isoformat(timespec='seconds')}\n")
        run_dirs.append(out)
        print(f"fold {k}: chose C {C:g} (val AUPRC {auprc:.4f}), PCA {args.pca} keeps "
              f"{pca.explained_variance_ratio_.sum():.0%} of variance")

    write_outputs(combine(run_dirs), f"{args.embeddings}_frozen_oof")


if __name__ == "__main__":
    main()
