"""Combine cross-fitted runs into one out-of-fold image score per tile, for fusion.

Usage (from the repo root):
    python src/crossfit.py --runs results/finetune/resnet50_lr0.0001_s0_fold{0,1,2,3,4}of5 \
        --name resnet50_ft_oof

Input: the n fold runs of finetune.py --fold k (or of frozen_oof.py), each with a
tile_scores.parquet (tile_key, split, fold, logit) and a config.json (fold,
n_folds). Every run must be finished (DONE) and use the same fold assignment.

Score per tile:
  - train tiles: the logit from the one run that held out the tile's fold, so
    no train tile is scored by a model that saw its label;
  - val and test tiles: the mean logit of all n runs (none of them saw these).

Writes:
    data/embeddings_<name>.parquet   tile_key, emb_0 (the score), one row per tile
        in tile_table() order. Fusion reads it with Elena's script, no code change:
        python src/train_gbdt.py --model xgb --embeddings <name> --pca 0 ...
    results/finetune/<name>/val_preds.csv, test_preds.csv   Crash ID, score: the
        image-only version of the same score, for evaluate.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_dataset import CRASHES, REPO_ROOT, tile_table  # noqa: E402

OUT_ROOT = REPO_ROOT / "results" / "finetune"


def combine(run_dirs):
    runs = {}
    for d in map(Path, run_dirs):
        if not (d / "DONE").exists():
            sys.exit(f"{d} is not finished (no DONE file)")
        cfg = json.loads((d / "config.json").read_text())
        if cfg.get("fold") is None:
            sys.exit(f"{d} is not a cross-fitting run (fold is None)")
        if cfg["fold"] in runs:
            sys.exit(f"fold {cfg['fold']} appears twice")
        runs[cfg["fold"]] = (cfg, pd.read_parquet(d / "tile_scores.parquet"))
    n_folds = {c["n_folds"] for c, _ in runs.values()}
    if len(n_folds) != 1 or set(runs) != set(range(n_folds.pop())):
        sys.exit(f"need exactly one run per fold 0..n-1, got folds {sorted(runs)}")
    for key in ["encoder", "norm", "lr", "seed", "train_blocks", "smoke", "fold_seed"]:
        vals = {json.dumps(c.get(key)) for c, _ in runs.values()}
        if len(vals) > 1:
            sys.exit(f"runs differ in {key}: {vals}")

    ref = runs[0][1].set_index("tile_key")
    logits = {}
    for k, (_, s) in runs.items():
        s = s.set_index("tile_key")
        if not s.index.equals(ref.index):
            sys.exit(f"fold {k} scored a different set of tiles")
        if not (s.fold.equals(ref.fold) and s.split.equals(ref.split)):
            sys.exit(f"fold {k} has a different fold or split assignment")
        logits[k] = s.logit.to_numpy()
    fold, split = ref.fold.to_numpy(), ref.split.to_numpy()
    if not ((fold >= 0) == (split == "train")).all():
        sys.exit("fold is set for non-train tiles or missing for train tiles")
    score = np.mean(np.stack([logits[k] for k in sorted(logits)]), axis=0)
    for k in logits:
        score[fold == k] = logits[k][fold == k]
    return pd.DataFrame({"tile_key": ref.index, "split": split, "score": score})


def write_outputs(scores, name, allow_partial=False):
    tiles = tile_table()
    pos = pd.Index(scores.tile_key).get_indexer(tiles.tile_key)
    if (pos < 0).any() and not allow_partial:
        sys.exit(f"{(pos < 0).sum():,} tiles have no score")
    tiles = tiles[pos >= 0]
    s = scores.score.to_numpy()[pos[pos >= 0]].astype(np.float32)
    if not np.isfinite(s).all():
        sys.exit("non-finite scores")
    emb_path = REPO_ROOT / "data" / f"embeddings_{name}.parquet"
    pq.write_table(pa.table({"tile_key": tiles.tile_key.to_numpy(), "emb_0": s}), emb_path)

    crashes = pd.read_csv(CRASHES, usecols=["Crash ID", "tile_key", "split_spatial"], dtype={"Crash ID": str})
    crashes["Crash ID"] = crashes["Crash ID"].str.strip()
    crashes = crashes.merge(pd.DataFrame({"tile_key": tiles.tile_key.to_numpy(), "score": s}), on="tile_key")
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        crashes.loc[crashes.split_spatial == split, ["Crash ID", "score"]].to_csv(out / f"{split}_preds.csv", index=False)
    print(f"Wrote {emb_path} ({len(tiles):,} tiles) and {out}/val_preds.csv, test_preds.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", required=True, help="e.g. resnet50_ft_oof")
    ap.add_argument("--allow-partial", action="store_true", help="smoke tests only: runs scored a tile subset")
    args = ap.parse_args()
    write_outputs(combine(args.runs), args.name, args.allow_partial)


if __name__ == "__main__":
    main()
