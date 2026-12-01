"""Frozen image embeddings, one row per tile (Phase 2, Track A).

Usage (from the repo root):
    python src/embed.py --encoder resnet50                  # vintage norm (default)
    python src/embed.py --encoder resnet50 --norm scale     # plain ImageNet preprocessing
    python src/embed.py --encoder dinov3_sat                # needs `hf auth login` (gated)
    python src/embed.py --encoder satlas_aerial
    python src/embed.py --encoder dinov3_sat --packed       # on the cluster: packed array, no TIFFs

Encoders: resnet50 (ImageNet, 2048-d average pool), dinov3_sat
(facebook/dinov3-vitl16-pretrain-sat493m, 1024-d CLS token), satlas_aerial
(SatlasPretrain Aerial_SwinB_SI, 1024-d average pool of the last Swin stage).

Writes data/embeddings_<encoder>.parquet (with --norm scale:
data/embeddings_<encoder>_scale.parquet): columns tile_key, emb_0 ... emb_N,
one row per tile in crashes_clean.csv, float32. This is the handoff file in
BRIEFING.md; fusion joins it to features.parquet on tile_key.

Encoders take RGB only (NIR is dropped). Inputs go through NaipTiles
(tile_dataset.py). With --norm vintage each NAIP year is standardized with its
own band stats, then put on the scale the encoder expects (input_targets()):
ResNet-50 and DINOv3 normalize their input as (x - mean) / std, so they get
the per-year z-scores directly; Satlas takes plain 0 to 1 input, so its
z-scores are mapped onto the pooled NAIP stats. With --norm scale the input is
the encoder's standard preprocessing with no vintage correction.

Fixed Nov 30: until then --norm vintage mapped ResNet-50 and DINOv3 inputs onto
their mean and std on the 0 to 1 scale and never applied (x - mean) / std, so
those encoders saw inputs with mean about 0.45 and std about 0.22 instead of
about 0 and 1. Embeddings made before the fix are in data/old_badnorm/.

After embedding, a vintage probe: logistic regression from the embedding to
naip_year, trained on split_spatial train tiles and scored (ROC AUC) on test
tiles. 0.5 means the encoder cannot tell 2020 from 2022 tiles; near 1.0 means
the vintage shift survives into the embedding. One row per run is appended to
results/embeddings/embedding_runs.csv.
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_dataset import (IMAGENET_MEAN, IMAGENET_STD, REPO_ROOT, RGB, STATS_CSV, NaipTiles,  # noqa: E402
                          PackedTiles, tile_table)

RUNS_CSV = REPO_ROOT / "results" / "embeddings" / "embedding_runs.csv"


DINOV3_ID = "facebook/dinov3-vitl16-pretrain-sat493m"
SATLAS_URL = "https://huggingface.co/allenai/satlas-pretrain/resolve/main/aerial_swinb_si.pth"
SATLAS_CACHE = Path.home() / ".cache" / "satlas" / "aerial_swinb_si.pth"


# Each builder returns (model, mean, std): the model maps [B, 3, 224, 224] to
# [B, D], and mean/std are the encoder's pretraining input stats (0 to 1 scale).
# mean None means the encoder takes plain 0 to 1 input with no mean/std step.

def build_resnet50():
    from torchvision.models import ResNet50_Weights, resnet50
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Identity()  # 2048-d global average pool output
    return model, IMAGENET_MEAN, IMAGENET_STD


class Dinov3Cls(torch.nn.Module):
    def __init__(self, hf_model):
        super().__init__()
        self.hf = hf_model

    def forward(self, x):
        return self.hf(pixel_values=x).pooler_output  # CLS token after the final norm, 1024-d


def build_dinov3():
    # Gated: accept Meta's license on Hugging Face and run `hf auth login` first.
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(DINOV3_ID)
    return Dinov3Cls(AutoModel.from_pretrained(DINOV3_ID)), tuple(proc.image_mean), tuple(proc.image_std)


class SatlasPooled(torch.nn.Module):
    def __init__(self, satlas_model):
        super().__init__()
        self.backbone = satlas_model.backbone

    def forward(self, x):
        return self.backbone(x)[-1].mean((2, 3))  # last Swin stage [B, 1024, 7, 7], average pooled


def build_satlas():
    # Satlas aerial models were pretrained on NAIP and take RGB divided by 255.
    # The package re-downloads the 350 MB weights on every call, so cache them.
    import requests
    from satlaspretrain_models.model import Model
    from satlaspretrain_models.utils import Backbone
    if not SATLAS_CACHE.exists():
        SATLAS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(SATLAS_URL, timeout=600)
        r.raise_for_status()
        SATLAS_CACHE.write_bytes(r.content)
    weights = torch.load(SATLAS_CACHE, map_location="cpu")
    return SatlasPooled(Model(3, False, Backbone.SWINB, fpn=False, weights=weights)), None, None


def pooled_naip_rgb():
    """Mean and std of R, G, B over both NAIP years (0 to 1 scale), weighted by pixel count."""
    s = pd.read_csv(STATS_CSV)
    n = s.valid_px.to_numpy(float)
    m = np.array([(s[f"mean_{b}"] * n).sum() / n.sum() for b in "rgb"])
    sq = np.array([((s[f"std_{b}"] ** 2 + s[f"mean_{b}"] ** 2) * n).sum() / n.sum() for b in "rgb"])
    return tuple(m / 255), tuple(np.sqrt(sq - m ** 2) / 255)


ENCODERS = {"resnet50": build_resnet50, "dinov3_sat": build_dinov3, "satlas_aerial": build_satlas}


def input_targets(mean, std, norm):
    """target_mean, target_std for NaipTiles, given an encoder's (mean, std) from its builder.

    NaipTiles with norm="vintage" outputs z * target_std + target_mean (0 to 1 scale),
    or the z-scores themselves when the target is None. An encoder that normalizes its
    input with (x - mean) / std expects that normalized value, which for NAIP mapped onto
    the pretraining distribution is the z-score, so its target is None. An encoder with
    no normalize step (mean None, Satlas) takes 0 to 1 input, so its z-scores go onto the
    pooled NAIP stats. With norm="scale", NaipTiles itself applies (x / 255 - mean) / std.
    """
    if norm == "vintage":
        return (None, None) if mean is not None else pooled_naip_rgb()
    return mean, std


def vintage_probe(emb, tiles, seed=0, n_train=20_000):
    train = np.flatnonzero(tiles.split_spatial.to_numpy() == "train")
    test = np.flatnonzero(tiles.split_spatial.to_numpy() == "test")
    train = np.random.default_rng(seed).choice(train, min(n_train, len(train)), replace=False)
    y = (tiles.naip_year.to_numpy() == 2022).astype(int)
    scaler = StandardScaler().fit(emb[train])
    clf = LogisticRegression(max_iter=2000, C=0.1).fit(scaler.transform(emb[train]), y[train])
    return roc_auc_score(y[test], clf.predict_proba(scaler.transform(emb[test]))[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    ap.add_argument("--norm", choices=["vintage", "scale"], default="vintage")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="first N tiles only, for a timing test")
    ap.add_argument("--packed", action="store_true",
                    help="read data/packed/naip_rgb_uint8.npy instead of the TIFFs (on the cluster)")
    args = ap.parse_args()

    suffix = "" if args.norm == "vintage" else f"_{args.norm}"
    out = Path(args.out or REPO_ROOT / "data" / f"embeddings_{args.encoder}{suffix}.parquet")
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available() else "cpu")

    tiles = tile_table()
    if args.limit:
        tiles = tiles.head(args.limit)
    model, mean, std = ENCODERS[args.encoder]()
    target_mean, target_std = input_targets(mean, std, args.norm)
    model = model.eval().to(device)
    reader = PackedTiles if args.packed else NaipTiles
    ds = reader(tiles.tile_key, tiles.naip_year, bands=RGB, norm=args.norm,
                target_mean=target_mean, target_std=target_std)
    loader = DataLoader(ds, batch_size=args.batch, num_workers=args.workers, persistent_workers=True)
    print(f"{args.encoder}, norm {args.norm}, {len(ds):,} tiles on {device}")

    chunks, keys, done, t0 = [], [], 0, time.time()
    with torch.inference_mode():
        for x, k in loader:
            chunks.append(model(x.to(device)).float().cpu().numpy())
            keys.extend(k)
            done += len(k)
            if done % (args.batch * 50) < args.batch:
                rate = done / (time.time() - t0)
                print(f"  {done:,} tiles ({rate:.0f}/s, about {(len(ds) - done) / rate / 60:.1f} min left)", flush=True)
    secs = time.time() - t0
    emb = np.concatenate(chunks)

    if keys != list(tiles.tile_key):
        sys.exit("row order does not match tile_table(); not writing")
    if not np.isfinite(emb).all():
        sys.exit("non-finite values in embeddings; not writing")
    cols = {"tile_key": pa.array(keys)}
    cols.update({f"emb_{j}": pa.array(emb[:, j]) for j in range(emb.shape[1])})
    pq.write_table(pa.table(cols), out)
    print(f"Wrote {out} ({len(keys):,} rows x {emb.shape[1]} dims) in {secs / 60:.1f} min")

    auc = vintage_probe(emb, tiles) if not args.limit else float("nan")
    print(f"Vintage probe (2020 vs 2022 from the embedding), test ROC AUC: {auc:.3f}")
    if not args.limit:
        RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
        new = not RUNS_CSV.exists()
        with open(RUNS_CSV, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["date", "encoder", "norm", "file", "rows", "dims", "minutes", "device", "vintage_probe_auc"])
            w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M"), args.encoder, args.norm, out.name,
                        len(keys), emb.shape[1], round(secs / 60, 1), device.type, round(auc, 4)])


if __name__ == "__main__":
    main()
