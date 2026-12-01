"""Fine-tune an image encoder to predict K+A from the crash's NAIP tile (Phase 4, Track A).

Usage (from the repo root; on the cluster through slurm/finetune.sbatch):
    python src/finetune.py --encoder resnet50 --lr 1e-4 --seed 0
    python src/finetune.py --encoder resnet50 --lr 1e-4 --fold 0      # cross-fitting, folds 0 to 4
    python src/finetune.py --encoder dinov3_sat --train-blocks 4 --lr 3e-5
    python src/finetune.py --encoder resnet50 --smoke                  # tiny run to test the code

Data: data/packed/naip_rgb_uint8.npy (pack_tiles.py) and labels from
data/crashes_clean.csv. One training example per tile.

Label: the tile's K+A share (K+A crashes / crashes on the tile), weighted by its
crash count, under binary cross-entropy. That loss equals the per-crash loss
with every crash taking its tile's score, which is how evaluate.py scores
crashes. A yes/no "any K+A on this tile" label would reward tiles for having
many crashes rather than severe ones.

Split: split_spatial. Train tiles train, val tiles pick the best epoch (crash
level AUPRC, early stopping with --patience), and the best epoch's scores are
written for every tile at the end. Scoring test with evaluate.py is a separate,
deliberate step, done once for the configuration chosen on val.

Cross-fitting (--fold k): train grid cells are split into --n-folds folds with a
fixed seed (FOLD_SEED, independent of --seed). The model trains on the other
folds, so its scores for fold k's tiles are out-of-fold. Val still picks the
epoch. crossfit.py combines the runs into one image score per tile for fusion.

Input: RGB with the same per-vintage normalization as embed.py (NaipTiles
affine with embed.input_targets()), applied on the GPU. Augmentation: random
horizontal flip and 90-degree rotation (aerial tiles have no "up", and the
crash stays at the center). bf16 autocast on CUDA.

Writes results/finetune/<run>/:
    config.json           arguments, data sizes, device and GPU name
    epochs.csv            per epoch: train loss, val AUPRC and ROC AUC, lr, seconds
    last.pt               full checkpoint after every epoch (resume after a requeue)
    best.pt               weights of the best epoch by val AUPRC
    tile_scores.parquet   tile_key, split, fold, logit for every tile (best epoch)
    val_preds.csv, test_preds.csv   Crash ID, score (evaluate.py input; not with --fold)
    embeddings.parquet    tile_key, emb_0..N at the best epoch (with --save-embeddings)
    DONE                  written last; rerunning a finished run exits at once
Rerunning an unfinished run resumes from last.pt if the arguments match.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed import ENCODERS, input_targets  # noqa: E402
from tile_dataset import CRASHES, PACK_DIR, REPO_ROOT, RGB, NaipTiles  # noqa: E402

OUT_ROOT = REPO_ROOT / "results" / "finetune"
FOLD_SEED = 20261130
YEARS = (2020, 2022)
# Arguments that must match to resume a run from its last.pt.
RESUME_KEYS = ["encoder", "norm", "lr", "head_lr_mult", "weight_decay", "dropout", "batch", "epochs",
               "patience", "warmup_steps", "train_blocks", "seed", "fold", "n_folds", "smoke"]


# ---------------------------------------------------------------- data

def load_tables(pack=PACK_DIR, crashes_path=CRASHES):
    """Tiles in packed-array row order with labels, and crashes with their tile row."""
    tiles = pd.read_csv(Path(pack) / "tiles.csv")
    if not (tiles["row"].to_numpy() == np.arange(len(tiles))).all():
        sys.exit("packed tiles.csv: rows are not 0..N-1 in order")
    c = pd.read_csv(crashes_path, usecols=["Crash ID", "y_ka", "tile_key", "cell", "split_spatial"],
                    dtype={"Crash ID": str, "cell": str})
    c["Crash ID"] = c["Crash ID"].str.strip()
    g = c.groupby("tile_key").agg(n=("y_ka", "size"), ka=("y_ka", "sum"), cell=("cell", "first"),
                                  n_cells=("cell", "nunique"), n_splits=("split_spatial", "nunique"))
    if (g.n_cells > 1).any() or (g.n_splits > 1).any():
        sys.exit("a tile spans more than one grid cell or split")
    if len(g) != len(tiles) or not g.index.isin(tiles.tile_key).all():
        sys.exit("packed tiles.csv and crashes_clean.csv have different tile keys")
    tiles = tiles.join(g[["n", "ka", "cell"]], on="tile_key")
    c["row"] = c.tile_key.map(pd.Series(tiles["row"].to_numpy(), index=tiles.tile_key))
    if (c.split_spatial.to_numpy() != tiles.split_spatial.to_numpy()[c["row"].to_numpy()]).any():
        sys.exit("split_spatial differs between packed tiles.csv and crashes_clean.csv")
    return tiles, c


def assign_folds(tiles, n_folds):
    """Fold 0..n_folds-1 for train tiles by grid cell (fixed seed), -1 for val and test tiles."""
    is_train = tiles.split_spatial.to_numpy() == "train"
    cells = np.array(sorted(tiles.loc[is_train, "cell"].unique()))
    perm = np.random.default_rng(FOLD_SEED).permutation(len(cells))
    fold_of = pd.Series(np.arange(len(cells)) % n_folds, index=cells[perm])
    fold = np.full(len(tiles), -1)
    fold[is_train] = fold_of.loc[tiles.loc[is_train, "cell"]].to_numpy()
    return fold


def input_affine(mean, std, norm, device):
    """Per-year (a, b) with x_norm = x_raw * a + b, as tensors [2, 3, 1, 1], index 0 = 2020."""
    tm, ts = input_targets(mean, std, norm)
    ref = NaipTiles(["_"] * len(YEARS), YEARS, bands=RGB, norm=norm, target_mean=tm, target_std=ts)
    a = torch.tensor(np.stack([ref.affine[y][0] for y in YEARS]), dtype=torch.float32, device=device)
    b = torch.tensor(np.stack([ref.affine[y][1] for y in YEARS]), dtype=torch.float32, device=device)
    return a, b


class Batcher:
    """Turns packed-array rows into normalized (optionally augmented) GPU batches."""

    def __init__(self, imgs, year_idx, a, b, device):
        self.imgs, self.year_idx, self.a, self.b, self.device = imgs, year_idx, a, b, device

    def __call__(self, rows, gen=None):
        x = torch.from_numpy(np.ascontiguousarray(self.imgs[rows]))
        if self.device.type == "cuda":
            x = x.pin_memory()
        x = x.to(self.device, non_blocking=True).float()
        yi = torch.from_numpy(self.year_idx[rows]).to(self.device)
        x = x * self.a[yi] + self.b[yi]
        if gen is not None:
            x = augment(x, gen)
        return x


def augment(x, gen):
    """Random horizontal flip and rotation by 0, 90, 180 or 270 degrees, per tile."""
    n = x.shape[0]
    flip = torch.randint(0, 2, (n,), generator=gen).bool().to(x.device)
    k = torch.randint(0, 4, (n,), generator=gen).to(x.device)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    out = torch.empty_like(x)
    for r in range(4):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, (2, 3))
    return out


# ---------------------------------------------------------------- model

class Net(torch.nn.Module):
    def __init__(self, encoder, dim, dropout, base_rate):
        super().__init__()
        self.encoder = encoder
        self.drop = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(dim, 1)
        torch.nn.init.normal_(self.head.weight, std=0.01)
        torch.nn.init.constant_(self.head.bias, math.log(base_rate / (1 - base_rate)))

    def forward(self, x):
        f = self.encoder(x)
        return self.head(self.drop(f)).squeeze(1), f


def dinov3_blocks(hf):
    """The transformer blocks of a Hugging Face DINOv3 model (the attribute moved between versions)."""
    return hf.layer if hasattr(hf, "layer") else hf.model.layer


def set_trainable(net, encoder, train_blocks):
    if train_blocks is None:
        return
    if encoder != "dinov3_sat":
        sys.exit("--train-blocks is only for dinov3_sat")
    hf = net.encoder.hf
    blocks = dinov3_blocks(hf)
    if not 1 <= train_blocks <= len(blocks):
        sys.exit(f"--train-blocks must be 1 to {len(blocks)}")
    for p in net.encoder.parameters():
        p.requires_grad = False
    for m in list(blocks[-train_blocks:]) + [hf.norm]:
        for p in m.parameters():
            p.requires_grad = True


def param_groups(net, lr, head_lr_mult, weight_decay):
    groups = {(False, False): [], (False, True): [], (True, False): [], (True, True): []}
    for name, p in net.named_parameters():
        if p.requires_grad:
            groups[(name.startswith("head."), p.ndim > 1)].append(p)
    return [{"params": ps, "lr": lr * (head_lr_mult if head else 1), "weight_decay": weight_decay if decay else 0.0}
            for (head, decay), ps in groups.items() if ps]


def lr_lambda(warmup, total):
    def f(step):
        if step < warmup:
            return 0.01 + 0.99 * step / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return f


@torch.no_grad()
def predict(net, batcher, rows, batch, autocast, want_emb=False):
    net.eval()
    logits, embs = [], []
    for i in range(0, len(rows), batch):
        with autocast():
            logit, f = net(batcher(rows[i:i + batch]))
        logits.append(logit.float().cpu().numpy())
        if want_emb:
            embs.append(f.float().cpu().numpy())
    out = np.concatenate(logits) if logits else np.zeros(0, np.float32)
    return (out, np.concatenate(embs)) if want_emb else out


def crash_metrics(tile_logit, crashes):
    """Crash-level AUPRC and ROC AUC, each crash scored with its tile's logit."""
    s = tile_logit[crashes["row"].to_numpy()]
    y = crashes.y_ka.to_numpy()
    if not np.isfinite(s).all():
        raise ValueError("non-finite or missing tile scores")
    return average_precision_score(y, s), roc_auc_score(y, s)


def gpu_mem():
    """Peak GPU memory so far, for the epoch log (empty off CUDA)."""
    return f"  peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if torch.cuda.is_available() else ""


def save_atomic(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    ap.add_argument("--norm", choices=["vintage", "scale"], default="vintage")
    ap.add_argument("--lr", type=float, default=1e-4, help="encoder learning rate")
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3, help="epochs without val improvement before stopping")
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--train-blocks", type=int, default=None, help="dinov3_sat: train only the last N blocks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=None, help="cross-fitting: hold out this train fold")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--save-embeddings", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny subset and 2 epochs, to test the code")
    ap.add_argument("--run", default=None, help="run name (default from the arguments)")
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--pack", default=str(PACK_DIR))
    ap.add_argument("--in-memory", choices=["auto", "yes", "no"], default="auto",
                    help="load the packed array into RAM (auto: yes on CUDA)")
    args = ap.parse_args(argv)
    if args.fold is not None and not 0 <= args.fold < args.n_folds:
        ap.error("--fold must be in 0 .. n_folds-1")
    if args.smoke:
        # Batch 32: a 16 GB Mac thrashes at batch 128 in fp32 (the cluster GPUs have 46 GB or more).
        args.epochs, args.warmup_steps, args.batch = min(args.epochs, 2), 5, min(args.batch, 32)
    if args.run is None:
        args.run = (f"{args.encoder}_lr{args.lr:g}_s{args.seed}"
                    + (f"_tb{args.train_blocks}" if args.train_blocks else "")
                    + (f"_{args.norm}" if args.norm != "vintage" else "")
                    + (f"_fold{args.fold}of{args.n_folds}" if args.fold is not None else "")
                    + ("_smoke" if args.smoke else ""))
    return args


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out_root) / args.run
    if (out / "DONE").exists():
        print(f"{out} is already finished (DONE exists); nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Data.
    tiles, crashes = load_tables(args.pack)
    fold = assign_folds(tiles, args.n_folds)
    split = tiles.split_spatial.to_numpy()
    if args.fold is None:
        train_rows, held_rows = np.flatnonzero(split == "train"), np.zeros(0, int)
    else:
        train_rows = np.flatnonzero((split == "train") & (fold != args.fold))
        held_rows = np.flatnonzero((split == "train") & (fold == args.fold))
    val_rows, test_rows = np.flatnonzero(split == "val"), np.flatnonzero(split == "test")
    if args.smoke:
        r = np.random.default_rng(0)
        pick = lambda rows, n: np.sort(r.choice(rows, min(n, len(rows)), replace=False))  # noqa: E731
        train_rows, val_rows, test_rows = pick(train_rows, 512), pick(val_rows, 256), pick(test_rows, 128)
        held_rows = pick(held_rows, 128) if len(held_rows) else held_rows
    score_rows = np.sort(np.concatenate([train_rows, held_rows, val_rows, test_rows]))
    val_crashes = crashes[crashes["row"].isin(val_rows)]
    target = (tiles.ka / tiles.n).to_numpy(np.float32)
    weight = tiles.n.to_numpy(np.float32)
    base_rate = float(tiles.ka.to_numpy()[train_rows].sum() / weight[train_rows].sum())
    year_idx = np.searchsorted(np.asarray(YEARS), tiles.naip_year.to_numpy()).astype(np.int64)
    if year_idx.max() >= len(YEARS) or not np.array_equal(np.asarray(YEARS)[year_idx], tiles.naip_year.to_numpy()):
        sys.exit(f"naip_year outside {YEARS}")

    in_memory = args.in_memory == "yes" or (args.in_memory == "auto" and device.type == "cuda")
    t0 = time.time()
    imgs = np.load(Path(args.pack) / "naip_rgb_uint8.npy", mmap_mode=None if in_memory else "r")
    if imgs.shape != (len(tiles), 3, 224, 224) or imgs.dtype != np.uint8:
        sys.exit(f"packed array is {imgs.shape} {imgs.dtype}, expected ({len(tiles)}, 3, 224, 224) uint8")
    print(f"packed array {'loaded' if in_memory else 'memory mapped'} in {time.time() - t0:.0f} s; "
          f"train {len(train_rows):,} tiles ({int(tiles.ka.to_numpy()[train_rows].sum())} K+A crashes), "
          f"held out (this run's fold) {len(held_rows):,}, val {len(val_rows):,}, test {len(test_rows):,}; "
          f"train crash K+A rate {base_rate:.4f}", flush=True)

    # Model.
    encoder, mean, std = ENCODERS[args.encoder]()
    a, b = input_affine(mean, std, args.norm, device)
    batcher = Batcher(imgs, year_idx, a, b, device)
    with torch.no_grad():
        dim = encoder.eval()(torch.zeros(1, 3, 224, 224)).shape[1]
    net = Net(encoder, dim, args.dropout, base_rate).to(device)
    set_trainable(net, args.encoder, args.train_blocks)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    opt = torch.optim.AdamW(param_groups(net, args.lr, args.head_lr_mult, args.weight_decay))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(min(args.warmup_steps, steps_per_epoch), args.epochs * steps_per_epoch))
    use_bf16 = device.type == "cuda"
    autocast = lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16)  # noqa: E731
    gpu = torch.cuda.get_device_name() if device.type == "cuda" else device.type

    # Resume, or start a new run.
    config = {k: getattr(args, k) for k in vars(args)} | {
        "device": device.type, "gpu": gpu, "dim": dim, "trainable_params": n_train,
        "train_tiles": len(train_rows), "held_tiles": len(held_rows), "val_tiles": len(val_rows),
        "test_tiles": len(test_rows), "train_base_rate": base_rate, "fold_seed": FOLD_SEED,
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "started": datetime.now().isoformat(timespec="seconds")}
    state = {"epoch": 0, "best_auprc": -1.0, "best_epoch": -1, "bad_epochs": 0}
    if (out / "last.pt").exists():
        old = json.loads((out / "config.json").read_text())
        diff = {k: (old.get(k), config[k]) for k in RESUME_KEYS if old.get(k) != config[k]}
        if diff:
            sys.exit(f"{out} has a checkpoint from different arguments {diff}; use another --run")
        ck = torch.load(out / "last.pt", map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        config["started"] = old.get("started")
        config["resumed"] = old.get("resumed", []) + [datetime.now().isoformat(timespec="seconds")]
        print(f"resumed from {out / 'last.pt'} after epoch {state['epoch']}", flush=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{args.run}: {args.encoder} ({dim}-d, {n_train / 1e6:.1f}M trainable params) on {gpu}, "
          f"{steps_per_epoch} steps per epoch", flush=True)

    # Train.
    log_path = out / "epochs.csv"
    for epoch in range(state["epoch"] + 1, args.epochs + 1):
        if state["bad_epochs"] >= args.patience:
            break
        t0 = time.time()
        net.train()
        gen = torch.Generator().manual_seed(args.seed * 1000 + epoch)
        order = np.random.default_rng([args.seed, epoch]).permutation(train_rows)
        loss_sum, w_sum = 0.0, 0.0
        for i in range(0, len(order), args.batch):
            rows = order[i:i + args.batch]
            x = batcher(rows, gen)
            t = torch.from_numpy(target[rows]).to(device)
            w = torch.from_numpy(weight[rows]).to(device)
            with autocast():
                logit, _ = net(x)
            loss = (F.binary_cross_entropy_with_logits(logit.float(), t, reduction="none") * w).sum() / w.sum()
            if not torch.isfinite(loss):
                sys.exit(f"non-finite loss at epoch {epoch}, step {i // args.batch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.item() * w.sum().item()
            w_sum += w.sum().item()
        train_secs = time.time() - t0
        val_logit = np.full(len(tiles), np.nan, np.float32)
        val_logit[val_rows] = predict(net, batcher, val_rows, args.batch * 2, autocast)
        auprc, roc = crash_metrics(val_logit, val_crashes)
        improved = auprc > state["best_auprc"]
        if improved:
            state.update(best_auprc=auprc, best_epoch=epoch, bad_epochs=0)
            save_atomic(net.state_dict(), out / "best.pt")
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        row = {"epoch": epoch, "train_loss": round(loss_sum / w_sum, 5), "val_auprc": round(auprc, 5),
               "val_roc_auc": round(roc, 4), "lr": f"{sched.get_last_lr()[0]:.3g}",
               "train_secs": round(train_secs), "total_secs": round(time.time() - t0), "best": improved}
        new = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            if new:
                wr.writeheader()
            wr.writerow(row)
        save_atomic({"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "state": state}, out / "last.pt")
        print(f"epoch {epoch:2d}  loss {row['train_loss']:.5f}  val AUPRC {auprc:.4f}  ROC {roc:.3f}  "
              f"{row['total_secs']} s{gpu_mem()}{'  *' if improved else ''}", flush=True)

    # Score every tile with the best epoch.
    net.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    res = predict(net, batcher, score_rows, args.batch * 2, autocast, want_emb=args.save_embeddings)
    logit, emb = res if args.save_embeddings else (res, None)
    if not np.isfinite(logit).all() or (emb is not None and not np.isfinite(emb).all()):
        sys.exit("non-finite scores or embeddings at the best epoch; not writing")
    keys = tiles.tile_key.to_numpy()[score_rows]
    pq.write_table(pa.table({"tile_key": keys, "split": split[score_rows], "fold": fold[score_rows],
                             "logit": logit}), out / "tile_scores.parquet")
    full = np.full(len(tiles), np.nan, np.float32)
    full[score_rows] = logit
    if args.fold is None:
        for name, rows in [("val", val_rows), ("test", test_rows)]:
            sub = crashes[crashes["row"].isin(rows)]
            pd.DataFrame({"Crash ID": sub["Crash ID"], "score": full[sub["row"].to_numpy()]}).to_csv(
                out / f"{name}_preds.csv", index=False)
    if emb is not None:
        cols = {"tile_key": pa.array(keys)}
        cols.update({f"emb_{j}": pa.array(emb[:, j]) for j in range(emb.shape[1])})
        pq.write_table(pa.table(cols), out / "embeddings.parquet")
    check_auprc, _ = crash_metrics(full, val_crashes)
    if abs(check_auprc - state["best_auprc"]) > 2e-3:
        sys.exit(f"best.pt scores val AUPRC {check_auprc:.4f}, logged {state['best_auprc']:.4f}; not marking DONE")
    (out / "DONE").write_text(f"best epoch {state['best_epoch']}, val AUPRC {state['best_auprc']:.5f}, "
                              f"{datetime.now().isoformat(timespec='seconds')}\n")
    print(f"done: best epoch {state['best_epoch']}, val AUPRC {state['best_auprc']:.4f}; wrote {out}")


if __name__ == "__main__":
    main()
