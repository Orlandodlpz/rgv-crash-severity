"""Grad-CAM for the fine-tuned ResNet-50: where the K+A image model looks (paper figure).

Usage (from the repo root, on the Mac; about a minute on CPU):
    python src/gradcam.py        # -> docs/report/figures/gradcam.jpg

Model: finetune.py run resnet50_lr0.0001_s0 (all of split_spatial train, best
epoch by val AUPRC). Its best.pt is copied from the cluster to
data/checkpoints/resnet50_lr0.0001_s0/best.pt (94 MB, sha256 035d8740...).

Before drawing, the script re-scores 256 test tiles and checks the logits
against the run's own tile_scores.parquet (written on the cluster in bf16), so
the weights and the input normalization are known to match training.

Tiles, all from the split_spatial test set, ranked by the model's logit:
    (one tile per 2 km cell, since neighboring tiles are near-duplicate images)
    row 1  highest-scoring tiles with a K+A crash (hits)
    row 2  highest-scoring tiles with no K+A crash and at least 2 crashes (false alarms)
    row 3  lowest-scoring tiles with at least 2 crashes
Grad-CAM (Selvaraju et al., 2017) on the last ResNet stage (layer4, 7 x 7):
channel weights = mean gradient of the logit, map = ReLU of the weighted sum,
upsampled to 224 x 224 and scaled to 0..1 per tile. It shows what raises this
model's score, not what causes severe crashes.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed import build_resnet50, input_targets  # noqa: E402
from figures import INK, INK2, MUTED, ORANGE, save  # noqa: E402
from finetune import Net  # noqa: E402
from tile_dataset import CRASHES, REPO_ROOT, RGB, TILES_DIR, NaipTiles  # noqa: E402

RUN = "resnet50_lr0.0001_s0"
CKPT = REPO_ROOT / "data" / "checkpoints" / RUN / "best.pt"
SCORES = REPO_ROOT / "results" / "finetune" / RUN / "tile_scores.parquet"
PER_ROW = 4


def load_model():
    enc, mean, std = build_resnet50()
    net = Net(enc, 2048, 0.2, 0.02)
    net.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    return net.eval(), input_targets(mean, std, "vintage")


def tiles_input(keys, years, targets):
    ds = NaipTiles(list(keys), list(years), bands=RGB, norm="vintage", target_mean=targets[0], target_std=targets[1])
    return torch.stack([ds[i][0] for i in range(len(ds))])


def check_logits(net, targets, tiles, n=256):
    s = tiles.sample(n, random_state=0)
    with torch.no_grad():
        logit = net(tiles_input(s.tile_key, s.naip_year, targets))[0].numpy()
    diff = np.abs(logit - s.logit.to_numpy())
    corr = np.corrcoef(logit, s.logit)[0, 1]
    print(f"check on {n} test tiles: max |logit diff| {diff.max():.3f}, mean {diff.mean():.4f}, corr {corr:.5f}")
    if corr < 0.999 or diff.mean() > 0.05:
        sys.exit("logits do not match the cluster run; not drawing")


def gradcam(net, x):
    acts, grads = {}, {}
    layer = net.encoder.layer4
    def keep(m, i, o):  # activations and, through a tensor hook, their gradient
        acts["a"] = o
        o.register_hook(lambda g: grads.update(g=g))
    h = layer.register_forward_hook(keep)
    logit = net(x)[0]
    net.zero_grad()
    logit.sum().backward()  # tiles are independent in eval mode, so each map uses its own logit
    h.remove()
    w = grads["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / cam.flatten(1).max(1).values.clamp_min(1e-8)[:, None, None]
    return cam.detach().numpy(), logit.detach().numpy()


def main():
    import tifffile
    net, targets = load_model()
    c = pd.read_csv(CRASHES, usecols=["tile_key", "y_ka", "cell"])
    agg = c.groupby("tile_key").agg(n=("y_ka", "size"), ka=("y_ka", "sum"), cell=("cell", "first"))
    t = pd.read_parquet(SCORES).join(agg, on="tile_key")
    t = t[t.split == "test"].copy()
    t["naip_year"] = t.tile_key.str[-4:].astype(int)
    check_logits(net, targets, t)

    # One tile per 2 km cell: neighboring tile keys are near-duplicate images.
    hi = t.sort_values("logit", ascending=False)
    lo = t.sort_values("logit")
    first = lambda d: d.drop_duplicates("cell").head(PER_ROW)  # noqa: E731
    rows = [("Highest scores,\nK+A crash", first(hi[hi.ka > 0])),
            ("Highest scores,\nno K+A", first(hi[(hi.ka == 0) & (hi.n >= 2)])),
            ("Lowest scores", first(lo[lo.n >= 2]))]
    cmap = LinearSegmentedColormap.from_list("cam", [(1, 1, 1, 0), matplotlib.colors.to_rgba(ORANGE, 0.75)])
    p_all = 1 / (1 + np.exp(-t.logit))
    fig, axes = plt.subplots(3, PER_ROW, figsize=(7, 5.6))
    for r, (label, sel) in enumerate(rows):
        cam, logit = gradcam(net, tiles_input(sel.tile_key, sel.naip_year, targets))
        for k, (_, row) in enumerate(sel.iterrows()):
            ax = axes[r, k]
            ax.imshow(tifffile.imread(TILES_DIR / str(row.naip_year) / f"{row.tile_key}.tif")[:, :, :3])
            ax.imshow(cam[k], cmap=cmap, vmin=0, vmax=1)
            pct = (p_all < 1 / (1 + np.exp(-logit[k]))).mean() * 100
            ax.set_title(f"{row.naip_year}, {row.ka}/{row.n} K+A, pct {pct:.0f}", fontsize=6.5, color=INK2)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[r, 0].set_ylabel(label, fontsize=7.5, color=INK)
    fig.text(0.5, 0.005, "Orange: Grad-CAM of the fine-tuned ResNet-50 (layer4), scaled per tile. "
             "Title: NAIP year, K+A crashes / crashes at the tile, score percentile among test tiles.",
             ha="center", fontsize=6.5, color=MUTED)
    save(fig, "gradcam", photo=True)


if __name__ == "__main__":
    main()
