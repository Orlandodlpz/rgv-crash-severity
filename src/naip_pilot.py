"""Pilot for task A1: fetch a few 4-band TIFF tiles per year and check them
before the full download.

Usage (from the repo root):
    python src/naip_pilot.py                # 10 tiles per year + 2 off-coverage probes

Writes into data/naip_pilot/ so the real tile folder and its fetch_log.csv stay
untouched. Unlike fetch_naip.py, every response is saved whatever its size,
because the point is to see what real and blank TIFFs look like before trusting
the empty-tile threshold.

Reports per file: HTTP status, content type, bytes, array shape and dtype as
tifffile reads it, TIFF compression, per-band means, constant bands, and NDVI
on visibly green pixels (the band order check). Also writes RGB and
false-color (NIR, R, G) previews with a crosshair at the tile center for the
road check, and a contact sheet of all RGB previews.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_naip import MIN_BYTES, REPO_ROOT, SERVICE, build_params  # noqa: E402

# Points outside NAIP coverage, to see what a blank TIFF looks like.
# NAIP is US only: one point well inside Reynosa, Mexico, one in the Gulf about 27 km offshore.
PROBES = [("probe_reynosa_mx", 25.9500, -98.3000, 2020),
          ("probe_gulf", 26.1000, -96.9000, 2022)]


def fetch_raw(session, lat, lon, year):
    url = SERVICE.format(yy=str(year)[2:])
    t0 = time.time()
    r = session.get(url, params=build_params(lat, lon, png=False), timeout=60)
    return r, time.time() - t0


def to_chw(arr):
    """tifffile returns pixel-interleaved files as (H, W, C); make it (C, H, W)."""
    if arr.ndim == 3 and arr.shape[-1] in (3, 4, 5) and arr.shape[0] not in (3, 4, 5):
        return np.moveaxis(arr, -1, 0)
    return arr


def inspect(path):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        raw = page.asarray()
        info = {"raw_shape": str(raw.shape), "dtype": str(raw.dtype),
                "compression": page.compression.name, "planar": page.planarconfig.name}
    x = to_chw(raw).astype(np.float64)
    info["chw_shape"] = str(x.shape)
    for i, name in enumerate(["r", "g", "b", "nir"][:x.shape[0]]):
        info[f"mean_{name}"] = round(x[i].mean(), 1)
    info["constant_bands"] = int(sum(x[i].min() == x[i].max() for i in range(x.shape[0])))
    if x.shape[0] >= 4:
        r, g, b, nir = x[0], x[1], x[2], x[3]
        # "Green" is judged from the visible bands only, so the NIR test is not circular.
        green = (g > r + 5) & (g > b + 5)
        ndvi = (nir - r) / (nir + r + 1e-6)
        info["green_px_share"] = round(green.mean(), 3)
        info["ndvi_green_px"] = round(float(np.median(ndvi[green])), 3) if green.sum() > 50 else np.nan
        info["ndvi_all_px"] = round(float(np.median(ndvi)), 3)
    return info, to_chw(raw)


def stretch(img):
    lo, hi = np.percentile(img, (2, 98))
    return np.clip((img - lo) / max(hi - lo, 1), 0, 1)


def save_preview(chw, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    rgb = stretch(np.moveaxis(chw[:3], 0, -1).astype(float))
    panels = [(rgb, "RGB")]
    if chw.shape[0] >= 4:
        fc = stretch(np.stack([chw[3], chw[0], chw[1]], -1).astype(float))
        panels.append((fc, "False color (NIR, R, G)"))
    for ax, (img, name) in zip(axes, panels):
        ax.imshow(img)
        h, w = img.shape[:2]
        ax.axhline(h / 2, color="yellow", lw=0.6)
        ax.axvline(w / 2, color="yellow", lw=0.6)
        ax.set_title(name, fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crashes", default=str(REPO_ROOT / "data" / "crashes_clean.csv"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "naip_pilot"))
    ap.add_argument("--per-year", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "previews").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.crashes)
    tiles = (df.assign(lat_r=df["lat"].round(4), lon_r=df["lon"].round(4))
               .drop_duplicates("tile_key")[["tile_key", "lat_r", "lon_r", "naip_year"]])
    sample = tiles.groupby("naip_year").sample(n=args.per_year, random_state=args.seed)
    jobs = [(t.tile_key, t.lat_r, t.lon_r, int(t.naip_year)) for t in sample.itertuples()]
    jobs += [(f"{name}_{yr}", lat, lon, yr) for name, lat, lon, yr in PROBES]

    rows, chws = [], {}
    with requests.Session() as s:
        for key, lat, lon, year in jobs:
            r, secs = fetch_raw(s, lat, lon, year)
            ctype = r.headers.get("Content-Type", "")
            row = {"tile_key": key, "lat": lat, "lon": lon, "year": year, "http": r.status_code,
                   "ctype": ctype, "bytes": len(r.content), "secs": round(secs, 2),
                   "below_min_bytes": len(r.content) < MIN_BYTES}
            if r.status_code == 200 and "image" in ctype:
                path = out / f"{key}.tif"
                path.write_bytes(r.content)
                try:
                    info, chw = inspect(path)
                    row.update(info)
                    chws[key] = chw
                    save_preview(chw, f"{key}  ({lat}, {lon})", out / "previews" / f"{key}.png")
                except Exception as e:  # noqa: BLE001 - report, do not hide
                    row["error"] = f"{type(e).__name__}: {e}"
            else:
                row["error"] = r.text[:200]
            rows.append(row)
            print(f"  {key}: HTTP {r.status_code}, {len(r.content):,} bytes, {secs:.2f}s")

    rep = pd.DataFrame(rows)
    rep.to_csv(out / "pilot_report.csv", index=False)

    real = [k for k in chws if not k.startswith("probe_")]
    if real:
        n = len(real)
        cols = 5
        fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(cols * 2.2, ((n + cols - 1) // cols) * 2.4))
        for ax in axes.flat:
            ax.axis("off")
        for ax, key in zip(axes.flat, real):
            ax.imshow(stretch(np.moveaxis(chws[key][:3], 0, -1).astype(float)))
            ax.axhline(chws[key].shape[1] / 2, color="yellow", lw=0.5)
            ax.axvline(chws[key].shape[2] / 2, color="yellow", lw=0.5)
            ax.set_title(key, fontsize=6)
        fig.tight_layout()
        fig.savefig(out / "pilot_sheet.png", dpi=120)
        plt.close(fig)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    show = [c for c in ["tile_key", "http", "bytes", "secs", "raw_shape", "dtype", "compression",
                        "planar", "mean_r", "mean_g", "mean_b", "mean_nir", "constant_bands",
                        "green_px_share", "ndvi_green_px", "ndvi_all_px", "error"] if c in rep]
    print("\n" + rep[show].to_string(index=False))
    ok = rep[~rep["tile_key"].str.startswith("probe_") & (rep["http"] == 200)]
    if len(ok):
        print(f"\nReal tiles: bytes min {ok['bytes'].min():,}, median {int(ok['bytes'].median()):,}, "
              f"max {ok['bytes'].max():,}. Request time median {ok['secs'].median():.2f}s.")
        print(f"Rough full-run estimate at 6 workers: "
              f"{74_294 * ok['secs'].median() / 6 / 3600:.1f} h, about "
              f"{74_294 * ok['bytes'].median() / 1e9:.1f} GB.")
    print(f"\nReport: {out / 'pilot_report.csv'}\nPreviews: {out / 'previews'}\nSheet: {out / 'pilot_sheet.png'}")


if __name__ == "__main__":
    main()
