"""Spot check for task A2: read every downloaded NAIP tile once and summarize.

Usage (from the repo root):
    python src/naip_spotcheck.py

Per tile (written to data/naip_tiles/tile_stats.csv, gitignored because it has
one row per tile): share of no-data pixels (all four bands 0, the black edge
of partial coverage), per-band sums over valid pixels for normalization stats,
mean NDVI, and sharpness (variance of the Laplacian of the green band).

Summaries in results/a2/:
    counts_by_year_county.csv   tiles, crashes, K+A, partial-coverage tiles
    band_stats_by_year.csv      per-vintage band mean and std over valid pixels
    partial_coverage.csv        every tile with any no-data pixels, worst first
    summary.md                  the numbers above plus K+A rate on partial tiles
    contact_2020.png, contact_2022.png   50 random tiles per year, crosshair at center
    contact_partial.png         the 25 tiles with the most no-data pixels

County comes from the raw CRIS files (joined on Crash ID); a tile takes the
county of its first crash. The contact-sheet sample uses seed 1 so it does not
repeat the pilot's seed 0 sample.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_naip import REPO_ROOT  # noqa: E402
from naip_pilot import stretch  # noqa: E402

BANDS = ["r", "g", "b", "nir"]


def read_cris_counties(paths):
    """Crash ID to County from the raw exports, skipping the disclaimer lines."""
    parts = []
    for p in paths:
        with open(p, encoding="utf-8-sig") as f:
            skip = next(i for i, line in enumerate(f) if line.startswith('"Crash ID"'))
        parts.append(pd.read_csv(p, skiprows=skip, usecols=["Crash ID", "County"]))
    return pd.concat(parts).drop_duplicates("Crash ID")


def tile_stats(path):
    a = tifffile.imread(path)
    nodata = (a == 0).all(axis=-1)
    valid = a[~nodata].astype(np.float64)
    row = {"nodata_frac": nodata.mean(), "n_valid": len(valid)}
    for i, b in enumerate(BANDS):
        row[f"sum_{b}"] = valid[:, i].sum()
        row[f"sumsq_{b}"] = (valid[:, i] ** 2).sum()
    if len(valid):
        r, nir = valid[:, 0], valid[:, 3]
        row["ndvi"] = float(np.mean((nir - r) / (nir + r + 1e-6)))
    g = a[..., 1].astype(np.float64)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    row["sharpness"] = lap.var()
    return row


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def contact_sheet(paths, titles, out, cols=10):
    rows = (len(paths) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.2))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, p, t in zip(np.atleast_1d(axes).flat, paths, titles):
        a = tifffile.imread(p)
        ax.imshow(stretch(a[..., :3].astype(float)))
        ax.axhline(a.shape[0] / 2, color="yellow", lw=0.5)
        ax.axvline(a.shape[1] / 2, color="yellow", lw=0.5)
        ax.set_title(t, fontsize=6)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crashes", default=str(REPO_ROOT / "data" / "crashes_clean.csv"))
    ap.add_argument("--tiles", default=str(REPO_ROOT / "data" / "naip_tiles"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "a2"))
    ap.add_argument("--per-year", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out, tiles_dir = Path(args.out), Path(args.tiles)
    out.mkdir(parents=True, exist_ok=True)

    crashes = pd.read_csv(args.crashes, usecols=["Crash ID", "y_ka", "naip_year", "tile_key"])
    county = read_cris_counties(sorted((REPO_ROOT / "data").glob("cris_*.csv")))
    crashes = crashes.merge(county, on="Crash ID", how="left")
    print(f"{crashes['County'].isna().sum()} crashes without a county match")

    tiles = crashes.drop_duplicates("tile_key")[["tile_key", "naip_year", "County"]].reset_index(drop=True)
    tiles["path"] = [str(tiles_dir / str(y) / f"{k}.tif") for k, y in zip(tiles.tile_key, tiles.naip_year)]
    tiles["present"] = [Path(p).exists() for p in tiles.path]
    print(f"{len(tiles):,} tiles expected, {tiles.present.sum():,} present; reading them")

    with Pool(args.workers) as pool:
        stats = pool.map(tile_stats, tiles.loc[tiles.present, "path"], chunksize=200)
    tiles = tiles.join(pd.DataFrame(stats, index=tiles.index[tiles.present]))
    tiles.drop(columns="path").to_csv(tiles_dir / "tile_stats.csv", index=False)

    # Counts by year and county.
    tiles["partial"] = tiles.nodata_frac > 0
    tiles["nodata_over_10pct"] = tiles.nodata_frac > 0.10
    tiles["nodata_over_50pct"] = tiles.nodata_frac > 0.50
    per_crash = crashes.merge(tiles[["tile_key", "partial"]], on="tile_key")
    counts = (tiles.groupby(["naip_year", "County"])
                   .agg(tiles=("tile_key", "size"), present=("present", "sum"),
                        partial=("partial", "sum"), nodata_over_10pct=("nodata_over_10pct", "sum"),
                        nodata_over_50pct=("nodata_over_50pct", "sum"))
                   .join(per_crash.groupby(["naip_year", "County"])
                                  .agg(crashes=("Crash ID", "size"), ka=("y_ka", "sum")))
                   .reset_index())
    counts.to_csv(out / "counts_by_year_county.csv", index=False)

    # Band stats over valid pixels, pooled per vintage.
    band_rows = []
    for year, g in tiles[tiles.present].groupby("naip_year"):
        n = g.n_valid.sum()
        row = {"naip_year": year, "tiles": len(g), "valid_px": int(n)}
        for b in BANDS:
            m = g[f"sum_{b}"].sum() / n
            row[f"mean_{b}"] = round(m, 2)
            row[f"std_{b}"] = round(np.sqrt(g[f"sumsq_{b}"].sum() / n - m ** 2), 2)
        row["ndvi_mean"] = round(g.ndvi.mean(), 3)
        row["sharpness_median"] = round(g.sharpness.median(), 1)
        band_rows.append(row)
    band = pd.DataFrame(band_rows)
    band.to_csv(out / "band_stats_by_year.csv", index=False)

    partial = (tiles[tiles.partial].sort_values("nodata_frac", ascending=False)
               [["tile_key", "naip_year", "County", "nodata_frac"]].round({"nodata_frac": 4}))
    partial.to_csv(out / "partial_coverage.csv", index=False)

    ka = per_crash.groupby("partial").agg(crashes=("y_ka", "size"), ka=("y_ka", "sum"))
    ka["ka_rate_pct"] = (100 * ka.ka / ka.crashes).round(2)

    # Contact sheets.
    sample = tiles[tiles.present].groupby("naip_year").sample(n=args.per_year, random_state=args.seed)
    for year, g in sample.groupby("naip_year"):
        contact_sheet(g.path, [k.rsplit("_", 1)[0] for k in g.tile_key], out / f"contact_{year}.png")
    worst = tiles[tiles.partial].nlargest(25, "nodata_frac")
    if len(worst):
        contact_sheet(worst.path, [f"{k.rsplit('_', 1)[0]} {f:.0%}" for k, f in zip(worst.tile_key, worst.nodata_frac)],
                      out / "contact_partial.png", cols=5)

    summary = [
        "# A2 NAIP spot check", "",
        f"Tiles expected {len(tiles):,}, present {tiles.present.sum():,}. "
        f"Partial coverage (any no-data pixel): {tiles.partial.sum():,}; "
        f"over 10% no-data: {tiles.nodata_over_10pct.sum():,}; over 50%: {tiles.nodata_over_50pct.sum():,}.", "",
        "## Counts by year and county", "", md_table(counts), "",
        "## Band stats by vintage (valid pixels)", "", md_table(band), "",
        "## K+A rate, crashes on partial vs full tiles", "",
        md_table(ka.reset_index()), "",
        f"Contact sheets: {args.per_year} random tiles per year (seed {args.seed}), plus the 25 most partial tiles.",
    ]
    (out / "summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
