"""Summarize a CRIS crash export for the proposal and build the spatial split.

Usage (from the repo root):
    python src/crash_stats.py data/cris_*.csv --out /tmp/crashes_check.csv

Prints the numbers the proposal needs ([N], [n], [p], [M]) and writes a clean
file with one row per crash, a binary K+A label, the NAIP vintage, the tile
location key, the 2 km grid cell, and the spatial and random split columns.

data/crashes_clean.csv is the locked source of truth. To verify it, write to a
scratch path and compare checksums (see data/README.md). The script refuses to
overwrite an existing output file unless --force is given.

Input order matters for split_random (row order feeds the RNG). Pass the five
files in alphabetical order, which is what the shell glob does.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

# Generous box around Hidalgo, Cameron, Starr, and Willacy counties.
LAT_MIN, LAT_MAX = 25.80, 27.05
LON_MIN, LON_MAX = -99.30, -97.00
CELL_M = 2000.0           # grid cell size for the spatial split
TILE_ROUND = 4            # decimals for tile location key (about 11 m)
SPLIT = (0.70, 0.15, 0.15)


def find_col(cols, patterns, exclude=()):
    for p in patterns:
        for c in cols:
            name = c.lower().replace("_", " ")
            if re.search(p, name) and not any(re.search(e, name) for e in exclude):
                return c
    return None


def naip_vintage(year):
    """Texas NAIP vintage paired with a crash year.

    2022 for 2022-2023 crashes and 2020 for 2019-2021 crashes. The 2018 service
    returned blank tiles for about two thirds of RGV locations, so 2019 crashes
    use 2020 imagery (one year after the crash) instead.
    """
    return 2022 if year >= 2022 else 2020


def severity_letter(v):
    """Map CRIS severity text or code to K, A, B, C, N (not injured), or None."""
    if pd.isna(v):
        return None
    s = str(v).strip().upper()
    if not s or "UNKNOWN" in s or s.startswith("99"):
        return None
    m = re.match(r"^([KABCNO])\b", s)
    if m:
        return "N" if m.group(1) == "O" else m.group(1)
    for word, letter in [("FATAL", "K"), ("SERIOUS", "A"), ("MINOR", "B"),
                         ("POSSIBLE", "C"), ("NOT INJURED", "N"), ("NO INJURY", "N")]:
        if word in s:
            return letter
    codes = {"1": "A", "2": "B", "3": "C", "4": "K", "5": "N"}  # CRIS numeric codes
    return codes.get(s)


def assign_spatial_split(cells, label, seeds=500):
    """Assign whole grid cells to train/val/test, choosing the seed whose split
    sizes and K+A rates best match the targets."""
    df = pd.DataFrame({"cell": cells, "y": label})
    agg = df.groupby("cell")["y"].agg(["size", "sum"])
    total, pos = agg["size"].sum(), agg["sum"].sum()
    base_rate = pos / total
    best = None
    for seed in range(seeds):
        order = np.random.default_rng(seed).permutation(agg.index.values)
        cum = agg.loc[order, "size"].cumsum() / total
        part = np.where(cum <= SPLIT[0], "train",
                        np.where(cum <= SPLIT[0] + SPLIT[1], "val", "test"))
        s = pd.Series(part, index=order)
        score = 0.0
        for name, target in zip(("train", "val", "test"), SPLIT):
            sub = agg.loc[s[s == name].index]
            if sub["size"].sum() == 0:
                score += 10
                continue
            score += abs(sub["size"].sum() / total - target)
            score += abs(sub["sum"].sum() / sub["size"].sum() - base_rate) / max(base_rate, 1e-9)
        if best is None or score < best[0]:
            best = (score, seed, s)
    return df["cell"].map(best[2]).values, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "crashes_clean.csv"))
    ap.add_argument("--years", default="2019-2023")
    ap.add_argument("--force", action="store_true", help="overwrite --out if it already exists")
    args = ap.parse_args()
    if Path(args.out).exists() and not args.force:
        sys.exit(f"{args.out} already exists. It may be the locked crashes_clean.csv; "
                 "write to another path, or pass --force if you really mean to replace it.")

    def header_row(path, enc):
        # CRIS Query exports start with a disclaimer block; find the real header line.
        with open(path, encoding=enc, errors="replace") as fh:
            for i, line in enumerate(fh):
                if line.lstrip("﻿").startswith('"Crash ID"') or line.startswith("Crash ID"):
                    return i
                if i > 50:
                    break
        return 0

    frames = []
    for path in args.csv:
        for enc in ("utf-8-sig", "latin-1"):
            try:
                frames.append(pd.read_csv(path, low_memory=False, encoding=enc,
                                          skiprows=header_row(path, enc)))
                break
            except UnicodeDecodeError:
                continue
    raw = pd.concat(frames, ignore_index=True)
    cols = list(raw.columns)
    print(f"Loaded {len(raw):,} rows, {len(cols)} columns from {len(args.csv)} file(s)")

    c_id = find_col(cols, [r"^crash id$", r"crash id", r"^crash_id$"])
    c_lat = find_col(cols, [r"^latitude$", r"latitude", r"\blat\b"])
    c_lon = find_col(cols, [r"^longitude$", r"longitude", r"\blon\b", r"\blong\b"])
    c_sev = find_col(cols, [r"crash severity", r"crash sev", r"severity", r"sev"],
                     exclude=[r"person", r"prsn", r"unit"])
    c_date = find_col(cols, [r"crash date", r"^date$", r"date"])
    c_year = find_col(cols, [r"crash year", r"^year$"])
    print(f"Columns used: id={c_id} lat={c_lat} lon={c_lon} severity={c_sev} "
          f"date={c_date} year={c_year}")
    missing = [n for n, c in [("latitude", c_lat), ("longitude", c_lon), ("severity", c_sev)] if c is None]
    if missing or (c_date is None and c_year is None):
        print("\nCould not find required columns:", missing or ["date or year"])
        print("Available columns:", cols)
        sys.exit(1)

    df = raw.copy()
    if c_id:
        before = len(df)
        df = df.drop_duplicates(subset=c_id)
        if len(df) < before:
            print(f"Dropped {before - len(df):,} duplicate crash IDs (person or unit level rows?)")
    n_rows = len(df)

    if c_year:
        df["year"] = pd.to_numeric(df[c_year], errors="coerce")
    else:
        df["year"] = pd.to_datetime(df[c_date], errors="coerce").dt.year
    y0, y1 = (int(x) for x in args.years.split("-"))
    df = df[df["year"].between(y0, y1)]

    df["lat"] = pd.to_numeric(df[c_lat], errors="coerce")
    df["lon"] = pd.to_numeric(df[c_lon], errors="coerce")
    has_xy = df["lat"].notna() & df["lon"].notna() & (df["lat"] != 0) & (df["lon"] != 0)
    in_box = has_xy & df["lat"].between(LAT_MIN, LAT_MAX) & df["lon"].between(LON_MIN, LON_MAX)

    df["sev"] = df[c_sev].map(severity_letter)
    known = df["sev"].notna()

    print("\n=== Coverage ===")
    print(f"Unique crashes {y0}-{y1}:            {len(df):,}")
    print(f"Missing or zero coordinates:        {(~has_xy).sum():,} ({(~has_xy).mean():.1%})")
    print(f"Coordinates outside the RGV box:    {(has_xy & ~in_box).sum():,}")
    print(f"Unknown severity:                   {(~known).sum():,} ({(~known).mean():.1%})")

    print("\nK+A share among crashes WITH vs WITHOUT coordinates (bias check):")
    for name, mask in [("with coords", has_xy & known), ("without coords", ~has_xy & known)]:
        sub = df.loc[mask, "sev"]
        rate = sub.isin(["K", "A"]).mean() if len(sub) else float("nan")
        print(f"  {name:15s} n={len(sub):>8,}  K+A={rate:.2%}")

    d = df[in_box & known].copy()
    d["y_ka"] = d["sev"].isin(["K", "A"]).astype(int)
    d["naip_year"] = d["year"].astype(int).map(naip_vintage)
    d["tile_key"] = (d["lat"].round(TILE_ROUND).astype(str) + "_" +
                     d["lon"].round(TILE_ROUND).astype(str) + "_" + d["naip_year"].astype(str))

    # Cells come from the rounded tile coordinates so one tile never spans two splits.
    lat_r, lon_r = d["lat"].round(TILE_ROUND), d["lon"].round(TILE_ROUND)
    lat0 = np.deg2rad(lat_r.mean())
    x_m = lon_r * 111_320.0 * np.cos(lat0)
    y_m = lat_r * 110_540.0
    d["cell"] = ((x_m // CELL_M).astype(int).astype(str) + "_" +
                 (y_m // CELL_M).astype(int).astype(str))
    d["split_spatial"], seed = assign_spatial_split(d["cell"].values, d["y_ka"].values)
    rng = np.random.default_rng(0)
    r = rng.random(len(d))
    d["split_random"] = np.where(r < SPLIT[0], "train", np.where(r < SPLIT[0] + SPLIT[1], "val", "test"))

    N, n = len(d), int(d["y_ka"].sum())
    M = d["tile_key"].nunique()
    print("\n=== Numbers for the proposal ===")
    print(f"[N] crashes with valid coordinates and known severity: {N:,}")
    print(f"[n] K+A crashes:                                       {n:,}")
    print(f"[p] K+A share:                                         {n / N:.2%}")
    print(f"[M] unique NAIP tiles (location x vintage):            {M:,}")

    print("\nSeverity breakdown:")
    print(d["sev"].value_counts().reindex(["K", "A", "B", "C", "N"]).fillna(0).astype(int).to_string())
    print("\nCrashes by year:")
    print(d["year"].astype(int).value_counts().sort_index().to_string())

    print(f"\nSpatial split (2 km cells, seed {seed}):")
    for name in ("train", "val", "test"):
        s = d[d["split_spatial"] == name]
        print(f"  {name:5s} crashes={len(s):>8,} ({len(s) / N:.1%})  cells={s['cell'].nunique():>5,}  "
              f"K+A={s['y_ka'].mean():.2%}")
    shared = d.groupby("tile_key")["split_spatial"].nunique().gt(1).sum()
    print(f"  tiles appearing in more than one split: {shared}")

    keep = [c for c in [c_id] if c] + ["year", "lat", "lon", "sev", "y_ka", "naip_year",
                                       "tile_key", "cell", "split_spatial", "split_random"]
    d[keep].to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
