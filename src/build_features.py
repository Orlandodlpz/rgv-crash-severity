"""Build data/features.parquet (B1) from the raw CRIS exports, plus the location
controls is_urban and dist_trauma_km (B2).

Usage (from the repo root):
    python src/build_features.py data/cris_*.csv
    python src/build_features.py data/cris_*.csv --out /tmp/features_check.parquet

One row per Crash ID in data/crashes_clean.csv (130,704). Keys and labels come
from crashes_clean.csv: Crash ID, tile_key, naip_year, cell, split_spatial,
split_random, y_ka. Everything else is a crash-report feature, cleaned:

  - "No Data", "99 - UNKNOWN", "Unknown" and empty become missing.
    Categoricals keep missing as its own level, "MISSING", so every model sees
    the same thing. Numeric columns keep NaN (tree models handle it; neural
    models impute with training-split statistics, never the full table).
  - Categorical levels seen in fewer than --min-level crashes become "RARE".
  - Yes/No and True/False flags become 0/1.
  - Speed limit and widths are numbers in some rows and text in others; they
    are parsed to numbers and the count of values that could not be parsed is
    printed. Speed limit -1 or 0 is missing.
  - Crash Time becomes hour (0-23), Crash Date becomes month (1-12).

Never used as features: Crash Severity (the label), Crash ID, Latitude,
Longitude, Crash Date. CRIS exports have no injury or death count columns, so
the only outcome field is Crash Severity. Raw coordinates are left out on
purpose: the location controls below are the agreed way to give models
location information.

Location controls:
  - is_urban: crash point inside a Census 2020 urban area
    (data/location_controls/census2020_urban_areas_rgv.geojson, EPSG:4269).
  - dist_trauma_km: distance to the nearest trauma facility, in UTM 14N.
    Needs data/location_controls/trauma_facilities_geocoded.csv with columns
    FACILITY, LEVEL, lat, lon. If that file is missing, the column is left out
    and a message says so.

Feature groups (FEATURE_GROUPS below) define the RQ2 ablation: "roadway" is
what imagery might recover. Import them with `from build_features import
FEATURE_GROUPS`.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"
CLEAN = DATA / "crashes_clean.csv"
URBAN = DATA / "location_controls" / "census2020_urban_areas_rgv.geojson"
TRAUMA = DATA / "location_controls" / "trauma_facilities_geocoded.csv"
UTM14N = "EPSG:32614"

MISSING_TEXT = {"", "NO DATA", "NAN", "NONE GIVEN", "UNKNOWN", "99 - UNKNOWN", "99"}

# Output column name -> raw CRIS column. Grouped for the RQ2 ablation.
FEATURE_GROUPS = {
    # Physical road attributes, the ones imagery could plausibly see.
    "roadway": {
        "road_class": "Road Class",
        "roadway_type": "Roadway Type",
        "roadway_function": "Roadway Function",
        "roadway_part": "Roadway Part",
        "roadway_alignment": "Roadway Alignment",
        "highway_lane_design": "Highway Lane Design",
        "median_type": "Median Type",
        "median_width": "Median Width",
        "num_lanes": "Number of Lanes",
        "roadbed_width": "Roadbed Width",
        "surface_width": "Surface Width",
        "surface_type": "Surface Type",
        "speed_limit": "Speed Limit",
        "adt": "Average Daily Traffic Amount",
        "traffic_control": "Traffic Control Type",
        "entering_roads": "Number of Entering Roads",
        "intersection_related": "Intersection Related",
        "at_intersection": "At Intersection Flag",
    },
    # Area descriptors from the report.
    "area": {
        "county": "County",
        "city": "City",
        "population_group": "Population Group",
        "rural_flag": "Rural Flag",
        "rural_urban_type": "Rural Urban Type",
    },
    # When and under what conditions.
    "conditions": {
        "crash_year": "Crash Year",
        "month": "Crash Date",
        "day_of_week": "Day of Week",
        "hour": "Crash Time",
        "light": "Light Condition",
        "weather": "Weather Condition",
        "surface_condition": "Surface Condition",
        "school_zone": "Active School Zone Flag",
        "construction_zone": "Construction Zone Flag",
    },
    # How the crash happened (recorded at the scene, not because of the outcome).
    "crash": {
        "manner_of_collision": "Manner of Collision",
    },
}
NUMERIC = {"median_width", "num_lanes", "roadbed_width", "surface_width", "speed_limit",
           "adt", "crash_year", "month", "hour"}
FLAGS = {"at_intersection", "rural_flag", "school_zone", "construction_zone"}
LOCATION_CONTROLS = ["is_urban", "dist_trauma_km"]
KEYS = ["Crash ID", "tile_key", "naip_year", "cell", "split_spatial", "split_random", "y_ka"]


def header_row(path, enc):
    """CRIS Query exports start with a disclaimer block; find the real header line."""
    with open(path, encoding=enc, errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.lstrip("﻿").startswith('"Crash ID"') or line.startswith("Crash ID"):
                return i
            if i > 50:
                break
    return 0


def read_cris(paths):
    frames = []
    for path in sorted(paths):
        for enc in ("utf-8-sig", "latin-1"):
            try:
                frames.append(pd.read_csv(path, dtype=str, keep_default_na=False,
                                          encoding=enc, skiprows=header_row(path, enc)))
                break
            except UnicodeDecodeError:
                continue
    raw = pd.concat(frames, ignore_index=True)
    raw.columns = [c.strip() for c in raw.columns]
    raw["Crash ID"] = raw["Crash ID"].str.strip()
    return raw.drop_duplicates(subset="Crash ID", keep="first")


def as_missing(s):
    t = s.astype(str).str.strip()
    return t.where(~t.str.upper().isin(MISSING_TEXT))


def to_number(s, name, report):
    t = as_missing(s).str.replace(",", "", regex=False)
    num = pd.to_numeric(t, errors="coerce")
    # Text like "45 MPH" or "45.0": take the leading number.
    bad = num.isna() & t.notna()
    if bad.any():
        lead = pd.to_numeric(t[bad].str.extract(r"^\s*(-?\d+(?:\.\d+)?)")[0], errors="coerce")
        num.loc[bad] = lead
        still = num.isna() & t.notna()
        report.append(f"  {name}: {bad.sum():,} text values, {still.sum():,} unparseable"
                      + (f" (e.g. {t[still].unique()[:4].tolist()})" if still.any() else ""))
    return num


def to_flag(s):
    t = as_missing(s).str.upper()
    return t.map({"YES": 1, "Y": 1, "TRUE": 1, "1": 1,
                  "NO": 0, "N": 0, "FALSE": 0, "0": 0}).astype("Int8")


def to_category(s, min_level):
    t = as_missing(s).str.upper().str.replace(r"\s+", " ", regex=True).fillna("MISSING")
    counts = t.value_counts()
    rare = counts.index[(counts < min_level) & (counts.index != "MISSING")]
    t = t.where(~t.isin(rare), "RARE")
    return t.astype("category")


def build(raw, min_level, report):
    raw = raw.reset_index(drop=True)  # align with `out` row by row
    out = pd.DataFrame({"Crash ID": raw["Crash ID"].values})
    for group, cols in FEATURE_GROUPS.items():
        for name, src in cols.items():
            if src not in raw.columns:
                sys.exit(f"Raw CRIS files have no column '{src}' (needed for {name}).")
            s = raw[src]
            if name == "hour":
                t = pd.to_numeric(as_missing(s), errors="coerce")
                out[name] = (t // 100).where(t.between(0, 2359))
            elif name == "month":
                out[name] = pd.to_datetime(as_missing(s), errors="coerce").dt.month
            elif name in NUMERIC:
                v = to_number(s, name, report)
                if name == "speed_limit":
                    v = v.where(v > 0)
                out[name] = v.astype("float64")
            elif name in FLAGS:
                out[name] = to_flag(s)
            else:
                out[name] = to_category(s, min_level)
    # Constant columns carry no information (Surface Type was all "No Data" in Starr).
    for name in [c for c in out.columns if c != "Crash ID"]:
        if out[name].nunique(dropna=True) <= 1:
            report.append(f"  {name}: dropped, single value {out[name].dropna().unique()[:1].tolist()}")
            out = out.drop(columns=name)
    return out


def add_is_urban(df, report, path=URBAN):
    import geopandas as gpd
    if not path.exists():
        report.append(f"  is_urban: skipped, {path} not found")
        return df
    areas = gpd.read_file(path)
    if areas.crs is None:
        areas = areas.set_crs("EPSG:4269")
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")
    hit = gpd.sjoin(pts, areas.to_crs("EPSG:4326")[["geometry"]], how="left", predicate="within")
    inside = hit["index_right"].notna().groupby(level=0).any()
    df["is_urban"] = inside.reindex(range(len(df)), fill_value=False).astype("int8").values
    return df


def add_dist_trauma(df, report, path=TRAUMA):
    import geopandas as gpd
    if not path.exists():
        report.append(f"  dist_trauma_km: skipped, {path.name} not found in {path.parent} "
                      "(columns FACILITY, LEVEL, lat, lon). Rerun once it exists.")
        return df
    fac = pd.read_csv(path)
    if not {"lat", "lon"} <= set(fac.columns) or fac[["lat", "lon"]].isna().any().any():
        sys.exit(f"{path} needs lat and lon filled for every facility.")
    f = gpd.GeoSeries(gpd.points_from_xy(fac["lon"], fac["lat"]), crs="EPSG:4326").to_crs(UTM14N)
    p = gpd.GeoSeries(gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326").to_crs(UTM14N)
    fx, fy = f.x.to_numpy(), f.y.to_numpy()
    px, py = p.x.to_numpy()[:, None], p.y.to_numpy()[:, None]
    df["dist_trauma_km"] = np.sqrt((px - fx) ** 2 + (py - fy) ** 2).min(axis=1) / 1000.0
    report.append(f"  dist_trauma_km: {len(fac)} facilities")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", nargs="+", help="the five raw CRIS exports")
    ap.add_argument("--out", default=str(DATA / "features.parquet"))
    ap.add_argument("--min-level", type=int, default=20,
                    help="categorical levels with fewer crashes become RARE (default 20)")
    ap.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    ap.add_argument("--clean", default=str(CLEAN), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if Path(args.out).exists() and not args.force:
        sys.exit(f"{args.out} exists. Pass --force to replace it, or write to another path.")

    clean = pd.read_csv(args.clean, dtype={"Crash ID": str}, low_memory=False)
    clean["Crash ID"] = clean["Crash ID"].str.strip()
    raw = read_cris(args.csv)
    print(f"Raw CRIS: {len(raw):,} unique crashes from {len(args.csv)} file(s); "
          f"crashes_clean.csv: {len(clean):,}")

    missing_ids = ~clean["Crash ID"].isin(raw["Crash ID"])
    if missing_ids.any():
        sys.exit(f"{missing_ids.sum():,} crashes in crashes_clean.csv are not in the raw files. "
                 "Pass all five CRIS exports.")
    raw = raw[raw["Crash ID"].isin(clean["Crash ID"])]

    report = []
    feats = build(raw, args.min_level, report)
    df = clean[KEYS + ["lat", "lon", "sev"]].merge(feats, on="Crash ID", how="left",
                                                   validate="one_to_one")

    # Label check: severity re-read from the raw file must agree with crashes_clean.
    sev_raw = raw.set_index("Crash ID")["Crash Severity"].str.strip().str[0].str.upper()
    sev_raw = sev_raw.replace({"O": "N"})
    disagree = (df["Crash ID"].map(sev_raw) != df["sev"]).sum()
    if disagree:
        sys.exit(f"{disagree:,} crashes have a different severity in the raw files than in "
                 "crashes_clean.csv. Stop and check before building features.")

    loc = Path(args.clean).parent / "location_controls"
    df = add_is_urban(df, report, loc / URBAN.name)
    df = add_dist_trauma(df, report, loc / TRAUMA.name)
    df = df.drop(columns=["lat", "lon", "sev"])

    print("\nCleaning notes:")
    print("\n".join(report) if report else "  none")

    feature_cols = [c for c in df.columns if c not in KEYS]
    print(f"\nRows: {len(df):,}   unique Crash IDs: {df['Crash ID'].nunique():,}   "
          f"features: {len(feature_cols)}")
    print(f"K+A: {int(df['y_ka'].sum()):,} ({df['y_ka'].mean():.2%})")
    print(df["split_spatial"].value_counts().reindex(["train", "val", "test"]).to_string())

    print("\nMissing share per feature (MISSING level for categoricals, NaN for numbers):")
    for c in feature_cols:
        s = df[c]
        share = (s == "MISSING").mean() if isinstance(s.dtype, pd.CategoricalDtype) else s.isna().mean()
        kind = f"{len(s.cat.categories)} levels" if isinstance(s.dtype, pd.CategoricalDtype) else str(s.dtype)
        print(f"  {c:22s} {share:6.1%}   {kind}")

    if "is_urban" in df:
        r = df.groupby("is_urban")["y_ka"].agg(["size", "mean"])
        print("\nK+A by is_urban (CLAUDE.md expects about 1.82% inside, 4.66% outside):")
        for k, row in r.iterrows():
            print(f"  is_urban={k}: {int(row['size']):,} crashes, K+A {row['mean']:.2%}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
