"""Download one NAIP tile per crash location from the Texas GIO image services.

Run on your own computer (needs internet). Only needs: pip install pandas requests

Usage (from the repo root; both paths default to data/):
    python src/fetch_naip.py --limit 200 --png     # quick sample to check access and band order
    python src/fetch_naip.py                       # full run into data/naip_tiles, resumable

Each tile is 224 x 224 pixels at about 0.6 m, so about 134 m across, centered on
the crash location, taken from the most recent NAIP vintage at or before the
crash year (column naip_year, written by crash_stats.py).
"""
import argparse
import io
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
import tifffile

SERVICE = "https://imagery.geographic.texas.gov/server/rest/services/NAIP/NAIP{yy}_NCCIR_60cm/ImageServer/exportImage"
SIZE_PX = 224
GSD_M = 0.6
# Blank responses outside coverage are 3,364 bytes as 4-band LZW TIFF (244 and 694
# as PNG); real tiles are 172 to 225 KB (pilot, Oct 20 2026). Size is the fast
# filter; is_blank() is the content check behind it.
MIN_BYTES = 5000
R_EARTH = 6378137.0
REPO_ROOT = Path(__file__).resolve().parents[1]


def mercator_bbox(lat, lon, size_m):
    """Square box in EPSG:3857 covering size_m of ground at this latitude."""
    x = R_EARTH * math.radians(lon)
    y = R_EARTH * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    half = (size_m / 2) / math.cos(math.radians(lat))  # Web Mercator stretches by 1/cos(lat)
    return x - half, y - half, x + half, y + half


def build_params(lat, lon, png):
    xmin, ymin, xmax, ymax = mercator_bbox(lat, lon, SIZE_PX * GSD_M)
    p = {
        "bbox": f"{xmin:.2f},{ymin:.2f},{xmax:.2f},{ymax:.2f}",
        "bboxSR": 3857,
        "imageSR": 3857,
        "size": f"{SIZE_PX},{SIZE_PX}",
        "pixelType": "U8",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    if png:
        p.update(format="png", bandIds="0,1,2")  # RGB preview, to eyeball band order
    else:
        p.update(format="tiff", compression="LZW")  # all 4 bands: R, G, B, NIR
    return p


def is_blank(content):
    """True if every band holds a single value, which is what the server returns
    (all zeros, HTTP 200) where it has no imagery. Raises if the TIFF does not decode."""
    arr = tifffile.imread(io.BytesIO(content))  # (H, W, bands), pixel interleaved
    flat = arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr.reshape(-1, 1)
    return bool((flat.min(axis=0) == flat.max(axis=0)).all())


def fetch_one(session, key, lat, lon, year, out_dir, png, retries=4):
    ext = "png" if png else "tif"
    path = out_dir / str(year) / f"{key}.{ext}"
    if path.exists() and path.stat().st_size > 0:
        return key, "skipped"
    url = SERVICE.format(yy=str(year)[2:])
    params = build_params(lat, lon, png)
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=60)
            ctype = r.headers.get("Content-Type", "")
            if r.status_code == 200 and "image" in ctype:
                # The server answers 200 with a single-color image where it has no
                # imagery. Real 224x224 tiles are tens of KB; blank ones are tiny.
                if len(r.content) < MIN_BYTES:
                    return key, f"empty ({len(r.content)} bytes, no imagery here)"
                if not png:
                    try:
                        if is_blank(r.content):
                            return key, "empty (single value in every band)"
                    except Exception as e:  # truncated or corrupt response: retry
                        msg = f"undecodable TIFF ({len(r.content)} bytes): {e}"
                        time.sleep(2 ** attempt)
                        continue
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
                return key, "ok"
            msg = f"HTTP {r.status_code} {ctype} {r.text[:200]!r}"
        except requests.RequestException as e:
            msg = str(e)
        time.sleep(2 ** attempt)
    return key, f"failed: {msg}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("crashes_csv", nargs="?", default=str(REPO_ROOT / "data" / "crashes_clean.csv"))
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "naip_tiles"))
    ap.add_argument("--limit", type=int, default=0, help="only fetch this many tiles (sample)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--png", action="store_true", help="save RGB PNG previews instead of 4-band TIFFs")
    args = ap.parse_args()

    df = pd.read_csv(args.crashes_csv)
    tiles = (df.assign(lat_r=df["lat"].round(4), lon_r=df["lon"].round(4))
               .drop_duplicates("tile_key")[["tile_key", "lat_r", "lon_r", "naip_year"]])
    if args.limit:
        tiles = tiles.sample(n=min(args.limit, len(tiles)), random_state=0)
    out_dir = Path(args.out)
    print(f"{len(tiles):,} tiles to fetch into {out_dir.resolve()}")

    log = []
    with requests.Session() as s, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fetch_one, s, t.tile_key, t.lat_r, t.lon_r, int(t.naip_year), out_dir, args.png)
                for t in tiles.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            key, status = f.result()
            log.append((key, status))
            if not status in ("ok", "skipped") and sum(st not in ("ok", "skipped") for _, st in log) <= 3:
                print(f"  {key}: {status}")
            if i % 500 == 0 or i == len(futs):
                ok = sum(st in ("ok", "skipped") for _, st in log)
                print(f"  {i:,}/{len(futs):,} done, {ok:,} saved")

    pd.DataFrame(log, columns=["tile_key", "status"]).to_csv(out_dir / "fetch_log.csv", index=False)
    failed = sum(st.startswith("failed") for _, st in log)
    empty = sum(st.startswith("empty") for _, st in log)
    saved = len(log) - failed - empty
    print(f"Finished: {saved:,} saved, {empty:,} empty (no imagery), {failed:,} failed. "
          f"Log: {out_dir / 'fetch_log.csv'}")


if __name__ == "__main__":
    main()
