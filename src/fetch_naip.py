"""Download one NAIP tile per crash location from the Texas GIO image services.

Run on your own computer (needs internet).

Usage (from the repo root; both paths default to data/):
    python src/fetch_naip.py --limit 200 --png     # quick RGB PNG sample, one request per tile
    python src/fetch_naip.py                       # full run into data/naip_tiles, resumable

Each tile is 224 x 224 pixels at about 0.6 m, so about 134 m across, centered on
the crash location, taken from the NAIP vintage paired with the crash year
(column naip_year, written by crash_stats.py).

Block mode (the default for TIFF): tiles of the same year are grouped into
blocks of about --block x --block tile footprints, each block is fetched with one
request, and every tile is cut out of it at its own center. Cut-out tiles match
direct per-tile requests to within half a pixel (0.3 m); the server's per-request
overhead, not pixel count, dominates request time, so fewer, larger requests are
much faster: 8x8 blocks measured about 3 h for the full set vs about 66 h with one
request per tile (Oct 27, 2026). Blocks larger than about 2,000 px get slower again.

The log (fetch_log.csv in --out) is written line by line, so a killed run keeps
its record. A tile can appear twice if its block was retried; the last line wins.
"""
import argparse
import csv
import io
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import tifffile

SERVICE = "https://imagery.geographic.texas.gov/server/rest/services/NAIP/NAIP{yy}_NCCIR_60cm/ImageServer/exportImage"
SIZE_PX = 224
GSD_M = 0.6
# Blank responses outside coverage are 3,364 bytes as 4-band LZW TIFF (244 and 694
# as PNG); real tiles are 172 to 225 KB (pilot, Oct 20 2026). Size is the fast
# filter for single-tile requests; is_blank() is the content check behind it.
MIN_BYTES = 5000
R_EARTH = 6378137.0
REPO_ROOT = Path(__file__).resolve().parents[1]
PROBE = (26.2037, -98.2393, 2020)  # a known good tile, used to test whether the server is back


def to_mercator(lat, lon):
    x = R_EARTH * math.radians(lon)
    y = R_EARTH * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    return x, y


def mercator_bbox(lat, lon, size_m):
    """Square box in EPSG:3857 covering size_m of ground at this latitude."""
    x, y = to_mercator(lat, lon)
    half = (size_m / 2) / math.cos(math.radians(lat))  # Web Mercator stretches by 1/cos(lat)
    return x - half, y - half, x + half, y + half


def export_params(xmin, ymin, xmax, ymax, w, h, png=False):
    p = {
        "bbox": f"{xmin:.2f},{ymin:.2f},{xmax:.2f},{ymax:.2f}",
        "bboxSR": 3857,
        "imageSR": 3857,
        "size": f"{w},{h}",
        "pixelType": "U8",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    if png:
        p.update(format="png", bandIds="0,1,2")  # RGB preview, to eyeball band order
    else:
        p.update(format="tiff", compression="LZW")  # all 4 bands: R, G, B, NIR
    return p


def build_params(lat, lon, png):
    return export_params(*mercator_bbox(lat, lon, SIZE_PX * GSD_M), SIZE_PX, SIZE_PX, png)


def single_value_bands(arr):
    """True if every band holds a single value: the server's all-zero answer where it has no imagery."""
    flat = arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr.reshape(-1, 1)
    return bool((flat.min(axis=0) == flat.max(axis=0)).all())


def is_blank(content):
    """single_value_bands() on a TIFF response. Raises if the TIFF does not decode."""
    return single_value_bands(tifffile.imread(io.BytesIO(content)))  # (H, W, bands), pixel interleaved


class OutageGate:
    """After `limit` failed requests in a row, hold every worker and probe the
    server every `wait` seconds until it answers, instead of marking thousands of
    tiles failed and loading a server that is already struggling."""

    def __init__(self, session, limit=10, wait=300):
        self.session, self.limit, self.wait_s = session, limit, wait
        self.open = threading.Event()
        self.open.set()
        self.lock = threading.Lock()
        self.fails = 0
        self.probing = False

    def wait(self):
        self.open.wait()

    def success(self):
        with self.lock:
            self.fails = 0

    def failure(self):
        with self.lock:
            self.fails += 1
            if self.fails < self.limit or self.probing:
                return
            self.probing = True
            self.open.clear()
        print(f"  {self.limit} failures in a row at {time.strftime('%H:%M')}: pausing, "
              f"probing the server every {self.wait_s // 60} min", flush=True)
        while not self.probe():
            time.sleep(self.wait_s)
        print(f"  server back at {time.strftime('%H:%M')}, resuming", flush=True)
        with self.lock:
            self.fails, self.probing = 0, False
            self.open.set()

    def probe(self):
        lat, lon, year = PROBE
        t0 = time.time()
        try:
            r = self.session.get(SERVICE.format(yy=str(year)[2:]), params=build_params(lat, lon, False), timeout=90)
            return r.status_code == 200 and len(r.content) > MIN_BYTES and time.time() - t0 < 30
        except requests.RequestException:
            return False


def plan_blocks(tiles, block):
    """Group tiles of the same NAIP year into square blocks of about block x block tile footprints."""
    t = tiles.copy()
    xy = [to_mercator(a, b) for a, b in zip(t["lat_r"], t["lon_r"])]
    t["x"], t["y"] = [p[0] for p in xy], [p[1] for p in xy]
    cell = block * SIZE_PX * GSD_M / math.cos(math.radians(t["lat_r"].mean()))
    keys = [t["naip_year"], (t["x"] // cell).astype(int), (t["y"] // cell).astype(int)]
    return [g for _, g in t.groupby(keys, sort=False)]


def block_geometry(members):
    """Request box and pixel size for a block, plus each member's crop offset.

    Every member's crop is 224 x 224 and starts within half a pixel of where a
    direct request for that tile would put its edge. With one member the box is
    exactly the single-tile box."""
    lat_c = (members["lat_r"].min() + members["lat_r"].max()) / 2
    p = GSD_M / math.cos(math.radians(lat_c))  # mercator units per pixel at this latitude
    half = SIZE_PX / 2 * p
    xmin = round(members["x"].min() - half, 2)
    ymax = round(members["y"].max() + half, 2)
    w = int(round((members["x"].max() + half - xmin) / p))
    h = int(round((ymax - (members["y"].min() - half)) / p))
    cols = np.round((members["x"].to_numpy() - xmin) / p - SIZE_PX / 2).astype(int)
    rows = np.round((ymax - members["y"].to_numpy()) / p - SIZE_PX / 2).astype(int)
    return (xmin, ymax - h * p, xmin + w * p, ymax), w, h, cols, rows


def fetch_block(session, members, out_dir, gate, retries=4):
    year = int(members["naip_year"].iloc[0])
    paths = [out_dir / str(year) / f"{k}.tif" for k in members["tile_key"]]
    todo = [i for i, p in enumerate(paths) if not (p.exists() and p.stat().st_size > 0)]
    results = {k: "skipped" for k in members["tile_key"]}
    if not todo:
        return list(results.items())

    bbox, w, h, cols, rows = block_geometry(members)
    url = SERVICE.format(yy=str(year)[2:])
    params = export_params(*bbox, w, h)
    msg = "no attempt"
    for attempt in range(retries):
        gate.wait()
        try:
            r = session.get(url, params=params, timeout=120)
            ctype = r.headers.get("Content-Type", "")
            if r.status_code == 200 and "image" in ctype:
                try:
                    arr = tifffile.imread(io.BytesIO(r.content))
                except Exception as e:  # truncated or corrupt response: retry
                    msg = f"undecodable TIFF ({len(r.content)} bytes): {e}"
                else:
                    if arr.shape != (h, w, 4):
                        msg = f"unexpected shape {arr.shape}, wanted {(h, w, 4)}"
                    else:
                        gate.success()
                        (out_dir / str(year)).mkdir(parents=True, exist_ok=True)
                        for i in todo:
                            crop = arr[rows[i]:rows[i] + SIZE_PX, cols[i]:cols[i] + SIZE_PX]
                            key = members["tile_key"].iloc[i]
                            if single_value_bands(crop):
                                results[key] = "empty (single value in every band)"
                            else:
                                tifffile.imwrite(paths[i], crop, photometric="rgb", compression="lzw")
                                results[key] = "ok"
                        return list(results.items())
            else:
                msg = f"HTTP {r.status_code} {ctype} {r.text[:200]!r}"
        except requests.RequestException as e:
            msg = str(e)
        time.sleep(2 ** attempt)
    gate.failure()
    for i in todo:
        results[members["tile_key"].iloc[i]] = f"failed: {msg}"
    return list(results.items())


def fetch_one(session, key, lat, lon, year, out_dir, png, retries=4):
    """One request per tile. Used for --png previews."""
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
    ap.add_argument("--block", type=int, default=8, help="block size in tile footprints per side (8 was fastest, Oct 27)")
    ap.add_argument("--png", action="store_true", help="save RGB PNG previews instead of 4-band TIFFs")
    args = ap.parse_args()

    df = pd.read_csv(args.crashes_csv)
    tiles = (df.assign(lat_r=df["lat"].round(4), lon_r=df["lon"].round(4))
               .drop_duplicates("tile_key")[["tile_key", "lat_r", "lon_r", "naip_year"]])
    if args.limit:
        tiles = tiles.sample(n=min(args.limit, len(tiles)), random_state=0)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "fetch_log.csv"

    last = {}
    t0 = time.time()
    with requests.Session() as s, ThreadPoolExecutor(max_workers=args.workers) as pool, \
            open(log_path, "w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["tile_key", "status"])
        if args.png:
            jobs = [tiles.iloc[[i]] for i in range(len(tiles))]

            def run(job):
                return [fetch_one(s, t.tile_key, t.lat_r, t.lon_r, int(t.naip_year), out_dir, True)
                        for t in job.itertuples()]
            print(f"{len(tiles):,} tiles to fetch into {out_dir.resolve()} (PNG, one request per tile)", flush=True)
            passes = 1
        else:
            gate = OutageGate(s)
            jobs = plan_blocks(tiles, args.block)

            def run(job):
                return fetch_block(s, job, out_dir, gate)
            print(f"{len(tiles):,} tiles in {len(jobs):,} blocks of up to {args.block}x{args.block} "
                  f"into {out_dir.resolve()}", flush=True)
            passes = 2  # second pass retries blocks that failed, for example during an outage

        for n_pass in range(passes):
            if n_pass:
                jobs = [g for g in jobs if any(last[k].startswith("failed") for k in g["tile_key"])]
                if not jobs:
                    break
                print(f"Retry pass: {len(jobs):,} blocks with failed tiles", flush=True)
            done, next_report, shown = 0, 500, 0
            futs = [pool.submit(run, j) for j in jobs]
            for f in as_completed(futs):
                for key, status in f.result():
                    last[key] = status
                    writer.writerow([key, status])
                    done += 1
                    if status.startswith(("failed", "empty")) and shown < 3:
                        print(f"  {key}: {status}", flush=True)
                        shown += 1
                log.flush()
                if done >= next_report:
                    rate = done / (time.time() - t0)
                    eta = (len(tiles) - len(last)) / rate / 3600 if not n_pass and rate else 0
                    print(f"  {done:,} tiles done ({rate:.1f}/s, about {eta:.1f} h left)", flush=True)
                    next_report += 500

    statuses = pd.Series(last)
    pd.DataFrame({"tile_key": statuses.index, "status": statuses.values}).to_csv(log_path, index=False)
    failed = statuses.str.startswith("failed").sum()
    empty = statuses.str.startswith("empty").sum()
    print(f"Finished in {(time.time() - t0) / 3600:.1f} h: {len(statuses) - failed - empty:,} saved or "
          f"already present, {empty:,} empty (no imagery), {failed:,} failed. Log: {log_path}", flush=True)


if __name__ == "__main__":
    main()
