"""Pack every NAIP tile's RGB bands into one uint8 array, for training on the cluster.

Usage (from the repo root):
    python src/pack_tiles.py              # writes data/packed/
    python src/pack_tiles.py --check-only # re-verify an existing pack

Writes:
    data/packed/naip_rgb_uint8.npy   shape (N, 3, 224, 224), uint8, raw 0 to 255
    data/packed/tiles.csv            row, tile_key, naip_year, split_spatial
    data/packed/SHA256SUMS           checksums, to verify the copy on the cluster

Why: 74k small TIFFs are slow to copy and slow to read on a shared cluster
filesystem. One .npy file copies in one go and can be memory mapped, so a
training job reads tiles by row number with no file opens. Row i is the i-th
tile of tile_table(), the same order as the embedding files.

Pixels stay raw (no normalization). The training code applies the per-vintage
affine from tile_dataset.py on the GPU, so normalization choices can change
without repacking. NIR is dropped because every encoder takes RGB only.
"""
import argparse
import hashlib
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_dataset import REPO_ROOT, RGB, TILES_DIR, tile_table  # noqa: E402

OUT_DIR = REPO_ROOT / "data" / "packed"
SHAPE = (3, 224, 224)


def read_rgb(path):
    a = tifffile.imread(path)
    if a.shape != (224, 224, 4) or a.dtype != np.uint8:
        raise ValueError(f"{path}: unexpected {a.shape} {a.dtype}")
    return np.ascontiguousarray(a.transpose(2, 0, 1)[list(RGB)])


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def check(arr, tiles, n=500, seed=0):
    """Compare random rows of the pack against a fresh read of the TIFF."""
    rows = np.random.default_rng(seed).choice(len(tiles), min(n, len(tiles)), replace=False)
    for i in rows:
        t = tiles.iloc[i]
        if not np.array_equal(arr[i], read_rgb(TILES_DIR / str(t.naip_year) / f"{t.tile_key}.tif")):
            sys.exit(f"row {i} ({t.tile_key}) does not match its TIFF")
    print(f"Check passed: {len(rows)} random rows match their TIFFs exactly")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    npy, csv = out / "naip_rgb_uint8.npy", out / "tiles.csv"
    tiles = tile_table()

    if not args.check_only:
        out.mkdir(parents=True, exist_ok=True)
        paths = [TILES_DIR / str(y) / f"{k}.tif" for k, y in zip(tiles.tile_key, tiles.naip_year)]
        arr = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(len(tiles), *SHAPE))
        print(f"Packing {len(tiles):,} tiles into {npy} ({arr.nbytes / 1e9:.1f} GB)")
        t0 = time.time()
        with Pool(args.workers) as pool:
            for i, x in enumerate(pool.imap(read_rgb, paths, chunksize=256)):
                arr[i] = x
                if (i + 1) % 10_000 == 0:
                    print(f"  {i + 1:,} tiles ({(i + 1) / (time.time() - t0):.0f}/s)", flush=True)
        arr.flush()
        del arr
        tiles.rename_axis("row").reset_index().to_csv(csv, index=False)
        print(f"Wrote {npy} and {csv} in {(time.time() - t0) / 60:.1f} min")

    arr = np.load(npy, mmap_mode="r")
    if arr.shape != (len(tiles), *SHAPE):
        sys.exit(f"pack shape {arr.shape} does not match {len(tiles):,} tiles")
    check(arr, tiles)
    sums = [f"{sha256(p)}  {p.name}" for p in (npy, csv)]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print("\n".join(sums))


if __name__ == "__main__":
    main()
