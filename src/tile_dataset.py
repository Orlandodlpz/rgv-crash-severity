"""PyTorch Dataset over the downloaded NAIP tiles (task A3).

Usage as a library:
    from tile_dataset import NaipTiles, tile_table
    tiles = tile_table()                                  # one row per tile_key
    ds = NaipTiles(tiles.tile_key, tiles.naip_year)       # [4, 224, 224] float32 z-scores

Usage as a check (the Phase 1 gate item "DataLoader returns [B, 4, 224, 224]"):
    python src/tile_dataset.py

Files are found from tile_key and naip_year (data/naip_tiles/<year>/<key>.tif),
never by globbing the folder. tifffile reads (224, 224, 4) uint8, height x
width x band, band order R, G, B, NIR; items come out channels first.

Normalization (norm=):
  "vintage" (default): z-score each band with the stats of the tile's own NAIP
      year (results/a2/band_stats_by_year.csv). 2022 tiles are brighter in the
      visible bands and darker in NIR than 2020 tiles; this removes that shift.
      With target_mean/target_std (0 to 1 scale, one per band kept) the
      z-scores are then mapped onto those stats, so a pretrained encoder still
      sees inputs in the range it was trained on.
  "scale": divide by 255, then (x - target_mean) / target_std if given. This is
      the standard preprocessing for an ImageNet encoder, with no vintage
      correction.
Note the two modes use the target differently: "vintage" maps onto it (the
output has that mean and std), "scale" normalizes by it (the output has mean
about 0). Which target an encoder needs is decided in embed.input_targets().

PackedTiles gives the same items from data/packed/naip_rgb_uint8.npy
(pack_tiles.py) instead of the TIFFs, RGB only.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
TILES_DIR = REPO_ROOT / "data" / "naip_tiles"
STATS_CSV = REPO_ROOT / "results" / "a2" / "band_stats_by_year.csv"
PACK_DIR = REPO_ROOT / "data" / "packed"
CRASHES = REPO_ROOT / "data" / "crashes_clean.csv"
BANDS = ["r", "g", "b", "nir"]
RGB = (0, 1, 2)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def tile_table(crashes=CRASHES):
    """One row per tile_key with its naip_year and spatial split, in file order."""
    df = pd.read_csv(crashes, usecols=["tile_key", "naip_year", "split_spatial"])
    return df.drop_duplicates("tile_key").reset_index(drop=True)


def load_band_stats(path=STATS_CSV):
    """{naip_year: (mean[4], std[4])} on the 0 to 255 scale."""
    s = pd.read_csv(path).set_index("naip_year")
    return {int(y): (s.loc[y, [f"mean_{b}" for b in BANDS]].to_numpy(np.float32),
                     s.loc[y, [f"std_{b}" for b in BANDS]].to_numpy(np.float32)) for y in s.index}


class NaipTiles(Dataset):
    def __init__(self, tile_keys, naip_years, root=TILES_DIR, bands=(0, 1, 2, 3), norm="vintage",
                 target_mean=None, target_std=None, stats_csv=STATS_CSV):
        if norm not in ("vintage", "scale"):
            raise ValueError(f"norm must be 'vintage' or 'scale', not {norm!r}")
        self.keys = list(tile_keys)
        self.years = [int(y) for y in naip_years]
        self.root = Path(root)
        self.bands = list(bands)
        tm = None if target_mean is None else np.asarray(target_mean, np.float32)
        ts = None if target_std is None else np.asarray(target_std, np.float32)
        # Every mode is out = x * a + b per band, with x the raw 0 to 255 value.
        if norm == "vintage":
            self.affine = {}
            for y, (m, s) in load_band_stats(stats_csv).items():
                m, s = m[self.bands], s[self.bands]
                if tm is None:
                    a, b = 1 / s, -m / s
                else:
                    a, b = ts / s, tm - m * ts / s
                self.affine[y] = (a[:, None, None], b[:, None, None])
            missing = set(self.years) - set(self.affine)
            if missing:
                raise ValueError(f"no band stats for naip_year {sorted(missing)}")
        else:
            a = np.full(len(self.bands), 1 / 255, np.float32)
            b = np.zeros(len(self.bands), np.float32)
            if tm is not None:
                a, b = a / ts, -tm / ts
            self.affine = {y: (a[:, None, None], b[:, None, None]) for y in set(self.years)}

    def __len__(self):
        return len(self.keys)

    def path(self, i):
        return self.root / str(self.years[i]) / f"{self.keys[i]}.tif"

    def __getitem__(self, i):
        arr = tifffile.imread(self.path(i))
        x = np.ascontiguousarray(arr.transpose(2, 0, 1)[self.bands], dtype=np.float32)
        a, b = self.affine[self.years[i]]
        return torch.from_numpy(x * a + b), self.keys[i]


class PackedTiles(NaipTiles):
    """Same items as NaipTiles(bands=RGB), read from the packed array of pack_tiles.py
    (data/packed/naip_rgb_uint8.npy, RGB only) instead of the TIFFs. Used on the
    cluster, where only the packed array is copied."""

    def __init__(self, tile_keys, naip_years, pack=PACK_DIR, **kw):
        if kw.pop("bands", RGB) != RGB:
            raise ValueError("the packed array holds RGB only")
        super().__init__(tile_keys, naip_years, bands=RGB, **kw)
        packed = pd.read_csv(Path(pack) / "tiles.csv")
        self.rows = pd.Index(packed.tile_key).get_indexer(self.keys)
        if (self.rows < 0).any():
            raise ValueError(f"{(self.rows < 0).sum()} tile keys are not in {pack}/tiles.csv")
        packed_years = packed.naip_year.to_numpy()[self.rows]
        if (packed_years != np.asarray(self.years)).any():
            raise ValueError("naip_year differs between the packed tiles.csv and the given years")
        self.npy = Path(pack) / "naip_rgb_uint8.npy"
        self.arr = None  # opened lazily, once per DataLoader worker

    def __getitem__(self, i):
        if self.arr is None:
            self.arr = np.load(self.npy, mmap_mode="r")
        x = self.arr[self.rows[i]].astype(np.float32)
        a, b = self.affine[self.years[i]]
        return torch.from_numpy(x * a + b), self.keys[i]


def main():
    tiles = tile_table()
    missing = sum(not (TILES_DIR / str(y) / f"{k}.tif").exists() for k, y in zip(tiles.tile_key, tiles.naip_year))
    print(f"{len(tiles):,} tiles, {missing} missing files")
    ds = NaipTiles(tiles.tile_key, tiles.naip_year)
    sample = tiles.sample(n=64 * 40, random_state=0)
    loader = DataLoader(NaipTiles(sample.tile_key, sample.naip_year), batch_size=64, num_workers=4)
    t0 = time.time()
    sums = {}
    for i, (x, keys) in enumerate(loader):
        if i == 0:
            print(f"batch: {tuple(x.shape)} {x.dtype}, {len(keys)} keys, first {keys[0]}")
        years = sample.set_index("tile_key").loc[list(keys), "naip_year"].to_numpy()
        for y in (2020, 2022):
            xy = x[torch.from_numpy(years == y)].double()
            s = sums.setdefault(y, [0, torch.zeros(4, dtype=torch.float64), torch.zeros(4, dtype=torch.float64)])
            s[0] += xy.shape[0] * 224 * 224
            s[1] += xy.sum((0, 2, 3))
            s[2] += (xy ** 2).sum((0, 2, 3))
    secs = time.time() - t0
    print(f"{len(sample):,} tiles in {secs:.1f} s ({len(sample) / secs:.0f} tiles/s, 4 workers); "
          f"full set at this rate about {len(ds) / (len(sample) / secs) / 60:.1f} min")
    print("after vintage norm, per band mean / std on this sample (should be near 0 / 1):")
    for y, (n, s1, s2) in sums.items():
        m = s1 / n
        sd = (s2 / n - m ** 2).sqrt()
        print(f"  {y}: " + "  ".join(f"{b} {mm:+.2f}/{ss:.2f}" for b, mm, ss in zip(BANDS, m.tolist(), sd.tolist())))
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
