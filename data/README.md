# data/

Nothing in this folder is in git except this README. Get the files from the team's shared folder (ask Orlando for the link) and copy them in with the layout below. Raw data never goes into git.

After copying, verify the checksums (file copies between machines have silently served stale versions before):

```bash
shasum -a 256 data/*.csv data/location_controls/*      # macOS
sha256sum     data/*.csv data/location_controls/*      # Linux
```

## Expected layout

```
data/
  cris_cameron_2019_2023.csv
  cris_hidalgo_2019_2021.csv
  cris_hidalgo_2022_2023.csv
  cris_starr_2019_2023.csv
  cris_willacy_2019_2023.csv
  crashes_clean.csv
  crash_stats_output.txt
  features.parquet               # built by src/build_features.py
  location_controls/
    dshs_trauma_facilities_2026-10-01.csv
    trauma_facilities_geocoded.csv   # hand-built, see below
    census2020_urban_areas_rgv.geojson
    tl_2024_us_uac20.zip
  naip_tiles/
    2020/  2022/  fetch_log.csv  tile_stats.csv
```

## Files

### CRIS crash records (raw)

Source: TxDOT CRIS Query (public), "Create an Attribute List" export, 37 crash-level columns, one row per crash. Each file has a 10-line disclaimer before the header row; `src/crash_stats.py` skips it.

| File | Rows | sha256 |
|---|---|---|
| `cris_cameron_2019_2023.csv` | 47,035 | `da0420f473370118aa5140a26f7126b9f1e8c5ffd6adf74c6d78ec8440a006de` |
| `cris_hidalgo_2019_2021.csv` | 56,940 | `9ef153464d0a4181c58fbc82291c7c86785dc3889588ab112e56ccfca22a35c5` |
| `cris_hidalgo_2022_2023.csv` | 43,805 | `b809c6832080424f331de57dfed705561ae3974278deca056b5ceecbf5a23831` |
| `cris_starr_2019_2023.csv` | 4,736 | `4872bbd711dea681c10ddfcadba03e9b9658fd4bc532a11ca352c8e8f1bb6eaf` |
| `cris_willacy_2019_2023.csv` | 1,427 | `9e855279e4426aa66df2a7e08706b760bc08d00053fa38ab2f40ea45f51c2136` |
| **Total** | **153,943** | |

To re-export from scratch: CRIS Query, one county per query (the County field takes one at a time), 2019 to 2023. Hidalgo must be split by year because one query is capped at 75,000 crashes.

### crashes_clean.csv (derived, locked)

Built by `src/crash_stats.py` from the five CRIS files. **Single source of truth for joins and splits. Never regenerate it, never edit it by hand.**

- 130,704 rows, 2,774 K+A (2.12%), 74,294 unique `tile_key`s.
- Columns: `Crash ID, year, lat, lon, sev, y_ka, naip_year, tile_key, cell, split_spatial, split_random`.
- `split_spatial` (seed 476): train 90,977, val 19,744, test 19,983. 0 tiles in more than one split.
- sha256: `1829b54f93819e9e38c277646bed6e3c881ffbfa7545c1cb8a4c2089796e0532`
- `crash_stats_output.txt` is the console output from the run that built it.

To verify it reproduces (writes to a scratch file, never over the real one):

```bash
python src/crash_stats.py data/cris_*.csv --out /tmp/crashes_check.csv
shasum -a 256 /tmp/crashes_check.csv    # must equal the hash above
```

### Location controls

| File | Rows | Notes | sha256 |
|---|---|---|---|
| `location_controls/dshs_trauma_facilities_2026-10-01.csv` | 288 | Texas DSHS designated trauma facilities (22 Level I, 31 II, 62 III, 173 IV). Columns `LEVEL, FACILITY, CONTINGENT, EXPIRATION DATE, TSA, CITY (TX), ZIP`. **No coordinates**; Track B geocodes the Valley ones (13 in TSA V). | `a0f5cbcf6236aeaa493b8367c3753c2551a93c2e70ab03c2a6786a84b1e75526` |
| `location_controls/census2020_urban_areas_rgv.geojson` | 8 | Census 2020 urban areas clipped to the Valley. **CRS is EPSG:4269 (NAD83)**, not 4326. | `5c6a64c12202c9210b8fd6ab218a9016bb89a50a0f7d75ab419f5cade269b936` |
| `location_controls/trauma_facilities_geocoded.csv` | 13 | The Valley (TSA V) trauma facilities with coordinates, geocoded by Elena. Columns `FACILITY, LEVEL, lat, lon`. Needed by `build_features.py` for `dist_trauma_km`; it must sit in `location_controls/`. | `8e197242765935ed0c16ad03812ce65d7c0cc37636fcbeb8ed869aefdf9eb310` |
| `location_controls/tl_2024_us_uac20.zip` | n/a | National Census TIGER/Line 2024 urban areas (UAC20), the source of the clip above. | `efa943399ad65d81421167502732a0ee3774be663da499681b25e0b412cd81f9` |

`trauma_facilities_geocoded.csv` (columns `FACILITY, LEVEL, lat, lon`) holds the 13 TSA V facilities, geocoded by hand on Nov 5, 2026. Rebuild it from this table if it is missing:

| Facility | Level | lat | lon | Source |
|---|---|---|---|---|
| DOCTORS HOSPITAL AT RENAISSANCE | I | 26.2527 | -98.2061 | latlong.net |
| SOUTH TEXAS HEALTH SYSTEM MCALLEN | I | 26.18647 | -98.22596 | mapcarta |
| VALLEY BAPTIST MEDICAL CENTER | II | 26.1751 | -97.6696 | FAA heliport 49TX |
| RIO GRANDE REGIONAL HOSPITAL | III | 26.18658 | -98.22126 | latlong.net |
| VALLEY BAPTIST MEDICAL CENTER - BROWNSVILLE | III | 25.91796 | -97.51108 | USGS GNIS (topoquest) |
| VALLEY REGIONAL MEDICAL CENTER | III | 25.97784 | -97.51601 | FAA heliport 2XS0 |
| DHR HEALTH BROWNSVILLE | IV | 25.973309 | -97.514038 | Google Maps |
| HARLINGEN MEDICAL CENTER | IV | 26.15776 | -97.67449 | OurAirports heliport |
| KNAPP MEDICAL CENTER | IV | 26.1526 | -97.9800 | heliport record |
| MISSION REGIONAL MEDICAL CENTER | IV | 26.19592 | -98.31487 | latlong.net |
| SOUTH TEXAS HEALTH SYSTEM EDINBURG | IV | 26.26274 | -98.18243 | OurAirports helipad |
| SOUTH TEXAS HEALTH SYSTEM HEART | IV | 26.1839 | -98.2182 | Wikipedia |
| STARR COUNTY MEMORIAL HOSPITAL | IV | 26.3776 | -98.8581 | heliport record |

Accurate to a few hundred meters, enough for a distance in km. Doctors Hospital at Renaissance is worth a second look on a map: one lookup gave 26.2891, -98.2016, about 4 km north.

Sources: Texas DSHS trauma designation list (downloaded 2026-10-01); Census TIGER/Line 2024, UAC20 layer. The clipping step that produced the RGV GeoJSON is not scripted in this repo yet.

### NAIP tiles

Downloaded by `src/fetch_naip.py` into `data/naip_tiles/<naip_year>/<tile_key>.<ext>`.

- Full run (Phase 1, A1, finished Oct 28): 74,294 4-band TIFFs (40,121 in `2020/`, 34,173 in `2022/`), 15 GB, 87 KB to 250 KB per tile (median 213 KB). 0 empty, 0 failed. Fetched with 8x8 block fetch in 3.7 h.
- `tile_stats.csv`: one row per tile from `src/naip_spotcheck.py` (A2): county, no-data share, per-band sums over valid pixels, NDVI, sharpness. Summaries are in `results/a2/`.
- Pilot tiles and previews are in `data/naip_pilot/`; the Oct 12 PNG sample log is kept as `naip_tiles/fetch_log_png_sample_2026-10-12.csv`.
- The image service is only reachable from a machine with open internet. Run `python src/fetch_naip.py` (resumable; rerun until failures stop). Progress lines in `fetch_run.log` show the rate and hours left.
- `fetch_log.csv` is rewritten on every run and only lists tiles from that run. It is written line by line; the last line per tile wins.

### Handoff files

Each gets a row count and a join check against `crashes_clean.csv` before anyone uses it. Too big for git; swap them through the shared folder.

| File | Producer | Rows | Columns | Size |
|---|---|---|---|---|
| `features.parquet` | Track B, `src/build_features.py` | 130,704 | keys, labels, 34 features, location controls | 4.8 MB, sha256 `c750b67ba43f29d4d3ca204d461275d0b2cbad21fbe7cd9fcc739ebac82b7972`; rebuilt on Orlando's Mac Nov 19 with identical content |
| `embeddings_resnet50.parquet` | Track A, `src/embed.py` (fixed norm, Nov 30, Mac) | 74,294 | `tile_key`, `emb_0` ... `emb_2047` | 610 MB, sha256 `c25fcb627e37ab85df0e85f029648e8bab9fec011db00ff4c0231d7a49f3c7ed` |
| `embeddings_dinov3_sat.parquet` | Track A, `src/embed.py --packed` (fixed norm, Dec 1, cluster) | 74,294 | `tile_key`, `emb_0` ... `emb_1023` | 457 MB, sha256 `d75e76da12b6f8eab24de4e12f7cacb4cc307bf8b3533f6def3fff836bfe2a14` |
| `embeddings_satlas_aerial.parquet` | Track A | 74,294 | `tile_key`, `emb_0` ... `emb_1023` | 457 MB |

`embeddings_resnet50_scale.parquet` (plain ImageNet preprocessing) is only for the vintage comparison; do not use it in models. `old_badnorm/` holds the ResNet-50 and DINOv3 files made before the Nov 30 normalization fix (see `src/embed.py`); do not use them.

One-column image scores (cross-fitted, one row per tile, `tile_key`, `emb_0`), read with `train_gbdt.py --embeddings <name> --pca 0`. Small (about 1 MB each), rebuilt by `python src/experiments.py run frozen` and `run combine`:

| File | Made by | sha256 |
|---|---|---|
| `embeddings_resnet50_frozen_oof.parquet` | `src/frozen_oof.py` | `777da394b6380547e1e06c9cb79408a4441a8eced54116951dc74e5592f8a357` |
| `embeddings_dinov3_sat_frozen_oof.parquet` | `src/frozen_oof.py` | `5c6e7d7ea5ab60140b2d80455035befb612a0056b117e50887e4e31d8d874ca6` |
| `embeddings_resnet50_ft_oof.parquet` | `src/crossfit.py` from 5 fine-tuned fold runs | `c078b3f6668c67dda8aea8b949acc20f2db59005fcc819560215e8f32c28ef61` |
| `embeddings_dinov3_sat_ft_oof.parquet` | `src/crossfit.py` from 5 fine-tuned fold runs | `c4d4399d449775284089e6b2569eb6a205d0bbe52aaac1b08b11203da90c2b16` |

### Packed tiles (for the cluster)

`packed/` holds every tile as one array, so the cluster does not need 74,294 TIFFs: `naip_rgb_uint8.npy` (74,294 x 3 x 224 x 224 uint8, RGB, raw values, 11.2 GB), `tiles.csv` (row, tile_key, naip_year, split_spatial, in `tile_table()` order) and `SHA256SUMS`. Built by `python src/pack_tiles.py` (checks 500 random rows against their TIFFs); verify a copy with `shasum -a 256 -c SHA256SUMS` (Linux: `sha256sum -c`). Run log with times and the vintage probe: `results/embeddings/embedding_runs.csv`. Console logs: `data/logs/`.
