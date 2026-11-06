# CSCI 6379 Team 05: Week 1 Tasks (Oct 19 to 25)

Go/no-go on Saturday Oct 25: records-only XGBoost result is in and the image download is complete.

## Setup (Orlando, Sunday Oct 19)

- [x] **Create the GitHub repo and add Elena.** Done Oct 19 (Orlandodlpz/rgv-crash-severity, Elena is elenavcodes, write access).
  Folders: `data/` (gitignored), `src/`, `notebooks/`, `results/`.
  *Done when:* Elena can clone it and run `crash_stats.py`.

- [x] **Request MTSL-RoadRisk access** (Google Form on https://www.gb-liang.com/projects/mtsl-roadrisk). Submitted Oct 20. If approved, they email a Data Use Agreement to sign; read its publication terms before signing.
- [x] **Request DINOv3 access** on Hugging Face (facebook/dinov3-vitl16-pretrain-sat493m). Submitted and granted Oct 20. Approval covers all 13 repos in the DINOv3 collection. Check status at huggingface.co/settings/gated-repos.

## Track A: Orlando

- [ ] **A1. Full NAIP download.** Confirm the NAIP server is up, then start the full tile download (4-band TIFF, not the `--png` preview).
  *Done when:* `fetch_log.csv` shows about 74,294 ok, with "empty" plus "failed" under 1%.
- [ ] **A2. Spot-check tiles.** Look at 50 random tiles from each year (2020, 2022).
  *Done when:* no blank, shifted or cloud-covered tiles in the sample.
- [ ] **A3. Tile loader.** PyTorch Dataset that loads a tile by `tile_key` (RGB + NIR, normalized).
  *Done when:* a DataLoader returns batches of shape `[B, 4, 224, 224]`.

## Track B: Elena

- [x] **B1. Feature table.** Done Nov 5 (`src/build_features.py`): 130,704 rows, 34 features in 4 groups, severity re-checked against `crashes_clean.csv`.
  Original task: Build `features.parquet` from the 5 raw CRIS files. Encode categoricals, handle "No Data" and Unknown values, and drop outcome fields (injury and death counts).
  *Done when:* one row per Crash ID, 130,704 rows, and it joins cleanly to `crashes_clean.csv`.
- [x] **B2. Location controls.** Done Nov 5: `is_urban` and `dist_trauma_km` (13 TSA V facilities, coordinates in `data/README.md`), no missing values.
  Original task: Look up coordinates for the ~20 trauma facilities near the Valley and compute `dist_trauma_km`. Compute `is_urban` from `census2020_urban_areas_rgv.geojson`.
  *Done when:* both columns are in `features.parquet` with no missing values.
- [x] **B3. `evaluate.py`.** Done Nov 5 (`src/evaluate.py`).
  *Done when:* it returns AUPRC with a 95% bootstrap CI over grid cells for any prediction file.
- [x] **B4. Records-only XGBoost on `split_spatial` (E1).** Done Nov 5: test AUPRC 0.090 [0.075, 0.110] vs 0.021 random. **Go.**
  *Done when:* test AUPRC with CI is reported. This is the Oct 25 go/no-go number.

## Check-in

Thursday Oct 22, after the presentation. Review B4 and A1 progress, then confirm go/no-go for Saturday.

## Watch out for

- **B1 is the biggest task this week.** The raw CRIS columns are messy: "No Data" strings, codes mixed with text, and speed limits stored as numbers in some rows and text in others. If B1 slips, all of Track B slips.
- **CRIS files start with a 10-line disclaimer** before the column headers. Skip it when loading (see `header_row()` in `crash_stats.py`).
- **Severity coding:** CRIS uses "N" for not injured, not "O", and has a "99 - UNKNOWN" category that should be dropped.
- **The NAIP server was down on Oct 12.** If it is down again, A1 waits, but nothing on Track B depends on it.
