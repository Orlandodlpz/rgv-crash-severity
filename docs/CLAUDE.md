# CLAUDE.md: Crash Severity from Aerial Imagery (CSCI 6379, Team 05)

Project context and conventions. Read this first in every session.
**Last Updated:** November 19, 2026

## Interaction Mode: Always On

**Use calibrated honesty for all work on this project, at all times, no exceptions.** Agree when the approach is right, push back plainly when it isn't, and don't manufacture agreement or hedge to avoid friction. This applies to code review, architecture decisions, data quality, experimental design, and any claims made in docs, results tables or commit messages, including anything already written in this file. If something in this project's plan is flawed, say so directly rather than deferring to what's documented.

When correcting something: state the correction first, explain why, then give the path forward. When uncertain, say so and say what would resolve it.

## Project Overview

Deep Learning class research project (CSCI 6379, UTRGV, Fall 2026, Dr. Kim). Team 05: Orlando De Leon and Elena Sanchez. Deliverable is a poster with results, presented the week of Dec 4 to 10, 2026, with a possible conference paper afterwards.

**Research question:** does NAIP aerial imagery of a crash location improve prediction of crash severity (fatal or suspected serious injury, KABCO K or A) beyond what the TxDOT CRIS crash report already records? Prior work predicts *where* crashes happen from imagery; this project asks what imagery adds about *how severe* an individual crash is.

- **RQ1:** Does adding imagery to crash features improve K+A prediction? Compare records-only models (XGBoost, FT-Transformer), an image-only model, XGBoost on records plus frozen image embeddings, and an end-to-end fusion model. K+A AUPRC with 95% bootstrap CIs over grid cells, with and without the location controls.
- **RQ2:** Can imagery recover the predictive value of the roadway attributes recorded in the crash report? Retrain without roadway fields, with and without imagery; report the fraction of lost AUPRC that imagery restores.
- **RQ3:** How much does a random split overstate fusion performance compared with a spatially blocked split?

**Hard constraints (never violate, never soften):**
- **No outcome leakage.** Never use fields recorded because of the outcome as inputs: injury counts, death counts, or anything derived from them.
- **Always evaluate on `split_spatial`.** Never re-split the data. `split_random` exists only for RQ3. Whole 2 km grid cells go to one split, so the same location never appears in two splits.
- **Every model is scored with the one shared `evaluate.py`.** No model gets its own metric code.
- **Never compare our numbers with numbers printed in other papers.** Other papers predict location risk on other data. A state-of-the-art comparison is valid only when both methods run on the same data, split and metric (see `SOTA_BASELINES.md`).
- **Every model gets the same tuning budget.** State the budget in results.
- **Report AUPRC and K+A recall, never accuracy as a headline.** K+A is 2.12% of crashes; a model that always predicts "not severe" is about 98% accurate.

## Environment

- **Data acquisition:** done on Orlando's machines (Windows PC and MacBook). The NAIP image service is only reachable from a machine with open internet.
- **GPU compute:** UTRGV university cluster. Scheduler, GPU type, storage quotas and whether compute nodes have internet access are **not yet confirmed**. Confirm before the first GPU job.
- **Software stack:** Python 3.13 in a venv. `requirements.txt` (CPU: pandas 3, numpy 2, geopandas, PyTorch, XGBoost, LightGBM, CatBoost, scikit-learn, tifffile) and `requirements-gpu.txt` (transformers for DINOv3, satlaspretrain-models, tabpfn), pinned to major version. Verified together on Oct 19, 2026.
- **TIFF reader: tifffile plus imagecodecs, not rasterio.** We only need pixel arrays (location is in `tile_key`), and rasterio bundles its own GDAL next to the one pyogrio bundles, a known source of crashes when both load in one process. imagecodecs is required because the tiles are LZW compressed.
- **Repo:** shared GitHub repo. Layout: `docs/`, `src/`, `notebooks/`, `results/`, `data/` (gitignored, tiles in `data/naip_tiles/`). Raw data is shared outside git (two CRIS files are over 20 MB, and the full tile set is several GB). `data/README.md` lists every file with row counts and sha256.

### Data facts (verified)

**CRIS crash records** (TxDOT CRIS Query, public, "Create an Attribute List" export):
- 5 files: Cameron 2019 to 2023 (47,035 crashes), Hidalgo 2019 to 2021 (56,940), Hidalgo 2022 to 2023 (43,805), Starr 2019 to 2023 (4,736), Willacy 2019 to 2023 (1,427). Total 153,943. Hidalgo was split because CRIS Query caps one query at 75,000 crashes.
- 37 crash-level columns, one row per crash. Each file starts with a **10-line disclaimer** before the header row (header line begins with `"Crash ID"`). `header_row()` in `crash_stats.py` finds it.
- Severity text values: `K - FATAL INJURY`, `A - SUSPECTED SERIOUS INJURY`, `B - SUSPECTED MINOR INJURY`, `C - POSSIBLE INJURY`, `N - NOT INJURED`, `99 - UNKNOWN`. CRIS uses **N**, not O, for not injured. Unknown is dropped.
- Missing coordinates appear as the string `No Data`.

**`crashes_clean.csv`** (built by `crash_stats.py`, single source of truth for joins and splits):
- Columns: `Crash ID, year, lat, lon, sev, y_ka, naip_year, tile_key, cell, split_spatial, split_random`.
- 130,704 rows (crashes with coordinates and known severity). 2,774 are K+A (2.12%).
- `tile_key` format: `<lat rounded to 4 dp>_<lon rounded to 4 dp>_<naip_year>`, e.g. `26.2028_-98.1167_2020`. 74,294 unique tiles.
- `naip_year`: 2020 for 2019 to 2021 crashes, 2022 for 2022 to 2023 crashes.
- Spatial split: 2 km grid cells computed from the rounded tile coordinates, assigned 70/15/15. Seed 476 was chosen from 500 candidates to balance split sizes and K+A rates: train 90,977 (K+A 2.13%), val 19,744 (2.10%), test 19,983 (2.11%). 0 tiles appear in more than one split.

**NAIP imagery** (Texas Geographic Information Office image services):
- Services: `https://imagery.geographic.texas.gov/server/rest/services/NAIP/NAIP20_NCCIR_60cm/ImageServer` and `.../NAIP22_NCCIR_60cm/ImageServer`, queried with `exportImage`.
- Tiles: 224 x 224 px, about 0.6 m per pixel, about 134 m across, centered on the rounded crash location. Requested in EPSG:3857 with the box width scaled by 1/cos(latitude) so the ground footprint is 134.4 m.
- Official catalog records cited in the proposal: NOAA InPort items 67553 (2020) and 71608 (2022).
- `fetch_naip.py` downloads tiles, is resumable, and marks a tile empty if it has a single value in every band (single-tile mode also rejects responses under 5,000 bytes). Undecodable TIFFs are retried. The log is written line by line; after 10 failed requests in a row all workers pause and probe the server every 5 minutes; failed blocks get one retry pass at the end.
- **Block fetch (since Oct 27):** tiles of the same year are grouped into 8x8 tile-footprint blocks; one `exportImage` request per block (up to about 2,000 px a side), and each tile is cut out at its own center. 5,304 requests instead of 74,294. Request time is mostly fixed server overhead (a 1,300 px block took about 7 s, the same as one tile), so this measured about 3 h for the full set vs about 66 h per tile. 12x12 blocks (about 2,900 px) were slower again.
- **Block cut tiles validated (Oct 27):** for the 20 pilot tiles, cut-out vs directly fetched tiles differ by a mean of 0.0 to 3.5 (of 255), correlation 0.984 to 1.000. A direct tile shifted by half a pixel differs from itself by 4.0 to 5.5 (correlation 0.966 to 0.991), so the differences are sub-pixel resampling, not misplacement. Crop offset is at most 0.5 px (0.3 m). The 33 tiles fetched one per request on Oct 21 stay as they are.
- **File format (pilot, Oct 20):** LZW TIFF, pixel interleaved. tifffile reads it as `(224, 224, 4)` uint8, height x width x band. Transpose to `(4, 224, 224)` for PyTorch.
- **Band order R, G, B, NIR: verified (Oct 20).** Three independent checks: service metadata `bandNames` is Red, Green, Blue, Infrared for both years; NDVI on visibly green pixels (green above red and blue, so the test does not use NIR) is positive in 20 of 20 pilot tiles (0.04 to 0.48); false color previews show vegetation bright red and pavement not.
- **Blank responses:** outside coverage the server returns HTTP 200 with a 3,364 byte TIFF, all zeros in all four bands. Real tiles are 172 to 225 KB (median 205 KB), so the full set is about 15 GB, not 10.
- **Server speed:** pilot requests took 3.5 to 16.8 s each (median 6.4 s), one at a time. Six workers fetching single tiles gave only 0.31 tiles/s (Oct 21), about twice one worker, so the server does not scale with parallel requests. The fix was fewer, larger requests (block fetch above), not more workers.
- **Full set checked (A2, Nov 1):** 74,294 tiles, 0 with any no-data pixel (all four bands 0). The 10 southernmost tiles (Brownsville) and 10 easternmost (Port Isabel, South Padre) are full imagery; darkest pixel 7 (NIR over water). NAIP coverage extends past every crash location, so partial coverage is not an issue. Per-tile stats in `data/naip_tiles/tile_stats.csv`; summaries and contact sheets in `results/a2/`, built by `src/naip_spotcheck.py` (36 s on 8 cores).
- **Tile rounding to 4 decimal places (about 11 m): confirmed (A2, Nov 1).** Crashes within about 11 m share a tile. On 50 random tiles per year, by eye, the center is on or touching a road in all but about 4 or 5 per year, which sit 15 to 30 m away in a lot, yard or field, none further (pilot: 18 of 20 on a road). Neighboring keys 0.0001 to 0.0003 degrees apart give near-duplicate tiles (seen at 25.8627, -97.4233 to -97.4236); they share a 2 km cell, so they stay in one split.
- **Empty-tile rule: under 5,000 bytes, or a single value in every band. Validated.** Blank TIFFs are 3,364 bytes vs real tiles 87 KB minimum over the full set; both off-coverage probes caught by both tests; no partial tiles exist (above).
- Pilot artifacts (gitignored): `data/naip_pilot/` with `pilot_report.csv`, `pilot_sheet.png` and per-tile previews. Built by `src/naip_pilot.py`.

**Location controls** (`data/location_controls/`):
- `dshs_trauma_facilities_2026-10-01.csv`: 288 Texas DSHS designated trauma facilities (22 Level I, 31 Level II, 62 Level III, 173 Level IV) with city and ZIP only, **no coordinates**. 13 are in Trauma Service Area V (the Valley).
- `census2020_urban_areas_rgv.geojson`: 8 Census 2020 urban areas clipped to the Valley, from `tl_2024_us_uac20.zip` (national file, also in that folder).

## Locked Decisions

Decisions already made. Do not re-litigate unless new evidence is presented, and if re-opened, say so explicitly.

- **Region: Hidalgo, Cameron, Starr and Willacy counties, 2019 to 2023.** Data is in hand; Austin is a fallback only, not part of the plan.
- **Target: binary K+A vs B, C and N.** Fatal alone is too rare (461 crashes).
- **Spatial block split on 2 km cells**, fixed in `crashes_clean.csv`.
- **NAIP 2020 and 2022 only.** The 2018 service returned blank tiles for about two thirds of Valley locations, so 2019 crashes use 2020 imagery (taken after the crash). This is a documented limitation for the paper.
- **Primary metric: K+A AUPRC on the test set**, 95% bootstrap CIs resampling grid cells.
- **Location controls: distance to nearest trauma facility and urban/rural status.** Motivated by data: K+A rate is 4.66% outside urban areas vs 1.82% inside.
- **Guaranteed RQ1 result: XGBoost on records plus frozen image embeddings.** End-to-end fusion is the stretch goal.
- **State-of-the-art image encoders (frozen):** ResNet-50 (ImageNet), DINOv3 ViT-L/16 SAT-493M (`facebook/dinov3-vitl16-pretrain-sat493m`, gated: access granted Oct 20, 2026), SatlasPretrain `Aerial_SwinB_SI`. All take RGB only.
- **State-of-the-art tabular baselines:** XGBoost, LightGBM, CatBoost, FT-Transformer, TabPFN-2.5 (fits: limit 100,000 training rows, our train set is 90,977; non-commercial license).
- **Work split:** Track A, imagery (Orlando). Track B, records and evaluation (Elena). See BRIEFING.md for the handoff files.
- **Branches (decided Oct 19):** one personal branch each, `orlando` and `elena`. Work and push only on your own branch. At each phase gate, open a pull request from your branch into `main`; Orlando merges as repo owner. After each merge, both of you merge `main` back into your own branch so you start the next phase with the other track's work. Never commit directly to `main` after the initial setup commit.

## Provisional Values

These have not been validated. Each says what would replace it.

- **The two NAIP vintages look different.** In the pilot, 2022 tiles are brighter in the visible bands and darker in NIR than 2020 tiles (urban tile means: red 155 to 187 vs 127 to 160, NIR 116 to 132 vs 133 to 172; whole-tile NDVI about -0.2 vs about 0) and look softer. An image model can therefore tell 2019 to 2021 crashes from 2022 to 2023 crashes by color alone. Label leakage through this is small, because K+A is 2.09% for naip_year 2020 vs 2.16% for 2022, but it is a domain shift. **Confirmed on the full set (A2, Nov 1)**, mean over valid pixels, 2020 vs 2022: R 141.1 vs 145.5, G 143.1 vs 140.3, B 127.7 vs 132.5, NIR 153.6 vs 126.1; std 33 to 38 vs 39 to 44; tile NDVI mean 0.045 vs -0.081; median sharpness (Laplacian variance, green) 233 vs 159, so 2022 is about 32% softer. Stats in `results/a2/band_stats_by_year.csv`. **Per-vintage normalization does not remove it (Nov 16 to 17).** A logistic regression from the embedding to naip_year (train tiles, scored on test tiles) gets ROC AUC 0.997 for ResNet-50 with per-vintage normalization vs 1.000 with plain ImageNet preprocessing, 0.998 for DINOv3 and 1.000 for Satlas. Blur and capture conditions survive any color fix. This is not leakage in fusion: `crash_year` is a records feature (`build_features.py`, group conditions) and naip_year is a function of it, so the image adds no vintage information the records lack. For the image-only model the vintage is learnable but carries only the 2.09% vs 2.16% K+A difference. Report it as a limitation. Per-vintage normalization stays the default (harmless, and it keeps both years on one input scale). Still provisional: that the image-only result is not driven by vintage; check its AUPRC within each naip_year.
- **2 km grid cell size.** Chosen to separate intersections without making splits too coarse. Adjacent cells can share edge context because 134 m tiles near a boundary overlap neighbors. A buffer zone may be needed; quantify before the paper.

## Verification Rules

- Every configuration change ships with its verification command.
- Every phase ends with its gate check (see BRIEFING.md) before the next phase starts.
- Every new data file gets a row count and a join check against `crashes_clean.csv` before anyone uses it.
- Every model result goes through `evaluate.py` and is saved in `results/` with the model name, encoder, features used, split and tuning budget.
- Never report a number from a run that used `split_random` except as part of RQ3.

## Current Status

- **Phase:** 1 (Data readiness and E1 baseline), Oct 19 to 25.
- **Done:** Phase 0 (data acquisition and proposal). See BRIEFING.md for results.
- **Done (Oct 19):** repo layout, `.gitignore`, requirements, README and `data/README.md`. Scripts moved to `src/` with repo-root defaults; `crash_stats.py` now refuses to overwrite an existing `--out` without `--force`. Gate passed from a simulated fresh clone with a new venv: `crashes_clean.csv` reproduced byte for byte (sha256 `1829b54f...`), 130,704 rows, 2,774 K+A, 74,294 tiles, train 90,977, val 19,744, test 19,983. Verify with `python src/crash_stats.py data/cris_*.csv --out /tmp/crashes_check.csv` and compare hashes.
- **Track A, A1 (Oct 20):** Step 0 and the pilot are done. Download runs on Orlando's Mac (server reachable, 276 GB free; cluster internet unknown), tiles go to the cluster by rsync during cluster setup Oct 23 to 25. Pilot verified band order, file format and the empty-tile rule on TIFF (see NAIP data facts). `fetch_naip.py` now also rejects single-value tiles and retries undecodable ones.
- **Track A, A1 (Oct 27): Phase 1 gate of Oct 25 missed.** The first full run (Oct 21, 14:00) hit a server outage (504s) after 33 tiles and was stopped; it was also on pace for about 66 h, past the gate. Nothing ran Oct 22 to 26 and cluster setup (planned Oct 23 to 25) did not happen. Oct 27: block fetch built, validated and benchmarked (see NAIP data facts); full run started 22:11 on Orlando's Mac, estimated 3 to 6 h. Next: A2, A3, then cluster setup and a new gate date with Elena.
- **Track A, A1 (Oct 28): DONE.** Full run finished 01:54 in 3.7 h: 74,294 of 74,294 tiles saved (40,121 for 2020, 34,173 for 2022), 0 empty, 0 failed, 15 GB. Checked against `crashes_clean.csv`: no missing or extra files; sizes 87 KB to 250 KB (median 213 KB), none under the 5,000 byte blank threshold; 500 random tiles read as (224, 224, 4) uint8. Partial-coverage tiles (black edges along the river and coast) pass the empty rule and are not yet counted; A2 measures them. Next: A2, A3, cluster setup, new gate date with Elena.
- **Track A, A2 (Nov 1): DONE.** `src/naip_spotcheck.py` read all 74,294 tiles: 0 partial coverage, tile rounding confirmed on 100 random tiles, vintage shift quantified (see NAIP data facts and Provisional Values). The 200 Oct 12 PNG sample tiles were deleted from `data/naip_tiles/` so only TIFFs go to the cluster. Cluster setup waits on a password reset for Orlando's account. Next: A3 tile Dataset.
- **Track B, B1 to B4 (Nov 5): DONE** on branch `elena` (PR #4). Elena set up from the shared `data/` folder; `crashes_clean.csv` reproduced byte for byte (`1829b54f...`).
  - `src/evaluate.py`: AUPRC, K+A recall at 5/10/20% precision, 95% CIs from 2,000 resamples of grid cells (seed 0), `--compare` for paired differences, `--out` appends to `results/scores.csv`. Random scores give 0.0217 [0.0179, 0.0284] (base rate 2.11%).
  - `src/build_features.py` -> `data/features.parquet`: 130,704 rows, 34 features in groups roadway / area / conditions / crash (`FEATURE_GROUPS`) plus `is_urban` and `dist_trauma_km`. `surface_type` dropped (all No Data). K+A by `is_urban`: 4.66% outside, 1.82% inside, matching the data facts.
  - `src/train_gbdt.py` (`--model xgb|lgbm|catboost`; `train_xgb.py` = xgb) and `src/train_ftt.py` (FT-Transformer, PyTorch): 30 random-search trials each, train on `split_spatial` train, early stopping on val, test scored once.
  - **Records-only test AUPRC** (with / without location controls): XGBoost 0.090 / 0.091, LightGBM 0.090 / 0.090, CatBoost 0.093 / 0.093, FT-Transformer 0.090 / 0.091. All CIs about [0.075, 0.113]. Location controls make no difference with the full report.
  - **Ablations (XGBoost):** no roadway fields 0.076 [0.064, 0.093]; paired gap to E1 **+0.014 [0.006, 0.024]**, 0% of resamples at or below 0 (the RQ2 target). No manner of collision 0.059 (strongest feature in every model). `dist_trauma_km` raises the no-roadway model from 0.069 to 0.076 but adds nothing to the full model.
  - Open decisions: keep `manner_of_collision` in the main results (proposed: yes, report the without-it number on the side); recall precision levels 5/10/20% are a proposal.
- **Track A, A3 and Phase 2 embeddings (Nov 16 to 17): DONE, on Orlando's Mac (M4, MPS), no cluster needed.**
  - `src/tile_dataset.py`: `NaipTiles` Dataset and `tile_table()`. Paths from tile_key and naip_year, channels first, `norm="vintage"` (z-score with the tile's own year stats, then mapped onto an encoder's pretraining mean and std) or `"scale"`. Check: `python src/tile_dataset.py` gives `[64, 4, 224, 224]` float32, every band mean 0.00 and std 1.00 within 0.01 in both years.
  - `src/embed.py --encoder resnet50|dinov3_sat|satlas_aerial`: RGB only, writes `data/embeddings_<encoder>.parquet` (tile_key, emb_0 ... emb_N, float32), refuses to write on row-order mismatch or non-finite values, appends a row to `results/embeddings/embedding_runs.csv`. ResNet-50 2048-d (8 min), DINOv3 ViT-L/16 SAT-493M 1024-d CLS token (117 min), Satlas Aerial_SwinB_SI 1024-d average pool of the last stage (68 min). All three: 74,294 rows, keys equal to `crashes_clean.csv`, all finite, no constant dimension. `embeddings_resnet50_scale.parquet` (plain ImageNet preprocessing) kept for the vintage comparison only.
  - Input stats: ResNet-50 ImageNet; DINOv3 its own processor stats (mean 0.430, 0.411, 0.296; std 0.213, 0.156, 0.143); Satlas takes RGB divided by 255 and was pretrained on NAIP, so vintage norm maps onto the pooled NAIP stats. Satlas weights are cached in `~/.cache/satlas/` (the package re-downloads 504 MB on every call otherwise).
- **Track B, RQ1 and RQ2 with frozen embeddings (Nov 17 to 18): DONE**, branch `elena`. `train_gbdt.py --embeddings <encoder>` joins `data/embeddings_<encoder>.parquet` by `tile_key`, PCA fitted on train tiles only (default 64 components), XGBoost with the same 30-trial budget. Paired deltas from `evaluate.py --compare`, all in `results/scores.csv`.
  - **RQ1, records + images vs E1 (0.090):** ResNet-50 0.090 (delta -0.000 [-0.011, +0.008]), DINOv3-SAT 0.087 (-0.003 [-0.019, +0.012]), Satlas 0.084 (-0.006 [-0.018, +0.007]). **No encoder adds anything** to the full crash report.
  - **RQ2, no roadway fields + images vs no roadway (0.076):** ResNet-50 0.068 (-0.008 [-0.018, -0.001]), DINOv3-SAT 0.065 (-0.011 [-0.021, -0.003]), Satlas 0.063 (-0.014 [-0.023, -0.006]). **Images do not recover the roadway fields; they lower AUPRC**, most for the aerial-pretrained encoders. Satlas with PCA 8 instead of 64: 0.068 [0.058, 0.081], still below 0.076, so the drop is not only from too many image columns.
  - Image components rarely enter the top 10 features; manner_of_collision, is_urban and light dominate in every run.
  - Open: whether the end-to-end fusion model (stretch goal) is still worth building given these results.
- **Track A, image-only model (Nov 19): DONE.** Same script and budget as Track B, no code change: `train_gbdt.py --model xgb --embeddings <encoder> --drop-groups roadway area conditions crash --no-location` leaves only the 64 PCA image columns (the scores.csv note still says "records + image" because that label is fixed in the script; `features=64` and the dropped list show it is image-only). Test AUPRC: ResNet-50 0.032 [0.027, 0.039], DINOv3-SAT 0.033 [0.027, 0.041], Satlas 0.036 [0.030, 0.048], vs base rate 0.021 and E1 0.090. ROC AUC 0.59 to 0.62. **Images alone carry a real but weak K+A signal at unseen locations** (lift 1.5 to 1.7x vs 4.3x for the crash report).
  - **Within each naip_year** (`src/score_by_vintage.py`, rows in `results/scores_by_vintage.csv`): 2020 / 2022 AUPRC ResNet-50 0.034 / 0.031, DINOv3 0.033 / 0.034, Satlas 0.041 / 0.034, base rate 0.021 in both. The signal holds within each year, so it is not the vintage shortcut. E1 within year: 0.082 / 0.104.
  - Satlas, the NAIP-pretrained encoder, is the best image-only model but the worst in fusion. Hypothesis for why images lower RQ2: image features let the model recognize places in the training cells, which does not transfer to held-out cells. RQ3 tests it: if true, images should help (or hurt less) on `split_random`.
- **Next:** Track A: poster figures that do not depend on results (study area map, example tiles, pipeline diagram). Cluster only needed if we fine-tune (Phase 4, likely cut). Track B: RQ3 (random vs spatial split) with E1, the RQ1/RQ2 image runs and the three image-only runs; error analysis; TabPFN-2.5 only if a GPU becomes available. Together: decide on end-to-end fusion, then poster draft.
- **Access:** DINOv3 granted Oct 20 (covers all 13 repos in the DINOv3 collection). MTSL-RoadRisk requested Oct 20, pending review, then a Data Use Agreement.
- **Known gotchas discovered so far:**
  - CRIS exports start with a 10-line disclaimer; severity uses N, not O; `No Data` strings for missing coordinates.
  - CRIS Query caps one query at 75,000 crashes and the County field takes one county at a time.
  - The NAIP 2018 service returns single-color tiles (all 0 or all 253) where it has no imagery, with HTTP 200. Detect by size, not status code.
  - The NAIP image server returned 504 Gateway Timeout on the afternoon of Oct 12, 2026. Downloads must be resumable and retried.
  - File copies between machines silently served stale versions once. After copying any script or data file, verify with a checksum.
  - 11.5% of crashes lack coordinates and are K+A only 0.70% of the time (vs 2.12% with coordinates). Dropping them is a selection effect; report it.
  - Running `crash_stats.py` with `--out data/crashes_clean.csv` would overwrite the locked splits. Always verify by writing to a scratch path and comparing sha256. The script now blocks overwrites unless `--force` is given.
  - `split_random` depends on input file order (row order feeds the RNG, and `drop_duplicates` keeps the first). Pass the CRIS files in alphabetical order, as the shell glob does. `split_spatial` does not depend on order.
  - NumPy does not guarantee the same `default_rng` stream across versions. Verified identical with numpy 2.5.4 and pandas 3.0.6 on Oct 19, 2026. Another reason to verify by hash and never regenerate.
  - tifffile cannot read LZW-compressed TIFFs without `imagecodecs` installed. `fetch_naip.py` requests LZW.
  - `census2020_urban_areas_rgv.geojson` is in EPSG:4269 (NAD83), not 4326. Set CRS explicitly when joining crash points, and compute `dist_trauma_km` in a projected CRS (for example UTM 14N, EPSG:32614), not in degrees.
  - `fetch_log.csv` is rewritten on every `fetch_naip.py` run and only lists that run's tiles. A `--limit` sample after the full run replaces the full log. Since Oct 27 it is written line by line, so a killed run keeps its record; a retried tile appears twice and the last line wins (the finished run rewrites it deduplicated).
  - The NAIP server failed in the afternoon twice (Oct 12, and Oct 21 from about 14:00, 504 Gateway Time-out and catalog timeouts). It was healthy the morning of Oct 20 and at 17:52 on Oct 27. If a run stalls, check the server before suspecting the code.
  - `pkill -f fetch_naip.py` also kills any monitor or script whose command line contains that text. Use the PID, or a pattern only the real process has (`python -u src/fetch_naip.py`).
  - System Python on Orlando's Mac is 3.14 with no packages. Use the 3.13 venv.
  - With personal branches synced only at phase gates, both branches will edit Current Status in this file and collide at merge time. Resolve by keeping both tracks' lines; the merge into `main` should never drop the other track's status.
  - DINOv3 access is granted to Orlando's Hugging Face account, not to a machine. Any machine that downloads the weights needs `hf auth login` with a read token from that account (install `requirements-gpu.txt` first). On the cluster, download on a node with internet and point `HF_HOME` at storage with room for the ViT-L weights (about 1.2 GB).
  - Long runs on the Mac must use `caffeinate -i` and stay on AC power with the lid open. The first Satlas run (Nov 16) was started without it, the Mac slept overnight on battery, and the run crawled from 33 tiles/s to under 1; it was killed and rerun. `embed.py` writes only at the end, so a killed run leaves no partial file.
  - `du -sh` on a Hugging Face cache folder shows about 44 KB because snapshots are symlinks to blobs. Check weights with `ls -laL`.
  - In shell edits, never use a sed address built from a grep that might not match: an empty line number makes `sed 'a'` insert after every line. Check the variable is set first, or use an editor tool.
  - pandas 3 `groupby(...).apply(...)` no longer passes the grouping column to the result, so code that reads it afterwards fails. For per-group sampling use `groupby(col).sample(n=..., random_state=...)`.
  - Ten road inventory fields (lanes, widths, median, ADT, roadway type and function, lane design, rural/urban type) are missing together for 36% of crashes, likely roads outside TxDOT's inventory (city streets). Missing is kept as its own level; it is informative.
  - On macOS, XGBoost, LightGBM and CatBoost need OpenMP: `brew install libomp`. Without it `import xgboost` fails with "libxgboost.dylib could not be loaded".
  - GitHub fine-grained personal access tokens cannot reach a private repo owned by another personal account, even for a collaborator (403 "Write access to repository not granted"). Use a classic token with `repo` scope, or GitHub Desktop.
  - FT-Transformer is slow: about 90 min for 30 trials on Elena's Mac (mps), versus 1 min for XGBoost and about 15 min for CatBoost. Run with `caffeinate -i` so the Mac does not sleep.
  - NAIP TIFFs read as `(H, W, 4)`, not `(4, H, W)`. Any code that assumes channels first will silently treat rows as bands. Transpose explicitly in the loader.
