# BRIEFING.md: Crash Severity from Aerial Imagery, Execution Plan

**Last Updated:** December 1, 2026
**Purpose:** The operational plan: what we're building, how the pieces fit, and the phased sequence to get there with minimal rework.

> Relationship to other docs: CLAUDE.md tracks decisions and state. This document is the **execution plan**.

## 1. What We're Building

A pipeline that predicts whether a crash in the Rio Grande Valley was fatal or seriously injurious (K+A), from the crash report, from aerial imagery of its location, and from both, then measures what imagery adds and whether it holds at unseen locations.

**Inputs:** 130,704 CRIS crash records (37 crash-level fields), 74,294 NAIP tiles (224 x 224 px, 4 bands, about 0.6 m), and two location controls per crash (distance to nearest trauma facility, urban or rural).
**Outputs:** results tables for RQ1 to RQ3 with K+A AUPRC and 95% bootstrap CIs, a state-of-the-art comparison table, figures, and a paper (changed from a poster on Nov 30; deadline and format to confirm).
**Constraint driving every decision:** honest evaluation on held-out locations. Spatial split, no outcome leakage, one shared evaluation script, equal tuning budgets.

## 2. Integration Map

Two tracks that work independently until fusion, connected by three handoff files.

| File | Producer | Consumer | Contract |
|---|---|---|---|
| `crashes_clean.csv` | `crash_stats.py` (done) | Both | Join keys and splits. Never modified by hand. |
| `embeddings_<encoder>.parquet` | Track A | Track B, fusion | One row per `tile_key`; columns `tile_key, emb_0 ... emb_N`. Row count equals the number of successfully downloaded tiles. |
| `features.parquet` | Track B | Track A, fusion | One row per `Crash ID`; includes `tile_key, split_spatial, split_random, y_ka`, encoded CRIS features, `dist_trauma_km`, `is_urban`. 130,704 rows. |
| `evaluate.py` | Track B | Everyone | Input: predictions with `Crash ID`. Output: AUPRC, recall at fixed precision, 95% bootstrap CIs resampling grid cells. |

Fusion joins `features.parquet` to an embeddings file on `tile_key`. Crashes whose tile is missing or empty must be counted and reported, not silently dropped.

## 3. Phases

Each phase ends with a gate. The gate must pass before the next phase begins. Completed phases get marked **DONE** with results and gotchas recorded.

### Phase 0: Data acquisition and proposal (DONE)
- **Goal:** data in hand and proposal submitted.
- **Steps:** CRIS export, cleaning and split; NAIP access test; location controls download; proposal.
- **Gate:** proposal submitted with all datasets marked downloaded.
- **Results:** 153,943 crashes exported; 130,704 usable; 2,774 K+A (2.12%); 74,294 unique tiles; spatial split balanced (K+A 2.10% to 2.13% across splits, 0 shared tiles); 200-tile NAIP sample verified; 288 trauma facilities and 8 urban areas downloaded. Proposal submitted Oct 12, 2026. Gotchas recorded in CLAUDE.md.

### Phase 1: Data readiness and E1 baseline (IN PROGRESS, Oct 19 to 25)
- **Goal:** all inputs ready and a records-only number on the board.
- **Steps:**
  - Setup: GitHub repo with docs, scripts and gitignored `data/`. Request MTSL-RoadRisk access. Accept the DINOv3 license. (Oct 19: repo live at Orlandodlpz/rgv-crash-severity, Elena added, `crashes_clean.csv` reproduction verified. Oct 20: DINOv3 access granted; MTSL-RoadRisk requested, pending review.)
  - A1: full NAIP download, 4-band TIFF. A2: spot-check 50 tiles per year. A3: PyTorch tile Dataset.
  - B1: `features.parquet`. B2: location controls. B3: `evaluate.py`. B4: records-only XGBoost.
- **Gate (go/no-go, Oct 25):** at least 99% of 74,294 tiles downloaded and non-empty; band order verified with NDVI; DataLoader returns `[B, 4, 224, 224]`; `features.parquet` has 130,704 rows and joins cleanly; E1 test AUPRC with CI reported through `evaluate.py`.
- **Gate status (Oct 27): missed.** Band order is verified. A1 was at 33 tiles on Oct 25 (server outage Oct 21, single-tile download too slow, then idle Oct 22 to 26). Block fetch restarted the full run on Oct 27, estimated 3 to 6 h. Track B status not yet reported in the repo. Phase 2 cannot start until the tiles are in; set a new gate date once A1 finishes and Track B reports.
- **Track B status (Nov 5):** B1 to B4 done. E1 records-only XGBoost test AUPRC 0.090 [0.075, 0.110] vs 0.021 random: **go**. Phase 2 Track B tabular baselines also done (LightGBM, CatBoost, FT-Transformer, all about 0.09); TabPFN-2.5 waits on a GPU. See CLAUDE.md Current Status.
- **RQ1/RQ2 status (Nov 18):** XGBoost on records plus frozen embeddings done for all three encoders. RQ1: no gain over E1 (paired deltas -0.006 to 0.000, all CIs include 0). RQ2: with roadway fields removed, images lower AUPRC by 0.008 to 0.014 (all CIs below 0), so imagery does not stand in for the roadway fields. Details in CLAUDE.md Current Status.
- **A1 done (Oct 28):** 74,294 of 74,294 tiles, 0 empty, 0 failed, 3.7 h, 15 GB. Gate items left: A2 spot check, A3 DataLoader, all of Track B.
- **A2 done (Nov 1):** 0 partial-coverage tiles, tile rounding confirmed, vintage shift quantified (2022 NIR 126 vs 154, about 32% softer). Gate items left: A3 DataLoader, all of Track B.
- **A3 done (Nov 16):** `NaipTiles` returns `[B, 4, 224, 224]`. With Track B's Nov 5 results, every Phase 1 gate item is now met, three weeks late.

### Phase 2: Encoders and tabular baselines (IN PROGRESS, Oct 26 to Nov 1, late)
- **Goal:** image representations and all records-only baselines.
- **Steps:** A: frozen embeddings from ResNet-50, then DINOv3-SAT and SatlasPretrain, on the cluster; image-only model. B: FT-Transformer, LightGBM, CatBoost, TabPFN-2.5; records-only with and without location controls.
- **Gate:** one embeddings file per encoder with the expected row count and no NaNs; every baseline scored through `evaluate.py` with its tuning budget recorded.
- **Status (Nov 17):** embeddings done on Orlando's Mac instead of the cluster: ResNet-50, DINOv3-SAT, Satlas, 74,294 rows each, all finite (8, 117 and 68 min). Track B tabular baselines done Nov 5 except TabPFN-2.5. Left: image-only model, TabPFN-2.5.
- **Status (Nov 19):** image-only model done: test AUPRC 0.032 to 0.036 vs base rate 0.021, holds within each NAIP year. Phase 2 is done except TabPFN-2.5 (needs a GPU). **TabPFN done Dec 1** (version 3.5, cradle GPU): test AUPRC 0.114, the best records-only model, +0.024 [+0.008, +0.041] over E1. RQ1 and RQ2 (Phase 3) done by Track B Nov 18: images add nothing to the full report and lower AUPRC without the roadway fields.

### Phase 3: Fusion and RQ2 (DONE, Nov 18; rerun Dec 1)
- **Goal:** the RQ1 answer.
- **Steps:** XGBoost on records plus each encoder's embeddings; end-to-end fusion model (stretch); RQ2 roadway-field ablation.
- **Gate:** RQ1 table complete for at least the frozen-embedding fusion, with CIs, with and without location controls.
- **Status (Dec 1):** rerun for ResNet-50 and DINOv3 after the Nov 30 normalization fix (`embed.py`), plus fusion with one cross-fitted image score per tile. Images still add nothing to the full report (RQ1 gaps -0.007 to +0.001) and do not recover the roadway fields (RQ2 gaps -0.012 to +0.003). End-to-end fusion: proposed to drop, since fusion with a fine-tuned image score already tests a trained image model. Numbers in CLAUDE.md Current Status.

### Phase 4: Fine-tuning and interpretation (fine-tuning DONE Dec 1; interpretation open)
- **Goal:** strongest model and figures.
- **Steps:** optional encoder fine-tuning; Grad-CAM; optional single-scale BetaRisk reimplementation; CIs for every model.
- **Gate:** a fine-tuned model replaces the frozen one only if it beats it on **validation** AUPRC (accuracy-regression check). Otherwise keep the frozen result.
- **Status (Dec 1):** ResNet-50 (all layers) and DINOv3 (last 4 blocks) fine-tuned on the cradle cluster: LR sweep, 3 seeds, 5 cross-fitting folds each, 19 runs, about 3 GPU-hours. Image-only test AUPRC 0.036 for both vs 0.033 to 0.035 frozen; no change in fusion. On val, DINOv3 fine-tuned beats frozen (0.038 to 0.040 vs 0.036 to 0.038) and ResNet-50 about ties. Grad-CAM and BetaRisk not started.

### Phase 5: RQ3, error analysis, paper draft (RQ3 DONE Dec 1; rest open)
- **Goal:** complete results and a draft poster.
- **Steps:** A: RQ3 random vs spatial split. B: error analysis by urban/rural and county. Both: poster draft.
- **Gate:** both teammates have reviewed the draft; every number on it traces to a file in `results/`.
- **Status (Dec 1):** RQ3 done for E1, no roadway and the three encoders (fusion and image-only) on `split_random`: E1 0.075 vs 0.090 spatial (within noise), images add nothing on either split. Error analysis done Dec 1: no subgroup (urban, rural, county) where images help; the image signal is mostly urban vs rural. Figures and tables for the final report done (`docs/report/`); TabPFN done (best records-only model, 0.114); adding the fine-tuned image score to TabPFN changes nothing (gaps +0.001 to +0.003, CIs include 0); without roadway fields, images recover at most about 7 to 9% of what the roadway fields add to TabPFN (+0.002 to +0.003 of +0.033, CIs include 0). The deliverable is a final report due Dec 10.

### Buffer (Nov 23 to 29) and Final (Nov 30 to Dec 3)
- No new experiments during Thanksgiving week. Final figures, proofread, print.

## 4. Open Risks

- **NAIP server reliability.** It returned 504 on Oct 12. Mitigation: resumable download with retries; start early; Track B does not depend on it in Phase 1.
- **Cluster.** Resolved Nov 30: cradle works (A100 80 GB on `kimq`, L40S on `gpul40q`), login node has internet, tiles copied as one packed array. Remaining risk: ssh from off campus dropped for about an hour on Dec 1; jobs keep running, so plan around it rather than waiting on it.
- **Empty-tile threshold for TIFF.** Resolved Oct 20 (pilot): blank TIFFs are 3,364 bytes and all zeros; the rule is under 5,000 bytes or a single value in every band. Partial coverage closed Nov 1 (A2): no tile in the full set has a no-data pixel.
- **Band order.** Resolved Oct 20: R, G, B, NIR verified by service metadata, NDVI on 20 pilot tiles and false color previews.
- **NAIP vintage shift.** 2022 tiles differ in color from 2020 tiles (pilot). Small label leakage risk (K+A 2.09% vs 2.16% by vintage) but a domain shift. A2 confirmed it on the full set (2022 NIR mean 126 vs 154, about 32% softer); A3 normalizes per vintage, but every encoder still identifies the vintage (probe AUC 0.997 to 1.000). Redundant with `crash_year` in fusion; a stated limitation for image-only results.
- **Spatial leakage at cell borders.** Tiles near a 2 km boundary overlap tiles in a neighboring cell. Quantify; add a buffer if it matters.
- **Class imbalance.** 2.12% K+A, about 420 positives in test. CIs will be wide; differences between models may not be distinguishable.
- **Timeline pressure.** Project presentation on Thursday Oct 22 falls inside Phase 1.
- **Licenses.** DINOv3 (gated, Meta license) and TabPFN-2.5 (non-commercial). Fine for class and academic research; read before publishing.
