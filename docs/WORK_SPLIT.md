# CSCI 6379 Team 05: Work Split

Orlando De Leon and Elena Sanchez

## Two tracks

| Track | Owner | Scope |
|---|---|---|
| A. Imagery | Orlando | Everything that touches NAIP tiles: download, loading, encoders, image-only and fusion networks |
| B. Records + Evaluation | Elena | Crash features, location controls, records-only baselines, metrics and confidence intervals |

## Shared rules

- `crashes_clean.csv` is the single source of truth. Join on `Crash ID` and `tile_key`.
- Always use the `split_spatial` column for train, validation and test. Never re-split. `split_random` is only for RQ3.
- Primary metric: K+A AUPRC on the test set, with 95% bootstrap confidence intervals over grid cells.
- One shared GitHub repo. Raw data stays out of git.
- Personal branches `orlando` and `elena`. At each phase gate, open a pull request into `main`; after it merges, merge `main` back into your branch.

## Handoff files

Agree on these now so nobody waits on the other.

| File | Made by | Contents |
|---|---|---|
| `embeddings_<model>.parquet` | Track A | One row per `tile_key`, columns `emb_0` ... `emb_N` |
| `features.parquet` | Track B | One row per `Crash ID`, with `tile_key`, `split_spatial`, `split_random`, `y_ka`, all encoded CRIS features, `dist_trauma_km`, `is_urban` |
| `evaluate.py` | Track B | Takes predictions and Crash IDs, returns AUPRC, recall at fixed precision, and bootstrap CIs. Every model is scored with this one script. |

## Timeline

### Week 1: Oct 19 to 25 (go/no-go Oct 25)
- **A:** Run the full NAIP download (74,294 tiles). Check for empty tiles and failures. Build a tile loader for PyTorch.
- **B:** Build `features.parquet` from the raw CRIS exports. Geocode the ~20 trauma facilities near the Valley and compute `dist_trauma_km` and `is_urban`. Write `evaluate.py`.
- **B:** Train records-only XGBoost (E1). This number is the go/no-go result.
- **Orlando:** Request MTSL-RoadRisk dataset access and accept the DINOv3 license on Hugging Face (see `SOTA_BASELINES.md`).

### Week 2: Oct 26 to Nov 1
- **A:** Frozen encoders over all tiles, saved as embeddings parquets: ResNet-50 first, then the state-of-the-art aerial encoders (DINOv3-SAT, SatlasPretrain). Train the image-only model.
- **B:** FT-Transformer on records only. State-of-the-art tabular baselines: LightGBM, CatBoost, and TabPFN-2.5 if a GPU is available. Records-only runs with and without the location controls.

### Week 3: Nov 2 to 8
- **A + B:** XGBoost on records plus frozen embeddings (cheap fusion). End-to-end fusion model: A builds the network, B plugs in features and evaluation.
- **B:** RQ2 ablation: drop roadway fields, with and without imagery.

### Week 4: Nov 9 to 15
- **A:** Fine-tune the encoder if time allows. Grad-CAM heatmaps for the poster. Optional: single-scale reimplementation of BetaRisk (Elallaf et al.).
- **B:** Bootstrap CIs for every model. Results table for RQ1 and RQ2.

### Week 5: Nov 16 to 22
- **A:** RQ3: same fusion model on `split_random` vs `split_spatial`.
- **B:** Error analysis: where the model fails, urban vs rural, by county.
- **A + B:** Poster draft. A owns Method and the imagery figures. B owns Data, Results and the RQ table.

### Nov 23 to 29: Thanksgiving buffer
No new experiments.

### Nov 30 to Dec 3: Final
Final figures, proofread, print.

## Research question ownership

| RQ | Owner | Notes |
|---|---|---|
| RQ1: Does imagery help? | Shared | A runs image-only and fusion; B runs records-only and the comparisons |
| RQ2: Can imagery replace roadway fields? | B | Uses A's embeddings |
| RQ3: Random vs spatial split | A | Scored with B's `evaluate.py` |

## If things slip

- End-to-end fusion is the stretch goal. XGBoost on records plus frozen embeddings is the guaranteed RQ1 result.
- If the NAIP server is down, Track B keeps going. Nothing in Week 1 for Track B needs images.

## State-of-the-art comparisons

We compare against current state-of-the-art image encoders and tabular models on our own data and split, and reimplement the closest prior method where possible. Full plan, feasibility and rules for a fair comparison: `SOTA_BASELINES.md`.

## Related documents

| Document | Contents |
|---|---|
| `WEEK1_TASKS.md` | This week's tasks with "done when" criteria |
| `SOTA_BASELINES.md` | State-of-the-art models to compare against, and what is feasible |
| `FUTURE_ADDITIONS.md` | Ideas for after the core results, ordered by cost |
