# CSCI 6379 Team 05: State-of-the-Art Baselines

Plan for comparing our models against current state-of-the-art methods, and which comparisons are actually feasible.

## The ground rule

A comparison only counts if both methods are run on **the same data, the same split and the same metric**.

We **cannot** put our numbers next to the numbers printed in other papers. Those papers predict a different thing (crash risk of a location, not severity of an individual crash) on different data (other cities, other years). A reviewer will reject that comparison immediately.

So there are two valid ways to compare:
1. **Run their methods on our data and our task** (Tiers 1 and 2 below).
2. **Run our method on their data and their task** (Tier 3 below). This is the only way to compare against a number someone else published.

## Tier 1: Feasible, recommended

These fit the current plan. Each one mostly costs an extra model run on data we already have.

### State-of-the-art image encoders (Track A)
Use each as a frozen feature extractor, then feed the embeddings into the same XGBoost model. Result: a table showing which pretrained representation carries the most severity signal.

| Encoder | Pretrained on | Why include it | Access |
|---|---|---|---|
| ResNet-50 (ImageNet) | Natural photos | Classic baseline; also the backbone used by Elallaf et al. | Open (torchvision) |
| DINOv3 ViT-L/16, SAT-493M | 493M Maxar satellite images at **0.6 m**, the same resolution as our NAIP tiles | Current state of the art for satellite imagery features | Hugging Face, gated: log in and accept Meta's DINOv3 license |
| SatlasPretrain `Aerial_SwinB_SI` | Aerial imagery at 0.5 to 2 m, including NAIP | Trained on the same kind of imagery we use | Open, `pip install satlaspretrain-models`, ODC-BY license |

Notes:
- All three take **RGB only**. The near-infrared band is only usable by models we train or fine-tune ourselves.
- DINOv3 ViT-L has about 300M parameters. Embedding 74,294 tiles once is a single long run on a GPU, not a training job.

### State-of-the-art tabular models (Track B)

| Model | Why include it | Notes |
|---|---|---|
| XGBoost | Already in the plan | Baseline |
| LightGBM, CatBoost | Strongest gradient boosting variants; CatBoost handles categorical columns natively, which suits CRIS | Cheap: same features, minutes to train |
| FT-Transformer | Already in the plan; strong deep tabular baseline | |
| TabPFN-2.5 | Current state-of-the-art tabular foundation model | Limit is 100,000 training rows; our spatial train set is 90,977, so it fits. Weights download after accepting a **non-commercial** license; read the terms before using it. Needs a GPU. |

## Tier 2: Reimplement the closest prior method on our task

| Method | What to build | Feasibility |
|---|---|---|
| Najjar et al. (AAAI 2017) style | CNN trained on imagery alone | Already planned as our image-only model. Cite it as the Najjar-style baseline. |
| Elallaf et al. BetaRisk (AAAI 2026) | ResNet-50 with a Beta distribution output head | No code release found. The paper describes the architecture well enough to rebuild. A **single-scale** version is cheap. Their **multi-scale** version needs tiles at three zoom levels, roughly tripling the image download. |

Value: lets us say "we reimplemented the closest prior method on our task," which is a strong statement on a poster.

## Tier 3: Run our method on their benchmark

**MTSL-RoadRisk** (created by Liang et al. 2023, also used by Elallaf et al. 2026). **Required citation, agreed in the access form:** Liang, G., Zulu, J., Xing, X., & Jacobs, N. (2023). Unveiling Roadway Hazards: Enhancing Fatal Crash Risk Estimation through Multi-Scale Satellite Imagery and Self-Supervised Cross-Matching. IEEE J-STARS.
- About 240,000 satellite images from 80,276 Texas locations in four metro areas, each at three zoom levels (about 1.2, 0.6 and 0.3 m per pixel).
- Labels: 16,451 locations with fatal crashes, 63,825 without.
- Access: by request through the Google Form on https://www.gb-liang.com/projects/mtsl-roadrisk

Run our frozen-encoder pipeline on their task and compare with their published numbers. This is the **only apples-to-apples comparison with a published state-of-the-art result.**

**Request access this week.** Approval may take days or weeks, so ask now even if we only use it after the poster.

## Not feasible

| Method | Why not |
|---|---|
| He et al. (ICCV 2021) | Needs GPS trajectory data for the region, which we don't have. |
| Zhang et al. (2025) | Needs a road network graph with traffic volume on every segment. Code and data release unconfirmed (their paper page could not be checked). Could be approximated later with OpenStreetMap roads plus TxDOT traffic counts, but that is a project of its own. Listed in FUTURE_ADDITIONS.md. |

## Where this fits in the timeline

| When | Who | Task |
|---|---|---|
| Week 1 (Oct 19 to 25) | Orlando | Request MTSL-RoadRisk access. Accept the DINOv3 license on Hugging Face. 5 minutes each. |
| Week 2 (Oct 26 to Nov 1) | A | Embeddings from ResNet-50, then DINOv3-SAT and SatlasPretrain. |
| Week 2 (Oct 26 to Nov 1) | B | LightGBM and CatBoost next to XGBoost. TabPFN-2.5 if a GPU is available. |
| Week 4 (Nov 9 to 15), optional | A | Single-scale BetaRisk reimplementation. |
| After the poster | Both | MTSL-RoadRisk benchmark, if access is granted. |

## Gotchas

- **Use the same `evaluate.py` for every model.** A state-of-the-art comparison scored with a different metric script is not a comparison.
- **Do not tune the new models more than our own.** If a baseline gets 5 minutes of tuning and our model gets 5 days, the comparison is biased. Give every model the same tuning budget and say so in the poster.
- **Encoder license terms.** DINOv3 and TabPFN-2.5 both require accepting license terms. Fine for class and academic research, but read them before publishing results.
- **Compute.** Plan where the GPU work runs (Jetson Orin Nano, a Mac with Apple Silicon, or a university cluster) before Week 2.
