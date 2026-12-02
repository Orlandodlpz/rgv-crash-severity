# PAPER_PLAN.md: Final Report, CSCI 6379 Team 05

**Last Updated:** December 1, 2026
**Purpose:** the one plan for the final report: requirements, outline, where every number and figure comes from, and the schedule to Dec 10. Update this file in place; do not start a second plan.

## Requirements (from the course, Dec 1)

- **Due Thursday, December 10, 2026.** Submit the PDF only, not the LaTeX or Word source.
- **At least 4 pages.**
- **Course template**, LaTeX or Word: `CSCI6379_Final_Report_Template_LaTeX.zip` (can be uploaded to Overleaf as is) or `CSCI6379_Final_Report_Template.docx`. Recommended: LaTeX, so tables are generated from `results/` and figures drop in as PDF. The template goes in `docs/paper/` (not here yet).

## Scope decisions (Dec 1)

- **Included:** RQ1, RQ2, RQ3, frozen and fine-tuned image models, TabPFN (state-of-the-art tabular baseline), error analysis by urban/rural and county, Grad-CAM, study area map, example tiles, pipeline diagram.
- **Dropped: end-to-end fusion.** Fusion with a fine-tuned, cross-fitted image score already tests a trained image model in fusion, and it found no gain. Say so in Methods or Discussion.
- **Not included:** BetaRisk reimplementation and MTSL-RoadRisk (data access pending since Oct 20). Mention both as future work.
- **Elena is not available**, so Orlando writes the report. **Orlando writes all the prose himself (decided Dec 1).** Claude's part: outline and key findings per section, generated tables and figures, grammar fixes only, and a check of every number in the text against `results/`.

## Headline (what the paper says)

Across three encoders, frozen or fine-tuned, as 64 PCA dimensions or as one cross-fitted score, aerial imagery does not improve K+A prediction beyond the TxDOT crash report at unseen locations (RQ1), and it does not recover the predictive value of the roadway fields (RQ2). TabPFN 3.5 is the strongest records-only model (0.114 vs 0.090 to 0.093). Images alone carry a real but weak signal (AUPRC 0.033 to 0.036 vs a 0.021 base rate, holding within each NAIP year). Grad-CAM and the error analysis show why: the image model mainly separates rural, undeveloped roadsides from dense urban blocks, which the report already encodes (`is_urban`, road class). Its lift drops from 1.7x overall to 1.4x within urban and 1.2x within rural crashes, and no subgroup shows an image gain. A random split does not overstate the result here (RQ3).

## Outline and page budget (about 5 to 6 pages with figures)

| Section | Pages | Content | Source |
|---|---|---|---|
| Abstract | 0.2 | Question, data, method, headline numbers | this file |
| 1. Introduction | 0.6 | Where vs how severe; why imagery might help (road context the report misses); three RQs; contributions | CLAUDE.md Project Overview |
| 2. Related work | 0.4 | Imagery for crash risk (Najjar et al. 2017; Liang et al. 2023; Elallaf et al. 2026); spatial vs random evaluation; tabular state of the art (gradient boosting, FT-Transformer, TabPFN) | SOTA_BASELINES.md |
| 3. Data | 0.7 | CRIS records, NAIP tiles, location controls, spatial split; Fig. 1 study area, Fig. 2 example tiles | CLAUDE.md Data facts |
| 4. Methods | 0.9 | Records models and budgets; encoders; per-year normalization; fusion (64 PCA dims, cross-fitted score); fine-tuning protocol; evaluation (AUPRC, cell bootstrap, paired gaps); Fig. 3 pipeline | CLAUDE.md Locked Decisions |
| 5. Results | 1.5 | Table 1 records-only baselines; Table 2 RQ1/RQ2; Fig. 4 gaps; Table 3 RQ3; image-only and per-year; Table 4 error analysis | `results/scores.csv`, `results/scores_by_vintage.csv`, `results/error_analysis/subgroups.csv` |
| 6. Discussion | 0.6 | Why images add nothing (Fig. 5 Grad-CAM); what the image signal is; limitations | Grad-CAM, CLAUDE.md |
| 7. Conclusion | 0.2 | Answer per RQ; future work | |
| References | 0.4 | | |

### Figures (all in `docs/paper/figures/`: PDF for LaTeX plus PNG preview; JPEG for the two photo figures)

| Fig. | File | Script |
|---|---|---|
| 1 | `study_area.pdf` | `python src/figures.py study_area` |
| 2 | `example_tiles.jpg` | `python src/figures.py example_tiles` |
| 3 | `pipeline.pdf` | `python src/figures.py pipeline` |
| 4 | `gaps.pdf` | `python src/figures.py gaps` |
| 5 | `gradcam.jpg` | `python src/gradcam.py` (needs `data/checkpoints/resnet50_lr0.0001_s0/best.pt`) |

### Tables (`python src/tables.py` writes `docs/paper/tables/*.tex`, so no number is typed by hand)

| Table | Rows | Columns |
|---|---|---|
| 1 Records-only | XGBoost (E1), LightGBM, CatBoost, FT-Transformer, TabPFN; with and without location controls | test AUPRC [95% CI], recall at 10% precision, ROC AUC, tuning budget |
| 2 RQ1 and RQ2 | E1 and no roadway; + ResNet-50, DINOv3, Satlas (64 PCA); + frozen and fine-tuned scores | test AUPRC [CI], paired gap [CI] |
| 3 RQ3 | E1, no roadway, + each encoder, image-only, on `split_random` next to `split_spatial` | AUPRC [CI], paired gap on the same split |
| 4 Error analysis | urban, rural, Cameron, Hidalgo, Starr+Willacy | base rate, AUPRC and lift for E1; image gaps (RQ1 ResNet-50 64 PCA, RQ1 DINOv3 fine-tuned score, RQ2 ResNet-50 fine-tuned score); image-only lift |

### Limitations to state

- 2019 crashes use 2020 imagery (taken after the crash); NAIP 2018 coverage was unusable.
- The two NAIP years differ (color, sharpness); every encoder identifies the year (probe AUC 0.997 to 1.000), handled by per-year normalization and per-year scoring, and redundant with `crash_year` in fusion.
- 11.5% of crashes lack coordinates and are dropped; they are K+A less often (0.70% vs 2.12%).
- One region, 134 m tiles, about 420 K+A test crashes, so CIs are wide and small gains are not detectable.
- Tiles near a cell boundary can overlap a neighboring cell's tiles.
- The Nov 30 normalization bug: found and fixed before any reported number; mention briefly in Methods for transparency.

## Schedule

| Date | Work |
|---|---|
| Dec 1 (Tue) | Done: error analysis, five figures, Grad-CAM, TabPFN, tables 1 to 4 |
| Dec 2 (Wed) | Template into `docs/paper/`; skeleton with figures and tables in place; decide on TabPFN + image |
| Dec 3 to 5 | Draft Data, Methods, Results (they follow from the tables), then Introduction, Related work, Discussion |
| Dec 6 to 7 | Full draft; check every number against its table; page count |
| Dec 8 | Read-through, references, captions |
| Dec 9 | Final PDF, buffer |
| Dec 10 (Thu) | Submit |

## Open items

- **Template files** into `docs/paper/`.
- **TabPFN + image score:** TabPFN (0.114) beats E1 (+0.024 [+0.008, +0.041] on test), so the paper's "images add nothing" rests on XGBoost fusion. One TabPFN run with the fine-tuned image score as an extra column (about 4 min on the cluster, needs the university network) would show whether that holds for the strongest records model. Recommended before Results is written.
- **Elena:** bug note and `embeddings_dinov3_sat.parquet` when she is back; whether she wants a section.
