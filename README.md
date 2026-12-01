# Crash Severity from Aerial Imagery (CSCI 6379, Team 05)

Does NAIP aerial imagery of a crash location improve prediction of crash severity beyond what the TxDOT CRIS crash report already records? We predict whether a crash in the Rio Grande Valley (Hidalgo, Cameron, Starr and Willacy counties, 2019 to 2023) was fatal or seriously injurious (KABCO K or A) from the crash record, from a 224 x 224 px NAIP tile of its location, and from both, and evaluate on a spatially blocked split so test locations are never seen in training. Team: Orlando De Leon (Track A, imagery) and Elena Sanchez (Track B, records and evaluation). UTRGV, Fall 2026, Dr. Kim.

Start with [docs/CLAUDE.md](docs/CLAUDE.md) (decisions, data facts, gotchas) and [docs/BRIEFING.md](docs/BRIEFING.md) (phases and handoff files).

## Layout

```
docs/        project docs: CLAUDE.md, BRIEFING.md, WORK_SPLIT.md, WEEK1_TASKS.md,
             SOTA_BASELINES.md, FUTURE_ADDITIONS.md
src/         scripts: data, features, evaluate.py, models, embed.py, finetune.py,
             and experiments.py (the list of every experiment and its status)
slurm/       job scripts for the UTRGV cradle cluster (fine-tuning, embeddings)
notebooks/   exploration only; anything results depend on goes in src/
results/     model outputs; only small CSV and markdown summaries are committed
data/        all data, gitignored, shared outside git (see data/README.md)
```

## Setup

Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# GPU machines only (encoders, TabPFN):
pip install -r requirements-gpu.txt
```

## Data

Data is not in git. The CRIS exports are over 20 MB each and the full tile set is several GB. Get the `data/` folder from the team's shared folder and check it against the checksums in [data/README.md](data/README.md).

## Verify crashes_clean.csv

`data/crashes_clean.csv` holds the locked spatial split. Do not regenerate it. To confirm your copy and environment reproduce it, run from the repo root:

```bash
python src/crash_stats.py data/cris_*.csv --out /tmp/crashes_check.csv
shasum -a 256 /tmp/crashes_check.csv data/crashes_clean.csv    # Linux: sha256sum
```

Expected: 130,704 crashes, 2,774 K+A, 74,294 unique tiles, spatial split train 90,977, val 19,744, test 19,983 (seed 476), and the two hashes identical. The script refuses to overwrite an existing `--out` file unless you pass `--force`.

## Run the experiments

Every experiment, records and imagery, is one step in `src/experiments.py`. From the repo root:

```bash
python src/experiments.py status              # done / ready / running / waiting, per group
python src/experiments.py run fixnorm         # run a group's ready steps; finished ones are skipped
python src/experiments.py run finetune        # cluster steps: copies src/ and slurm/, then sbatch via ssh
python src/experiments.py sync                # bring cluster results back (no checkpoints)
```

Groups: `fixnorm`, `frozen`, `finetune`, `combine`, `fusion_ft`, `rq3`, `vintage`. Every model row lands in `results/scores.csv` through `evaluate.py`. Cluster setup and gotchas are in [docs/CLAUDE.md](docs/CLAUDE.md) (Environment).

## Download NAIP tiles (Track A)

```bash
python src/fetch_naip.py --limit 200 --png    # sample, RGB previews
python src/fetch_naip.py                      # full 4-band TIFF run into data/naip_tiles, resumable
```
