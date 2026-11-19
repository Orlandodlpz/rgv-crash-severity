"""Score prediction files within each NAIP vintage (naip_year 2020 and 2022).

Usage (from the repo root):
    python src/score_by_vintage.py results/image_only_xgboost_resnet_50/test_preds.csv ...

Every encoder can tell 2020 tiles from 2022 tiles (probe AUC 0.997 to 1.000,
CLAUDE.md). An image model could therefore score well overall just by ranking
one vintage above the other. Within one vintage that shortcut is gone, so a
model whose AUPRC holds within each year is using more than the vintage.

Uses evaluate.evaluate() on the test split of split_spatial, restricted to one
naip_year at a time (the other year's crashes are passed as missing on
purpose). Appends rows to results/scores_by_vintage.csv.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "results" / "scores_by_vintage.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+", help="prediction files with Crash ID and score")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    years = pd.read_csv(ev.CLEAN, usecols=["Crash ID", "naip_year"], dtype={"Crash ID": str})
    years["Crash ID"] = years["Crash ID"].str.strip()
    rows = []
    for f in args.preds:
        p = pd.read_csv(f, dtype={"Crash ID": str})
        p["Crash ID"] = p["Crash ID"].str.strip()
        p = p.merge(years, on="Crash ID", how="left")
        for scope, sub in [("all", p)] + [(str(y), p[p.naip_year == y]) for y in (2020, 2022)]:
            r = ev.evaluate(sub[["Crash ID", "score"]], split=args.split, allow_missing=scope != "all")
            rows.append({"timestamp": datetime.now().isoformat(timespec="seconds"), "pred_file": f,
                         "naip_year": scope, "n": r["n"], "n_pos": r["n_pos"],
                         "base_rate": round(r["base_rate"], 4), "auprc": round(r["auprc"], 4),
                         "auprc_lo": round(r["auprc_lo"], 4), "auprc_hi": round(r["auprc_hi"], 4),
                         "lift": round(r["auprc"] / r["base_rate"], 2)})
            print(f"{f}  {scope:>4}: n {r['n']:,}, K+A {r['n_pos']}, base {r['base_rate']:.4f}, "
                  f"AUPRC {r['auprc']:.4f} [{r['auprc_lo']:.4f}, {r['auprc_hi']:.4f}], "
                  f"lift {r['auprc'] / r['base_rate']:.2f}x")
    out = Path(args.out)
    pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(f"Appended {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
