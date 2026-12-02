"""Error analysis: test AUPRC by urban/rural and by county, and the image gap within each.

Usage (from the repo root; about 15 min on the Mac):
    python src/error_analysis.py            # -> results/error_analysis/subgroups.csv

Question: images add nothing overall (RQ1, RQ2), but do they help in some part
of the Valley, for example rural roads, where the crash report records less
about the road? For every model below, on the split_spatial test set:

  - AUPRC with its 95% CI within each subgroup, through evaluate.evaluate()
    (cell bootstrap, the same as every other result), and lift = AUPRC / base
    rate, because base rates differ a lot between subgroups (rural K+A is about
    4.8%, urban about 1.8%) and AUPRC moves with the base rate;
  - for fusion models, the paired AUPRC gap to the matching records-only model
    (RQ1 models vs E1, RQ2 models vs no roadway) on the same subgroup crashes.

Subgroups: is_urban (Census 2020 urban areas, from features.parquet) and county.
Starr and Willacy have 12 and 11 K+A test crashes, too few to score alone, so
they are one group, "STARR+WILLACY"; its CIs are still wide.

Each subgroup is scored by passing only its crashes, with allow_missing=True,
so the crashes outside the subgroup are the "missing" ones by design.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from tile_dataset import REPO_ROOT  # noqa: E402

OUT = REPO_ROOT / "results" / "error_analysis" / "subgroups.csv"
R = "results/{}/test_preds.csv"
E1, NOROAD = R.format("e1_xgboost_records_only_trauma_distance"), R.format("rq2_no_roadway_fields_v2")

# (label, kind, prediction file, reference for the paired gap or None)
MODELS = [
    ("E1 records-only", "records", E1, None),
    ("No roadway", "records", NOROAD, None),
    ("RQ1 + ResNet-50 (64 PCA)", "RQ1", R.format("rq1_xgboost_resnet_50_fixed_norm"), E1),
    ("RQ1 + DINOv3 (64 PCA)", "RQ1", R.format("rq1_xgboost_dinov3_sat_fixed_norm"), E1),
    ("RQ1 + Satlas (64 PCA)", "RQ1", R.format("rq1_xgboost_satlas"), E1),
    ("RQ1 + ResNet-50 frozen score", "RQ1", R.format("rq1_xgboost_resnet_50_frozen_score"), E1),
    ("RQ1 + ResNet-50 fine-tuned score", "RQ1", R.format("rq1_xgboost_resnet_50_fine_tuned_score"), E1),
    ("RQ1 + DINOv3 frozen score", "RQ1", R.format("rq1_xgboost_dinov3_sat_frozen_score"), E1),
    ("RQ1 + DINOv3 fine-tuned score", "RQ1", R.format("rq1_xgboost_dinov3_sat_fine_tuned_score"), E1),
    ("RQ2 + ResNet-50 (64 PCA)", "RQ2", R.format("rq2_no_roadway_resnet_50_fixed_norm"), NOROAD),
    ("RQ2 + DINOv3 (64 PCA)", "RQ2", R.format("rq2_no_roadway_dinov3_sat_fixed_norm"), NOROAD),
    ("RQ2 + Satlas (64 PCA)", "RQ2", R.format("rq2_no_roadway_satlas"), NOROAD),
    ("RQ2 + ResNet-50 fine-tuned score", "RQ2", R.format("rq2_no_roadway_resnet_50_fine_tuned_score"), NOROAD),
    ("RQ2 + DINOv3 fine-tuned score", "RQ2", R.format("rq2_no_roadway_dinov3_sat_fine_tuned_score"), NOROAD),
    ("Image-only ResNet-50 fine-tuned", "image", "results/finetune/resnet50_ft_oof/test_preds.csv", None),
    ("Image-only DINOv3 fine-tuned", "image", "results/finetune/dinov3_sat_ft_oof/test_preds.csv", None),
    ("Image-only Satlas (64 PCA)", "image", R.format("image_only_xgboost_satlas"), None),
]


def subgroups():
    f = pd.read_parquet(REPO_ROOT / "data" / "features.parquet", columns=["Crash ID", "county", "is_urban"])
    f["Crash ID"] = f["Crash ID"].astype(str).str.strip()
    county = f.county.astype(str).str.upper().replace({"STARR": "STARR+WILLACY", "WILLACY": "STARR+WILLACY"})
    groups = [("all", "all", f["Crash ID"])]
    groups += [("area", "urban" if u else "rural", f.loc[f.is_urban == u, "Crash ID"]) for u in (1, 0)]
    groups += [("county", c, f.loc[county == c, "Crash ID"]) for c in sorted(county.unique())]
    return groups


def read(path):
    p = pd.read_csv(REPO_ROOT / path, dtype={"Crash ID": str})
    p["Crash ID"] = p["Crash ID"].str.strip()
    return p


def main():
    missing = [m[2] for m in MODELS if not (REPO_ROOT / m[2]).exists()]
    if missing:
        sys.exit(f"missing prediction files: {missing}")
    rows = []
    for var, name, ids in subgroups():
        ids = set(ids)
        for label, kind, path, ref in MODELS:
            p = read(path)
            p = p[p["Crash ID"].isin(ids)]
            c = read(ref)[lambda d: d["Crash ID"].isin(ids)] if ref else None
            r = ev.evaluate(p, compare=c, allow_missing=var != "all")
            row = {"subgroup_var": var, "subgroup": name, "model": label, "kind": kind, "pred_file": path,
                   "n": r["n"], "n_pos": r["n_pos"], "n_cells": r["n_cells"], "base_rate": r["base_rate"],
                   "auprc": r["auprc"], "auprc_lo": r["auprc_lo"], "auprc_hi": r["auprc_hi"],
                   "lift": r["auprc"] / r["base_rate"], "roc_auc": r["roc_auc"], "ref_file": ref or ""}
            if ref:
                row.update(ref_auprc=r["compare_auprc"], delta_auprc=r["delta_auprc"],
                           delta_lo=r["delta_auprc_lo"], delta_hi=r["delta_auprc_hi"],
                           delta_le0_share=r["delta_le0_share"])
            rows.append(row)
            gap = (f"  gap {row['delta_auprc']:+.4f} [{row['delta_lo']:+.4f}, {row['delta_hi']:+.4f}]"
                   if ref else "")
            print(f"{name:14s} {label:34s} n {r['n']:6,} K+A {r['n_pos']:4d}  AUPRC {r['auprc']:.4f} "
                  f"[{r['auprc_lo']:.4f}, {r['auprc_hi']:.4f}]  lift {row['lift']:.2f}{gap}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(6).to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
