"""Score K+A predictions. Every model in the project is scored with this script.

Usage (from the repo root):
    python src/evaluate.py results/e1_xgb_test.csv --name "E1 XGBoost records-only"
    python src/evaluate.py preds.csv --split val                 # tuning, not reporting
    python src/evaluate.py fusion.csv --compare records.csv      # paired difference
    python src/evaluate.py preds.csv --name "..." --notes "features=records; budget=50 trials" \
        --out results/scores.csv                                 # append one row

Input: a CSV or parquet file with one row per crash, a `Crash ID` column and a
score column (default `score`, any monotone score works: probability, logit,
rank). Labels, grid cells and splits come from data/crashes_clean.csv, never
from the prediction file, so a model cannot bring its own labels or split.

Output, for the chosen split (default: test of split_spatial):
  - AUPRC (average precision, sklearn's step-wise definition) with a 95%
    percentile bootstrap CI that resamples whole 2 km grid cells. Crashes in
    one cell are correlated, so resampling single crashes would make the CI
    too narrow.
  - Recall of K+A at fixed precision levels (default 5%, 10% and 20%,
    about 2.4, 4.7 and 9.4 times the K+A base rate), with CIs.
  - ROC AUC as a secondary number. K+A base rate, which is what AUPRC of a
    random model equals.
  - With --compare: the paired AUPRC difference (this file minus the other),
    computed on the same resamples, with its CI.

Checks (the script stops instead of guessing):
  - duplicate Crash IDs, or IDs not in crashes_clean.csv
  - missing or non-finite scores
  - crashes in the split with no prediction. These must be counted and
    reported, not silently dropped (BRIEFING.md); --allow-missing scores the
    rest and records the count.

Can also be imported: `from evaluate import evaluate`.
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEAN = REPO_ROOT / "data" / "crashes_clean.csv"
N_BOOT = 2000
SEED = 0
PRECISIONS = (0.05, 0.10, 0.20)


def read_table(path):
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def normalize_ids(s):
    """Crash IDs as strings, so 123, 123.0 and "123" all match."""
    if pd.api.types.is_float_dtype(s):
        if s.notna().all() and (s % 1 == 0).all():
            s = s.astype("int64")
    return s.astype(str).str.strip()


def recall_at_precision(y, score, p, w=None):
    """Highest K+A recall reachable at precision >= p (0 if never reached)."""
    prec, rec, _ = precision_recall_curve(y, score, sample_weight=w)
    ok = prec >= p
    return float(rec[ok].max()) if ok.any() else 0.0


def point_metrics(y, score, precisions, w=None):
    out = {"auprc": average_precision_score(y, score, sample_weight=w)}
    for p in precisions:
        out[f"recall_at_p{round(p * 100)}"] = recall_at_precision(y, score, p, w)
    return out


def load_split(split_col, split, clean_path=CLEAN):
    clean = pd.read_csv(clean_path, dtype={"Crash ID": str}, low_memory=False)
    clean["Crash ID"] = clean["Crash ID"].str.strip()
    if split_col not in clean.columns:
        sys.exit(f"{split_col} is not a column of {clean_path}")
    return clean, clean[clean[split_col] == split]


def attach_scores(preds, clean, rows, score_col, allow_missing, label="predictions"):
    """Join one prediction table onto the split rows. Returns rows with `score`
    and the number of split crashes without a prediction."""
    if "Crash ID" not in preds.columns:
        sys.exit(f"{label}: no 'Crash ID' column (found {list(preds.columns)[:10]})")
    if score_col not in preds.columns:
        sys.exit(f"{label}: no '{score_col}' column; pass --score-col "
                 f"(found {list(preds.columns)[:10]})")
    p = pd.DataFrame({"Crash ID": normalize_ids(preds["Crash ID"]),
                      "score": pd.to_numeric(preds[score_col], errors="coerce")})
    dup = p["Crash ID"].duplicated()
    if dup.any():
        sys.exit(f"{label}: {dup.sum():,} duplicate Crash IDs, e.g. {p.loc[dup, 'Crash ID'].iloc[0]}")
    unknown = ~p["Crash ID"].isin(clean["Crash ID"])
    if unknown.any():
        sys.exit(f"{label}: {unknown.sum():,} Crash IDs are not in crashes_clean.csv, "
                 f"e.g. {p.loc[unknown, 'Crash ID'].iloc[0]}. Wrong file or ID format?")
    m = rows[["Crash ID", "y_ka", "cell"]].merge(p, on="Crash ID", how="left")
    bad = m["score"].notna() & ~np.isfinite(m["score"].fillna(0))
    if bad.any():
        sys.exit(f"{label}: {bad.sum():,} non-finite scores (inf)")
    no_pred = m["score"].isna()
    if no_pred.any():
        in_file = m.loc[no_pred, "Crash ID"].isin(p["Crash ID"]).sum()
        if in_file:
            sys.exit(f"{label}: {in_file:,} crashes have an empty or non-numeric score")
        if not allow_missing:
            sys.exit(f"{label}: {no_pred.sum():,} of {len(m):,} crashes in this split have no "
                     "prediction. Fix the model output, or pass --allow-missing to score the "
                     "rest (the count is reported).")
    return m[~no_pred].reset_index(drop=True), int(no_pred.sum())


def evaluate(preds, split_col="split_spatial", split="test", score_col="score",
             compare=None, precisions=PRECISIONS, n_boot=N_BOOT, seed=SEED,
             allow_missing=False, clean_path=CLEAN):
    """Score one prediction table (and optionally a paired comparison). Returns a dict."""
    clean, rows = load_split(split_col, split, clean_path)
    a, missing = attach_scores(preds, clean, rows, score_col, allow_missing)
    res = {"split_col": split_col, "split": split, "n_split": len(rows), "missing": missing,
           "n": len(a), "n_pos": int(a["y_ka"].sum()), "base_rate": float(a["y_ka"].mean()),
           "n_cells": int(a["cell"].nunique()), "n_boot": n_boot, "seed": seed}
    if res["n_pos"] == 0 or res["n_pos"] == res["n"]:
        sys.exit("Need both K+A and non-K+A crashes to score.")

    b = None
    if compare is not None:
        b, missing_b = attach_scores(compare, clean, rows, score_col, allow_missing, "--compare")
        common = set(a["Crash ID"]) & set(b["Crash ID"])
        if len(common) != len(a) or len(common) != len(b):
            sys.exit("Paired comparison needs both files to cover the same crashes "
                     f"({len(a):,} vs {len(b):,} scored, {len(common):,} in common).")
        b = a[["Crash ID"]].merge(b, on="Crash ID", how="left")

    y, s, cell = a["y_ka"].to_numpy(), a["score"].to_numpy(), a["cell"].to_numpy()
    res.update(point_metrics(y, s, precisions))
    res["roc_auc"] = float(roc_auc_score(y, s))
    if b is not None:
        res["compare_auprc"] = float(average_precision_score(y, b["score"].to_numpy()))
        res["delta_auprc"] = res["auprc"] - res["compare_auprc"]

    # Cluster bootstrap: draw cells with replacement; a crash's weight is how many
    # times its cell was drawn. Weighted metrics equal metrics on duplicated rows.
    codes, uniq = pd.factorize(cell)
    rng = np.random.default_rng(seed)
    keys = ["auprc"] + [f"recall_at_p{round(p * 100)}" for p in precisions]
    boot = {k: [] for k in keys + (["delta_auprc"] if b is not None else [])}
    skipped = 0
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = counts[codes]
        keep = w > 0
        yk, wk = y[keep], w[keep]
        if (yk * wk).sum() == 0:
            skipped += 1
            continue
        m = point_metrics(yk, s[keep], precisions, wk)
        for k in keys:
            boot[k].append(m[k])
        if b is not None:
            boot["delta_auprc"].append(
                m["auprc"] - average_precision_score(yk, b["score"].to_numpy()[keep], sample_weight=wk))
    res["boot_skipped"] = skipped
    for k, vals in boot.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        res[f"{k}_lo"], res[f"{k}_hi"] = float(lo), float(hi)
    if b is not None:
        # Share of resamples where this model did not beat the comparison.
        res["delta_le0_share"] = float(np.mean(np.array(boot["delta_auprc"]) <= 0))
    return res


def report(res, precisions):
    lines = [f"Split: {res['split_col']} = {res['split']}"]
    lines.append(f"Crashes scored: {res['n']:,} of {res['n_split']:,}"
                 + (f"  ({res['missing']:,} WITHOUT a prediction, excluded)" if res["missing"] else ""))
    lines.append(f"K+A: {res['n_pos']:,} ({res['base_rate']:.2%}, = AUPRC of a random model)   "
                 f"grid cells: {res['n_cells']:,}")
    lines.append("")
    lines.append(f"AUPRC            {res['auprc']:.4f}   95% CI [{res['auprc_lo']:.4f}, {res['auprc_hi']:.4f}]")
    for p in precisions:
        k = f"recall_at_p{round(p * 100)}"
        lines.append(f"Recall @ P>={p:.0%}   {res[k]:.4f}   95% CI [{res[k + '_lo']:.4f}, {res[k + '_hi']:.4f}]")
    lines.append(f"ROC AUC          {res['roc_auc']:.4f}   (secondary, no CI)")
    if "delta_auprc" in res:
        lines.append("")
        lines.append(f"Compare AUPRC    {res['compare_auprc']:.4f}")
        lines.append(f"Delta AUPRC      {res['delta_auprc']:+.4f}   95% CI "
                     f"[{res['delta_auprc_lo']:+.4f}, {res['delta_auprc_hi']:+.4f}]   "
                     f"resamples with delta <= 0: {res['delta_le0_share']:.1%}")
    lines.append("")
    lines.append(f"Bootstrap: {res['n_boot']:,} resamples of grid cells, seed {res['seed']}"
                 + (f", {res['boot_skipped']} skipped (no K+A)" if res["boot_skipped"] else ""))
    return "\n".join(lines)


def append_row(path, res, args):
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "name": args.name,
           "pred_file": args.preds, "compare_file": args.compare or "", "notes": args.notes}
    for k in ("compare_auprc", "delta_auprc", "delta_auprc_lo", "delta_auprc_hi", "delta_le0_share"):
        row[k] = ""  # fixed columns, so runs with and without --compare share one file
    row.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:
        with open(path, newline="") as fh:
            header = next(csv.reader(fh))
        extra = [k for k in row if k not in header]
        if extra:
            sys.exit(f"{path} has different columns (missing {extra}). Write to a new file.")
    else:
        header = list(row)
    with open(path, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=header)
        if new:
            wr.writeheader()
        wr.writerow({k: row.get(k, "") for k in header})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("preds", help="CSV or parquet with 'Crash ID' and a score column")
    ap.add_argument("--score-col", default="score")
    ap.add_argument("--split-col", default="split_spatial",
                    help="split_spatial for all results; split_random only for RQ3")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--compare", help="second prediction file for a paired AUPRC difference")
    ap.add_argument("--precision", type=float, nargs="+", default=list(PRECISIONS),
                    help="precision levels for recall (default 0.05 0.10 0.20)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--allow-missing", action="store_true",
                    help="score crashes that have a prediction and report how many do not")
    ap.add_argument("--name", default="", help="model name for the results row")
    ap.add_argument("--notes", default="", help="features, encoder, tuning budget, ...")
    ap.add_argument("--out", help="append one row to this CSV, e.g. results/scores.csv")
    ap.add_argument("--clean", default=str(CLEAN), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.out and not args.name:
        sys.exit("--out needs --name so the row says which model it is.")
    precisions = tuple(args.precision)
    res = evaluate(read_table(args.preds), args.split_col, args.split, args.score_col,
                   read_table(args.compare) if args.compare else None, precisions,
                   args.n_boot, args.seed, args.allow_missing, args.clean)
    if args.name:
        print(args.name)
    print(report(res, precisions))
    if args.out:
        append_row(args.out, res, args)
        print(f"\nAppended to {args.out}")


if __name__ == "__main__":
    main()
