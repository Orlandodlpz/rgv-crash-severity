"""Paper tables as LaTeX fragments, read straight from results/ so no number is typed by hand.

Usage (from the repo root):
    python src/tables.py        # -> docs/report/tables/*.tex, and a plain-text preview on screen

In the paper: \\input{tables/records_only.tex} inside a table environment.
Plain tabular with \\hline, so the course template needs no extra package.

Tables:
    records_only   Table 1: records-only baselines with and without location controls
    rq1_rq2        Table 2: image variants in fusion (RQ1, RQ2) and image only
    rq3            Table 3: the same models on split_random vs split_spatial
    subgroups      Table 4: error analysis by urban/rural and county
A model whose rows are missing shows "pending" (for example TabPFN before its run).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_dataset import REPO_ROOT  # noqa: E402

OUT = REPO_ROOT / "docs" / "report" / "tables"
S = pd.read_csv(REPO_ROOT / "results" / "scores.csv").drop_duplicates("name", keep="last").set_index("name")


def num(v, sign=False):
    v = 0.0 if round(v, 3) == 0 else v  # no "-0.000"
    t = f"{v:+.3f}" if sign and v else f"{v:.3f}"
    return f"${t.replace('-', '{-}')}$"


def ci(lo, hi, sign=False):
    return f"[{num(lo, sign)}, {num(hi, sign)}]".replace("$, $", ", ").replace("[$", "$[").replace("$]", "]$")


def auprc(name):
    if name not in S.index:
        return "pending"
    r = S.loc[name]
    return f"{num(r.auprc)} {ci(r.auprc_lo, r.auprc_hi)}"


def gap(name):
    if name not in S.index:
        return "pending"
    r = S.loc[name]
    return f"{num(r.delta_auprc, True)} {ci(r.delta_auprc_lo, r.delta_auprc_hi, True)}"


def field(name, col, fmt="{:.2f}"):
    return fmt.format(S.loc[name, col]) if name in S.index else "pending"


def write(name, header, rows, colspec, note=None):
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\hline", " & ".join(header) + " \\\\", "\\hline"]
    for r in rows:
        lines.append("\\hline" if r == "---" else " & ".join(r) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"\n== {name}.tex" + (f"  ({note})" if note else ""))
    for r in [header] + [r for r in rows if r != "---"]:
        print("  " + " | ".join(c.replace("$", "").replace("{-}", "-") for c in r))


def records_only():
    models = [("XGBoost (E1)", "E1 XGBoost records-only + trauma distance", "E1 no location controls", "30 trials"),
              ("LightGBM", "LightGBM records-only", "LightGBM no location", "30 trials"),
              ("CatBoost", "CatBoost records-only", "CatBoost no location", "30 trials"),
              ("FT-Transformer", "FT-Transformer records-only", "FT-Transformer no location", "30 trials"),
              ("TabPFN", "TabPFN records-only", "TabPFN no location", "none (in-context)")]
    rows = [[m, auprc(a), field(a, "recall_at_p10"), field(a, "roc_auc", "{:.3f}"), auprc(b), budget]
            for m, a, b, budget in models]
    write("records_only", ["Model", "AUPRC [95\\% CI]", "Recall@10\\%P", "ROC AUC", "AUPRC, no location", "Tuning"],
          rows, "lccccl")


def rq1_rq2():
    variants = [  # label, RQ1 gap row, RQ2 gap row, image-only row
        ("ResNet-50, 64 PCA dims", "RQ1 gap: ResNet-50 fixed norm vs E1", "RQ2 gap: ResNet-50 fixed norm vs no roadway",
         "Image-only XGBoost + ResNet-50 fixed norm"),
        ("DINOv3-SAT, 64 PCA dims", "RQ1 gap: DINOv3-SAT fixed norm vs E1",
         "RQ2 gap: DINOv3-SAT fixed norm vs no roadway", "Image-only XGBoost + DINOv3-SAT fixed norm"),
        ("Satlas, 64 PCA dims", "gap: rq1_xgboost_satlas vs E1", "gap: rq2_no_roadway_satlas vs no-roadway",
         "Image-only XGBoost + Satlas"),
        ("ResNet-50, frozen score", "RQ1 gap: ResNet-50 frozen score vs E1",
         "RQ2 gap: ResNet-50 frozen score vs no roadway", "Image-only ResNet-50 frozen OOF score"),
        ("ResNet-50, fine-tuned score", "RQ1 gap: ResNet-50 fine-tuned score vs E1",
         "RQ2 gap: ResNet-50 fine-tuned score vs no roadway", "Image-only ResNet-50 fine-tuned OOF score"),
        ("DINOv3-SAT, frozen score", "RQ1 gap: DINOv3-SAT frozen score vs E1",
         "RQ2 gap: DINOv3-SAT frozen score vs no roadway", "Image-only DINOv3-SAT frozen OOF score"),
        ("DINOv3-SAT, fine-tuned score", "RQ1 gap: DINOv3-SAT fine-tuned score vs E1",
         "RQ2 gap: DINOv3-SAT fine-tuned score vs no roadway", "Image-only DINOv3-SAT fine-tuned OOF score"),
    ]
    rows = [["None (records only)", auprc("E1 XGBoost records-only + trauma distance"), "",
             auprc("RQ2 no roadway fields (v2)"), "", ""], "---"]
    for label, g1, g2, io in variants:
        rows.append([label, f"{num(S.loc[g1, 'auprc'])}", gap(g1), f"{num(S.loc[g2, 'auprc'])}", gap(g2), auprc(io)])
    # TabPFN, the strongest records-only model, with the fine-tuned image score (RQ1 only).
    rows += ["---", ["TabPFN, records only", auprc("TabPFN records-only"), "", auprc("TabPFN no roadway"), "", ""]]
    for label, enc in (("ResNet-50", "ResNet-50"), ("DINOv3-SAT", "DINOv3-SAT")):
        g1 = f"RQ1 gap: TabPFN + {enc} fine-tuned score vs TabPFN"
        g2 = f"RQ2 gap: TabPFN no roadway + {enc} fine-tuned score vs TabPFN no roadway"
        rows.append([f"\\quad + {label}, fine-tuned score",
                     num(S.loc[g1, "auprc"]) if g1 in S.index else "pending", gap(g1),
                     num(S.loc[g2, "auprc"]) if g2 in S.index else "pending", gap(g2), ""])
    write("rq1_rq2", ["Image input", "RQ1 AUPRC", "Gap vs records only", "RQ2 AUPRC", "Gap vs no roadway", "Image only"],
          rows, "lccccc", "XGBoost rows: gaps vs E1 / no roadway; TabPFN rows: vs TabPFN records only / TabPFN no roadway; paired, 95% CI over grid cells")


def rq3():
    enc = [("ResNet-50", "ResNet-50 fixed norm", "ResNet-50"), ("DINOv3-SAT", "DINOv3-SAT fixed norm", "DINOv3-SAT"),
           ("Satlas", "Satlas", "Satlas")]
    rows = [["E1 records only", auprc("E1 XGBoost records-only + trauma distance"),
             auprc("RQ3 random: E1 records-only"), ""]]
    for lab, sp, rn in enc:
        rows.append([f"\\quad + {lab}", auprc(f"RQ1 XGBoost + {sp}"), auprc(f"RQ3 random: RQ1 + {rn}"),
                     gap(f"RQ3 random gap: RQ1 {rn} vs E1")])
    rows += ["---", ["No roadway fields", auprc("RQ2 no roadway fields (v2)"), auprc("RQ3 random: no roadway"), ""]]
    for lab, sp, rn in enc:
        rows.append([f"\\quad + {lab}", auprc(f"RQ2 no roadway + {sp}"), auprc(f"RQ3 random: RQ2 no roadway + {rn}"),
                     gap(f"RQ3 random gap: RQ2 {rn} vs no roadway")])
    rows.append("---")
    io = {"ResNet-50": "Image-only XGBoost + ResNet-50 fixed norm", "DINOv3-SAT": "Image-only XGBoost + DINOv3-SAT fixed norm",
          "Satlas": "Image-only XGBoost + Satlas"}
    for lab, _, rn in enc:
        rows.append([f"Image only, {lab}", auprc(io[lab]), auprc(f"RQ3 random: image-only {rn}"), ""])
    write("rq3", ["Model", "Spatial split", "Random split", "Image gap, random"], rows, "lccc",
          "64 PCA dims; random-split gaps are paired within the random split")


def subgroups():
    path = REPO_ROOT / "results" / "error_analysis" / "subgroups.csv"
    if not path.exists():
        print("\n== subgroups.tex skipped: run src/error_analysis.py first")
        return
    d = pd.read_csv(path)
    order = [("all", "All test crashes"), ("urban", "Urban"), ("rural", "Rural"), ("CAMERON", "Cameron"),
             ("HIDALGO", "Hidalgo"), ("STARR+WILLACY", "Starr + Willacy")]
    show = [("RQ1 + ResNet-50 (64 PCA)", "RQ1 gap, ResNet-50"), ("RQ1 + DINOv3 fine-tuned score", "RQ1 gap, DINOv3 FT"),
            ("RQ2 + ResNet-50 fine-tuned score", "RQ2 gap, ResNet-50 FT")]
    rows = []
    for key, lab in order:
        g = d[d.subgroup == key].set_index("model")
        e1 = g.loc["E1 records-only"]
        row = [lab, f"{int(e1.n):,}", f"{int(e1.n_pos)}", num(e1.base_rate), f"{num(e1.auprc)} ({e1.lift:.1f}x)"]
        for m, _ in show:
            r = g.loc[m]
            row.append(f"{num(r.delta_auprc, True)} {ci(r.delta_lo, r.delta_hi, True)}")
        io = g.loc["Image-only ResNet-50 fine-tuned"]
        row.append(f"{num(io.auprc)} ({io.lift:.1f}x)")
        rows.append(row)
        if key in ("all", "rural"):
            rows.append("---")
    write("subgroups", ["Subgroup", "Crashes", "K+A", "Base rate", "E1 AUPRC (lift)"] + [s[1] for s in show]
          + ["Image only, ResNet-50 FT (lift)"], rows, "lrrrcccccc")


if __name__ == "__main__":
    for f in (records_only, rq1_rq2, rq3, subgroups):
        f()
