"""Report tables as LaTeX fragments, read straight from results/ so no number is typed by hand.

Usage (from the repo root, after src/seed_summary.py):
    python src/tables.py        # -> docs/report/tables/*.tex, and a plain-text preview on screen

In the report: \\input{tables/records_only.tex} inside a table environment.
booktabs rules (\\toprule, \\midrule, \\bottomrule), which the course template loads.

Tables (numbers are mean +/- std over 3 seeds, with the 95% cell-bootstrap CI of
the seed mean, from results/seeds/, written by seed_summary.py):
    data           Table 1: dataset summary by split (crashes_clean.csv)
    records_only   Table 2: records-only models with and without location controls
    rq1_rq2        Table 3: image variants in fusion (RQ1, RQ2) and image only
    rq3            Table 4: the same models on split_random vs split_spatial
    subgroups      Table 5: error analysis by urban/rural and county
    numbers        one LaTeX macro per number quoted in the text (\\input{tables/numbers.tex}),
                   so the prose never types a result by hand
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_dataset import REPO_ROOT  # noqa: E402

OUT = REPO_ROOT / "docs" / "report" / "tables"
SEEDS = REPO_ROOT / "results" / "seeds"
M = pd.read_csv(SEEDS / "models.csv").set_index("model")
G = pd.read_csv(SEEDS / "gaps.csv").set_index("gap")
E1, NR = "E1 XGBoost records-only + trauma distance", "RQ2 no roadway fields (v2)"


def f3(v, sign=False, signed_zero=False):
    # A value that rounds to zero prints as 0.000, except a signed CI bound, which keeps its sign
    # (-0.000 or +0.000) so the reader sees on which side of zero the interval ends.
    v = 0.0 if round(v, 3) == 0 and not (signed_zero and v) else v
    t = f"{v:+.3f}" if sign and v else f"{v:.3f}"
    return t.replace("-", "{-}")


def pm(mean, std, sign=False, bold=False):
    a, b = f3(mean, sign), f3(std)
    if bold:
        a, b = f"\\mathbf{{{a}}}", f"\\mathbf{{{b}}}"
    return f"${a} \\pm {b}$" if not np.isnan(std) else f"${a}$"


def ci(lo, hi, sign=False):
    return f"$[{f3(lo, sign, sign)}, {f3(hi, sign, sign)}]$"


def auprc(name, bold=False):
    r = M.loc[name]
    return pm(r.auprc_mean, r.auprc_std, bold=bold)


def auprc_ci(name):
    r = M.loc[name]
    return ci(r.auprc_lo, r.auprc_hi)


def gap(name):
    r = G.loc[name]
    return f"{pm(r.gap_mean, r.gap_std, sign=True)} {ci(r.gap_lo, r.gap_hi, sign=True)}"


def write(name, colspec, header, blocks, note=None):
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, block in enumerate(blocks):
        if i:
            lines.append("\\midrule")
        lines += [" & ".join(r) + " \\\\" for r in block]
    lines += ["\\bottomrule", "\\end{tabular}"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"\n== {name}.tex" + (f"  ({note})" if note else ""))
    for r in [header] + [r for b in blocks for r in b]:
        print("  " + " | ".join(c.replace("$", "").replace("{-}", "-").replace("\\pm", "+/-")
                               .replace("\\mathbf", "") for c in r))


def data():
    c = pd.read_csv(REPO_ROOT / "data" / "crashes_clean.csv", usecols=["y_ka", "tile_key", "cell", "split_spatial"])
    rows = []
    for split, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        d = c[c.split_spatial == split]
        rows.append([label, f"{len(d):,}", f"{int(d.y_ka.sum()):,}", f"{d.y_ka.mean():.2%}".replace("%", "\\%"),
                     f"{d.cell.nunique():,}", f"{d.tile_key.nunique():,}"])
    total = [["Total", f"{len(c):,}", f"{int(c.y_ka.sum()):,}", f"{c.y_ka.mean():.2%}".replace("%", "\\%"),
              f"{c.cell.nunique():,}", f"{c.tile_key.nunique():,}"]]
    write("data", "lrrrrr", ["Split", "Crashes", "K+A", "K+A rate", "2 km cells", "Tiles"], [rows, total])


def records_only():
    models = [("XGBoost (E1)", E1, "E1 no location controls", "30 trials"),
              ("LightGBM", "LightGBM records-only", "LightGBM no location", "30 trials"),
              ("CatBoost", "CatBoost records-only", "CatBoost no location", "30 trials"),
              ("FT-Transformer", "FT-Transformer records-only", "FT-Transformer no location", "30 trials"),
              ("TabPFN", "TabPFN records-only", "TabPFN no location", "none")]
    best = {k: max(M.loc[a, k] for _, a, _, _ in models) for k in ("auprc_mean", "recall_at_p10_mean", "roc_auc_mean")}
    best_noloc = max(M.loc[b, "auprc_mean"] for _, _, b, _ in models)
    base = M.loc[E1, "base_rate"]
    rows = [[m, pm(M.loc[a, "auprc_mean"], M.loc[a, "auprc_std"], bold=M.loc[a, "auprc_mean"] == best["auprc_mean"]),
             auprc_ci(a),
             pm(M.loc[a, "recall_at_p10_mean"], M.loc[a, "recall_at_p10_std"],
                bold=M.loc[a, "recall_at_p10_mean"] == best["recall_at_p10_mean"]),
             pm(M.loc[a, "roc_auc_mean"], M.loc[a, "roc_auc_std"], bold=M.loc[a, "roc_auc_mean"] == best["roc_auc_mean"]),
             pm(M.loc[b, "auprc_mean"], M.loc[b, "auprc_std"], bold=M.loc[b, "auprc_mean"] == best_noloc), budget]
            for m, a, b, budget in models]
    write("records_only", "lcccccl",
          ["Model", "AUPRC", "95\\% CI", "Recall@10\\%P", "ROC AUC", "AUPRC, no loc.", "Tuning"],
          [[["Random ranking", f"${f3(base)}$", "", "$0.000$", "$0.500$", f"${f3(base)}$", "none"]], rows])


def rq1_rq2():
    variants = [  # label, RQ1 model, RQ1 gap, RQ2 model, RQ2 gap, image-only model
        ("ResNet-50, 64 PCA", "RQ1 XGBoost + ResNet-50 fixed norm", "RQ1: ResNet-50 64 PCA",
         "RQ2 no roadway + ResNet-50 fixed norm", "RQ2: ResNet-50 64 PCA", "Image-only XGBoost + ResNet-50 fixed norm"),
        ("DINOv3-SAT, 64 PCA", "RQ1 XGBoost + DINOv3-SAT fixed norm", "RQ1: DINOv3-SAT 64 PCA",
         "RQ2 no roadway + DINOv3-SAT fixed norm", "RQ2: DINOv3-SAT 64 PCA", "Image-only XGBoost + DINOv3-SAT fixed norm"),
        ("Satlas, 64 PCA", "RQ1 XGBoost + Satlas", "RQ1: Satlas 64 PCA", "RQ2 no roadway + Satlas", "RQ2: Satlas 64 PCA",
         "Image-only XGBoost + Satlas"),
    ]
    for enc in ("ResNet-50", "DINOv3-SAT"):
        for kind, io in (("frozen", f"Image-only {enc} frozen OOF score"), ("fine-tuned", f"Image-only {enc} fine-tuned")):
            variants.append((f"{enc}, {kind} score", f"RQ1 XGBoost + {enc} {kind} score", f"RQ1: {enc} {kind} score",
                             f"RQ2 no roadway + {enc} {kind} score", f"RQ2: {enc} {kind} score", io))
    tp = ("ResNet-50", "DINOv3-SAT")
    col1 = [E1, "TabPFN records-only"] + [v[1] for v in variants] + [f"TabPFN + {e} fine-tuned score" for e in tp]
    col2 = [NR, "TabPFN no roadway"] + [v[3] for v in variants] + [f"TabPFN no roadway + {e} fine-tuned score" for e in tp]
    best1, best2 = (max(M.loc[n, "auprc_mean"] for n in col) for col in (col1, col2))  # best of the whole column
    besti = max(M.loc[v[5], "auprc_mean"] for v in variants)
    b1 = lambda n: auprc(n, M.loc[n, "auprc_mean"] == best1)  # noqa: E731
    b2 = lambda n: auprc(n, M.loc[n, "auprc_mean"] == best2)  # noqa: E731
    top = [["None (records only)", b1(E1), "", b2(NR), "", ""]]
    xgb = [[lab, b1(a), gap(g1), b2(b), gap(g2), auprc(io, M.loc[io, "auprc_mean"] == besti)]
           for lab, a, g1, b, g2, io in variants]
    tab = [["TabPFN, records only", b1("TabPFN records-only"), "", b2("TabPFN no roadway"), "", ""]]
    for enc in tp:
        tab.append([f"\\quad + {enc}, fine-tuned score", b1(f"TabPFN + {enc} fine-tuned score"),
                    gap(f"RQ1 TabPFN: {enc} fine-tuned score"), b2(f"TabPFN no roadway + {enc} fine-tuned score"),
                    gap(f"RQ2 TabPFN: {enc} fine-tuned score"), ""])
    write("rq1_rq2", "lccccc", ["Image input", "RQ1 AUPRC", "RQ1 gap [95\\% CI]", "RQ2 AUPRC", "RQ2 gap [95\\% CI]",
                                "Image only"], [top, xgb, tab],
          "XGBoost gaps vs E1 / no roadway; TabPFN gaps vs TabPFN / TabPFN no roadway")


def rq3():
    enc = [("ResNet-50", "RQ1 XGBoost + ResNet-50 fixed norm", "RQ2 no roadway + ResNet-50 fixed norm",
            "Image-only XGBoost + ResNet-50 fixed norm"),
           ("DINOv3-SAT", "RQ1 XGBoost + DINOv3-SAT fixed norm", "RQ2 no roadway + DINOv3-SAT fixed norm",
            "Image-only XGBoost + DINOv3-SAT fixed norm"),
           ("Satlas", "RQ1 XGBoost + Satlas", "RQ2 no roadway + Satlas", "Image-only XGBoost + Satlas")]
    b1 = [["E1 records only", auprc(E1), auprc("RQ3 random: E1 records-only"), ""]]
    b1 += [[f"\\quad + {lab}", auprc(r1), auprc(f"RQ3 random: RQ1 + {lab}"), gap(f"RQ3 random, RQ1: {lab}")]
           for lab, r1, _, _ in enc]
    b2 = [["No roadway fields", auprc(NR), auprc("RQ3 random: no roadway"), ""]]
    b2 += [[f"\\quad + {lab}", auprc(r2), auprc(f"RQ3 random: RQ2 no roadway + {lab}"), gap(f"RQ3 random, RQ2: {lab}")]
           for lab, _, r2, _ in enc]
    b3 = [[f"Image only, {lab}", auprc(io), auprc(f"RQ3 random: image-only {lab}"), ""] for lab, _, _, io in enc]
    write("rq3", "lccc", ["Model", "Spatial split", "Random split", "Image gap, random [95\\% CI]"], [b1, b2, b3])


def subgroups():
    d = pd.read_csv(SEEDS / "subgroups.csv")
    order = [("all", "All test crashes"), ("urban", "Urban"), ("rural", "Rural"), ("CAMERON", "Cameron"),
             ("HIDALGO", "Hidalgo"), ("STARR+WILLACY", "Starr + Willacy")]
    gaps = ["RQ1: ResNet-50 64 PCA", "RQ1: DINOv3-SAT fine-tuned score", "RQ2: ResNet-50 fine-tuned score"]
    blocks, cur = [], []
    for key, lab in order:
        g = d[d.subgroup == key].set_index("label")
        e1, io = g.loc[E1], g.loc["Image-only ResNet-50 fine-tuned"]
        row = [lab, f"{int(e1.n):,}", f"{int(e1.n_pos)}", f"${f3(e1.base_rate)}$",
               f"{pm(e1['mean'], e1['std'])} ({e1.lift:.1f}x)"]
        row += [f"{pm(g.loc[k, 'mean'], g.loc[k, 'std'], sign=True)} {ci(g.loc[k, 'lo'], g.loc[k, 'hi'], sign=True)}"
                for k in gaps]
        row.append(f"{pm(io['mean'], io['std'])} ({io.lift:.1f}x)")
        cur.append(row)
        if key in ("all", "rural", "STARR+WILLACY"):
            blocks.append(cur)
            cur = []
    write("subgroups", "lrrrccccc", ["Subgroup", "Crashes", "K+A", "Base rate", "E1 AUPRC (lift)",
                                     "RQ1 gap, ResNet-50 PCA", "RQ1 gap, DINOv3 FT", "RQ2 gap, ResNet-50 FT",
                                     "Image only, ResNet-50 FT (lift)"], blocks)


def numbers():
    """\\newcommand macros for the numbers quoted in the text. a* = AUPRC mean +/- std, ci* = its 95% CI,
    g* = paired gap mean +/- std, gci* = its CI, le* = share of resamples with gap <= 0 (percent)."""
    out = []

    def mac(name, value):
        out.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    def model(tag, name):
        r = M.loc[name]
        mac(f"a{tag}", pm(r.auprc_mean, r.auprc_std))
        mac(f"ci{tag}", ci(r.auprc_lo, r.auprc_hi))
        mac(f"m{tag}", f"${f3(r.auprc_mean)}$")

    def gp(tag, name):
        r = G.loc[name]
        mac(f"g{tag}", pm(r.gap_mean, r.gap_std, sign=True))
        mac(f"gci{tag}", ci(r.gap_lo, r.gap_hi, sign=True))
        mac(f"le{tag}", f"{100 * r.le0_share:.1f}\\%")

    model("XGB", E1); model("XGBnoloc", "E1 no location controls"); model("LGBM", "LightGBM records-only")
    model("CAT", "CatBoost records-only"); model("FTT", "FT-Transformer records-only")
    model("TP", "TabPFN records-only"); model("TPnoloc", "TabPFN no location")
    model("NR", NR); model("TPNR", "TabPFN no roadway"); model("NoMan", "E1 no manner of collision (v2)")
    gp("Man", "Manner of collision: E1 vs E1 without it")
    r = M.loc["TabPFN records-only"]
    mac("rocTP", pm(r.roc_auc_mean, r.roc_auc_std)); mac("recTP", pm(r.recall_at_p10_mean, r.recall_at_p10_std))
    r = M.loc[E1]
    mac("rocXGB", pm(r.roc_auc_mean, r.roc_auc_std)); mac("recXGB", pm(r.recall_at_p10_mean, r.recall_at_p10_std))
    mac("base", f"${f3(r.base_rate)}$")
    mac("liftXGB", f"{r.auprc_mean / r.base_rate:.1f}")
    mac("liftTP", f"{M.loc['TabPFN records-only', 'auprc_mean'] / r.base_rate:.1f}")
    gp("TPvsXGB", "Records: TabPFN vs E1"); gp("Loc", "Location controls: E1 vs E1 no location")
    gp("RoadXGB", "Roadway value: E1 vs no roadway"); gp("RoadTP", "Roadway value: TabPFN vs TabPFN no roadway")
    enc = {"Res": "ResNet-50", "Dino": "DINOv3-SAT", "Sat": "Satlas"}
    for k, rq in (("One", "RQ1"), ("Two", "RQ2")):
        for e, label in enc.items():
            gp(f"{k}{e}PCA", f"{rq}: {label} 64 PCA")
        for e in ("Res", "Dino"):
            for kind, kt in (("frozen", "Fro"), ("fine-tuned", "Fin")):
                gp(f"{k}{e}{kt}", f"{rq}: {enc[e]} {kind} score")
            gp(f"{k}TP{e}", f"{rq} TabPFN: {enc[e]} fine-tuned score")
        for e, label in enc.items():
            gp(f"Rand{k}{e}", f"RQ3 random, {rq}: {label}")
    model("OneTPRes", "TabPFN + ResNet-50 fine-tuned score"); model("OneTPDino", "TabPFN + DINOv3-SAT fine-tuned score")
    model("TwoTPRes", "TabPFN no roadway + ResNet-50 fine-tuned score")
    model("TwoTPDino", "TabPFN no roadway + DINOv3-SAT fine-tuned score")
    for e, name in (("ResPCA", "Image-only XGBoost + ResNet-50 fixed norm"),
                    ("DinoPCA", "Image-only XGBoost + DINOv3-SAT fixed norm"), ("SatPCA", "Image-only XGBoost + Satlas"),
                    ("ResFro", "Image-only ResNet-50 frozen OOF score"), ("DinoFro", "Image-only DINOv3-SAT frozen OOF score"),
                    ("ResFin", "Image-only ResNet-50 fine-tuned"), ("DinoFin", "Image-only DINOv3-SAT fine-tuned"),
                    ("ResOOF", "Image-only ResNet-50 fine-tuned OOF score"),
                    ("DinoOOF", "Image-only DINOv3-SAT fine-tuned OOF score")):
        model(f"Img{e}", name)
    io = [M.loc[n, "auprc_mean"] for n in ("Image-only XGBoost + ResNet-50 fixed norm", "Image-only XGBoost + DINOv3-SAT fixed norm",
                                         "Image-only XGBoost + Satlas", "Image-only ResNet-50 frozen OOF score",
                                         "Image-only DINOv3-SAT frozen OOF score", "Image-only ResNet-50 fine-tuned",
                                         "Image-only DINOv3-SAT fine-tuned")]
    mac("imgLo", f"${f3(min(io))}$"); mac("imgHi", f"${f3(max(io))}$")
    base = M.loc[E1, "base_rate"]
    mac("imgLiftLo", f"{min(io) / base:.1f}"); mac("imgLiftHi", f"{max(io) / base:.1f}")
    model("RandXGB", "RQ3 random: E1 records-only"); model("RandNR", "RQ3 random: no roadway")
    rr = [M.loc[f"RQ3 random: image-only {lab}", "auprc_mean"] for lab in enc.values()]
    mac("randImgLo", f"${f3(min(rr))}$"); mac("randImgHi", f"${f3(max(rr))}$")
    # Share of the roadway fields' value that the image recovers (RQ2), in percent of the seed-mean gap.
    road_x, road_t = G.loc["Roadway value: E1 vs no roadway", "gap_mean"], G.loc["Roadway value: TabPFN vs TabPFN no roadway", "gap_mean"]
    xgb2 = {f"RQ2: {enc[e]} {k}": None for e in ("Res", "Dino") for k in ("frozen score", "fine-tuned score")}
    xgb2.update({f"RQ2: {lab} 64 PCA": None for lab in enc.values()})
    best = max(xgb2, key=lambda n: G.loc[n, "gap_mean"])
    mac("fracXGBbest", f"{100 * G.loc[best, 'gap_mean'] / road_x:.0f}\\%")
    mac("fracXGBbestName", best.split(": ")[1].replace("score", "score"))
    mac("fracTPRes", f"{100 * G.loc['RQ2 TabPFN: ResNet-50 fine-tuned score', 'gap_mean'] / road_t:.0f}\\%")
    mac("fracTPDino", f"{100 * G.loc['RQ2 TabPFN: DINOv3-SAT fine-tuned score', 'gap_mean'] / road_t:.0f}\\%")
    fr = [G.loc[best, "gap_mean"] / road_x] + [G.loc[f"RQ2 TabPFN: {e} fine-tuned score", "gap_mean"] / road_t
                                               for e in ("ResNet-50", "DINOv3-SAT")]
    mac("fracMax", f"{100 * max(fr):.0f}\\%")  # the most any image variant recovers, XGBoost or TabPFN
    # Largest upper CI bound of any image gap on the spatial split (RQ1 and RQ2, XGBoost and TabPFN).
    img = [n for n in G.index if n.startswith(("RQ1", "RQ2")) and G.loc[n, "split_col"] == "split_spatial"]
    mac("gainHiMax", f"${f3(G.loc[img, 'gap_hi'].max())}$")
    # Error analysis (Table 5).
    d = pd.read_csv(SEEDS / "subgroups.csv")
    for key, tag in (("all", "All"), ("urban", "Urban"), ("rural", "Rural")):
        g = d[d.subgroup == key].set_index("label")
        mac(f"sub{tag}Base", f"{100 * g.loc[E1, 'base_rate']:.1f}\\%")
        mac(f"sub{tag}LiftXGB", f"{g.loc[E1, 'lift']:.1f}")
        mac(f"sub{tag}LiftImg", f"{g.loc['Image-only ResNet-50 fine-tuned', 'lift']:.1f}")
    g = d[d.subgroup == "rural"].set_index("label")
    mac("subRuralGapTwoResFin", pm(g.loc["RQ2: ResNet-50 fine-tuned score", "mean"],
                                   g.loc["RQ2: ResNet-50 fine-tuned score", "std"], sign=True))
    mac("subRuralGciTwoResFin", ci(g.loc["RQ2: ResNet-50 fine-tuned score", "lo"],
                                   g.loc["RQ2: ResNet-50 fine-tuned score", "hi"], sign=True))
    for key, tag, gname, gtag in (("STARR+WILLACY", "SW", "RQ2: ResNet-50 fine-tuned score", "TwoResFin"),
                                  ("HIDALGO", "Hid", "RQ1: ResNet-50 64 PCA", "OneResPCA")):
        r = d[(d.subgroup == key) & (d.label == gname)].iloc[0]
        mac(f"sub{tag}Gap{gtag}", pm(r["mean"], r["std"], sign=True))
        mac(f"sub{tag}Gci{gtag}", ci(r["lo"], r["hi"], sign=True))
    gaps = d[d.kind == "gap"]
    mac("subGapMax", f"${f3(gaps['mean'].max(), sign=True)}$")
    mac("subNExcl", str(int(((gaps.lo > 0) | (gaps.hi < 0)).sum())))  # gap CIs that exclude zero
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "numbers.tex").write_text("% Generated by src/tables.py from results/seeds/. Do not edit by hand.\n"
                                     + "\n".join(out) + "\n")
    print(f"\n== numbers.tex ({len(out)} macros)")


if __name__ == "__main__":
    for f in (data, records_only, rq1_rq2, rq3, subgroups, numbers):
        f()
