"""Report figures (Dec 1). Writes to docs/report/figures/: PDF (for LaTeX) and PNG (preview) for
charts and diagrams, JPEG for the figures made of aerial photos.

Usage (from the repo root, on the Mac):
    python src/figures.py                 # all figures
    python src/figures.py study_area gaps # some of them

Figures:
    study_area     the four counties, 2 km grid cells colored by spatial split,
                   K+A crashes, Census 2020 urban areas
    example_tiles  NAIP tiles from the test split: K+A and non-K+A, 2020 and 2022
    pipeline       data, encoders, fusion and evaluation in one diagram
    gaps           paired AUPRC gaps (with image minus without) with 95% CIs, RQ1 and RQ2

Inputs: data/crashes_clean.csv, data/boundaries/rgv_counties.geojson (Census
cartographic boundary 2023, 1:500k, four counties), data/location_controls/
census2020_urban_areas_rgv.geojson, data/naip_tiles/, results/scores.csv.
Colors: neutral gray for train cells, then the first two categorical slots of
the dataviz reference palette (blue, orange), which pass all-pair color-vision
checks in light mode.
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tile_dataset import CRASHES, REPO_ROOT, TILES_DIR  # noqa: E402

OUT = REPO_ROOT / "docs" / "report" / "figures"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, TRAIN = "#2a78d6", "#eb6834", "#cfcdc7"
SPLIT_COLORS = {"train": TRAIN, "val": BLUE, "test": ORANGE}
CELL_M = 2000.0  # crash_stats.py

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def save(fig, name, photo=False):
    """Vector figures: PDF for LaTeX plus a PNG preview. Photo figures (aerial tiles): one JPEG,
    since lossless PDF/PNG of the tiles is over 1 MB, the repo's limit per file."""
    OUT.mkdir(parents=True, exist_ok=True)
    if photo:
        fig.savefig(OUT / f"{name}.jpg", bbox_inches="tight", facecolor="white", dpi=250,
                    pil_kwargs={"quality": 90, "optimize": True})
        written = f"{name}.jpg"
    else:
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
        written = f"{name}.pdf and .png"
    plt.close(fig)
    print(f"wrote {OUT.relative_to(REPO_ROOT)}/{written}")


def study_area():
    import geopandas as gpd
    c = pd.read_csv(CRASHES, usecols=["lat", "lon", "y_ka", "cell", "split_spatial"])
    lat0 = np.deg2rad(c.lat.round(4).mean())  # the same projection crash_stats.py used for cells
    cells = c.groupby("cell").agg(split=("split_spatial", "first"), n=("y_ka", "size"))
    ij = cells.index.to_series().str.split("_", expand=True).astype(int)
    kx, ky = 111_320.0 * np.cos(lat0), 110_540.0
    patches = [Rectangle((i * CELL_M / kx, j * CELL_M / ky), CELL_M / kx, CELL_M / ky)
               for i, j in zip(ij[0], ij[1])]
    counties = gpd.read_file(REPO_ROOT / "data" / "boundaries" / "rgv_counties.geojson").to_crs(4326)
    urban = gpd.read_file(REPO_ROOT / "data" / "location_controls" / "census2020_urban_areas_rgv.geojson").to_crs(4326)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.add_collection(PatchCollection(patches, facecolor=[SPLIT_COLORS[s] for s in cells.split],
                                      edgecolor="white", linewidth=0.3, zorder=1))
    ka = c[c.y_ka == 1]
    ax.scatter(ka.lon, ka.lat, s=1.2, color=INK, linewidths=0, zorder=3)
    counties.boundary.plot(ax=ax, color=INK2, linewidth=0.8, zorder=2)
    urban.boundary.plot(ax=ax, color=INK2, linewidth=0.5, linestyle=(0, (2, 1.5)), zorder=2)
    for _, r in counties.iterrows():
        p = r.geometry.representative_point()
        ax.annotate(r.NAME, (p.x, p.y), ha="center", fontsize=8, color=INK2, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_aspect(1 / np.cos(lat0))
    ax.set_xlim(counties.total_bounds[0] - 0.05, counties.total_bounds[2] + 0.05)
    ax.set_ylim(counties.total_bounds[1] - 0.05, counties.total_bounds[3] + 0.05)
    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    n = cells.split.value_counts()
    handles = [Patch(fc=SPLIT_COLORS[s], ec="none", label=f"{s} cells ({n[s]:,})") for s in ("train", "val", "test")]
    handles += [Line2D([], [], color=INK2, lw=0.5, ls=(0, (2, 1.5)), label="Census 2020 urban area"),
                Line2D([], [], marker="o", ls="", ms=2.5, color=INK, label=f"K+A crash ({len(ka):,})"),
                Line2D([], [], color=INK2, lw=0.8, label="County boundary")]
    ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.9, edgecolor="none", fontsize=7)
    ax.grid(False)
    save(fig, "study_area")


def example_tiles(per=2, seed=6379):
    import tifffile
    c = pd.read_csv(CRASHES, usecols=["tile_key", "naip_year", "y_ka", "split_spatial"])
    t = c[c.split_spatial == "test"].groupby(["tile_key", "naip_year"]).y_ka.agg(["size", "sum"]).reset_index()
    rng = np.random.default_rng(seed)
    rows = [("K+A crash at this tile", t[t["sum"] > 0]), ("No K+A crash", t[(t["sum"] == 0) & (t["size"] >= 2)])]
    fig, axes = plt.subplots(2, 2 * per, figsize=(7, 3.8))
    for r, (label, pool) in enumerate(rows):
        col = 0
        for year in (2020, 2022):
            pick = pool[pool.naip_year == year].sample(per, random_state=rng.integers(1 << 31))
            for _, p in pick.iterrows():
                img = tifffile.imread(TILES_DIR / str(year) / f"{p.tile_key}.tif")[:, :, :3]
                ax = axes[r, col]
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.set_title(f"NAIP {year}, {p['size']} crash{'es' if p['size'] > 1 else ''}", fontsize=7, color=INK2)
                col += 1
        axes[r, 0].set_ylabel(label, fontsize=8, color=INK)
    fig.text(0.5, 0.01, "Each tile: 224 x 224 px, about 0.6 m per pixel (134 m across), centered on the crash location.",
             ha="center", fontsize=7, color=MUTED)
    save(fig, "example_tiles", photo=True)


def pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(-2, 104)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, title, body, strong=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc="#eef4fc" if strong else "#f6f5f2", ec=BLUE if strong else MUTED, lw=0.8))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7, color=INK, weight="bold")
        ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=6, color=INK2, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8,
                                                            shrinkA=0, shrinkB=0))

    box(0, 22, 21, 16, "CRIS crash records", "130,704 crashes\n2019 to 2023, 2.12% K+A\n32 report features\n+ 2 location controls")
    box(0, 1, 21, 16, "NAIP tiles", "74,294 tiles\n224 x 224 px, 0.6 m\n2020 and 2022 imagery\nper-year normalization")
    box(27, 1, 22, 16, "Image encoders", "frozen: ResNet-50,\nDINOv3-SAT, Satlas\nfine-tuned on K+A:\nResNet-50, DINOv3-SAT")
    box(55, 1, 21, 16, "Image features", "64 PCA dims of the\nembedding, or one\ncross-fitted K+A score\n(5 folds by grid cell)")
    box(55, 22, 21, 16, "XGBoost or TabPFN", "records only, records\n+ image, or image only\nXGBoost: 30 trials\nTabPFN: no tuning")
    box(82, 11.5, 21, 16, "Spatial evaluation", "2 km cells, 70/15/15\n19,983 test crashes\nK+A AUPRC, 95% CI\nby cell bootstrap", strong=True)
    arrow(21.8, 30, 54.2, 30)
    arrow(21.8, 9, 26.2, 9)
    arrow(49.8, 9, 54.2, 9)
    arrow(65.5, 17.8, 65.5, 21.2)
    arrow(76.8, 30, 81.2, 24)
    save(fig, "pipeline")


def gaps():
    """Paired AUPRC gap from adding each image variant, mean of 3 seeds with the 95% cell-bootstrap CI
    of the seed mean (results/seeds/gaps.csv, from seed_summary.py).

    One panel, one row per image variant with two intervals: RQ1 (full report, blue circle) and RQ2
    (report without roadway fields, orange square). Shape repeats the color for print and color-blind
    readers. A marker is filled only when its CI excludes zero."""
    g = pd.read_csv(REPO_ROOT / "results" / "seeds" / "gaps.csv").set_index("gap")
    groups = [("XGBoost, 64 PCA components", [("ResNet-50", "ResNet-50 64 PCA"), ("DINOv3-SAT", "DINOv3-SAT 64 PCA"),
                                              ("Satlas", "Satlas 64 PCA")]),
              ("XGBoost, one cross-fitted image score", [("ResNet-50, frozen", "ResNet-50 frozen score"),
                                                         ("ResNet-50, fine-tuned", "ResNet-50 fine-tuned score"),
                                                         ("DINOv3-SAT, frozen", "DINOv3-SAT frozen score"),
                                                         ("DINOv3-SAT, fine-tuned", "DINOv3-SAT fine-tuned score")]),
              ("TabPFN, fine-tuned image score", [("ResNet-50", "TabPFN: ResNet-50 fine-tuned score"),
                                                  ("DINOv3-SAT", "TabPFN: DINOv3-SAT fine-tuned score")])]
    # gaps.csv names: "RQ1: <variant>" for XGBoost, "RQ1 TabPFN: <variant>" for TabPFN
    key = lambda k, v: f"RQ{k} {v}" if v.startswith("TabPFN") else f"RQ{k}: {v}"  # noqa: E731
    missing = [key(k, v) for _, rs in groups for _, v in rs for k in (1, 2) if key(k, v) not in g.index]
    if missing:
        sys.exit(f"results/seeds/gaps.csv has no rows {missing}")
    series = [(1, BLUE, "o", "RQ1: full crash report"), (2, ORANGE, "s", "RQ2: report without roadway fields")]
    fig, ax = plt.subplots(figsize=(2.9, 3.45))  # about the column width once saved with the labels
    y, ticks, labels, headers = 0.0, [], [], []
    for header, rs in groups:
        headers.append((y, header))
        y -= 0.85
        for label, v in rs:
            ticks.append(y); labels.append(label)
            for (k, color, marker, _), dy in zip(series, (0.17, -0.17)):
                r = g.loc[key(k, v)]
                sig = r.gap_lo > 0 or r.gap_hi < 0
                ax.hlines(y + dy, r.gap_lo, r.gap_hi, color=color, lw=1.3, zorder=2, capstyle="round")
                ax.scatter(r.gap_mean, y + dy, s=20, marker=marker, zorder=3, linewidth=1.1,
                           facecolor=color if sig else "white", edgecolor=color)
            y -= 1.0
        y -= 0.25
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y + 0.6, 0.55)
    for yh, header in headers:  # group headers, left-aligned at the figure's left edge
        ax.annotate(header, xy=(0.01, yh), xycoords=("figure fraction", "data"), ha="left", va="center",
                    fontsize=7, fontweight="bold", color=INK, zorder=4,
                    bbox={"fc": "white", "ec": "none", "pad": 0.8})  # gridlines stop behind the text
    ax.set_xlim(-0.026, 0.013)
    ax.set_xticks([-0.02, -0.01, 0, 0.01])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.2f}" if v else "0"))
    ax.set_xlabel("AUPRC gap, with minus without image\n(mean of 3 seeds, 95% CI over grid cells)", fontsize=7)
    tr = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(-0.0007, 1.005, "← image hurts", transform=tr, ha="right", va="bottom", fontsize=6.5, color=MUTED)
    ax.text(0.0007, 1.005, "image helps →", transform=tr, ha="left", va="bottom", fontsize=6.5, color=MUTED)
    handles = [Line2D([], [], color=c, marker=mk, ls="-", lw=1.3, ms=4.5, mfc=c, label=lab) for _, c, mk, lab in series]
    handles.append(Line2D([], [], color=MUTED, marker="o", ls="", ms=4.5, mfc="white", label="hollow: 95% CI includes 0"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.3, -0.19), ncol=1, frameon=False, fontsize=6.5,
              handlelength=1.6, borderaxespad=0)
    save(fig, "gaps")

FIGS = {"study_area": study_area, "example_tiles": example_tiles, "pipeline": pipeline, "gaps": gaps}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        if n not in FIGS:
            sys.exit(f"unknown figure {n}; choose from {list(FIGS)}")
        FIGS[n]()
