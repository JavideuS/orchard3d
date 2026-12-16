"""See where the scaffold count agrees with the hand labels, tree by tree (instead of reading a CSV).

    python evaluation/scaffold_gallery.py [--per-page 12] [--all]

For every tree with a scaffold count in reviews/crotch_labels.json: two side views (the azimuth
of the label's line and 90 degrees from it) of the cloud's lower part in light grey, with the
stage-6 skeleton (06_qsm_graph.json) drawn on top:
    trunk (order 0) brown; each counted scaffold and all its wood in its own colour (1, 2, 3, ...
    in the legend order: blue, orange, green, purple, ...); the rest of the wood thin grey;
    your crotch line black, the pipeline's crotch dashed.
Title: "you N | pipeline M" (+ "near split" when you marked a limb that forks again just above).
Disagreements come first (pipeline too few, then too many), then the agreements (--all to
include them; by default only the disagreements are drawn).
Writes work/figs/labels_eval/scaffolds_<k>.png, a few trees per page.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import open3d as o3d

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from pipeline_paths import tree_dir  # noqa: E402

OUT = ROOT / "work" / "figs" / "labels_eval"
SCAF_COLOURS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#17becf", "#bcbd22"]


def scaffold_of_nodes(g):
    """Per node: index of the scaffold whose subtree it belongs to (-1: none), from the graph."""
    nodes = g["nodes"]; par = np.array([n["parent"] for n in nodes])
    kids = [[] for _ in nodes]
    for c, p in enumerate(par):
        if p >= 0:
            kids[p].append(c)
    lab = np.full(len(nodes), -1)
    for k, s in enumerate(g["scaffolds"]):
        stack = [s["node"]]
        while stack:
            n = stack.pop(); lab[n] = k; stack.extend(kids[n])
    return lab


def draw(ax, t, lab, g, az, zmax):
    w = tree_dir(t)
    pc = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points)
    root = next(n for n in g["nodes"] if n["parent"] < 0)["xyz"]
    a = np.radians(az)
    u = lambda P: (P[:, 0] - root[0]) * np.cos(a) + (P[:, 1] - root[1]) * np.sin(a)   # noqa: E731
    m = pc[:, 2] <= zmax
    sub = pc[m][np.random.default_rng(0).choice(m.sum(), min(m.sum(), 25000), replace=False)]
    ax.scatter(u(sub), sub[:, 2], s=0.6, c="0.82", lw=0, rasterized=True)
    xyz = np.array([n["xyz"] for n in g["nodes"]]); par = np.array([n["parent"] for n in g["nodes"]])
    order = np.array([n["order"] for n in g["nodes"]]); rad = np.array([n["radius"] for n in g["nodes"]])
    sc = scaffold_of_nodes(g)
    for c in np.where(par >= 0)[0]:
        p = par[c]
        if min(xyz[c][2], xyz[p][2]) > zmax:
            continue
        P = xyz[[p, c]]
        if order[c] == 0:
            col, lw = "#5b3a1e", 3.0
        elif sc[c] >= 0:
            col, lw = SCAF_COLOURS[sc[c] % len(SCAF_COLOURS)], max(1.0, min(3.0, 120 * rad[c]))
        else:
            col, lw = "0.55", 0.6
        ax.plot(u(P), P[:, 2], c=col, lw=lw, solid_capstyle="round")
    ln = lab.get("line")
    if ln:
        ax.axhline(lab["crotch_m"], c="k", lw=1.0)
    ax.axhline(g["crotch_height_m"], c="k", lw=1.0, ls="--")
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(min(0, sub[:, 2].min()), zmax); ax.set_aspect("equal")
    ax.set_xticks([]); ax.tick_params(labelsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-page", type=int, default=8)
    ap.add_argument("--all", action="store_true", help="also draw the trees where the counts agree")
    ap.add_argument("--zmax", type=float, default=2.6)
    args = ap.parse_args()
    labels = json.loads((ROOT / "reviews" / "crotch_labels.json").read_text())
    rows = []
    for t, l in labels.items():
        if l.get("reject") or l.get("n_scaffolds") is None or not (tree_dir(t) / "06_qsm_graph.json").exists():
            continue
        g = json.loads((tree_dir(t) / "06_qsm_graph.json").read_text())
        rows.append((t, l, g, g["n_scaffolds"] - l["n_scaffolds"]))
    agree = sum(r[3] == 0 for r in rows)
    print(f"{len(rows)} labelled trees: agree {agree}, pipeline too few {sum(r[3] < 0 for r in rows)}, "
          f"too many {sum(r[3] > 0 for r in rows)}")
    rows.sort(key=lambda r: (r[3] == 0, r[3] > 0, r[0]))
    if not args.all:
        rows = [r for r in rows if r[3] != 0]
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("scaffolds_*.png"):
        old.unlink()
    for k in range(0, len(rows), args.per_page):
        page = rows[k:k + args.per_page]
        cols = 4                                              # 2 trees per row, 2 views each
        nrow = (len(page) + 1) // 2
        fig, axs = plt.subplots(nrow, cols, figsize=(4.2 * cols, 4.6 * nrow), squeeze=False)
        for ax in axs.ravel():
            ax.axis("off")
        for j, (t, l, g, diff) in enumerate(page):
            az = (l.get("line") or {}).get("azimuth_deg", 0)
            for v, a in enumerate((az, az + 90)):
                ax = axs[j // 2, 2 * (j % 2) + v]; ax.axis("on")
                draw(ax, t, l, g, a, args.zmax)
                if v == 0:
                    verdict = "OK" if diff == 0 else ("pipeline too FEW" if diff < 0 else "pipeline too MANY")
                    ax.set_title(f"{t}: you {l['n_scaffolds']}{' (near split)' if l.get('near_split') else ''}"
                                 f" | pipeline {g['n_scaffolds']}  [{verdict}]", loc="left", fontsize=10,
                                 color="k" if diff == 0 else "#b00020")
                else:
                    ax.set_title(f"+90 deg", loc="left", fontsize=9, color="0.4")
        fig.text(0.01, 0.005, "brown = trunk; colours = each counted scaffold with all its wood; thin grey = other wood; "
                 "solid line = your crotch, dashed = pipeline's crotch", fontsize=9)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        f = OUT / f"scaffolds_{k // args.per_page + 1}.png"
        fig.savefig(f, dpi=90); plt.close(fig)
        print("wrote", f)


if __name__ == "__main__":
    main()
