"""Before / after images for a stage-2 change (made for the gravity links), tree by tree.

    python tools/gravity_figs.py <candidate_dir> [--min-change 0.03] [--still 10]

<candidate_dir>/<tree>/ holds a rerun of stages 2, 2b, 6 (02_skeleton.json, 06_qsm_graph.json); the
current pipeline output (work/) is "now". Per tree, rows = now / candidate, columns = two side views
(x-z, y-z) over the cloud in light grey:
    trunk brown; each counted scaffold with all its wood in its own colour; other wood dark grey;
    hanging wood (validate_trees rule, on 02_skeleton.json) drawn over it in thick red, dot = attachment.
Trees drawn and their file prefix in work/figs/gravity/:
    1_scaffolds_<tree>  scaffold count changed
    2_fixed_<tree>      hanging share fell by at least --min-change and is now below 5 %
    3_partly_<tree>     fell by at least --min-change but still >= 5 %
    4_worse_<tree>      rose by at least --min-change
    5_still_<tree>      unchanged, the --still largest hanging shares (what the change does not reach)
and writes summary.csv there.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import open3d as o3d

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "tools"))
from pipeline_paths import all_plots, plot_trees, tree_dir  # noqa: E402
import validate_trees as vt  # noqa: E402
from hanging_figs import hanging_nodes  # noqa: E402
from scaffold_gallery import SCAF_COLOURS, scaffold_of_nodes  # noqa: E402

OUT = ROOT / "work" / "figs" / "gravity"


def panel(ax, cloud, d, i):
    g = json.loads((d / "06_qsm_graph.json").read_text())
    N = g["nodes"]; xyz = np.array([n["xyz"] for n in N]); par = np.array([n["parent"] for n in N])
    order = np.array([n["order"] for n in N]); sc = scaffold_of_nodes(g)
    ax.scatter(cloud[:, i], cloud[:, 2], s=0.5, c="0.83", lw=0, rasterized=True)
    for c in np.where(par >= 0)[0]:
        p = par[c]
        if order[c] == 0:
            col, lw = "#5b3a1e", 3.0
        elif sc[c] >= 0:
            col, lw = SCAF_COLOURS[sc[c] % len(SCAF_COLOURS)], 1.4
        else:
            col, lw = "0.35", 0.7
        ax.plot(xyz[[p, c], i], xyz[[p, c], 2], c=col, lw=lw, solid_capstyle="round")
    hang, attach, hx, hp = hanging_nodes(json.loads((d / "02_skeleton.json").read_text())["nodes"])
    for c in np.where(hang)[0]:
        ax.plot(hx[[hp[c], c], i], hx[[hp[c], c], 2], c="#d62728", lw=2.6, alpha=0.75)
    for a in attach:
        ax.plot(hx[a, i], hx[a, 2], "o", c="#d62728", ms=7, mec="k")
    ax.axhline(g["crotch_height_m"], c="k", lw=0.8, ls="--")
    ax.set_aspect("equal"); ax.tick_params(labelsize=7)
    return g["n_scaffolds"]


def draw(t, cand, info, label, f):
    w = tree_dir(t)
    cloud = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points)
    cloud = cloud[np.random.default_rng(0).choice(len(cloud), min(len(cloud), 40000), replace=False)]
    fig, axs = plt.subplots(2, 2, figsize=(13, 13))
    for r, (name, d, h) in enumerate((("NOW", w, info["hang_now"]), ("GRAVITY", cand / t, info["hang_new"]))):
        for c, (i, view) in enumerate(((0, "x-z"), (1, "y-z"))):
            n = panel(axs[r, c], cloud, d, i)
            axs[r, c].set_title(f"{name} ({view}): {100 * h:.0f}% hanging, {n} scaffolds", loc="left",
                                fontsize=11, fontweight="bold" if c == 0 else "normal")
    lab = f" | your label: {label} scaffolds" if label is not None else ""
    fig.suptitle(f"{t} ({info['verdict']}){lab}", fontsize=13)
    fig.text(0.01, 0.005, "brown = trunk; colours = counted scaffolds with all their wood; dark grey = other wood; "
             "thick red = hanging wood (dot = attachment); dashed = pipeline crotch", fontsize=9)
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    fig.savefig(f, dpi=80); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--min-change", type=float, default=0.03)
    ap.add_argument("--still", type=int, default=10)
    args = ap.parse_args()
    labels = json.loads((ROOT / "reviews" / "crotch_labels.json").read_text())
    rows = []
    for t in [t for p in all_plots() for t in plot_trees(p)]:
        d = args.candidate / t
        if not (d / "06_qsm_graph.json").exists():
            continue
        w = tree_dir(t)
        hn = vt.hanging_of_nodes(json.loads((w / "02_skeleton.json").read_text())["nodes"])["hanging_share"]
        hg = vt.hanging_of_nodes(json.loads((d / "02_skeleton.json").read_text())["nodes"])["hanging_share"]
        sn = json.loads((w / "06_qsm_graph.json").read_text())["n_scaffolds"]
        sg = json.loads((d / "06_qsm_graph.json").read_text())["n_scaffolds"]
        l = labels.get(t, {})
        rows.append({"tree": t, "verdict": json.loads((w / "validation.json").read_text())["verdict"],
                     "hang_now": hn, "hang_new": hg, "scaf_now": sn, "scaf_new": sg,
                     "label": None if l.get("reject") else l.get("n_scaffolds")})
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()
    with open(OUT / "summary.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    todo = []
    for r in rows:
        dh = r["hang_new"] - r["hang_now"]
        if r["scaf_new"] != r["scaf_now"]:
            todo.append(("1_scaffolds", r))
        elif dh <= -args.min_change:
            todo.append(("2_fixed" if r["hang_new"] < 0.05 else "3_partly", r))
        elif dh >= args.min_change:
            todo.append(("4_worse", r))
    still = sorted((r for r in rows if abs(r["hang_new"] - r["hang_now"]) < args.min_change and r["scaf_new"] == r["scaf_now"]
                    and r["hang_new"] >= 0.05), key=lambda r: -r["hang_new"])[: args.still]
    todo += [("5_still", r) for r in still]
    counts = {}
    for k, r in todo:
        counts[k] = counts.get(k, 0) + 1
        draw(r["tree"], args.candidate, r, r["label"], OUT / f"{k}_{r['tree']}.png")
    print(len(rows), "trees;", counts, "->", OUT)


if __name__ == "__main__":
    main()
