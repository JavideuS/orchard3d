"""See the hanging wood the validator reports: skeleton over the cloud, hanging parts in red.

    python evaluation/hanging_figs.py [--trees MIR2_T134 ...] [--top 12]

Hanging part = a part of the stage-2 skeleton (02_skeleton.json) reached from above through a scan
gap, so it hangs below the node it is attached to (validate_trees.hanging: more than HANG_DROP_M
below, HANG_MIN_SHARE of the wood, mostly below its attachment). Without --trees: the --top trees
with the largest hanging_share in their validation.json. Two side views (x-z, y-z) per tree; the
red dot marks where each hanging part is attached. Writes work/figs/hanging/<tree>.png.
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
from pipeline_paths import all_plots, plot_trees, tree_dir  # noqa: E402
import validate_trees as vt  # noqa: E402

OUT = ROOT / "work" / "figs" / "hanging"


def hanging_nodes(nodes):
    """Node ids of the hanging parts and their attachment nodes (same rule as validate_trees.hanging)."""
    xyz = np.array([n["xyz"] for n in nodes]); par = np.array([n["parent"] for n in nodes])
    kids = [[] for _ in nodes]
    for c, p in enumerate(par):
        if p >= 0:
            kids[p].append(c)
    root = int(np.where(par < 0)[0][0]); order, stack = [], [root]
    while stack:
        n = stack.pop(); order.append(n); stack.extend(kids[n])
    low = xyz[:, 2].copy(); ln = np.zeros(len(nodes))
    for n in reversed(order):
        for c in kids[n]:
            low[n] = min(low[n], low[c]); ln[n] += ln[c] + np.linalg.norm(xyz[c] - xyz[n])
    total = max(ln[root], 1e-9); inside = np.zeros(len(nodes), bool); attach = []
    for c in order:
        p = par[c]
        if p < 0 or inside[c]:
            continue
        if xyz[p][2] - low[c] > vt.HANG_DROP_M and (ln[c] + np.linalg.norm(xyz[c] - xyz[p])) / total >= vt.HANG_MIN_SHARE:
            sub, stack = [], [c]
            while stack:
                n = stack.pop(); sub.append(n); stack.extend(kids[n])
            seg = np.array([np.linalg.norm(xyz[n] - xyz[par[n]]) for n in sub])
            mid = np.array([0.5 * (xyz[n][2] + xyz[par[n]][2]) for n in sub])
            if seg.sum() > 0 and seg[mid < xyz[p][2]].sum() >= vt.HANG_BELOW_SHARE * seg.sum():
                inside[sub] = True; attach.append(p)
    return inside, attach, xyz, par


def draw(t):
    w = tree_dir(t)
    nodes = json.loads((w / "02_skeleton.json").read_text())["nodes"]
    hang, attach, xyz, par = hanging_nodes(nodes)
    cloud = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points)
    cloud = cloud[np.random.default_rng(0).choice(len(cloud), min(len(cloud), 40000), replace=False)]
    v = json.loads((w / "validation.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(13, 7.5))
    for ax, (i, lab) in zip(axs, ((0, "x-z"), (1, "y-z"))):
        ax.scatter(cloud[:, i], cloud[:, 2], s=0.6, c="0.8", lw=0, rasterized=True)
        for c in np.where(par >= 0)[0]:
            p = par[c]
            ax.plot(xyz[[p, c], i], xyz[[p, c], 2], c="#d62728" if hang[c] else "#2e4057", lw=1.8 if hang[c] else 0.9)
        for a in attach:
            ax.plot(xyz[a, i], xyz[a, 2], "o", c="#d62728", ms=7, mec="k")
        ax.set_aspect("equal"); ax.set_title(lab, fontsize=10); ax.tick_params(labelsize=7)
    m = v["metrics"]
    fig.suptitle(f"{t} ({v['verdict']}): {100 * m.get('hanging_share', 0):.0f}% of the wood hangs (red), "
                 f"{m.get('hanging_parts', 0)} part(s), deepest {m.get('hanging_max_drop_m', 0)} m, "
                 f"{m.get('hanging_short_gap', 0)} with a short gap (<= {vt.HANG_SHORT_GAP_M} m); dot = where it is attached",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{t}.png", dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", nargs="+")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()
    trees = args.trees
    if not trees:
        cand = []
        for t in [t for p in all_plots() for t in plot_trees(p)]:
            f = tree_dir(t) / "validation.json"
            if f.exists():
                cand.append((json.loads(f.read_text())["metrics"].get("hanging_share", 0), t))
        trees = [t for s, t in sorted(cand, reverse=True)[: args.top] if s > 0]
    for t in trees:
        draw(t); print("wrote", OUT / f"{t}.png", flush=True)


if __name__ == "__main__":
    main()
