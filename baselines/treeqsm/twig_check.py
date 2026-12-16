"""Do the extra thin cylinders of TreeQSM follow real points? Close-up figure + point support.

    python baselines/treeqsm/twig_check.py [--trees MIR1_T08 ...] [--fig-dir work/treeqsm/figs]

Point support of a cylinder = share of samples along its axis (every 1 cm) that have at least one
scan point within radius + 1.5 cm. A cylinder with support 0 is not backed by any point (bridged
or invented); 1 means points along its whole length. Reported for thin wood (< 1.2 cm diameter)
and the rest, for both models. Also: the share of the cloud's points within 2 cm of each model's
surface (how much of the scan each model explains).
The figure shows a 1 m window of the crown (side view, a 0.5 m deep slab): points in grey, the
model on top, thin cylinders in orange.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pipeline_paths import tree_dir  # noqa: E402  (given trees live in work/given/)

ROOT = Path(__file__).resolve().parents[2]
THIN_R = 0.006          # radius: < 1.2 cm diameter
TOL = 0.015
AZIM = np.radians(-60)
DEFAULT_TREES = ["MIR1_T07", "MIR1_T08", "MIR2_T086", "MIR2_T133", "MIR3_T48", "MIR3_T59"]


def segments(t):
    o = pd.read_csv(tree_dir(t) / "06_qsm_cylinders.csv")
    ours = (o[["x0", "y0", "z0"]].to_numpy(), o[["x1", "y1", "z1"]].to_numpy(),
            0.5 * (o.radius_start_m + o.radius_end_m).to_numpy())
    f = ROOT / "work" / "treeqsm" / t / "treeqsm_cylinders.csv"
    if not f.exists():                                       # MATLAB TreeQSM was only run on 6 trees
        return ours, None
    q = pd.read_csv(f)
    s = q[["sx", "sy", "sz"]].to_numpy()
    tq = (s, s + q[["ax", "ay", "az"]].to_numpy() * q[["length_m"]].to_numpy(), q.radius_m.to_numpy())
    return ours, tq


def support(seg, tree):
    a, b, r = seg
    out = np.zeros(len(a))
    for i in range(len(a)):
        n = max(2, int(np.linalg.norm(b[i] - a[i]) / 0.01) + 1)
        pts = a[i] + np.linspace(0, 1, n)[:, None] * (b[i] - a[i])
        out[i] = np.mean([len(h) > 0 for h in tree.query_ball_point(pts, r[i] + TOL)])
    return out


def explained(seg, cloud):
    """Share of cloud points within 2 cm of the model surface (distance to the nearest axis sample minus radius)."""
    a, b, r = seg
    samples, rad = [], []
    for i in range(len(a)):
        n = max(2, int(np.linalg.norm(b[i] - a[i]) / 0.01) + 1)
        samples.append(a[i] + np.linspace(0, 1, n)[:, None] * (b[i] - a[i])); rad.append(np.full(n, r[i]))
    samples, rad = np.vstack(samples), np.concatenate(rad)
    d, j = cKDTree(samples).query(cloud, k=8)
    return float(np.mean(np.min(np.abs(d - rad[j]), axis=1) <= 0.02))


def uv(p):
    return p[..., 0] * np.cos(AZIM) + p[..., 1] * np.sin(AZIM), p[..., 2], -p[..., 0] * np.sin(AZIM) + p[..., 1] * np.cos(AZIM)


def window(tq, ours):
    """1 x 1 m side-view window with the most TreeQSM thin length (the place where the models differ most)."""
    a, b, r = tq
    u, z, _ = uv(0.5 * (a + b)); L = np.linalg.norm(b - a, axis=1); thin = r < THIN_R
    best, arg = -1, None
    for u0 in np.arange(u.min(), u.max() - 1, 0.1):
        for z0 in np.arange(1.0, z.max() - 1, 0.1):
            m = thin & (u >= u0) & (u < u0 + 1) & (z >= z0) & (z < z0 + 1)
            if L[m].sum() > best:
                best, arg = L[m].sum(), (u0, z0)
    return arg


def draw(ax, seg, cloud, win, title):
    u0, z0 = win
    cu, cz, cw = uv(cloud)
    # depth slab: centred on the median depth of the points in the window
    inwin = (cu >= u0) & (cu < u0 + 1) & (cz >= z0) & (cz < z0 + 1)
    w0 = np.median(cw[inwin]); slab = np.abs(cw - w0) < 0.25
    m = inwin & slab
    ax.scatter(cu[m], cz[m], s=1.2, c="0.62", lw=0, zorder=1)
    a, b, r = seg
    ua, za, wa = uv(a); ub, zb, wb = uv(b)
    keep = (np.abs(0.5 * (wa + wb) - w0) < 0.25)
    for i in np.where(keep)[0]:
        thin = r[i] < THIN_R
        ax.plot([ua[i], ub[i]], [za[i], zb[i]], color="#ff7f0e" if thin else "#2e86ab",
                lw=1.4 if thin else max(1.6, 220 * r[i]), alpha=0.9, solid_capstyle="round", zorder=2)
    ax.set_xlim(u0, u0 + 1); ax.set_ylim(z0, z0 + 1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, loc="left", fontsize=11)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", nargs="+", default=DEFAULT_TREES)
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "work" / "treeqsm" / "figs")
    args = ap.parse_args()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = []
    for t in args.trees:
        cloud = np.asarray(o3d.io.read_point_cloud(str(tree_dir(t) / "01_clean.ply")).points)
        kd = cKDTree(cloud)
        ours, tq = segments(t)
        row = {"tree": t, "points": len(cloud)}
        for name, seg in (("ours", ours), ("tq", tq)):
            s = support(seg, kd); L = np.linalg.norm(seg[1] - seg[0], axis=1); thin = seg[2] < THIN_R
            row[f"{name}_thin_len_m"] = round(float(L[thin].sum()), 1)
            row[f"{name}_thin_support"] = round(float(np.average(s[thin], weights=L[thin])), 2) if thin.any() else np.nan
            row[f"{name}_thin_len_unsupported_m"] = round(float(L[thin & (s < 0.5)].sum()), 1)
            row[f"{name}_rest_support"] = round(float(np.average(s[~thin], weights=L[~thin])), 2)
            row[f"{name}_cloud_explained"] = round(explained(seg, cloud), 2)
        rows.append(row)
        win = window(tq, ours)
        fig, axs = plt.subplots(1, 3, figsize=(13, 4.8))
        draw(axs[0], (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)), cloud, win, "(a) scan points")
        draw(axs[1], ours, cloud, win, "(b) ours")
        draw(axs[2], tq, cloud, win, "(c) TreeQSM")
        fig.legend([Line2D([], [], color="0.62", marker="o", ls="", ms=4), Line2D([], [], color="#2e86ab", lw=3),
                    Line2D([], [], color="#ff7f0e", lw=2)],
                   ["scan points (0.5 m deep slice)", "wood ≥ 1.2 cm diameter", "twigs < 1.2 cm"],
                   loc="lower center", ncol=3, frameon=False, fontsize=10)
        fig.suptitle(f"{t}: 1 m × 1 m window of the crown where the two models differ most", x=0.01, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, 0.07, 1, 0.95)); args.fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.fig_dir / f"twigs_{t.lower()}.png", dpi=170); plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "work" / "treeqsm" / "twig_support.csv", index=False)
    with pd.option_context("display.width", 200):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
