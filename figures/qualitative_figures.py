"""Render FitTree-style qualitative rows for selected trees.

Each row shows the cleaned input, our skeleton on the input, our stage-7 QSM
on the input, and the input coloured by its distance to the QSM cylinders.
All panels use one orthographic camera per tree.

    python figures/qualitative_figures.py [--trees MIR1_T08 MIR2_T133 MIR3_T59]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT.parent / "figures"
DEFAULT_TREES = ["MIR1_T08", "MIR2_T133", "MIR3_T59"]
MAX_CLOUD_POINTS = 35_000
SEED = 2609
ORDER_COLOURS = ["#56351e", "#c74b5b", "#3285a8", "#3e9b68", "#e2a543", "#8064a2"]
ERROR_COLOURS = ["#2166ac", "#67a9cf", "#fdae61", "#d73027"]


def tree_dir(tree):
    return ROOT / "work" / tree.split("_")[0] / "trees" / tree


def read_ply(path):
    with path.open("rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Invalid PLY header: {path}")
            header.append(line.decode("ascii", "replace").strip())
            if header[-1] == "end_header":
                break
        count = int(next(x for x in header if x.startswith("element vertex ")).split()[-1])
        props = [x.split()[1:] for x in header if x.startswith("property ")]
        types = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
                 "uchar": "u1", "uint8": "u1"}
        dtype = np.dtype([(name, types[typ]) for typ, name in props])
        data = np.fromfile(f, dtype=dtype, count=count)
    xyz = np.column_stack([data[k] for k in ("x", "y", "z")]).astype(np.float32)
    if all(k in data.dtype.names for k in ("red", "green", "blue")):
        rgb = np.column_stack([data[k] for k in ("red", "green", "blue")]).astype(np.float32)
        rgb /= 65535.0 if rgb.max() > 255 else 255.0
        rgb = np.clip(rgb, 0, 1)
    else:
        rgb = np.full((len(xyz), 3), 0.53, dtype=np.float32)
    return xyz, rgb


def read_cylinders(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    starts = np.array([[float(r[k]) for k in ("x0", "y0", "z0")] for r in rows])
    ends = np.array([[float(r[k]) for k in ("x1", "y1", "z1")] for r in rows])
    radii = np.array([0.5 * (float(r["radius_start_m"]) + float(r["radius_end_m"])) for r in rows])
    orders = np.array([int(float(r["order"])) for r in rows])
    return starts, ends, radii, orders


def sample_indices(n, limit, seed):
    if n <= limit:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, limit, replace=False)


def distance_to_cylinder_solids(points, starts, ends, radii):
    """Minimum outside distance to the union of finite capped cylinders, in metres."""
    axis = ends - starts
    lens2 = np.maximum(np.einsum("ij,ij->i", axis, axis), 1e-12)
    out = np.empty(len(points), dtype=np.float32)
    for lo in range(0, len(points), 256):
        p = points[lo:lo + 256]
        rel = p[:, None, :] - starts[None, :, :]
        t = np.clip(np.einsum("pci,ci->pc", rel, axis) / lens2[None, :], 0, 1)
        delta = rel - t[:, :, None] * axis[None, :, :]
        axis_distance = np.sqrt(np.einsum("pci,pci->pc", delta, delta))
        # A zero residual means the scan point lies inside any modeled cylinder.
        out[lo:lo + len(p)] = np.maximum(axis_distance - radii[None, :], 0).min(axis=1)
    return out


def draw_cloud(ax, xyz, rgb, indices, colour=None, size=0.45):
    c = rgb[indices] if colour is None else colour
    ax.scatter(*xyz[indices].T, c=c, s=size, linewidths=0, alpha=0.82, depthshade=False, rasterized=True)


def setup_axis(ax, xyz):
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    span = hi - lo
    pad = span.max() * 0.035
    mid = (lo + hi) / 2
    ax.set_xlim(mid[0] - span.max()/2 - pad, mid[0] + span.max()/2 + pad)
    ax.set_ylim(mid[1] - span.max()/2 - pad, mid[1] + span.max()/2 + pad)
    ax.set_zlim(lo[2] - pad, hi[2] + pad)
    ax.set_box_aspect((1, 1, max(span[2] / span.max(), 0.3)))
    ax.set_proj_type("ortho")
    ax.view_init(elev=21, azim=-58)
    ax.set_axis_off()


def render_tree(tree, outdir):
    d = tree_dir(tree)
    xyz, rgb = read_ply(d / "01_clean.ply")
    sk = json.loads((d / "02_skeleton.json").read_text())["nodes"]
    cyl_path = d / "06_qsm_cylinders.csv"
    starts, ends, radii, orders = read_cylinders(cyl_path)
    rng_indices = sample_indices(len(xyz), MAX_CLOUD_POINTS, SEED)
    # Keep the displayed input and residual panels point-for-point identical.
    error_indices = rng_indices
    err = distance_to_cylinder_solids(xyz[error_indices], starts, ends, radii)

    fig = plt.figure(figsize=(16, 5.2), facecolor="white")
    axes = [fig.add_subplot(1, 4, i + 1, projection="3d") for i in range(4)]
    titles = ["Input cloud", "Our skeleton on cloud", "Our stage-7 QSM on cloud", "Cloud-to-QSM residual"]
    for ax, title in zip(axes, titles):
        setup_axis(ax, xyz)
        ax.set_title(title, fontsize=11, pad=2)

    draw_cloud(axes[0], xyz, rgb, rng_indices)
    draw_cloud(axes[1], xyz, rgb, rng_indices, size=0.38)
    sx = np.array([n["xyz"] for n in sk]); par = np.array([n["parent"] for n in sk], dtype=int)
    sr = np.array([n.get("radius", 0.01) for n in sk])
    for c, p in enumerate(par):
        if p >= 0:
            axes[1].plot(*np.array([sx[p], sx[c]]).T, color="#3d281b",
                         linewidth=max(0.45, min(5.5, sr[c] * 60)), alpha=0.96)

    # Pale scan points keep the input visible; cylinders use the orchard order colours.
    pale = np.tile([0.72, 0.72, 0.72], (len(rng_indices), 1))
    draw_cloud(axes[2], xyz, rgb, rng_indices, colour=pale, size=0.34)
    for a, b, r, order in zip(starts, ends, radii, orders):
        col = ORDER_COLOURS[min(max(order, 0), len(ORDER_COLOURS) - 1)]
        axes[2].plot(*np.array([a, b]).T, color=col, linewidth=max(0.45, min(5.5, r * 60)), alpha=0.96)

    boundaries = [0, 0.02, 0.05, 0.10, max(float(err.max()), 0.100001)]
    cmap = ListedColormap(ERROR_COLOURS)
    norm = BoundaryNorm(boundaries, cmap.N, clip=True)
    draw_cloud(axes[3], xyz, rgb, error_indices, colour=cmap(norm(err)), size=0.46)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(mappable, ax=axes[3], fraction=0.045, pad=0.01, ticks=[0.01, 0.035, 0.075, 0.100])
    cb.ax.set_yticklabels(["0--2", "2--5", "5--10", ">10 cm"])
    cb.ax.tick_params(labelsize=8, length=0)
    fig.suptitle(f"{tree}  |  {len(xyz):,} input points  |  QSM cylinders: {len(starts):,}",
                 x=0.04, ha="left", fontsize=12, y=0.99)
    order_handles = [Line2D([0], [0], color=c, lw=2.5, label=label)
                     for c, label in zip(ORDER_COLOURS[:5], ["trunk", "order 1", "order 2", "order 3", "order 4+"])]
    fig.legend(handles=order_handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.50, 0.005), fontsize=8, handlelength=1.5, columnspacing=1.2)
    fig.subplots_adjust(left=0.005, right=0.965, top=0.90, bottom=0.07, wspace=0.015)
    path = outdir / f"qual_{tree}.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trees", nargs="+", default=DEFAULT_TREES)
    ap.add_argument("--out", type=Path, default=FIGURES)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for tree in args.trees:
        render_tree(tree, args.out)


if __name__ == "__main__":
    main()
