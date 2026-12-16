"""Tube meshes of both QSMs (ours, TreeQSM), coloured by branch order with OUR rule, for viewing.

    python baselines/treeqsm/export_meshes.py [--trees MIR1_T08 ...]

Writes work/treeqsm/<tree>/mesh_ours.{obj,ply} and mesh_treeqsm.{obj,ply}: one 10-sided tube per
cylinder, with vertex colours (OBJ "v x y z r g b", read by MeshLab / CloudCompare; PLY for Blender).
Same local frame (metres, base at the origin, z up) for both, so they overlay exactly.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pipeline_paths import tree_dir  # noqa: E402  (given trees live in work/given/)
import compare  # noqa: E402  (also loads 06_qsm: label + ORDER_COLOURS)

ROOT = compare.ROOT
SIDES = 10
COLOURS = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in compare.qsm.ORDER_COLOURS])


def tubes(a, b, r0, r1, order):
    V, C, F = [], [], []
    ang = np.linspace(0, 2 * np.pi, SIDES, endpoint=False)
    for i in range(len(a)):
        d = b[i] - a[i]; L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        d /= L
        u = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0]); u /= np.linalg.norm(u)
        v = np.cross(d, u)
        ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
        base = len(V) * 0 + sum(len(x) for x in V)
        V.append(np.vstack([a[i] + r0[i] * ring, b[i] + r1[i] * ring]))
        C.append(np.repeat(COLOURS[min(int(order[i]), len(COLOURS) - 1)][None], 2 * SIDES, axis=0))
        for k in range(SIDES):
            k2 = (k + 1) % SIDES
            F += [(base + k, base + k2, base + SIDES + k2), (base + k, base + SIDES + k2, base + SIDES + k)]
    return np.vstack(V), np.vstack(C), np.array(F)


def write(stem, V, C, F):
    with open(f"{stem}.obj", "w") as f:
        for p, c in zip(V, C):
            f.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\n")
        for t in F + 1:
            f.write(f"f {t[0]} {t[1]} {t[2]}\n")
    with open(f"{stem}.ply", "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n")
        for p, c in zip(V, (255 * C).astype(int)):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
        for t in F:
            f.write(f"3 {t[0]} {t[1]} {t[2]}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", nargs="+")
    args = ap.parse_args()
    dirs = sorted(p.parent for p in (ROOT / "work" / "treeqsm").glob("*/treeqsm_cylinders.csv"))
    for d in dirs:
        t = d.name
        if args.trees and t not in args.trees:
            continue
        o = pd.read_csv(tree_dir(t) / "06_qsm_cylinders.csv")
        V, C, F = tubes(o[["x0", "y0", "z0"]].to_numpy(), o[["x1", "y1", "z1"]].to_numpy(),
                        o.radius_start_m.to_numpy(), o.radius_end_m.to_numpy(), o.order.to_numpy())
        write(d / "mesh_ours", V, C, F)
        _, _, cyl, _ = compare.treeqsm_metrics(d)
        s = cyl[["sx", "sy", "sz"]].to_numpy(); e = s + cyl[["ax", "ay", "az"]].to_numpy() * cyl[["length_m"]].to_numpy()
        r = cyl.radius_m.to_numpy()
        V2, C2, F2 = tubes(s, e, r, r, cyl.our_order.to_numpy())
        write(d / "mesh_treeqsm", V2, C2, F2)
        print(f"{t}: ours {len(F)} triangles, TreeQSM {len(F2)} triangles")


if __name__ == "__main__":
    main()
