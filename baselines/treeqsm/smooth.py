"""Smooth TreeQSM's cylinders into continuous branches, and compare again with ours.

    python baselines/treeqsm/smooth.py [--trees MIR1_T07 ...] [--iters 1] [--attach-m 0.10]

TreeQSM looks blocky because every cylinder is a separate box: small kinks and gaps between
consecutive cylinders, radius steps, and child branches that start next to (not on) the parent.
Smoothing, per TreeQSM branch:
  1. polyline = start of the first cylinder, then the midpoint of each junction (end of cylinder
     i and start of i+1), then the end of the last one;
  2. attach: prepend the nearest point on the parent branch if it is within max(attach_m,
     3 x parent radius); farther pieces stay loose (no invented bridges);
  3. Laplacian smoothing of the inner points (lambda 0.5, `iters` passes, ends fixed; 1 by default: 3 passes drop the fit to the points, 90% -> 79% on MIR1_T07);
  4. radius: running median of 3, then non-increasing from base to tip, and at most the
     parent's radius at the attachment.
Our model gets the same continuous-tube drawing (its lineages from 06_qsm_graph.json, no extra
smoothing: stage 2b already smooths it), so the comparison is about geometry, not drawing.
Writes work/treeqsm/<tree>/mesh_{ours_tube,treeqsm_smooth}.{obj,ply}, adds the smoothed model to
work/treeqsm/smooth_summary.csv (length, volume, point support, share of cloud explained) and
renders figs/smooth_<tree>.png (ours | TreeQSM raw | TreeQSM smoothed).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from pipeline_paths import tree_dir  # noqa: E402  (given trees live in work/given/)
import compare  # noqa: E402
import export_meshes as em  # noqa: E402
import twig_check as tc  # noqa: E402

ROOT = compare.ROOT
W = ROOT / "work" / "treeqsm"


def _nearest_on_polyline(p, pts):
    best, bd = pts[0], np.inf
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a; t = np.clip(np.dot(p - a, d) / (np.dot(d, d) + 1e-12), 0, 1); q = a + t * d
        if np.linalg.norm(p - q) < bd:
            best, bd = q, np.linalg.norm(p - q)
    return best, bd


def treeqsm_branches(d, iters, attach_m):
    _, _, cyl, _ = compare.treeqsm_metrics(d)            # adds our_order to each cylinder
    br = pd.read_csv(d / "treeqsm_branches.csv")
    s = cyl[["sx", "sy", "sz"]].to_numpy(); e = s + cyl[["ax", "ay", "az"]].to_numpy() * cyl[["length_m"]].to_numpy()
    out = {}
    groups = dict(tuple(cyl.groupby("branch")))
    # parents first: by TreeQSM branch order (MATLAB also numbers parents before children, PyTLidar does not)
    for b in sorted(groups, key=lambda k: (int(groups[k]["order"].iloc[0]), k)):
        g = groups[b]
        g = g.sort_values("pos_in_branch"); i = g.index.to_numpy()
        pts = [s[i[0]]] + [0.5 * (e[i[k]] + s[i[k + 1]]) for k in range(len(i) - 1)] + [e[i[-1]]]
        rad = [g.radius_m.iloc[0]] + [0.5 * (g.radius_m.iloc[k] + g.radius_m.iloc[k + 1]) for k in range(len(i) - 1)] + [g.radius_m.iloc[-1]]
        orders = [g.our_order.iloc[0]] + list(g.our_order.to_numpy())
        pts, rad = np.array(pts), np.array(rad)
        par = int(br["parent"].iloc[b - 1]) if b - 1 < len(br) else 0
        attached = False
        if par > 0 and par in out:
            q, dist = _nearest_on_polyline(pts[0], out[par]["pts"])
            if dist <= max(attach_m, 3 * out[par]["rad"].max()):
                pts = np.vstack([q, pts]); rad = np.concatenate([[rad[0]], rad]); orders = [orders[0]] + orders
                attached = True
                rad = np.minimum(rad, out[par]["rad"].max())
        for _ in range(iters):                            # Laplacian, ends fixed
            if len(pts) > 2:
                pts[1:-1] = pts[1:-1] + 0.5 * (0.5 * (pts[:-2] + pts[2:]) - pts[1:-1])
        if len(rad) >= 3:
            rad = np.concatenate([[rad[0]], [np.median(rad[k - 1:k + 2]) for k in range(1, len(rad) - 1)], [rad[-1]]])
        rad = np.minimum.accumulate(rad)
        out[b] = {"pts": pts, "rad": rad, "order": np.array(orders), "attached": attached, "id": int(b), "parent": par}
    return list(out.values())


def our_branches(t, g=None):
    """Continuous lineages of a stage-6 graph: the tree's own 06_qsm_graph.json, or the graph dict g."""
    if g is None:
        g = json.loads((tree_dir(t) / "06_qsm_graph.json").read_text())
    nodes = {n["id"]: n for n in g["nodes"]}
    kids = {}
    for n in g["nodes"]:
        kids.setdefault(n["parent"], []).append(n["id"])
    out = []
    for b, start in enumerate(_lineage_starts(g)):
        chain = [start]
        while True:
            nxt = [c for c in kids.get(chain[-1], []) if nodes[c]["qsm_branch"] == b]
            if not nxt:
                break
            chain.append(nxt[0])
        p = nodes[start]["parent"]
        ids = ([p] if p >= 0 else []) + chain
        out.append({"pts": np.array([nodes[i]["xyz"] for i in ids]), "rad": np.array([nodes[i]["radius"] for i in ids]),
                    "order": np.array([nodes[chain[0]]["order"]] * (p >= 0) + [nodes[i]["order"] for i in chain]),
                    "attached": p >= 0})
    return out


def _lineage_starts(g):
    starts, nodes = {}, {n["id"]: n for n in g["nodes"]}
    for n in g["nodes"]:
        b = n["qsm_branch"]; p = n["parent"]
        if p < 0 or nodes[p]["qsm_branch"] != b:
            starts[b] = n["id"]
    return [starts[b] for b in sorted(starts)]


def tube_mesh(branches, sides=10):
    V, C, F = [], [], []
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    nv = 0
    for br in branches:
        P, R, O = br["pts"], br["rad"], br["order"]
        if len(P) < 2:
            continue
        T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        u = np.cross(T[0], [0, 0, 1.0] if abs(T[0][2]) < 0.9 else [1.0, 0, 0]); u /= np.linalg.norm(u)
        for k in range(len(P)):                          # parallel transport of the ring frame
            if k:
                u = u - np.dot(u, T[k]) * T[k]; u /= np.linalg.norm(u) + 1e-12
            v = np.cross(T[k], u)
            V.append(P[k] + R[k] * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v))
            C.append(np.repeat(em.COLOURS[min(int(O[k]), len(em.COLOURS) - 1)][None], sides, axis=0))
        for k in range(len(P) - 1):
            a0, b0 = nv + k * sides, nv + (k + 1) * sides
            for j in range(sides):
                j2 = (j + 1) % sides
                F += [(a0 + j, a0 + j2, b0 + j2), (a0 + j, b0 + j2, b0 + j)]
        nv += len(P) * sides
    return np.vstack(V), np.vstack(C), np.array(F)


def as_segments(branches):
    a, b, r = [], [], []
    for br in branches:
        for k in range(len(br["pts"]) - 1):
            a.append(br["pts"][k]); b.append(br["pts"][k + 1]); r.append(0.5 * (br["rad"][k] + br["rad"][k + 1]))
    return np.array(a), np.array(b), np.array(r)


def measures(seg, cloud, kd):
    a, b, r = seg
    L = np.linalg.norm(b - a, axis=1); s = tc.support(seg, kd); thin = r < tc.THIN_R
    return {"length_m": round(float(L.sum()), 1), "volume_l": round(float(1000 * np.sum(np.pi * r ** 2 * L)), 1),
            "thin_support": round(float(np.average(s[thin], weights=L[thin])), 2) if thin.any() else np.nan,
            "rest_support": round(float(np.average(s[~thin], weights=L[~thin])), 2),
            "cloud_explained": round(tc.explained(seg, cloud), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", nargs="+")
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--attach-m", type=float, default=0.10)
    args = ap.parse_args()
    rows = []
    for d in sorted(p.parent for p in W.glob("*/treeqsm_cylinders.csv")):
        t = d.name
        if args.trees and t not in args.trees:
            continue
        cloud = np.asarray(o3d.io.read_point_cloud(str(tree_dir(t) / "01_clean.ply")).points)
        kd = cKDTree(cloud)
        tq = treeqsm_branches(d, args.iters, args.attach_m)
        ours = our_branches(t)
        o_seg, t_seg = tc.segments(t)
        for name, br, seg in (("ours", ours, o_seg), ("treeqsm_raw", None, t_seg), ("treeqsm_smooth", tq, as_segments(tq))):
            rows.append({"tree": t, "model": name, **measures(seg, cloud, kd),
                         "loose_branches": int(sum(not b["attached"] for b in br)) - 1 if br else np.nan})
        em.write(d / "mesh_ours_tube", *tube_mesh(ours))
        em.write(d / "mesh_treeqsm_smooth", *tube_mesh(tq))
        out = W / "figs" / "mesh3d"
        for m in ("ours_tube", "treeqsm_smooth"):
            subprocess.run(["blender", "-b", "--factory-startup", "--python", str(ROOT / "figures" / "render_glb.py"), "--",
                            str(out / f"{t}_{m}.png"), str(d / f"mesh_{m}.ply"), "--size", "1600"],
                           check=True, capture_output=True)
        print(t, "done")
    df = pd.DataFrame(rows)
    df.to_csv(W / "smooth_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
