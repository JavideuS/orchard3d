"""Quality metric: how much each model improves on the raw cloud (docs/notes/quality_metric.md, metric v1).

    python evaluation/quality_metric.py [--trees MIR1_T07 ...] | --plot MIR2 | --all  [--methods ...] [--fig]

For every representation available for a tree, on the same clean cloud (01_clean.ply):
  raw              the scan points; pieces = raw-cloud fragments (validate_trees linking, voxel cloud)
  pytlidar         PyTLidar cylinders, raw (work/pytlidar/<tree>/, 43 trees): THE baseline (Dec 7: the
                   Python TreeQSM replaces MATLAB TreeQSM, which only ran on 6 trees)
  ours             stage 6 graph (06_qsm_graph.json)
  hybrid           our trunk + PyTLidar branches (work/hybrid/<tree>/hybrid_skeleton.json)
  optional (--methods): treeqsm (MATLAB, 6 trees), pytlidar_smooth (smooth.treeqsm_branches)
it computes
  A fidelity       coverage (share of points within SURF_TOL of the surface; twig_check.explained),
                   support (length-weighted; twig_check.support), invented wood = 1 - support, in m too
  B continuity     connected coverage (points explained by wood connected to the base), loose pieces
  C plausibility   bridges = stretches of model with no scan point along them (1 cm samples, the
                   support rule) longer than LINK_M, followed across segment ends, checked for length
                   (> BRIDGE_MAX), kink (> KINK_MAX from the wood before) and radius inversion
                   (> RADIUS_INV x the radius before); a failed bridge makes everything beyond it
                   joined badly, and so do hanging parts (validator rule) and U-turns (wood beyond a
                   point where it turns back on itself, shape_checks.uturns); radius inversion on all wood.
                   v1 (Dec 7, 2026): long bridges are counted (C2_long) but no longer make wood joined
                   badly (LONG_IS_FAULT): BRIDGE_MAX is the current rule's own reach, and the user's visual
                   check preferred long joins to the right limb (docs/notes/quality_metric.md "Shape checks")
  D fate           each scan point: joined well | joined badly | loose | dropped. PCC = joined well.
                   Split by the point's raw fragment: base piece, near (reachable from it in hops
                   <= BRIDGE_MAX), far (not: the deterministic ceiling). gain_pp - loss_pp = PCC - PCC_raw:
                   raw fragments joined well, minus base-piece points not followed or joined badly.
Every model is turned into the same node graph (nodes with parent; an edge is wood or a joint),
so all methods go through the same code. Writes work/metrics/quality/<tree>.json and summary.csv
(one row per tree x method); with --fig a fate figure per tree in work/metrics/quality/figs/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "baselines" / "treeqsm"))
from pipeline_paths import all_plots, plot_trees, tree_dir  # noqa: E402
import validate_trees as vt  # noqa: E402
import hanging_figs as hf  # noqa: E402
import twig_check as tc  # noqa: E402
import smooth  # noqa: E402
import shape_checks  # noqa: E402

SURF_TOL = 0.02        # twig_check.explained
SUPPORT_MIN = 0.5      # a segment with less point support is unsupported (twig_check: unsupported_len_m)
LINK_M = vt.LINK_M     # raw fragments, 3 x 40 mm voxel
JOIN_TOL = 0.02        # a model piece touches its parent within this (check_mesh.GAP_MM)
BRIDGE_MAX = 0.5       # 02_skeleton.GRAV_GAP_M: the longest gap the gravity links bridge
LONG_IS_FAULT = False  # v0: True (a bridge > BRIDGE_MAX made the wood beyond it joined badly)
KINK_MAX = 90.0        # degrees from the direction of the wood before the bridge
KINK_BEFORE_M = 0.2    # that direction: chord over this much wood before the bridge
RADIUS_INV = 1.2       # radius beyond a join > this x the radius before it = inversion
FATES = ["well", "bad", "loose", "dropped"]
OUT = ROOT / "work" / "metrics" / "quality"
METHODS = ["raw", "treeqsm", "pytlidar", "pytlidar_smooth", "ours", "hybrid"]
DEFAULT_METHODS = ["raw", "pytlidar", "ours", "hybrid"]


# ---------------------------------------------------------------- models as node graphs
# A model = xyz (N,3), par (N,) parent node or -1 (a root), er (N,) radius of the edge par -> node,
# wood (N,) the edge par -> node is wood (False: a root, or a joint linking a piece to its parent).
# Node 0 is the base root; other roots start loose pieces.

def graph_model(nodes):
    """06_qsm_graph / hybrid_skeleton nodes (one tree, edge radius = mean of its end radii, as hybrid.graph_segments;
    the first edge of a side branch takes the branch's own radius)."""
    idx = {n["id"]: i for i, n in enumerate(nodes)}
    xyz = np.array([n["xyz"] for n in nodes], float); rad = np.array([n["radius"] for n in nodes], float)
    par = np.array([idx[n["parent"]] if n["parent"] >= 0 else -1 for n in nodes])
    root = int(np.where(par < 0)[0][0])
    if root != 0:                                            # put the base first
        perm = np.r_[root, np.delete(np.arange(len(nodes)), root)]; inv = np.argsort(perm)
        xyz, rad, par = xyz[perm], rad[perm], np.where(par[perm] >= 0, inv[np.maximum(par[perm], 0)], -1)
    er = np.where(par >= 0, 0.5 * (rad + rad[np.maximum(par, 0)]), 0.0)
    side = side_starts(xyz, par)
    er[side] = rad[side]                     # a side branch starts at its own radius, not the fork's...
    inside = np.where(side, rad[np.maximum(par, 0)], 0.0)   # ...and its first fork radius of axis lies in the parent's wood
    return {"xyz": xyz, "par": par, "er": er, "wood": par >= 0, "inside_r": inside}


def side_starts(xyz, par):
    """Child nodes that start a side branch: at each fork every child but the one carrying the longest subtree
    (02b.split_branches' rule). Their first edge is the branch's own wood, so its radius is the child's."""
    kids = children(par); sub = np.zeros(len(par)); order = topdown(par, kids)
    for c in reversed(order):
        if par[c] >= 0:
            sub[par[c]] += sub[c] + np.linalg.norm(xyz[c] - xyz[par[c]])
    out = np.zeros(len(par), bool)
    for k in kids:
        if len(k) >= 2:
            out[k] = True; out[max(k, key=lambda c: sub[c] + np.linalg.norm(xyz[c] - xyz[par[c]]))] = False
    return out


def _seg_dist(p, a, b):
    d = b - a; t = np.clip(np.dot(p - a, d) / (np.dot(d, d) + 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * d))), t


def cylinder_model(csv):
    """TreeQSM / PyTLidar cylinders, raw. Node 2i = start of cylinder i, 2i+1 = its end (wood edge).
    A cylinder touches its parent when the two surfaces come within JOIN_TOL at its start (start-to-parent
    axis distance - both radii; check_mesh's rule for mesh pieces): it is joined to the parent's nearer
    end by a joint (not wood). Otherwise, and when it has no parent, it starts a loose piece."""
    q = pd.read_csv(csv)
    s = q[["sx", "sy", "sz"]].to_numpy(); e = s + q[["ax", "ay", "az"]].to_numpy() * q[["length_m"]].to_numpy()
    r = q["radius_m"].to_numpy(); p = q["parent"].to_numpy().astype(int) - 1; n = len(q)
    xyz = np.empty((2 * n, 3)); xyz[0::2], xyz[1::2] = s, e
    par = np.full(2 * n, -1); er = np.zeros(2 * n); wood = np.zeros(2 * n, bool)
    par[1::2] = np.arange(0, 2 * n, 2); er[1::2] = r; wood[1::2] = True
    gaps, attach = [], []
    for i in np.where(p >= 0)[0]:
        d, t = _seg_dist(s[i], s[p[i]], e[p[i]])
        gaps.append(d - r[p[i]] - r[i])
        if gaps[-1] <= JOIN_TOL:
            par[2 * i] = 2 * p[i] + (1 if t >= 0.5 else 0); er[2 * i] = r[i]
            attach.append((2 * i, 2 * p[i] + 1, t))
    return {"xyz": xyz, "par": par, "er": er, "wood": wood, "join_gaps": np.array(gaps), "attach": attach}


def shape_graph(M):
    """The model graph for the shape checks. Cylinder models: a child is joined to its parent's nearer end,
    which reads as the wood stepping back along the parent (a false U-turn); here it hangs from a node
    inserted where it starts along the parent's axis. The first len(M["par"]) nodes are M's own."""
    if not M.get("attach"):
        return M["xyz"], M["par"]
    xyz, par = list(M["xyz"]), M["par"].copy().tolist()
    by_edge = {}
    for c, end, t in M["attach"]:
        by_edge.setdefault(end, []).append((t, c))
    for end, lst in by_edge.items():
        a, b = M["xyz"][par[end]], M["xyz"][end]; prev = par[end]
        for t, c in sorted(lst):
            xyz.append(a + t * (b - a)); par.append(prev); prev = len(par) - 1; par[c] = prev
        par[end] = prev
    return np.array(xyz), np.array(par)


def smooth_model(branches):
    """smooth.treeqsm_branches output: each branch a polyline; an attached branch starts on its parent's
    polyline (joined by a joint to the parent's nearest vertex), a loose one starts a new piece."""
    xyz, par, er, wood, first = [], [], [], [], {}
    for k, br in enumerate(branches):
        P, R = br["pts"], br["rad"]; base = len(xyz)
        if k > 0 and br["attached"] and br["parent"] in first:
            pb, pn = first[br["parent"]]
            j = int(np.argmin(np.linalg.norm(pb["pts"] - P[0], axis=1)))
            par.append(pn + j); er.append(float(R[0]))
        else:
            par.append(-1); er.append(0.0)
        xyz.append(P[0]); wood.append(False)
        for i in range(1, len(P)):
            xyz.append(P[i]); par.append(base + i - 1); er.append(0.5 * (R[i - 1] + R[i])); wood.append(True)
        first[br["id"]] = (br, base)
    return {"xyz": np.array(xyz), "par": np.array(par), "er": np.array(er), "wood": np.array(wood)}


def load_models(t, methods):
    w = tree_dir(t); out = {}
    for m in methods:
        if m == "ours" and (w / "06_qsm_graph.json").exists():
            out[m] = graph_model(json.loads((w / "06_qsm_graph.json").read_text())["nodes"])
        elif m == "hybrid" and (ROOT / "work" / "hybrid" / t / "hybrid_skeleton.json").exists():
            out[m] = graph_model(json.loads((ROOT / "work" / "hybrid" / t / "hybrid_skeleton.json").read_text())["nodes"])
        elif m == "treeqsm" and (ROOT / "work" / "treeqsm" / t / "treeqsm_cylinders.csv").exists():
            out[m] = cylinder_model(ROOT / "work" / "treeqsm" / t / "treeqsm_cylinders.csv")
        elif m == "pytlidar" and (ROOT / "work" / "pytlidar" / t / "treeqsm_cylinders.csv").exists():
            out[m] = cylinder_model(ROOT / "work" / "pytlidar" / t / "treeqsm_cylinders.csv")
        elif m == "pytlidar_smooth" and (ROOT / "work" / "pytlidar" / t / "treeqsm_cylinders.csv").exists():
            out[m] = smooth_model(smooth.treeqsm_branches(ROOT / "work" / "pytlidar" / t, 1, 0.10))
    return out


# ---------------------------------------------------------------- raw cloud fragments

def fragments(vox):
    """Raw-cloud pieces: the graph of validate_trees.continuity (K_NEIGHBOURS nearest, edges <= LINK_M).
    The base piece is the one holding most of the 20 lowest points (the validator's main piece is the
    largest; they agree on the 6 comparison trees). Returns labels, base label, gap of each piece to it."""
    k = vt.K_NEIGHBOURS
    d, idx = cKDTree(vox).query(vox, k=k + 1)
    rows = np.repeat(np.arange(len(vox)), k); cols = idx[:, 1:].ravel(); keep = d[:, 1:].ravel() <= LINK_M
    _, lab = connected_components(coo_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])),
                                             shape=(len(vox), len(vox))), directed=False)
    base = int(np.bincount(lab[np.argsort(vox[:, 2])[:20]]).argmax())
    gap = np.full(lab.max() + 1, np.inf); gap[base] = 0.0
    other = lab != base
    if other.any():
        g, _ = cKDTree(vox[~other]).query(vox[other])
        np.minimum.at(gap, lab[other], g)
    return lab, base, gap, int(np.bincount(lab).argmax()) == base


REACH_HOPS = [0.12, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]   # bridge lengths at which the reach curve is reported


def reach_hop(vox, base_mask, k=30):
    """For every voxel point, the longest single gap on the best path to it from the base piece through
    the scan (minimax hop = largest edge on the path in the Euclidean minimum spanning tree). A method that
    bridges gaps up to h can reach, at best, the points with reach_hop <= h. Built on the k-nearest graph,
    with the nearest edge out of each remaining component added until the graph is connected."""
    from scipy.sparse.csgraph import minimum_spanning_tree
    n = len(vox); kd = cKDTree(vox)
    d, idx = kd.query(vox, k=min(k + 1, n))
    rows = np.repeat(np.arange(n), idx.shape[1] - 1); cols = idx[:, 1:].ravel(); w = np.maximum(d[:, 1:].ravel(), 1e-9)
    while True:
        g = coo_matrix((w, (rows, cols)), shape=(n, n))
        nc, comp = connected_components(g, directed=False)
        if nc == 1:
            break
        add_r, add_c, add_w = [], [], []
        for c in range(nc):                                  # nearest point outside each component
            m = comp == c
            dd, jj = cKDTree(vox[~m]).query(vox[m]); i = int(np.argmin(dd))
            add_r.append(np.flatnonzero(m)[i]); add_c.append(np.flatnonzero(~m)[jj[i]]); add_w.append(max(dd[i], 1e-9))
        rows, cols, w = np.r_[rows, add_r], np.r_[cols, add_c], np.r_[w, add_w]
    mst = minimum_spanning_tree(coo_matrix((w, (rows, cols)), shape=(n, n))).tocsr()
    mst = mst + mst.T
    hop = np.full(n, np.inf); start = np.flatnonzero(base_mask)
    hop[start] = 0.0; stack = list(start)
    while stack:                                             # widest path from the base piece
        u = stack.pop()
        for v, wv in zip(mst.indices[mst.indptr[u]:mst.indptr[u + 1]], mst.data[mst.indptr[u]:mst.indptr[u + 1]]):
            hv = max(hop[u], wv)
            if hv < hop[v]:
                hop[v] = hv; stack.append(v)
    return hop


# ---------------------------------------------------------------- the metric on one model

def children(par):
    kids = [[] for _ in par]
    for c, p in enumerate(par):
        if p >= 0:
            kids[p].append(c)
    return kids


def topdown(par, kids):
    order = []
    for r in np.where(par < 0)[0]:
        stack = [r]
        while stack:
            n = stack.pop(); order.append(n); stack.extend(kids[n])
    return order


def wood_before(xyz, par, wood, n, length):
    """Unit direction of the last `length` m of wood ending at node n (chord), or None at the base."""
    cur, acc = n, 0.0
    while par[cur] >= 0 and acc < length:
        if wood[cur]:
            acc += np.linalg.norm(xyz[cur] - xyz[par[cur]])
        cur = par[cur]
    v = xyz[n] - xyz[cur]
    return v / np.linalg.norm(v) if acc > 0 and np.linalg.norm(v) > 1e-9 else None


def analyse(M, cloud, kd):
    xyz, par, er, wood = M["xyz"], M["par"], M["er"], M["wood"]
    kids = children(par); order = topdown(par, kids)
    comp = np.full(len(par), -1)
    for n in order:
        comp[n] = n if par[n] < 0 else comp[par[n]]
    on_base = comp == 0
    ed = np.where(wood)[0]                                   # wood edges, by their end node
    a, b, r = xyz[par[ed]], xyz[ed], er[ed]
    L = np.linalg.norm(b - a, axis=1)
    # samples every 1 cm along each axis; a sample is hit when a scan point lies within radius + tc.TOL
    # (the rule of twig_check.support, so support below equals tc.support; hits also give the gaps)
    samples, owner, frac = [], [], []
    for i in range(len(ed)):
        k = max(2, int(L[i] / 0.01) + 1); f = np.linspace(0, 1, k)
        samples.append(a[i] + f[:, None] * (b[i] - a[i])); owner.append(np.full(k, i)); frac.append(f)
    samples, owner, frac = np.vstack(samples), np.concatenate(owner), np.concatenate(frac)
    rs = r[owner]
    if "inside_r" in M:                                      # graph models: a side branch's axis inside the parent
        ins = M["inside_r"][ed][owner]                       # is judged with the parent's radius (cylinder models
        rs = np.where((ins > 0) & (frac * L[owner] <= ins), ins, rs)   # start their branches at its surface)
    hit = kd.query(samples)[0] <= rs + tc.TOL
    starts = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
    sup = np.full(len(par), np.nan); sup[ed] = np.add.reduceat(hit, starts) / np.diff(np.r_[starts, len(owner)])
    supported = sup >= SUPPORT_MIN                           # nan (roots, joints) -> False

    # C: bridges = stretches of model with no hit, longer than LINK_M (a gap the raw cloud does not link),
    # followed along the tree across segment ends. Top-down per node: run = no-hit length open at the node,
    # rs = where it started, entry = the node before it (for the direction of the wood before).
    hits_of = np.split(hit, starts[1:]); frac_of = np.split(frac, starts[1:]); pos = {e: i for i, e in enumerate(ed)}
    run = np.zeros(len(par)); rs = xyz.copy(); entry = np.arange(len(par)); bridges = []
    bad = np.zeros(len(par), bool)
    hang, _, _, _ = hf.hanging_nodes([{"xyz": xyz[i].tolist(), "parent": int(par[i])} for i in range(len(par))])
    bad |= hang                                              # C1: hanging parts (validator rule)
    ut = shape_checks.uturn_summary(*shape_graph(M)); ut["beyond"] = ut["beyond"][:len(par)]
    bad |= ut["beyond"]                                      # C5: wood beyond a U-turn

    def bridge(n, start, end, length, e0):
        before = wood_before(xyz, par, wood, e0, KINK_BEFORE_M) if par[e0] >= 0 else np.array([0, 0, 1.0])
        chord = end - start
        ang = (float(np.degrees(np.arccos(np.clip(np.dot(before, chord) / (np.linalg.norm(chord) + 1e-12), -1, 1))))
               if before is not None and np.linalg.norm(chord) > 1e-6 else 0.0)
        e_in = e0 if wood[e0] else (pw[e0] if pw[e0] >= 0 else -1)
        ratio = float(er[n] / er[e_in]) if e_in >= 0 and er[e_in] > 0 else np.nan
        flags = {"long": bool(length > BRIDGE_MAX), "kink": bool(ang > KINK_MAX),
                 "radius": bool(ratio > RADIUS_INV) if np.isfinite(ratio) else False}
        bridges.append({"length_m": round(float(length), 3), "angle_deg": round(ang, 1),
                        "radius_ratio": round(ratio, 2) if np.isfinite(ratio) else None,
                        "z": round(float(end[2]), 2), **flags})
        return flags["kink"] or flags["radius"] or (LONG_IS_FAULT and flags["long"])

    pw = np.full(len(par), -1)                               # nearest wood edge at or above the base side
    for n in order:
        p = par[n]
        if p < 0:
            continue
        pw[n] = p if wood[p] else pw[p]
        bad[n] |= bad[p]
        run[n], rs[n], entry[n] = run[p], rs[p], entry[p]
        if not wood[n]:
            continue
        h, f = hits_of[pos[n]], frac_of[pos[n]]; Ln = np.linalg.norm(xyz[n] - xyz[p]); d = xyz[n] - xyz[p]
        if run[p] == 0:
            rs[n], entry[n] = xyz[p], p
        if not h.any():
            run[n] = run[p] + Ln; continue
        hi = np.flatnonzero(h)
        lead = run[p] + f[hi[0]] * Ln                        # the open run closes at the first hit
        if lead > LINK_M and on_base[n] and bridge(n, rs[n], xyz[p] + f[hi[0]] * d, lead, entry[n]):
            bad[n] = True                                    # it and everything beyond it (inherited)
        if len(hi) > 1:                                      # gaps between hits inside the segment
            g = np.diff(f[hi]) * Ln; j = int(np.argmax(g))
            if g[j] > LINK_M and on_base[n] and bridge(n, xyz[p] + f[hi[j]] * d, xyz[p] + f[hi[j + 1]] * d, g[j], p):
                bad[n] = True
        run[n] = (1 - f[hi[-1]]) * Ln                        # a run left open at the end of the segment
        rs[n], entry[n] = xyz[p] + f[hi[-1]] * d, n

    # fate of each wood edge
    rank = np.where(~on_base, 2, np.where(bad, 1, 0))       # 0 well, 1 bad, 2 loose
    # A1 + D: points within SURF_TOL of the surface of any wood edge (twig_check.explained, on the same
    # samples); each point takes the best fate among the edges that explain it
    d, j = cKDTree(samples).query(cloud, k=8)
    near = np.abs(d - r[owner[j]]) <= SURF_TOL
    fate = np.where(near, rank[ed[owner[j]]], 3).min(axis=1)

    # C4 on all wood: radius grows away from the base across a node (nearest wood edge before -> this one)
    inv = np.array([pw[n] >= 0 and er[pw[n]] > 0 and er[n] > RADIUS_INV * er[pw[n]] for n in ed])

    base_len = float(L[on_base[ed]].sum())
    loose_roots = [x for x in np.where(par < 0)[0] if x != 0 and (comp[ed] == x).any()]
    hang_len = float(L[hang[ed]].sum())
    return {
        "fate": fate,
        "length_m": round(float(L.sum()), 2),
        "A1_coverage": round(float((fate < 3).mean()), 4),
        "A2_support": round(float(np.average(sup[ed], weights=L)), 4),
        "invented_share": round(1 - float(np.average(sup[ed], weights=L)), 4),
        "invented_m": round(float(np.sum(L * (1 - sup[ed]))), 2),
        "unsupported_len_m": round(float(L[~supported[ed]].sum()), 2),
        "B1_connected_coverage": round(float((fate <= 1).mean()), 4),
        "B2_loose_pieces": len(loose_roots),
        "B2_loose_len_m": round(float(L[~on_base[ed]].sum()), 2),
        "C_bridges": len(bridges),
        "C_bridges_implausible": sum(x["kink"] or x["radius"] or (LONG_IS_FAULT and x["long"]) for x in bridges),
        "C2_long": sum(x["long"] for x in bridges), "C3_kink": sum(x["kink"] for x in bridges),
        "C4_radius": sum(x["radius"] for x in bridges),
        "C1_hanging_share": round(hang_len / max(base_len, 1e-9), 4),
        "C5_uturns": ut["uturns"], "C5_uturn_share": round(float(L[ut["beyond"][ed]].sum() / max(L.sum(), 1e-9)), 4),
        "C4_radius_inversion_share": round(float(L[inv].sum() / max(L.sum(), 1e-9)), 4),
        "bad_len_m": round(float(L[on_base[ed] & bad[ed]].sum()), 2),
        "bridges": bridges,
        **({"join_gap_over_tol": int((M["join_gaps"] > JOIN_TOL).sum())} if "join_gaps" in M else {}),
    }


# ---------------------------------------------------------------- per tree

def run_tree(t, methods, fig_dir=None):
    w = tree_dir(t)
    cloud = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points)
    vox = np.asarray(o3d.io.read_point_cloud(str(w / "01_voxel40mm.ply")).points)
    kd = cKDTree(cloud)
    lab, base, gap, base_is_main = fragments(vox)
    _, vi = cKDTree(vox).query(cloud)
    # near = reachable from the base piece in hops of at most BRIDGE_MAX (single linkage on the voxel
    # cloud); far = not, the share no rule that bridges up to BRIDGE_MAX can reach
    pairs = cKDTree(vox).query_pairs(BRIDGE_MAX, output_type="ndarray")
    _, hop = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                                             shape=(len(vox), len(vox))), directed=False)
    reach = hop == hop[np.argmax(lab == base)]
    zone = np.where(lab[vi] == base, "base", np.where(reach[vi], "near", "far"))
    hop = reach_hop(vox, lab == base)[vi]                    # per clean point
    res = {"tree": t, "points": len(cloud), "base_is_largest_piece": bool(base_is_main),
           "share_base": round(float((zone == "base").mean()), 4),
           "share_near": round(float((zone == "near").mean()), 4),
           "share_far": round(float((zone == "far").mean()), 4),
           "reach_curve": {str(h): round(float((hop <= h + 1e-9).mean()), 4) for h in REACH_HOPS},
           "hop_q": {str(q): round(float(np.quantile(hop, q)), 3) for q in (0.9, 0.95, 0.99)},
           "params": {"SURF_TOL": SURF_TOL, "SUPPORT_MIN": SUPPORT_MIN, "SUPPORT_TOL": tc.TOL, "LINK_M": LINK_M,
                      "JOIN_TOL": JOIN_TOL, "BRIDGE_MAX": BRIDGE_MAX, "KINK_MAX": KINK_MAX, "LONG_IS_FAULT": LONG_IS_FAULT,
                      "UTURN_SCALES_M": shape_checks.UTURN_SCALES_M, "UTURN_DEG": shape_checks.UTURN_DEG,
                      "KINK_BEFORE_M": KINK_BEFORE_M, "RADIUS_INV": RADIUS_INV},
           "methods": {}}
    fates = {}
    if "raw" in methods:
        f = np.where(zone == "base", 0, 2)
        fates["raw"] = f
        res["methods"]["raw"] = {"A1_coverage": 1.0, "A2_support": 1.0, "invented_share": 0.0, "invented_m": 0.0,
                                 "B1_connected_coverage": res["share_base"],
                                 "B2_loose_pieces": int(np.isfinite(gap).sum() - 1)}
    for m, M in load_models(t, methods).items():
        r = analyse(M, cloud, kd); fates[m] = r.pop("fate")
        res["methods"][m] = r
    for m, f in fates.items():
        r = res["methods"][m]
        for i, k in enumerate(FATES):
            r[f"D_{k}"] = round(float((f == i).mean()), 4)
        r["PCC"] = r["D_well"]
        for z in ("base", "near", "far"):
            sel = zone == z
            r[f"PCC_{z}"] = round(float((f[sel] == 0).mean()), 4) if sel.any() else None
        # against the raw cloud (PCC_base 1, near/far 0): PCC - PCC_raw = gain - loss, in points of the scan
        r["gain_pp"] = round(100 * float(((f == 0) & (zone != "base")).mean()), 1)
        r["loss_pp"] = round(100 * float(((f != 0) & (zone == "base")).mean()), 1)
        r["gain_far_pp"] = round(100 * float(((f == 0) & (zone == "far")).mean()), 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{t}.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if fig_dir:
        figure(t, cloud, fates, res, fig_dir)
    return res


COLOURS = {0: "#257de0", 1: "#f47230", 2: "#ee7fac", 3: "#c8c8c8"}   # well, bad, loose, dropped
LABELS = {0: "joined well", 1: "joined badly", 2: "loose", 3: "dropped"}
FIG_NAMES = {"raw": "raw cloud (largest piece)", "treeqsm": "TreeQSM", "pytlidar": "PyTLidar",
             "pytlidar_smooth": "PyTLidar, smoothed"}   # panel titles; others keep the method name


def figure(t, cloud, fates, res, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    az = np.radians(-60); u = cloud[:, 0] * np.cos(az) + cloud[:, 1] * np.sin(az); z = cloud[:, 2]
    sel = np.random.default_rng(0).permutation(len(cloud))[:60000]
    fig, axs = plt.subplots(1, len(fates), figsize=(3.2 * len(fates), 4.6), sharey=True)
    for ax, (m, f) in zip(np.atleast_1d(axs), fates.items()):
        for k in (3, 2, 0, 1):                               # dropped underneath, badly joined on top
            s = sel[f[sel] == k]
            ax.scatter(u[s], z[s], s=0.8, c=COLOURS[k], lw=0, rasterized=True)
        r = res["methods"][m]
        ax.set_title(f"{FIG_NAMES.get(m, m)}\nPCC {r['PCC']:.0%}, invented {r['invented_share']:.0%}", fontsize=9, loc="left")
        ax.set_aspect("equal"); ax.axis("off")
    fig.legend([Line2D([], [], color=COLOURS[k], marker="o", ls="", ms=5) for k in range(4)],
               [LABELS[k] for k in range(4)], loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"{t}: fate of the scan points", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95)); fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"fate_{t.lower()}.png", dpi=150); plt.close(fig)


SUMMARY_COLS = ["PCC", "gain_pp", "loss_pp", "gain_far_pp", "invented_share", "invented_m", "A1_coverage", "A2_support", "B1_connected_coverage",
                "B2_loose_pieces", "B2_loose_len_m", "D_well", "D_bad", "D_loose", "D_dropped",
                "PCC_base", "PCC_near", "PCC_far", "C_bridges", "C_bridges_implausible", "C2_long", "C3_kink", "C5_uturns", "C5_uturn_share",
                "C4_radius", "C1_hanging_share", "C4_radius_inversion_share", "length_m", "unsupported_len_m"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trees", nargs="+", default=None)
    ap.add_argument("--plot")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=METHODS)
    ap.add_argument("--fig", action="store_true", help="fate figure per tree (work/metrics/quality/figs/)")
    args = ap.parse_args()
    plots = all_plots() if args.all else [args.plot] if args.plot else []
    trees = (args.trees or ([] if plots else tc.DEFAULT_TREES)) + [t for p in plots for t in plot_trees(p)]
    rows = []
    for t in trees:
        if not (tree_dir(t) / "01_clean.ply").exists():
            continue
        res = run_tree(t, args.methods, OUT / "figs" if args.fig else None)
        for m, r in res["methods"].items():
            rows.append({"tree": t, "method": m, "points": res["points"], "share_near": res["share_near"],
                         "share_far": res["share_far"], **{f"reach_{h}": v for h, v in res["reach_curve"].items()}, **{k: r.get(k) for k in SUMMARY_COLS}})
        print(t, "done", flush=True)
    df = pd.DataFrame(rows)
    # one file per selection, so a run on a few trees does not overwrite the full table
    name = "summary.csv" if args.all else f"summary_{args.plot}.csv" if args.plot else \
        "summary_comparison6.csv" if not args.trees else "summary_trees.csv"
    df.to_csv(OUT / name, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(df[["tree", "method", "share_near", "share_far", "PCC", "gain_pp", "loss_pp", "invented_share",
                  "A1_coverage", "D_bad", "D_loose", "D_dropped", "PCC_near", "PCC_far", "C_bridges",
                  "C_bridges_implausible", "C1_hanging_share"]].to_string(index=False))


if __name__ == "__main__":
    main()
