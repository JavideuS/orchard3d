"""Stage 2c: hybrid skeleton = our trunk and crotch + PyTLidar (TreeQSM) branches above it.

    python pipeline/02c_branches.py <tree_dir> [--pytlidar <dir>] [--plot]

Needs PyTLidar's optimum model of the tree (02c_pytlidar.py, run in ~/.venvs/pytlidar):
<tree_dir>/02c_pytlidar/treeqsm_{cylinders,branches}.csv (or --pytlidar <dir> with the same files).
If it is missing, this stage does nothing and the later stages use 02_skeleton.json.

  1. Ours (02_skeleton.json) is kept up to the top of the crotch zone (06_qsm.label): the nodes
     reachable from the base without leaving the zone, plus one "exit" node per limb crossing it.
  2. PyTLidar's cylinders are smoothed into continuous branches (junction midpoints, one Laplacian
     pass, tapering radius). Branches whose start is within ATTACH_M of their parent are attached;
     the rest are loose. Its own trunk and crotch (reachable from its base below the zone top) are
     discarded; the subtrees crossing the zone top hang from the nearest exit of ours (within
     max(EXIT_TOL_M, 4 exit radii)) or kept node of ours (within max(ATTACH_TOL_M, 3 radii)).
  3. Geodesic connection. Everything left over (subtrees too far from an exit, loose branches)
     is a "piece". Pieces are connected to the model through the point cloud itself: a kNN graph
     on the cloud (voxel GEO_VOXEL_M, edges up to GEO_MAX_EDGE_M, so it never jumps a real gap),
     multi-source Dijkstra from the points on the current model, and the piece whose end is
     closest along the cloud is joined first by that path (resampled, lightly smoothed). The path
     must be at most GEO_MAX_PATH_M long and at most GEO_DETOUR x the straight distance, may not dip
     more than GEO_MAX_DIP_M below its lower end, and never starts on the trunk below the crotch
     (only from the trunk top; no limb joins the trunk lower than the crotch). The model
     grows and the search repeats until no piece qualifies. Pieces that never connect are dropped.
     Connections are flagged (source "geodesic", added=1) so their length is reported apart.
  4. An exit of ours that received no PyTLidar wood keeps OUR limb unless PyTLidar (including the
     connected pieces) already covers it (COVERED_SHARE of its length within COVERED_M).
Writes <tree_dir>/02c_skeleton.json (02_skeleton format + `source` and `added` per node, `stats`).
Stages 03, 06 and the validator use it instead of 02_skeleton.json when it exists.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

_spec = importlib.util.spec_from_file_location("qsm", Path(__file__).parent / "06_qsm.py")
qsm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(qsm)

ATTACH_M = 0.10         # PyTLidar branch attached to its parent if it starts this close (or 3 parent radii)
SMOOTH_ITERS = 1        # Laplacian passes on PyTLidar branches (3 drop the fit: 90% -> 79% of points on MIR1_T07)
EXIT_TOL_M = 0.06       # a PyTLidar limb belongs to an exit of ours if they cross the zone top this close
ATTACH_TOL_M = 0.10     # otherwise: nearest kept node of ours within this
COVERED_M = 0.05        # an unmatched limb of ours is "covered" if its nodes lie this close to grafted wood
COVERED_SHARE = 0.5
GEO_VOXEL_M = 0.015     # cloud graph for the geodesic connection: voxel size...
GEO_K = 8               # ...neighbours per point...
GEO_MAX_EDGE_M = 0.08   # ...and longest edge (a gap wider than this is never crossed)
GEO_SEED_TOL_M = 0.03   # cloud points within radius + this of the model are "on the model"
GEO_END_TOL_M = 0.05    # a piece's end is reached at cloud points within max(this, 2 radii) of it
GEO_MAX_PATH_M = 0.80   # longest connection
GEO_DETOUR = 2.5        # connection length at most this x the straight distance (+ GEO_MAX_EDGE_M)
GEO_MIN_PIECE_M = 0.10  # pieces shorter than this are not worth connecting (noise sticks)
GEO_STEP_M = 0.03       # connection resampled every this much
GEO_MAX_DIP_M = 0.10    # a connection may not dip more than this below the lower of its two ends
CROTCH_SLICE_M = 0.05   # cloud crotch: slice height...
CROTCH_CELL_MIN_M = 0.03  # ...2D grid cell = 1.5 x the 8th-neighbour spacing, within these bounds
CROTCH_CELL_MAX_M = 0.06
CROTCH_TRACK_CELLS = 2  # a piece is followed if it lies within this many cells of the pieces tracked below
CROTCH_SPLIT_SHARE = 0.15  # 2+ pieces each holding this share of the tracked points = split...
CROTCH_PERSIST = 2      # ...if it stays split this many more slices
CROTCH_BASE_R_M = 0.25  # the trunk is seeded with the lowest points within this of our base node
CROTCH_UNCERTAIN_M = 0.25  # crotch flagged uncertain if the trunk widens this much below the separation
# tuned on 43 hand labels (Nov 18, tools/eval_labels.py --tune): MAE 0.09 m fitted; leave-one-plot-out
# MIR1 0.06, MIR3 0.09, given 0.22, MIR2 0.31 (the false-split fallback is only learnable from MIR2)
CROTCH_RULE_PARAMS = {"WIDEN_FACTOR": 1.3, "WIDEN_OFFSET_M": 0.0, "FALSE_SPLIT_M": 0.25, "FORK_BIAS_M": 0.1}
# FORK_BIAS_M 0.2 until Dec 16; 0.1 retuned on the Dec 16 skeleton (eval_labels --tune: fork 13.5 cm off the labels)
from pipeline_paths import apply_constants  # noqa: E402
apply_constants("02c_branches", globals())   # a variant's own values (pipeline_paths)
WIDEN_FACTOR = CROTCH_RULE_PARAMS["WIDEN_FACTOR"]  # the trunk has forked where a slice is this x wider than below...
WIDEN_DIP = 0.85        # ...and no slice up to the split falls below this share of that width
WIDEN_BASE_M = (0.15, 0.50)  # ...whose width is measured over this height range (above the flare)...
WIDEN_FROM_M = 0.30     # ...looking from this height up (lower: root flare, ground debris)
CROTCH_MAX_Z_M = 2.5    # safety stop (no split found: fall back to the crotch-zone mode)
TRUNK_SMOOTH_M = 0.08   # Gaussian smoothing of the trunk centres over height
CROTCH_REACH_M = 0.15   # a limb crossing the crotch height hangs from the trunk top if it crosses within
CROTCH_REACH_RADII = 4.0  # max(this, this many trunk radii) of the trunk axis (else: a geodesic piece)


# ---------------------------------------------------------------- PyTLidar branches
def _nearest_on_polyline(p, pts):
    best, bd, bk, bt = pts[0], np.inf, 0, 0.0
    for k, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        d = b - a; t = float(np.clip(np.dot(p - a, d) / (np.dot(d, d) + 1e-12), 0, 1)); q = a + t * d
        if np.linalg.norm(p - q) < bd:
            best, bd, bk, bt = q, float(np.linalg.norm(p - q)), k, t
    return best, bd, bk, bt


def pytlidar_branches(d, iters=SMOOTH_ITERS, attach_m=ATTACH_M):
    """TreeQSM cylinders -> one smoothed polyline per branch, parents first.
    Each: pts, rad, id, parent (TreeQSM branch id, 0 = none), attached (starts on its parent)."""
    cyl = pd.read_csv(Path(d) / "treeqsm_cylinders.csv")
    br = pd.read_csv(Path(d) / "treeqsm_branches.csv")
    s = cyl[["sx", "sy", "sz"]].to_numpy(); e = s + cyl[["ax", "ay", "az"]].to_numpy() * cyl[["length_m"]].to_numpy()
    groups = dict(tuple(cyl.groupby("branch")))
    out = {}
    # parents first: by TreeQSM branch order (MATLAB numbers parents before children, PyTLidar does not)
    for b in sorted(groups, key=lambda k: (int(groups[k]["order"].iloc[0]), k)):
        g = groups[b].sort_values("pos_in_branch"); i = g.index.to_numpy(); r = g.radius_m.to_numpy()
        pts = np.array([s[i[0]]] + [0.5 * (e[i[k]] + s[i[k + 1]]) for k in range(len(i) - 1)] + [e[i[-1]]])
        rad = np.array([r[0]] + [0.5 * (r[k] + r[k + 1]) for k in range(len(i) - 1)] + [r[-1]])
        par = int(br["parent"].iloc[b - 1]) if b - 1 < len(br) else 0
        attached = False
        if par > 0 and par in out:
            q, dist, _, _ = _nearest_on_polyline(pts[0], out[par]["pts"])
            if dist <= max(attach_m, 3 * out[par]["rad"].max()):
                pts = np.vstack([q, pts]); rad = np.concatenate([[rad[0]], rad]); attached = True
                rad = np.minimum(rad, out[par]["rad"].max())
        for _ in range(iters):                              # Laplacian, ends fixed
            if len(pts) > 2:
                pts[1:-1] = pts[1:-1] + 0.5 * (0.5 * (pts[:-2] + pts[2:]) - pts[1:-1])
        if len(rad) >= 3:
            rad = np.concatenate([[rad[0]], [np.median(rad[k - 1:k + 2]) for k in range(1, len(rad) - 1)], [rad[-1]]])
        out[b] = {"pts": pts, "rad": np.minimum.accumulate(rad), "id": int(b), "parent": par, "attached": attached}
    return list(out.values())


def pytlidar_forest(branches):
    """Node forest of the smoothed branches: the trunk tree (TreeQSM branch 1 and everything
    attached to it) plus one tree per loose branch (with whatever attaches to it).
    Returns xyz, rad, par (-1 = a root), and the root ids (roots[0] = the trunk's base)."""
    xyz, rad, par, roots = [], [], [], []
    chains = {}

    def add(p, r, parent):
        xyz.append(np.asarray(p, float)); rad.append(float(r)); par.append(parent)
        return len(xyz) - 1

    for b in branches:
        P, R = b["pts"], b["rad"]
        if b["attached"] and b["parent"] in chains:
            ch = chains[b["parent"]]
            _, _, k, t = _nearest_on_polyline(P[0], np.array([xyz[i] for i in ch]))
            if len(ch) < 2 or t < 0.05:
                anchor = ch[k]
            elif t > 0.95:
                anchor = ch[k + 1]
            else:                                           # split the parent's segment at the attachment
                anchor = add(P[0], (1 - t) * rad[ch[k]] + t * rad[ch[k + 1]], ch[k])
                par[ch[k + 1]] = anchor; ch.insert(k + 1, anchor)
            prev, chain, P, R = anchor, [anchor], P[1:], R[1:]
        else:                                               # the trunk, or a loose branch: a new root
            prev, chain = -1, []
        for p, r in zip(P, R):
            prev = add(p, r, prev); chain.append(prev)
            if par[prev] < 0:
                roots.append(prev)
        chains[b["id"]] = chain
    return np.array(xyz), np.array(rad), np.array(par), roots


# ---------------------------------------------------------------- graph helpers
def _kids(par):
    kids = [[] for _ in par]
    for c, p in enumerate(par):
        if p >= 0:
            kids[p].append(c)
    return kids


def _subtree(kids, root):
    out, stack = [], [root]
    while stack:
        n = stack.pop(); out.append(n); stack.extend(kids[n])
    return out


def _inside(xyz, kids, root, zone):
    """Reachable from root without going above the zone top (06_qsm.label's crotch region)."""
    inside = np.zeros(len(xyz), bool)
    stack = [root]
    while stack:
        n = stack.pop(); inside[n] = True
        stack.extend(c for c in kids[n] if xyz[c][2] <= zone)
    return inside


def _cross(a, b, zone):
    t = np.clip((zone - a[2]) / (b[2] - a[2] + 1e-12), 0, 1)
    return a + t * (b - a), float(t)


def _sub_len(xyz, par, nodes):
    return float(sum(np.linalg.norm(xyz[n] - xyz[par[n]]) for n in nodes if par[n] >= 0))


# ---------------------------------------------------------------- geodesic connection
class CloudGraph:
    """kNN graph on the voxelised cloud; edges never longer than GEO_MAX_EDGE_M."""

    def __init__(self, cloud):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud)).voxel_down_sample(GEO_VOXEL_M)
        self.p = np.asarray(pc.points)
        self.kd = cKDTree(self.p)
        d, j = self.kd.query(self.p, k=GEO_K + 1)
        i = np.repeat(np.arange(len(self.p)), GEO_K); d = d[:, 1:].ravel(); j = j[:, 1:].ravel()
        ok = np.isfinite(d) & (d <= GEO_MAX_EDGE_M) & (d > 0)
        n = len(self.p)
        self.g = coo_matrix((d[ok], (i[ok], j[ok])), shape=(n, n)).tocsr()
        self.g = self.g.maximum(self.g.T)

    def near(self, xyz, rad, tol):
        """Cloud vertices within rad + tol of any of the given points (densified segments)."""
        out = set()
        for p, r in zip(xyz, rad):
            out.update(self.kd.query_ball_point(p, r + tol))
        return out


def _densify(xyz, rad, par, ids, step=0.02):
    P, R = [], []
    for n in ids:
        P.append(xyz[n]); R.append(rad[n])
        p = par[n]
        if p >= 0:
            L = np.linalg.norm(xyz[n] - xyz[p]); k = int(L // step)
            for t in np.linspace(0, 1, k + 2)[1:-1]:
                P.append((1 - t) * xyz[p] + t * xyz[n]); R.append((1 - t) * rad[p] + t * rad[n])
    return np.array(P), np.array(R)


def _resample(path, step):
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return path[:1]
    k = max(1, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], k + 1)
    out = np.column_stack([np.interp(t, s, path[:, j]) for j in range(3)])
    for _ in range(2):                                      # Laplacian, ends fixed
        if len(out) > 2:
            out[1:-1] += 0.5 * (0.5 * (out[:-2] + out[2:]) - out[1:-1])
    return out


def connect_pieces(H, add, pieces, cg, blocked=frozenset()):
    """Greedy geodesic connection of pieces to the model in H (see module doc, step 3).
    pieces: dicts with xyz/rad/par of a small tree (par -1 at its root) and `ends`: the node ids
    it may be connected at (its root; for a bare chain also its tip, which is then reversed)."""
    stats = {"pieces": len(pieces), "connected": 0, "connected_len_m": 0.0, "geodesic_len_m": 0.0,
             "unconnected": 0, "unconnected_len_m": 0.0}
    # blocked: model nodes a connection may not start from (the trunk below the crotch: only its
    # top node is allowed, so a limb can never join the trunk below the crotch)
    ok_ids = lambda: [i for i in range(len(H["xyz"])) if i not in blocked]   # noqa: E731
    seeds = cg.near(*_densify(np.array(H["xyz"]), np.array(H["rad"]), np.array(H["par"]), ok_ids()), GEO_SEED_TOL_M)

    class _KD:
        def __init__(self):
            self.ids = ok_ids(); self.kd = cKDTree(np.array([H["xyz"][i] for i in self.ids]))

        def query(self, p):
            d, j = self.kd.query(p)
            return d, self.ids[j]
    model_kd = _KD
    todo = list(range(len(pieces)))
    ends = {}
    for k in todo:
        pc = pieces[k]
        ends[k] = [(e, cg.near([pc["xyz"][e]], [max(GEO_END_TOL_M, 2 * pc["rad"][e])], 0.0)) for e in pc["ends"]]
    while todo and seeds:
        src = np.fromiter(seeds, int)
        dist, pred = dijkstra(cg.g, directed=False, indices=src, min_only=True, return_predecessors=True)[:2]
        mkd = model_kd()
        best = None
        for k in todo:
            pc = pieces[k]
            for e, vs in ends[k]:
                if not vs:
                    continue
                v = min(vs, key=lambda u: dist[u])
                if not np.isfinite(dist[v]) or dist[v] > GEO_MAX_PATH_M:
                    continue
                straight = mkd.query(pc["xyz"][e])[0]
                if dist[v] > GEO_DETOUR * straight + GEO_MAX_EDGE_M:
                    continue
                path = [v]
                while pred[path[-1]] >= 0:
                    path.append(pred[path[-1]])
                a = mkd.query(cg.p[path[-1]])[1]
                low = min(pc["xyz"][e][2], H["xyz"][a][2])
                if cg.p[path][:, 2].min() < low - GEO_MAX_DIP_M:   # dips under both ends: stray points
                    continue
                if best is None or dist[v] < best[0]:
                    best = (dist[v], k, e, v)
        if best is None:
            break
        _, k, e, v = best
        pc = pieces[k]
        path = [v]
        while pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        path = cg.p[path]                                   # piece end -> model
        a = int(mkd.query(path[-1])[1])                     # anchor: model node nearest the path's model end
        line = _resample(np.vstack([pc["xyz"][e], path, H["xyz"][a]])[::-1], GEO_STEP_M)  # model -> piece end
        r_end = min(pc["rad"][e], H["rad"][a])
        prev = a
        for p in line[1:-1]:
            prev = add(p, r_end, prev, "geodesic", added=1)
        # the piece itself, re-rooted at e (a chain attached at its tip is reversed)
        if e != pc["root"]:
            order = list(reversed(_subtree(_kids(pc["par"]), pc["root"])))   # bare chain: tip ... root
            parent_of = {order[i + 1]: order[i] for i in range(len(order) - 1)}
        else:
            order = _subtree(_kids(pc["par"]), pc["root"])
            parent_of = {n: pc["par"][n] for n in order}
        m = {}
        new_ids = []
        for n in order:
            pp = parent_of.get(n, -1)
            m[n] = add(pc["xyz"][n], min(pc["rad"][n], r_end), m[pp] if pp in m else prev, pc["src"])
            new_ids.append(m[n])
        seeds |= cg.near(*_densify(np.array(H["xyz"]), np.array(H["rad"]), np.array(H["par"]),
                                   range(len(H["xyz"]) - len(order) - len(line) + 2, len(H["xyz"]))),
                         GEO_SEED_TOL_M)
        stats["connected"] += 1
        stats["connected_len_m"] += pc["len"]
        stats["geodesic_len_m"] += float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        todo.remove(k)
    for k in todo:
        stats["unconnected"] += 1; stats["unconnected_len_m"] += pieces[k]["len"]
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in stats.items()}


# ---------------------------------------------------------------- crotch and trunk from the cloud
def cloud_crotch(cloud, base_xy):
    """Walk up the trunk in CROTCH_SLICE_M slices. In each slice the points are split into
    connected pieces on a 2D grid; only the pieces touching (within CROTCH_TRACK_CELLS cells) the
    tracked pieces of the slice below are followed, so wood hanging down from the crown is never
    mistaken for the trunk. Crotch = the first slice where the tracked points form 2+ pieces each
    holding CROTCH_SPLIT_SHARE of them, and stay split for CROTCH_PERSIST more slices.
    Returns ({crotch_m = split_m: where the pieces separate (the crotch), widen_m: where the trunk starts widening, uncertain}
    or None, trunk centres [(x, y, z)] below the crotch, per-slice log)."""
    from scipy import ndimage
    # the raw data has 20-50% exact duplicates: they halve the apparent spacing -> cells too small
    cloud = np.unique(cloud, axis=0)
    nn = cKDTree(cloud).query(cloud[:: max(1, len(cloud) // 20000)], k=9)[0][:, 8]
    cell = float(np.clip(1.5 * np.median(nn), CROTCH_CELL_MIN_M, CROTCH_CELL_MAX_M))
    z0 = float(cloud[:, 2].min())
    near = np.linalg.norm(cloud[:, :2] - base_xy, axis=1) <= CROTCH_BASE_R_M
    o = cloud[:, :2].min(axis=0) - 3 * cell
    ij = np.floor((cloud[:, :2] - o) / cell).astype(int)
    shape = tuple(ij.max(axis=0) + 4)
    tracked = np.zeros(shape, bool)
    seed = ij[near & (cloud[:, 2] < z0 + 2 * CROTCH_SLICE_M)]
    if not len(seed):
        return None, [], []
    tracked[seed[:, 0], seed[:, 1]] = True
    struct = np.ones((3, 3), bool)
    centres, log, split_run, first_split = [], [], 0, None
    slices = []                                               # (z, tracked points xy) per slice
    z = z0
    while z < z0 + CROTCH_MAX_Z_M:
        m = (cloud[:, 2] >= z) & (cloud[:, 2] < z + CROTCH_SLICE_M)
        occ = np.zeros(shape, bool); occ[ij[m, 0], ij[m, 1]] = True
        lab, n = ndimage.label(occ, structure=struct)
        reach = ndimage.binary_dilation(tracked, struct, iterations=CROTCH_TRACK_CELLS)
        keep = [k for k in range(1, n + 1) if (reach & (lab == k)).any()]
        if not keep:                                          # empty slice (sparse scan): carry on
            log.append({"z": round(z, 3), "pieces": 0}); z += CROTCH_SLICE_M
            continue
        pts_lab = lab[ij[m, 0], ij[m, 1]]
        slices.append((z, cloud[m][np.isin(pts_lab, keep), :2]))
        cnt = np.array([(pts_lab == k).sum() for k in keep]); share = cnt / cnt.sum()
        major = [k for k, s in zip(keep, share) if s >= CROTCH_SPLIT_SHARE]
        log.append({"z": round(z, 3), "pieces": len(keep), "major": len(major),
                    "shares": [round(float(x), 2) for x in sorted(share, reverse=True)[:4]]})
        if len(major) >= 2:
            split_run += 1
            if first_split is None:
                first_split = (z, len(centres))
            if split_run > CROTCH_PERSIST:
                return _widening(slices, z0, first_split[0], centres, log)
        else:
            split_run, first_split = 0, None
            sel = m.copy(); sel[m] = np.isin(pts_lab, major or keep)
            centres.append((*np.median(cloud[sel, :2], axis=0), z + 0.5 * CROTCH_SLICE_M))
        tracked = np.isin(lab, keep)
        z += CROTCH_SLICE_M
    return None, centres, log


def _width(xy):
    """Robust extent (5-95th percentile) of a slice along its major axis."""
    if len(xy) < 6:
        return np.nan
    q = xy - np.median(xy, axis=0)
    v = np.linalg.eigh(np.cov(q.T))[1][:, 1]
    return float(np.ptp(np.percentile(q @ v, [5, 95])))


def _widening(slices, z0, split_z, centres, log):
    """Where the trunk stops being one piece: the first window of 2 slices (from WIDEN_FROM_M up)
    at least WIDEN_FACTOR x the trunk width (30th percentile of the windows in WIDEN_BASE_M) that stays
    that wide up to the split (median; no window below WIDEN_DIP of it). The split height becomes the top of the crotch zone."""
    W = []
    for k in range(len(slices) - 1):
        z = slices[k][0]
        W.append((z, _width(np.vstack([slices[k][1], slices[k + 1][1]]))))
    base = [w for z, w in W if z0 + WIDEN_BASE_M[0] <= z < z0 + WIDEN_BASE_M[1] and np.isfinite(w)]
    onset = split_z
    if base:
        tw = float(np.percentile(base, 30))                  # trunk width (low quantile: bumps and debris widen slices)
        lim = WIDEN_FACTOR * tw
        for k, (z, w) in enumerate(W):
            if z < z0 + WIDEN_FROM_M or z >= split_z:
                continue
            rest = [ww for zz, ww in W[k:] if zz < split_z and np.isfinite(ww)]
            if rest and w >= lim and np.median(rest) >= lim and min(rest) >= WIDEN_DIP * lim:
                onset = z
                break
        log.append({"trunk_width_m": round(tw, 3), "widen_limit_m": round(lim, 3),
                    "widths": [(round(z, 2), round(w, 3)) for z, w in W]})
    keep = [c for c in centres if c[2] < split_z]
    # the separation is the crotch (hard limit); where the trunk already widens much lower the
    # split is uncertain (sparse scans: point spread merges the limbs), so it is flagged
    return {"crotch_m": split_z, "split_m": split_z, "widen_m": onset,
            "uncertain": bool(split_z - onset > CROTCH_UNCERTAIN_M)}, keep, log


def crotch_rule(fork_m, res, p=None):
    """Crotch height (where the trunk ends; the hand labels' low end) from the skeleton fork and the
    cloud slices (res from cloud_crotch). The widening onset is the estimate (minus a small offset:
    it reacts once the limb has started to leave); a widening far below the fork is a false split
    of a sparse scan (point spread, few points per slice), and then the fork minus its measured
    bias is used. Parameters tuned on the labels: tools/eval_labels.py --tune."""
    p = p or CROTCH_RULE_PARAMS
    if res is None or res.get("widen_m") is None:
        return round(fork_m - p["FORK_BIAS_M"], 3)
    est = res["widen_m"] - p["WIDEN_OFFSET_M"]
    if est < fork_m - p["FALSE_SPLIT_M"]:
        return round(fork_m - p["FORK_BIAS_M"], 3)
    return round(est, 3)


def trunk_polyline(centres, crotch_z, our_xyz, our_rad, our_par):
    """Trunk nodes from the slice centres (Gaussian-smoothed in xy), radius from our main path."""
    C = np.array(centres)
    if len(C) >= 3:
        from scipy.ndimage import gaussian_filter1d
        sig = TRUNK_SMOOTH_M / CROTCH_SLICE_M
        C[:, 0] = gaussian_filter1d(C[:, 0], sig, mode="nearest"); C[:, 1] = gaussian_filter1d(C[:, 1], sig, mode="nearest")
    root = int(np.where(our_par < 0)[0][0])
    # our main path (largest subtree): radius at each height, and the trunk's course above the
    # last cloud centre when the crotch lies above it (the rule fell back to the skeleton fork)
    kids = _kids(our_par)
    sub = qsm._subtree_len(our_xyz, our_par, kids, root)
    path, cur = [root], root
    while kids[cur]:
        cur = max(kids[cur], key=lambda c: sub[c]); path.append(cur)
    pz, pr = our_xyz[path, 2], our_rad[path]
    o = np.argsort(pz)
    if crotch_z - C[-1, 2] > 2 * CROTCH_SLICE_M:
        above = [our_xyz[n] for n in path if C[-1, 2] < our_xyz[n][2] < crotch_z]
        if above:
            C = np.vstack([C, np.array(above)])
        top = np.array([np.interp(crotch_z, pz[o], our_xyz[path, 0][o]), np.interp(crotch_z, pz[o], our_xyz[path, 1][o]), crotch_z])
    else:
        top = C[-1].copy(); top[2] = crotch_z
    C = np.vstack([C, top])
    C[0, 2] = min(C[0, 2], our_xyz[root][2])
    R = np.interp(C[:, 2], pz[o], pr[o])
    R = np.minimum.accumulate(R)                             # never thicker going up
    keep = [0] + [k for k in range(1, len(C)) if C[k, 2] - C[k - 1, 2] > 1e-6]
    return C[keep], R[keep]


# ---------------------------------------------------------------- the hybrid
def graft(sk, ptl_dir, cloud, geodesic=True, trunk="cloud"):
    """trunk="cloud": crotch from the cloud split, one-piece trunk below it, everything that stays
    below the crotch dropped (see module doc). trunk="zone" (old): ours up to the crotch-zone top
    of 06_qsm.label, where the limbs leave the zone."""
    nodes = sk["nodes"]
    oxyz = np.array([n["xyz"] for n in nodes]); orad = np.array([n["radius"] for n in nodes])
    opar = np.array([n["parent"] for n in nodes]); okids = _kids(opar)
    oroot = int(np.where(opar < 0)[0][0])
    _, _, _, info = qsm.label(sk)
    stats = {"crotch_fork_m": info["crotch_height_m"]}
    crotch = None
    if trunk == "cloud":
        res, centres, _ = cloud_crotch(cloud, oxyz[oroot][:2])
        stats["crotch_cloud_m"] = None if res is None else round(res["crotch_m"], 3)
        stats["split_cloud_m"] = None if res is None else round(res["split_m"], 3)
        stats["widen_cloud_m"] = None if res is None else round(res["widen_m"], 3)
        stats["crotch_uncertain"] = None if res is None else res["uncertain"]
        if res is not None and len(centres) >= 2:
            # the crotch rule (tuned on the hand labels): widening onset, or the fork minus its bias
            # when the widening is a false split; the separation stays the top of the crotch zone
            crotch, split = crotch_rule(info["major_fork_m"], res), res["split_m"]
            centres = [c for c in centres if c[2] < crotch] or centres[:1]
            stats["crotch_rule_m"] = crotch
    zone = crotch if crotch is not None else info["crotch_zone_top_m"]
    stats["cut_m"] = round(zone, 3)
    stats["trunk_mode"] = "cloud" if crotch is not None else "zone"
    oin = _inside(oxyz, okids, oroot, zone)

    H = {"xyz": [], "rad": [], "par": [], "src": [], "added": []}

    def add(p, r, parent, src, added=0):
        H["xyz"].append(np.asarray(p, float)); H["rad"].append(float(r)); H["par"].append(parent)
        H["src"].append(src); H["added"].append(added)
        return len(H["xyz"]) - 1

    exits = []
    if crotch is not None:
        # 1a. one-piece trunk from the cloud; everything of ours below the crotch is replaced by it
        C, R = trunk_polyline(centres, crotch, oxyz, orad, opar)
        prev = -1
        for p, r in zip(C, R):
            prev = add(p, r, prev, "trunk_cloud")
        top_id, r_top = prev, float(R[-1])
        stats["ours_below_m"] = round(_sub_len(oxyz, opar, np.where(oin)[0]), 2)   # replaced by the trunk
        for c in np.where(~oin)[0]:                           # our limbs crossing the crotch height
            p = opar[c]
            if p >= 0 and oin[p]:
                x, _ = _cross(oxyz[p], oxyz[c], zone)
                exits.append({"id": None, "node": int(c), "xyz": x, "used": False, "r": float(orad[c])})
        kept = np.array([H["xyz"][top_id]]); kept_r = np.array([r_top]); kept_ids = [top_id]
        reach = max(CROTCH_REACH_M, CROTCH_REACH_RADII * r_top)
    else:
        # 1b. (old) ours inside the crotch zone, then one exit node per limb
        new = {}
        for n in _subtree(okids, oroot):
            if oin[n]:
                new[n] = add(oxyz[n], orad[n], new.get(opar[n], -1), "ours")
        for c in np.where(~oin)[0]:
            p = opar[c]
            if p >= 0 and oin[p]:
                x, t = _cross(oxyz[p], oxyz[c], zone)
                exits.append({"id": add(x, (1 - t) * orad[p] + t * orad[c], new[p], "ours_exit"), "node": int(c),
                              "xyz": x, "used": False, "r": float(orad[c])})
        kept_ids = list(range(len(H["xyz"])))
        kept = np.array(H["xyz"]); kept_r = np.array(H["rad"])
        reach = None

    # 2. PyTLidar subtrees crossing the cut height
    txyz, trad, tpar, troots = pytlidar_forest(pytlidar_branches(ptl_dir))
    tkids = _kids(tpar)
    tin = _inside(txyz, tkids, troots[0], zone)
    cross_roots = [c for c in np.where(~tin)[0] if tpar[c] >= 0 and tin[tpar[c]]]
    stats.update({"tq_subtrees": len(cross_roots), "to_exit": 0, "to_node": 0,
                  "pytlidar_dropped_below_m": round(_sub_len(txyz, tpar, [n for n in np.where(tin)[0]]), 2)})
    ex_xyz = np.array([e["xyz"] for e in exits]) if exits else np.zeros((0, 3))
    pieces = []

    def piece(root, sub, src):
        ids = {n: i for i, n in enumerate(sub)}
        par = np.array([-1 if n == root else ids[tpar[n]] for n in sub])
        chain = all(len(tkids[n]) <= 1 for n in sub)
        tip = [ids[n] for n in sub if not tkids[n]]
        return {"xyz": txyz[sub], "rad": trad[sub], "par": par, "root": 0, "src": src,
                "ends": [0] + (tip if chain and tip and tip[0] != 0 else []),
                "len": _sub_len(txyz, tpar, [n for n in sub if n != root])}

    for c in cross_roots:
        x, _ = _cross(txyz[tpar[c]], txyz[c], zone)
        sub = _subtree(tkids, c)
        anchor, first = None, None
        if len(ex_xyz):                                       # mark the limb of ours it replaces
            de = np.linalg.norm(ex_xyz - x, axis=1); j = int(np.argmin(de))
            if de[j] <= max(EXIT_TOL_M, 4 * exits[j]["r"]):
                exits[j]["used"] = True
                if crotch is None:
                    anchor = exits[j]["id"]; stats["to_exit"] += 1
        if anchor is None:
            if crotch is not None:                            # every limb leaves the trunk top
                if np.linalg.norm(x[:2] - kept[0][:2]) <= reach:
                    anchor = top_id; first = x; stats["to_exit"] += 1
            else:
                dn = np.linalg.norm(kept - x, axis=1); j = int(np.argmin(dn))
                if dn[j] <= max(ATTACH_TOL_M, 3 * kept_r[j]):
                    anchor = kept_ids[j]; stats["to_node"] += 1
        if anchor is None:
            pieces.append(piece(c, sub, "pytlidar"))
            continue
        cap = H["rad"][anchor]; m = {tpar[c]: anchor}
        if first is not None:                                 # start the limb where it crosses the crotch
            m[tpar[c]] = add(first, min(trad[c], cap), anchor, "pytlidar")
        for n in sub:                                         # _subtree lists parents before children
            m[n] = add(txyz[n], min(trad[n], cap), m[tpar[n]], "pytlidar")

    for r in troots[1:]:                                      # loose PyTLidar trees above the cut: pieces
        sub = _subtree(tkids, r)
        if txyz[sub][:, 2].max() <= zone:
            stats["pytlidar_dropped_below_m"] += round(_sub_len(txyz, tpar, sub), 2)
            continue
        pieces.append(piece(r, sub, "pytlidar_loose"))
    pieces = [p for p in pieces if p["len"] >= GEO_MIN_PIECE_M]
    stats["pieces_len_m"] = round(sum(p["len"] for p in pieces), 2)

    # 3. geodesic connection through the cloud
    if geodesic and pieces:
        blocked = frozenset(i for i, src in enumerate(H["src"]) if src == "trunk_cloud" and i != top_id) \
            if crotch is not None else frozenset()
        stats.update(connect_pieces(H, add, pieces, CloudGraph(cloud), blocked))
    else:
        stats.update({"pieces": len(pieces), "connected": 0, "unconnected": len(pieces),
                      "unconnected_len_m": stats["pieces_len_m"]})

    # 4. limbs of ours with no PyTLidar wood: kept unless PyTLidar already covers that wood
    grafted = np.array([p for p, s in zip(H["xyz"], H["src"]) if s not in ("ours", "ours_exit", "trunk_cloud")])
    kd = cKDTree(grafted) if len(grafted) else None
    dead = set()
    stats.update({"exits": len(exits), "exits_kept_ours": 0, "kept_ours_len_m": 0.0, "exits_pruned": 0})
    for e in exits:
        if e["used"] or (e["id"] is not None and any(H["par"][i] == e["id"] for i in range(len(H["par"])))):
            continue
        sub = _subtree(okids, e["node"])
        L = np.array([np.linalg.norm(oxyz[n] - oxyz[opar[n]]) for n in sub])
        near = (kd.query(oxyz[sub])[0] <= COVERED_M) if kd is not None else np.zeros(len(sub), bool)
        if L[near].sum() >= COVERED_SHARE * L.sum() or (crotch is not None
                                                        and np.linalg.norm(e["xyz"][:2] - kept[0][:2]) > reach):
            if e["id"] is not None:
                dead.add(e["id"])
            stats["exits_pruned"] += 1
            continue
        stats["exits_kept_ours"] += 1; stats["kept_ours_len_m"] += float(L.sum())
        anchor = e["id"]
        if anchor is None:
            anchor = add(e["xyz"], min(e["r"], r_top), top_id, "ours_limb")
        m = {opar[e["node"]]: anchor}
        for n in sub:
            m[n] = add(oxyz[n], orad[n], m[opar[n]], "ours_limb")
    stats["kept_ours_len_m"] = round(stats["kept_ours_len_m"], 2)

    # 5. prune the stubs of ours that only led to pruned exits (old mode)
    par = np.array(H["par"]); kids = _kids(par)
    remove = np.zeros(len(par), bool)
    for n in reversed(range(len(par))):                       # children always have larger ids than parents
        if n in dead or (H["src"][n] == "ours" and kids[n] and all(remove[k] for k in kids[n])
                         and any(k in dead or remove[k] for k in kids[n]) and n != 0):
            remove[n] = True
    keep = np.where(~remove)[0]; re = {int(o): i for i, o in enumerate(keep)}
    out_nodes = [{"id": re[int(o)], "xyz": [round(float(v), 4) for v in H["xyz"][o]], "radius": round(H["rad"][o], 4),
                  "parent": re.get(int(par[o]), -1), "source": H["src"][o], "added": H["added"][o]} for o in keep]
    src_len = {}
    for n in out_nodes:
        if n["parent"] >= 0:
            L = float(np.linalg.norm(np.subtract(n["xyz"], out_nodes[n["parent"]]["xyz"])))
            src_len[n["source"]] = src_len.get(n["source"], 0.0) + L
    stats["length_by_source_m"] = {k: round(v, 2) for k, v in sorted(src_len.items())}
    out = {"source": "02c hybrid: one-piece trunk up to the cloud crotch (or ours up to the crotch zone) + "
                     "PyTLidar above, geodesic connections",
           "nodes": out_nodes, "trunk_profile": sk.get("trunk_profile"), "stats": stats}
    if crotch is not None:
        out["crotch"] = {"height_m": round(crotch, 3), "zone_top_m": round(max(split, crotch), 3),
                         "source": "crotch_rule", "uncertain": stats["crotch_uncertain"],
                         "trunk_top_node": re[top_id]}
    return out, stats, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree_dir", type=Path)
    ap.add_argument("--pytlidar", type=Path, help="PyTLidar model dir (default <tree_dir>/02c_pytlidar)")
    ap.add_argument("--no-geodesic", action="store_true")
    ap.add_argument("--trunk", choices=["cloud", "zone"], default="cloud")
    args = ap.parse_args()
    w = args.tree_dir
    d = args.pytlidar or w / "02c_pytlidar"
    if not (d / "treeqsm_cylinders.csv").exists():
        print(json.dumps({"tree": w.name, "skipped": "no PyTLidar model"}))
        return
    sk = json.loads((w / "02_skeleton.json").read_text())
    cloud = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points)
    hy, stats, _ = graft(sk, d, cloud, geodesic=not args.no_geodesic, trunk=args.trunk)
    (w / "02c_skeleton.json").write_text(json.dumps(hy))
    print(json.dumps({"tree": w.name, **stats}))


if __name__ == "__main__":
    main()
