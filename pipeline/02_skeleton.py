"""Phase 2: level-set skeleton of a single tree.

Method (Verroust & Lazarus 2000, as used by TreeQSM):
  1. k-nearest-neighbour graph over the working (voxel) cloud. Disconnected pieces
     (photogrammetry gaps in thin twigs) are chained together: a minimum spanning tree
     over the pieces, where a link costs its gap, more when it runs across the branch
     direction at its ends. So a dotted twig becomes a chain of short links instead of
     a fan of long straight ones to the trunk ("--bridge chain", the default until Dec 8;
     "--bridge main": older rule, every piece straight to the largest one). Default since Dec 8,
     "--bridge route" (route_links): a limb piece joins where its whole route from the base is
     shortest (wood + ROUTE_PENALTY x gap), not at its nearest point; crumbs keep the chain links.
     Controlled cuts: right limb 61% vs 45%; where the two disagree, route links are right 87%
     (docs/notes/quality_metric.md, "Route links", "How good is the visual check?").
  2. Trunk base = the largest connected patch of the lowest slice (drops
     ground debris). Geodesic distance from all of its points. Gravity links (gravity_links):
     a part whose shortest path comes DOWN from the crown (a limb reached from above through a
     scan gap) gets a penalised link from its bottom to wood below, across gaps up to
     --gravity-gap-m, so it is reached from below as it grows.
  3. Slice by geodesic distance; split each slice into connected clusters.
     With --merge (the default until Dec 16), clusters of the same slice that overlap (arcs of one hollow
     limb ring) are merged, which removes the parallel "diamond" chains but pulls nearby forks together.
  4. Parent of a cluster = the cluster its shortest path to the base comes from.
  5. Smoothing of node positions along the tree (default since Dec 16: 1 Taubin iteration, forks free to move,
     tips and root fixed). Laplacian smoothing (3 passes, the default until then) cuts corners at bends and forks
     (limb axes 2-4 cm off the bark's centre, docs/notes/photo_analysis.md, Dec 14); Taubin does not shrink.
  6. Radius from the full-resolution points in the plane across the branch: a robust
     circle fit where the bark shell is resolved (recovers half rings seen from above,
     and re-centres the node), else the median distance to the axis.

Usage:
    python pipeline/02_skeleton.py work/<Tree_ID> [--cloud 01_voxel40mm.ply]
        [--smooth-iters 1] [--smooth laplacian|taubin|taubin-forks] [--merge] [--bridge route|chain|main]
        [--voxel-m 0.025] [--bin-m 0.04] [--k 16] [--max-edge-m 0.12] [--out 02_skeleton_raw] [--plot]
  --voxel-m other than 0.04 with the default --cloud: the working cloud is made from --ref at that voxel size
  (in memory, open3d's voxel_down_sample as 01_prepare). Defaults changed Dec 16 (see VOXEL_M); the run before:
  --voxel-m 0.04 --bin-m 0.06 --k 10 --merge --smooth laplacian --smooth-iters 3.

Writes into the work dir:
    <out>.json    nodes {id, xyz, radius, parent, level, n_points}
    <out>.obj     polylines, for overlaying in CloudCompare
    <out>.png     side views + trunk-base close-up over the cloud (with --plot)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

# Defaults since Dec 16 (docs/notes/photo_analysis.md, "Median radius, full run"): finer working cloud and slices, Taubin
# smoothing with forks free, no cluster merging; limb axes 3-4 cm closer to the bark's centre, photo F1 0.73 -> 0.81.
# Until Dec 15: --voxel-m 0.04 (the 01_voxel40mm.ply file) --bin-m 0.06 --k 10 --merge --smooth laplacian
# --smooth-iters 3.
VOXEL_M = 0.025         # working cloud spacing (made in memory from 01_clean.ply; 0.04 = the 01_voxel40mm.ply file)
BIN_M = 0.04            # slice width
K_DEFAULT = 16          # kNN graph neighbours
MAX_EDGE_M = 0.12       # kNN edges longer than this are dropped
SMOOTH_DEFAULT = "taubin-forks"
SMOOTH_ITERS_DEFAULT = 1
# Before Dec 16 (still used by evaluation/classical_limit.py): k, edge and slice width relative to the voxel size
K_NEIGHBOURS = 10
MAX_EDGE_FACTOR = 3.0   # kNN edges longer than this x voxel size are dropped
BIN_FACTOR = 1.5        # slice width = this x voxel size
BASE_SLICE_M = 0.10
BASE_RING_FACTOR = 1.4  # base points farther than this x median ring radius = ground debris
MIN_RADIUS_M = 0.003
CIRCLE_MIN_POINTS = 15      # circle fit only where the shell is resolved...
CIRCLE_MIN_RADIUS_M = 0.012 # ...i.e. enough points and a median radius of at least this
CIRCLE_MAX_GROWTH = 2.5     # accept a fitted radius up to this x the median-distance radius
CIRCLE_MAX_RMS = 0.35       # and only if the residual rms is below this share of the radius
SMOOTH_LAMBDA = 0.5
BRIDGE_ANGLE_WEIGHT = 1.0  # link cost = gap x (1 + this x (1 - |cos|) to the branch direction)
BRIDGE_DIR_RADIUS_M = 0.15 # branch direction at a link end: PCA of the piece's points within this
BRIDGE_ELONGATION = 3.0    # ...used only if clearly elongated (l1 > this x l2)
BRIDGE_SEARCH_M = 1.5      # candidate links between pieces up to this gap
DEFAULT_SMOOTH_ITERS = 3    # Laplacian passes before Dec 16 (evaluation/classical_limit.py); the CLI default: SMOOTH_ITERS_DEFAULT
GRAV_GAP_M = 0.5          # gravity links (see gravity_links): longest gap bridged below a hanging part...
GRAV_PENALTY = 2.0        # ...each costs this x its length in the shortest-path search
GRAV_MIN_DESCENT_M = 0.3  # a point "hangs" when its path from the base comes down this far after its highest point
GRAV_OK_DESCENT_M = 0.1   # a point is properly reached (a link target) when it descends at most this
GRAV_BOTTOM_M = 0.05      # links start from the lowest points of a hanging part (within this of its bottom)...
GRAV_RISE_M = 0.05        # ...and never go up by more than this
GRAV_MIN_POINTS = 20      # hanging parts smaller than this (~0.8 m of thin limb) are droop, not limbs: ignored (MIR3_T48)
GRAV_ROUNDS = 3
ROUTE_PENALTY = GRAV_PENALTY  # route links (--bridge route): a link costs this x its gap (2: best on controlled cuts)
ROUTE_CELL_M = 0.1        # each limb piece is offered one link per cell of this size of other wood...
ROUTE_MAX_LINKS = 400     # ...at most this many (the nearest)...
ROUTE_SLACK_M = 0.5       # ...at most this longer than its nearest link (longer: crumb chains pulled down)
ROUTE_MIN_POINTS = GRAV_MIN_POINTS  # pieces smaller than this are crumbs: chain links


def load_points(path):
    return np.asarray(o3d.io.read_point_cloud(str(path)).points)


def bin_m_of(args):
    """Slice width: --bin-m, or (0 / not given, as evaluation/classical_limit.py) BIN_FACTOR x the voxel size."""
    return getattr(args, "bin_m", None) or BIN_FACTOR * args.voxel_m


def knn_graph(pts, k, max_edge):
    dist, idx = cKDTree(pts).query(pts, k=k + 1)
    rows = np.repeat(np.arange(len(pts)), k)
    cols = idx[:, 1:].ravel()
    d = dist[:, 1:].ravel()
    keep = d <= max_edge
    return rows[keep], cols[keep], d[keep]


def end_direction(pts, i, members):
    """Unit branch direction of a piece at point i, or None where it is not elongated."""
    q = pts[members][np.linalg.norm(pts[members] - pts[i], axis=1) < BRIDGE_DIR_RADIUS_M]
    if len(q) < 3:
        return None
    q = q - q.mean(0)
    w, v = np.linalg.eigh(q.T @ q)
    return v[:, 2] if w[2] > BRIDGE_ELONGATION * max(w[1], 1e-12) else None


def chain_components(pts, rows, cols, d):
    """Connect the pieces through each other: Kruskal over candidate links between pieces
    (shortest gap of each pair within BRIDGE_SEARCH_M), cost raised for links that leave
    a piece sideways. Pieces with no candidate fall back to the shortest link to the tree."""
    n = len(pts)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(g, directed=False)
    if n_comp == 1:
        return rows, cols, d, 0
    members = [np.flatnonzero(labels == c) for c in range(n_comp)]
    trees = [cKDTree(pts[m]) for m in members]
    lo = np.array([pts[m].min(0) for m in members])
    hi = np.array([pts[m].max(0) for m in members])
    cand = []
    for a in range(n_comp):
        box_gap = np.linalg.norm(np.maximum(0, np.maximum(lo[a] - hi, lo - hi[a])), axis=1)
        for b in np.flatnonzero(box_gap <= BRIDGE_SEARCH_M):
            if b <= a:
                continue
            small, big = (a, b) if len(members[a]) <= len(members[b]) else (b, a)
            gap, j = trees[big].query(pts[members[small]])
            k = np.argmin(gap)
            if gap[k] > BRIDGE_SEARCH_M:
                continue
            i1, i2 = members[small][k], members[big][j[k]]
            v = (pts[i2] - pts[i1]) / max(gap[k], 1e-9)
            align = [abs(e @ v) for e in (end_direction(pts, i1, members[small]),
                                          end_direction(pts, i2, members[big])) if e is not None]
            miss = 1 - np.mean(align) if align else 0.5
            cand.append((gap[k] * (1 + BRIDGE_ANGLE_WEIGHT * miss), gap[k], i1, i2))
    cand.sort()
    root = np.arange(n_comp)

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    new_r, new_c, new_d = [], [], []
    for _, gap, i1, i2 in cand:
        a, b = find(labels[i1]), find(labels[i2])
        if a != b:
            root[a] = b
            new_r.append(i1); new_c.append(i2); new_d.append(gap)
    rows, cols, d = (np.concatenate([rows, new_r]).astype(int), np.concatenate([cols, new_c]).astype(int),
                     np.concatenate([d, new_d]))
    linked = len(new_r)
    if len({find(c) for c in range(n_comp)}) > 1:  # isolated pieces: old rule for those
        rows, cols, d, extra = bridge_components(pts, rows, cols, d)
        linked += extra
    return rows, cols, d, linked


def route_links(pts, rows, cols, d):
    """--bridge route: each limb piece (>= ROUTE_MIN_POINTS) joins where its whole route from the base is
    shortest, not at its nearest point. It is offered a link to every ROUTE_CELL_M cell of other wood within
    BRIDGE_SEARCH_M and at most ROUTE_SLACK_M longer than its nearest link, each costing ROUTE_PENALTY x the
    gap and usable only INTO the piece; a directed shortest-path search from the trunk base chooses. The
    piece keeps the one link it was entered by (weight = gap), so the result has the shape of the chain links
    and no piece becomes a shortcut between two others. Crumbs and pieces with nothing in reach: chain links.
    Why: where the scan misses a stretch of limb, the part above is often nearer to another limb than to its
    own stump; the stump is reached straight up the tree, the other limb only after a detour through the
    crown. Controlled cuts on 46 dense trees: right route 61% vs 45% (chain + gravity links), Dec 7
    (evaluation/classical_limit.py, docs/notes/quality_metric.md "Route links")."""
    n = len(pts)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(g, directed=False)
    if n_comp == 1:
        return rows, cols, d, 0
    size = np.bincount(labels); big = size.argmax()
    lr, lc, lg = [], [], []                                   # offered links: wood lr -> piece point lc
    limbs = [a for a in np.flatnonzero(size >= ROUTE_MIN_POINTS) if a != big]
    for a in limbs:
        m = np.flatnonzero(labels == a)
        lo, hi = pts[m].min(0) - BRIDGE_SEARCH_M, pts[m].max(0) + BRIDGE_SEARCH_M
        cand = np.flatnonzero(np.all((pts >= lo) & (pts <= hi), axis=1) & (labels != a))
        if not len(cand):
            continue
        gap, j = cKDTree(pts[m]).query(pts[cand], distance_upper_bound=BRIDGE_SEARCH_M)
        ok = np.isfinite(gap)
        if not ok.any():
            continue
        ok &= gap <= gap[ok].min() + ROUTE_SLACK_M
        cand, gap, j = cand[ok], gap[ok], j[ok]
        cell = np.floor(pts[cand] / ROUTE_CELL_M).astype(int)
        order = np.lexsort((gap, cell[:, 2], cell[:, 1], cell[:, 0]))
        first = np.ones(len(order), bool); cs = cell[order]; first[1:] = np.any(cs[1:] != cs[:-1], axis=1)
        sel = order[first]; sel = sel[np.argsort(gap[sel])][:ROUTE_MAX_LINKS]
        lr += list(cand[sel]); lc += list(m[j[sel]]); lg += list(np.maximum(gap[sel], 1e-3))
    linked = 0
    if lr:
        lr, lc, lg = np.array(lr, int), np.array(lc, int), np.array(lg)
        gk = coo_matrix((d, (rows, cols)), shape=(n, n)).tocsr(); gk = gk.maximum(gk.T)
        base, _ = trunk_base(pts, gk.tocoo())
        gd = (gk + coo_matrix((ROUTE_PENALTY * lg, (lr, lc)), shape=(n, n)).tocsr()).tocsr()
        dist, pred = dijkstra(gd, directed=True, indices=base, min_only=True, return_predecessors=True)[:2]
        link_gap = {(int(r), int(c)): float(x) for r, c, x in zip(lr, lc, lg)}
        new_r, new_c, new_d = [], [], []
        for a in limbs:
            m = np.flatnonzero((labels == a) & np.isfinite(dist))
            entered = m[(pred[m] >= 0) & (labels[np.maximum(pred[m], 0)] != a)]
            if not len(entered):
                continue
            e = entered[np.argmin(dist[entered])]          # the piece's first point reached from outside it
            new_r.append(int(pred[e])); new_c.append(int(e)); new_d.append(link_gap[(int(pred[e]), int(e))])
        rows, cols, d = np.r_[rows, new_r].astype(int), np.r_[cols, new_c].astype(int), np.r_[d, new_d]
        linked = len(new_r)
    rows, cols, d, chained = chain_components(pts, rows, cols, d)   # crumbs and the rest
    return rows, cols, d, linked + chained


def bridge_components(pts, rows, cols, d):
    """Connect every component to the tree, at its closest point.

    The tree is the LARGEST component. (It used to be the one holding the lowest point; in
    Tree_001 that was a 3-point speck under the trunk, so the whole tree and all crown fragments
    were bridged to it, giving a "starburst" of long straight links. For trees whose lowest
    point is on the trunk both rules pick the same component, so they are unaffected.)"""
    n = len(pts)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(g, directed=False)
    if n_comp == 1:
        return rows, cols, d, 0
    in_main = labels == np.bincount(labels).argmax()
    main_idx, other_idx = np.where(in_main)[0], np.where(~in_main)[0]
    gap, nearest = cKDTree(pts[in_main]).query(pts[~in_main])
    new_r, new_c, new_d = [], [], []
    for comp in np.unique(labels[other_idx]):
        j = np.argmin(np.where(labels[other_idx] == comp, gap, np.inf))
        new_r.append(other_idx[j]); new_c.append(main_idx[nearest[j]]); new_d.append(gap[j])
    return (np.concatenate([rows, new_r]), np.concatenate([cols, new_c]),
            np.concatenate([d, new_d]), len(new_r))


def gravity_links(pts, graph, base, gap_m=GRAV_GAP_M):
    """Gravity prior: wood is reached from below. Where the scan misses a stretch of a limb, the limb
    stays connected only through the crown, so its shortest path from the base goes up a neighbouring
    limb and back down, and the level-set skeleton hangs it from the crown (MIR2_T134, MIR3_T40).
    Here: run the shortest-path search, measure how far each point's path DESCENDS after its highest
    point; points descending more than GRAV_MIN_DESCENT_M hang. For each hanging part (connected
    hanging points), link its BOTTOM (lowest points) to the nearest properly reached point (descent
    <= GRAV_OK_DESCENT_M) at most gap_m away and not higher, at GRAV_PENALTY x the gap length.
    Repeated GRAV_ROUNDS times (a fixed part changes the descent of others). Only the bottom is
    linked, so a hanging point that merely passes close to another limb in the crown is not joined
    to it. Returns the graph with the links and [(gap_m, part_points), ...]."""
    n = len(pts); z = pts[:, 2]; added = []
    for _ in range(GRAV_ROUNDS):
        geo, pred = dijkstra(graph, directed=False, indices=base, min_only=True, return_predecessors=True)[:2]
        reach = np.isfinite(geo)
        maxz = z.copy()
        for i in np.argsort(geo):                              # parents come first along each path
            if reach[i] and pred[i] >= 0:
                maxz[i] = max(maxz[i], maxz[pred[i]])
        descent = maxz - z
        hang = reach & (descent > GRAV_MIN_DESCENT_M)
        ok = reach & (descent <= GRAV_OK_DESCENT_M)
        if not hang.any() or not ok.any():
            break
        part = components_within(graph.tocoo(), hang, n)
        kd = cKDTree(pts[ok]); ok_idx = np.flatnonzero(ok)
        new = []
        for c in np.unique(part[hang]):
            members = np.flatnonzero(hang & (part == c))
            if len(members) < GRAV_MIN_POINTS:
                continue
            bottom = members[z[members] <= z[members].min() + GRAV_BOTTOM_M]
            best = None
            for h in bottom:
                for dist, j in zip(*kd.query(pts[h], k=16, distance_upper_bound=gap_m)):
                    if not np.isfinite(dist):
                        break
                    t = ok_idx[j]
                    if z[t] <= z[h] + GRAV_RISE_M and (best is None or dist < best[0]):
                        best = (dist, h, t); break
            if best is not None:
                new.append(best); added.append((round(float(best[0]), 3), int(len(members))))
        if not new:
            break
        r = [h for _, h, _ in new]; c_ = [t for _, _, t in new]; w = [max(dist, 1e-3) * GRAV_PENALTY for dist, _, _ in new]
        link = coo_matrix((w + w, (r + c_, c_ + r)), shape=(n, n)).tocsr()
        graph = _add_edges(graph, link)
    return graph, added


def _add_edges(graph, link):
    """Union of two weighted graphs, keeping the smaller weight where both have an edge."""
    a = graph.tocoo(); b = link.tocoo()
    rows = np.concatenate([a.row, b.row]); cols = np.concatenate([a.col, b.col]); w = np.concatenate([a.data, b.data])
    order = np.lexsort((w, cols, rows))
    rows, cols, w = rows[order], cols[order], w[order]
    first = np.ones(len(rows), bool); first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    return coo_matrix((w[first], (rows[first], cols[first])), shape=graph.shape).tocsr()


def components_within(graph_coo, mask, n):
    """Connected components of the graph restricted to edges whose both ends satisfy mask."""
    keep = mask[graph_coo.row] & mask[graph_coo.col]
    sub = coo_matrix((np.ones(keep.sum()), (graph_coo.row[keep], graph_coo.col[keep])), shape=(n, n))
    return connected_components(sub, directed=False)[1]


def trunk_base(pts, graph_coo):
    """Largest connected patch of the lowest slice, minus points far outside the trunk ring."""
    in_slice = pts[:, 2] < pts[:, 2].min() + BASE_SLICE_M
    labels = components_within(graph_coo, in_slice, len(pts))
    patch = np.bincount(labels[in_slice]).argmax()
    base = np.where(in_slice & (labels == patch))[0]
    centre = np.median(pts[base, :2], axis=0)
    r = np.linalg.norm(pts[base, :2] - centre, axis=1)
    return base[r <= BASE_RING_FACTOR * np.median(r)], int(in_slice.sum())


def level_set_clusters(pts, graph, base, bin_m):
    n = len(pts)
    geo, pred, _ = dijkstra(graph, directed=False, indices=base, min_only=True,
                            return_predecessors=True)
    level = np.floor(geo / bin_m).astype(int)
    g = graph.tocoo()
    same = level[g.row] == level[g.col]
    sub = coo_matrix((np.ones(same.sum()), (g.row[same], g.col[same])), shape=(n, n))
    _, cluster = connected_components(sub, directed=False)
    return cluster, level, geo, pred


def merge_overlapping(pts, cluster, level, voxel_m):
    """Union clusters of the same level whose extents overlap (d < spread_a + spread_b + voxel)."""
    n_cl = cluster.max() + 1
    counts = np.bincount(cluster, minlength=n_cl)
    cen = np.zeros((n_cl, 3))
    np.add.at(cen, cluster, pts)
    cen /= counts[:, None]
    spread = np.zeros(n_cl)
    np.maximum.at(spread, cluster, np.linalg.norm(pts - cen[cluster], axis=1))
    cl_level = np.zeros(n_cl, dtype=int)
    cl_level[cluster] = level

    root = np.arange(n_cl)

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    merged = 0
    order = np.argsort(cl_level)
    bounds = np.searchsorted(cl_level[order], np.unique(cl_level))
    for cs in np.split(order, bounds[1:]):
        if len(cs) < 2:
            continue
        d = np.linalg.norm(cen[cs][:, None] - cen[cs][None], axis=2)
        lim = spread[cs][:, None] + spread[cs][None] + voxel_m
        for i, j in zip(*np.where(np.triu(d < lim, 1))):
            a, b = find(cs[i]), find(cs[j])
            if a != b:
                root[b] = a
                merged += 1
    reps = np.array([find(c) for c in range(n_cl)])
    _, new_id = np.unique(reps, return_inverse=True)
    return new_id[cluster], merged


def cluster_parents(cluster, geo, pred):
    """Walk each cluster's lowest point down its shortest path until another cluster."""
    n_cl = cluster.max() + 1
    first = np.full(n_cl, -1)
    for i in np.argsort(geo):
        if first[cluster[i]] < 0:
            first[cluster[i]] = i
    parent = np.full(n_cl, -1)
    for c in range(n_cl):
        i = first[c]
        while i >= 0 and cluster[i] == c:
            i = pred[i]
        parent[c] = cluster[i] if i >= 0 else -1
    return parent


def taubin_positions(xyz, parent, iters, lam=0.5, mu=-0.53, rounds=10, forks=False):
    """Taubin smoothing (a shrink step, then an inflate step): smooths zigzags without pulling bends inwards.
    Root and tips stay; forks stay too unless forks=True (a fork node sitting low between its limbs then moves:
    fixed forks keep step-downs in the trunk, Dec 15)."""
    n = len(parent); c = np.flatnonzero(parent >= 0)
    adj = coo_matrix((np.ones(2 * len(c)), (np.r_[c, parent[c]], np.r_[parent[c], c])), shape=(n, n)).tocsr()
    deg = np.asarray(adj.sum(1)).ravel()
    movable = (parent >= 0) & ((deg == 2) | (forks & (deg > 2)))
    xyz = xyz.copy()
    for k in range(2 * rounds * iters):
        f = lam if k % 2 == 0 else mu
        xyz[movable] += f * (adj @ xyz / np.maximum(deg, 1)[:, None] - xyz)[movable]
    return xyz


def smooth_positions(xyz, parent, iters):
    """Laplacian smoothing over the tree; root and tips stay fixed."""
    n = len(parent)
    nbr_sum_idx = [[] for _ in range(n)]
    for c, p in enumerate(parent):
        if p >= 0:
            nbr_sum_idx[c].append(p)
            nbr_sum_idx[p].append(c)
    movable = np.array([parent[c] >= 0 and len(nbr_sum_idx[c]) >= 2 for c in range(n)])
    xyz = xyz.copy()
    for _ in range(iters):
        avg = np.array([xyz[nb].mean(0) if nb else xyz[i] for i, nb in enumerate(nbr_sum_idx)])
        xyz[movable] += SMOOTH_LAMBDA * (avg[movable] - xyz[movable])
    return xyz


def fit_circle(xy):
    """Algebraic (Kasa) circle fit; returns centre (2,), radius, rms residual."""
    A = np.column_stack([xy, np.ones(len(xy))])
    b = -(xy ** 2).sum(axis=1)
    (D, E, F), *_ = np.linalg.lstsq(A, b, rcond=None)
    centre = -0.5 * np.array([D, E])
    r2 = centre @ centre - F
    if r2 <= 0:
        return centre, 0.0, np.inf
    r = np.sqrt(r2)
    res = np.linalg.norm(xy - centre, axis=1) - r
    return centre, r, np.sqrt(np.mean(res ** 2))


def estimate_radii(centroids, parent, cluster_full, ref_pts):
    """Radius per cluster from the full-resolution points in the plane across the branch.

    Drone photos mostly see the top of a limb, so a slice is often a half ring whose
    centroid sits off-centre and whose median distance underestimates the radius.
    Where the shell is resolved, a robust circle fit recovers the radius and the true
    centre (the node is moved there); otherwise the median distance is used.
    Returns radii, corrected centres, and which nodes used the circle fit.
    """
    radii = np.full(len(centroids), MIN_RADIUS_M)
    centres = centroids.copy()
    fitted = np.zeros(len(centroids), dtype=bool)
    order = np.argsort(cluster_full)
    bounds = np.searchsorted(cluster_full[order], np.arange(len(centroids) + 1))
    for c in range(len(centroids)):
        q = ref_pts[order[bounds[c]:bounds[c + 1]]]
        if len(q) < 3:
            continue
        axis = centroids[c] - centroids[parent[c]] if parent[c] >= 0 else np.array([0, 0, 1.0])
        norm = np.linalg.norm(axis)
        axis = axis / norm if norm > 1e-9 else np.array([0, 0, 1.0])
        u = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(axis, u)
        v = q - centroids[c]
        xy = np.column_stack([v @ u, v @ w])
        r_med = max(np.median(np.linalg.norm(xy, axis=1)), MIN_RADIUS_M)
        radii[c] = r_med
        if len(q) < CIRCLE_MIN_POINTS or r_med < CIRCLE_MIN_RADIUS_M:
            continue
        centre, r, rms = fit_circle(xy)
        if np.isfinite(rms):  # one robust pass: drop halo outliers, refit
            res = np.abs(np.linalg.norm(xy - centre, axis=1) - r)
            keep = res <= max(3 * np.median(res), 1e-4)
            if keep.sum() >= CIRCLE_MIN_POINTS:
                centre, r, rms = fit_circle(xy[keep])
        plausible = (r_med <= r <= CIRCLE_MAX_GROWTH * r_med and rms <= CIRCLE_MAX_RMS * r
                     and np.linalg.norm(centre) <= r)
        if plausible:
            radii[c] = r
            centres[c] = centroids[c] + centre[0] * u + centre[1] * w
            fitted[c] = True
    return radii, centres, fitted


def save_obj_polylines(path, xyz, parent):
    with open(path, "w") as f:
        for p in xyz:
            f.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
        for c, p in enumerate(parent):
            if p >= 0:
                f.write(f"l {p + 1} {c + 1}\n")


def plot(path, cloud_pts, xyz, parent, radius, base_pts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    child = np.where(parent >= 0)[0]
    fig, axes = plt.subplots(1, 3, figsize=(22, 9), gridspec_kw={"width_ratios": [2, 2, 1.2]})
    views = [((0, 2), "side X-Z", None), ((1, 2), "side Y-Z", None), ((0, 2), "trunk base X-Z", 1.2)]
    for ax, ((a, b), title, zmax) in zip(axes, views):
        cp = cloud_pts if zmax is None else cloud_pts[cloud_pts[:, 2] < zmax]
        ax.scatter(cp[:, a], cp[:, b], s=0.05 if zmax is None else 0.3, c="0.75")
        if zmax is not None:
            ax.scatter(base_pts[:, a], base_pts[:, b], s=8, c="tab:orange", label="base sources")
            ax.legend(loc="upper right")
        sel = child if zmax is None else child[xyz[child, 2] < zmax]
        segs = np.stack([xyz[parent[sel]][:, [a, b]], xyz[sel][:, [a, b]]], axis=1)
        ax.add_collection(LineCollection(segs, colors="tab:blue", linewidths=0.4 + 60 * radius[sel]))
        ax.scatter(xyz[parent < 0, a], xyz[parent < 0, b], s=60, c="tab:red", marker="x", zorder=5)
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_title(f"{title}  (line width ~ radius, red x = root)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def build_skeleton(pts, ref, rows, cols, d, bridge, args):
    """Links (bridge), shortest paths, level-set clusters, node positions and radii: the skeleton of one run."""
    from types import SimpleNamespace
    n = len(pts)
    rows, cols, d, bridged = bridge(pts, rows, cols, d)
    graph = coo_matrix((d, (rows, cols)), shape=(n, n)).tocsr()
    graph = graph.maximum(graph.T)

    base, base_slice_total = trunk_base(pts, graph.tocoo())
    gravity = []
    if args.gravity_gap_m > 0:
        graph, gravity = gravity_links(pts, graph, base, args.gravity_gap_m)
    bin_m = bin_m_of(args)
    cluster, level, geo, pred = level_set_clusters(pts, graph, base, bin_m)
    n_before_merge = cluster.max() + 1
    merged = 0
    if not args.no_merge:
        cluster, merged = merge_overlapping(pts, cluster, level, args.voxel_m)
    parent = cluster_parents(cluster, geo, pred)

    n_cl = cluster.max() + 1
    counts = np.bincount(cluster, minlength=n_cl)
    centroids = np.zeros((n_cl, 3))
    np.add.at(centroids, cluster, pts)
    centroids /= counts[:, None]
    cl_level = np.zeros(n_cl, dtype=int)
    np.maximum.at(cl_level, cluster, level)
    # the root sits at the centre of the base patch, at ground height
    root = int(np.where(parent < 0)[0][0])
    centroids[root] = [*pts[base, :2].mean(0), pts[base, 2].min()]
    # radii are measured before smoothing: smoothing moves nodes off their own points
    _, nearest = cKDTree(pts).query(ref)  # each full-res point inherits its nearest working point's cluster
    radii, centroids, fitted = estimate_radii(centroids, parent, cluster[nearest], ref)
    if args.smooth_iters:
        mode = getattr(args, "smooth", "laplacian")
        if mode == "laplacian":
            centroids = smooth_positions(centroids, parent, args.smooth_iters)
        else:
            centroids = taubin_positions(centroids, parent, args.smooth_iters, forks=mode == "taubin-forks")
    return SimpleNamespace(bridged=bridged, base=base, base_slice_total=base_slice_total, gravity=gravity,
                           cluster=cluster, level=level, n_before_merge=n_before_merge, merged=merged, parent=parent,
                           n_cl=n_cl, counts=counts, centroids=centroids, cl_level=cl_level, root=root,
                           radii=radii, fitted=fitted)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir", type=Path)
    ap.add_argument("--cloud", default="01_voxel40mm.ply", help="working cloud in the work dir")
    ap.add_argument("--ref", default="01_clean.ply", help="full-resolution cloud for radii")
    ap.add_argument("--voxel-m", type=float, default=VOXEL_M, help="spacing of the working cloud")
    ap.add_argument("--smooth-iters", type=int, default=SMOOTH_ITERS_DEFAULT,
                    help="smoothing iterations (0: off; Laplacian: passes, Taubin: 10 rounds each)")
    ap.add_argument("--smooth", choices=["laplacian", "taubin", "taubin-forks"], default=SMOOTH_DEFAULT,
                    help="laplacian: the original (cuts corners); taubin: no shrinking, forks and tips fixed; "
                         "taubin-forks (default): forks move too")
    ap.add_argument("--bin-m", type=float, default=BIN_M, help="slice width")
    ap.add_argument("--k", type=int, default=K_DEFAULT, help="kNN graph neighbours")
    ap.add_argument("--max-edge-m", type=float, default=MAX_EDGE_M, help="longest kNN edge")
    ap.add_argument("--merge", dest="no_merge", action="store_false",
                    help="merge overlapping same-level clusters (the default until Dec 16)")
    ap.add_argument("--no-merge", dest="no_merge", action="store_true", help="keep them (default)")
    ap.set_defaults(no_merge=True)
    ap.add_argument("--bridge", choices=["route", "chain", "main"], default="route",
                    help="route: limb pieces join where their route from the base is shortest (default since Dec 8, "
                         "route_links); chain: pieces linked through each other (default until Dec 8); main: each "
                         "straight to the tree")
    ap.add_argument("--gravity-gap-m", type=float, default=GRAV_GAP_M,
                    help="gravity links below hanging parts up to this gap (0: off, the behaviour before Nov 24)")
    ap.add_argument("--out", default="02_skeleton_raw", help="output file stem")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    ref = load_points(args.work_dir / args.ref)
    if args.voxel_m != 0.04 and args.cloud == "01_voxel40mm.ply":   # another working resolution, from the full cloud
        pts = np.asarray(o3d.io.read_point_cloud(str(args.work_dir / args.ref)).voxel_down_sample(args.voxel_m).points)
    else:
        pts = load_points(args.work_dir / args.cloud)
    n = len(pts)

    max_edge = args.max_edge_m or MAX_EDGE_FACTOR * args.voxel_m     # 0: relative to the voxel (before Dec 16)
    rows, cols, d = knn_graph(pts, args.k, max_edge)
    bridge = {"chain": chain_components, "main": bridge_components, "route": route_links}[args.bridge]
    S = build_skeleton(pts, ref, rows, cols, d, bridge, args)
    bridged, base, base_slice_total, gravity = S.bridged, S.base, S.base_slice_total, S.gravity
    n_before_merge, merged, parent, n_cl, counts = S.n_before_merge, S.merged, S.parent, S.n_cl, S.counts
    centroids, cl_level, root, radii, fitted = S.centroids, S.cl_level, S.root, S.radii, S.fitted

    n_children = np.bincount(parent[parent >= 0], minlength=n_cl)
    edge = np.linalg.norm(centroids[parent >= 0] - centroids[parent[parent >= 0]], axis=1)
    stats = {
        "working_points": n, "reference_points": len(ref), "bridge": args.bridge, "bridged_components": int(bridged),
        "gravity_links": len(gravity), "gravity_gap_m": [g for g, _ in gravity],
        "base_points": {"slice": base_slice_total, "used": int(len(base))},
        "clusters_before_merge": int(n_before_merge), "merges": int(merged),
        "smooth_iters": args.smooth_iters,
        "nodes": int(n_cl), "roots": int((parent < 0).sum()),
        "forks": int((n_children >= 2).sum()), "tips": int((n_children == 0).sum()),
        "edge_m": {"median": round(float(np.median(edge)), 3), "max": round(float(edge.max()), 3)},
        "circle_fitted_nodes": int(fitted.sum()),
        "radius_m": {"root": round(float(radii[root]), 3), "median": round(float(np.median(radii)), 4),
                     "max": round(float(radii.max()), 3)},
    }
    print(json.dumps(stats, indent=2))

    nodes = [{"id": int(c), "xyz": centroids[c].round(4).tolist(), "radius": round(float(radii[c]), 4),
              "parent": int(parent[c]), "level": int(cl_level[c]), "n_points": int(counts[c])}
             for c in range(n_cl)]
    out = {"source_cloud": args.cloud, "params": {
        "k": args.k, "max_edge_m": max_edge, "voxel_m": args.voxel_m, "smooth": args.smooth,
        "bin_m": bin_m_of(args), "merge": not args.no_merge,
        "smooth_iters": args.smooth_iters, "gravity_gap_m": args.gravity_gap_m}, "stats": stats, "nodes": nodes}
    (args.work_dir / f"{args.out}.json").write_text(json.dumps(out))
    save_obj_polylines(args.work_dir / f"{args.out}.obj", centroids, parent)
    if args.plot:
        plot(args.work_dir / f"{args.out}.png", ref[::4], centroids, parent, radii, pts[base])


if __name__ == "__main__":
    main()
