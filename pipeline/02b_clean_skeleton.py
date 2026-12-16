"""Phase 2 (steps 6-8): clean the raw skeleton, split it into branches, resample.

Steps:
  0. Remove false links: long segments with little cloud along them (gap bridges), with their subtree
     if it is short; kept when the scan-free run is within the scan's own link distance and the join is
     plausible (no turn back, no radius inversion, no hanging).
     Remove "diamonds": branches running alongside another branch (close in
     3D but far along the tree), and short stubs leaving the trunk near the ground.
  1. Prune short tip stubs (halo noise), a few passes. Off by default since Dec 16 (--prune-tip-stubs): the
     photos show most stubs are real twigs.
  2. Split into branches: at each fork the child with the longest subtree
     continues the parent branch; the others start new branches.
     Depth: 0 trunk, 1 main limb, 2 secondary, 3+ shoots.
  3. Radii per branch: re-estimate slices next to forks from their neighbours
     (they span several limbs), Gaussian smoothing over arc length, best-fit
     never-thickening taper (isotonic regression), capped at the parent's fork radius.
     Thin wood (< GL_THICK_M), whose measured radius is the scan's floor, takes the pipe model:
     radius ~ growth length ^ GL_EXPONENT (0.37 since Dec 16, 0.5 before), with the factor
     fitted on the tree's own thick wood; never thicker than measured.
  5. Trunk profile: the real trunk outline (24 directions per level, smoothed), up to the crotch.
     If the trunk line runs systematically outside it, the line is snapped onto its centre.
  3b. Default since Dec 16 (--radius-from-bark 50; 0 turns it off, the run before; docs/notes/photo_analysis.md
     Dec 14-16): move each node across its branch until the bark points nearest to it lie one radius away
     (moves averaged along the wood, then a non-shrinking smooth), and measure the radius again from those
     points (P-th percentile of their distance to the axis), cleaned as in step 3. Twice. --recentre alone:
     the move only.
  4. Resample: keep forks and tips, drop in-between nodes closer than
     clamp(3 x radius, min, max) to the last kept node. Each side branch gets a start node at the
     parent's surface with its own radius (else its first edge is a cone from the parent's radius).

Usage:
    python pipeline/02b_clean_skeleton.py work/<Tree_ID> [--plot] [--recentre] [--radius-from-bark 50]
        [--prune-tip-stubs] [--no-pipe-model]
  The run before Dec 16: --radius-from-bark 0 --prune-tip-stubs (and GL_EXPONENT 0.5).

Reads 02_skeleton_raw.json, writes:
    02_skeleton.json   nodes {id, xyz, radius, parent, branch_id},
                       branches {id, parent, depth, length_m, nodes},
                       trunk_profile {z, angles, centre, radius} (real trunk outline up to the crotch)
    02_skeleton.obj    polylines, for CloudCompare
    02_skeleton.png    side views coloured by branch depth (with --plot)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

MIN_STUB_M = 0.10        # tip branches shorter than this are removed
STUB_PASSES = 2
PARALLEL_NEAR_M = 0.05   # + node radius: "running alongside" distance in 3D
PARALLEL_PATH_M = 0.20   # ... while at least this far apart along the tree
PARALLEL_FRACTION = 0.5  # share of a branch's nodes running alongside -> duplicate
BASAL_Z_M = 0.40         # main-limb branches forking off the trunk below this...
BASAL_MAX_LEN_M = 0.50   # ...and shorter than this are basal stubs (debris, flare)
BRIDGE_MIN_LEN_M = 0.12  # segments at least this long are checked against the cloud...
BRIDGE_MIN_SUPPORT = 0.5  # ...and are false links (gap bridges through air) below this support...
BRIDGE_TOL_M = 0.02      # (a sample is supported if a cloud point lies within radius + this)
BRIDGE_MAX_SUBTREE_M = 0.6  # ...their subtree is removed if no longer than this (else kept, counted)...
BRIDGE_GAP_OK_M = 3 * 0.04 + BRIDGE_TOL_M  # ...unless the scan-free run is within the scan's own link distance
                         # (02_skeleton: 3 x 40 mm voxel, + one sample) and the join is plausible:
BRIDGE_KINK_MAX_DEG = 90.0  # not turning back on the wood before it (quality_metric.KINK_MAX)
BRIDGE_RADIUS_INV = 1.2     # not thicker than its parent (quality_metric.RADIUS_INV)
BRIDGE_BELOW_SHARE = 0.5    # not hanging: less than this share of its wood below the join (validate_trees.HANG_BELOW_SHARE;
                            # "below" = more than BRIDGE_TOL_M under it, so level wood is not hanging)
TRUNK_LEVEL_M = 0.04     # trunk profile: one outline every this much height
TRUNK_ANGLES = 24        # directions per outline
TRUNK_GRID_M = 0.02      # 2D grid cell for splitting a level into connected pieces
TRUNK_SPLIT_SHARE = 0.15  # a level with 2+ pieces holding this share of points each = crotch reached
TRUNK_MIN_PIECE_SHARE = 0.05  # pieces smaller than this share of a level are noise, not trunk
TRUNK_OUTER_PCT = 90     # outer surface = this percentile of distance from the centre (halo-robust)
TRUNK_MAX_SPREAD = 1.4   # stop if a level spreads this much wider than the one below
TRUNK_MAX_LOBE = 1.6     # cap each direction at this x the level's median radius
TRUNK_SPREAD_FROM_LEVEL = 2  # the spread check starts at this level (base levels can be partial rings)
SNAP_POKE_M = 0.05       # trunk node "sticks out" of the measured trunk by more than this...
SNAP_MIN_NODES = 3       # ...and only if at least this many do (above the base): snap the trunk line
SNAP_SKIP_BASE_M = 0.05  # the base node is ignored (the bottom ring can be partial)
TRUNK_SMOOTH_Z_M = 0.06  # Gaussian smoothing of the outline over height...
TRUNK_SMOOTH_ANGLE_BINS = 1.0  # ...and around the circle (in direction bins)
TRUNK_MAX_Z_M = 2.0      # safety stop
RADIUS_SIGMA_M = 0.08    # Gaussian smoothing of radius along each branch (arc length)
FORK_EXCLUDE_FACTOR = 1.5  # slices within this x radius of a fork are re-estimated from neighbours
MIN_RADIUS_M = 0.003
GL_THICK_M = 0.02        # wood at least this thick: the scan measures its radius (kept as measured)...
GL_THIN_M = 0.01         # ...below this the measured radius is the scan's floor (~7 mm whatever the twig):
GL_EXPONENT = 0.37       # (0.5 until Dec 16: pipe ratio 0.86 vs 0.84, photo F1 0.775 vs 0.783) thin wood takes the pipe model, radius = a x growth length ^ this (cross-section
                         # proportional to the wood it carries), a fitted on the tree's own thick wood; blended between
GL_TIP_M = 0.02          # a tip carries its own few cm of wood
SPACING_RADIUS_FACTOR = 3.0
MIN_SPACING_M = 0.04
RADIUS_FROM_BARK_PCT = 50.0  # step 3b by default (Dec 16): median; 35th made 2-10 cm limbs too thin in the photos
RC_MIN_RADIUS_M = 0.01   # re-centring: only wood at least this thick moves...
RC_MIN_POINTS = 15       # ...with at least this many bark points assigned to the node...
RC_REACH = 2.5           # ...taken within max(this x radius, radius + RC_REACH_PLUS_M) of the axis
RC_REACH_PLUS_M = 0.04
RC_MAX_MOVE_PLUS_M = 0.02  # a node moves at most its radius + this per round
RB_MIN_POINTS = 8        # radius from the bark: nodes with fewer assigned points keep their radius

from pipeline_paths import apply_constants  # noqa: E402
CONSTANTS_CHANGED = apply_constants("02b_clean_skeleton", globals())   # a variant's own values (pipeline_paths)
MAX_SPACING_M = 0.20


def children_of(parent):
    ch = [[] for _ in parent]
    for c, p in enumerate(parent):
        if p >= 0:
            ch[p].append(c)
    return ch


def edge_len(xyz, parent, c):
    return np.linalg.norm(xyz[c] - xyz[parent[c]]) if parent[c] >= 0 else 0.0


def topo_order(parent):
    """Nodes ordered so every parent comes before its children."""
    ch = children_of(parent)
    order = [int(r) for r in np.where(parent < 0)[0]]
    for i in order:
        order.extend(ch[i])
    return order


def prune_stubs(xyz, parent, alive):
    removed = 0
    for _ in range(STUB_PASSES):
        ch = children_of(np.where(alive, parent, -2))
        ch = [[c for c in cs if alive[c]] for cs in ch]
        for tip in np.where(alive)[0]:
            if ch[tip]:
                continue
            # walk down to the fork, measuring the stub length
            chain, length, i = [tip], 0.0, tip
            while parent[i] >= 0 and len(ch[parent[i]]) == 1:
                length += edge_len(xyz, parent, i)
                i = parent[i]
                chain.append(i)
            if parent[i] < 0:
                continue  # never remove the trunk
            length += edge_len(xyz, parent, i)
            if length < MIN_STUB_M:
                alive[chain] = False
                removed += len(chain)
    return removed


def subtree(ch, root):
    out = [root]
    for i in out:
        out.extend(ch[i])
    return out


def path_lengths_from(xyz, parent, src, limit):
    c = np.where(parent >= 0)[0]
    w = np.linalg.norm(xyz[c] - xyz[parent[c]], axis=1)
    g = coo_matrix((w, (c, parent[c])), shape=(len(parent),) * 2)
    return dijkstra(g, directed=False, indices=src, limit=limit)


def remove_parallel(xyz, radius, parent, alive):
    """Diamonds: delete branches that run alongside another branch (close in 3D,
    far along the tree), shortest first. Children of a deleted branch are
    re-attached to the nearest surviving node outside their own subtree."""
    _, branches = split_branches(xyz, parent)
    kd = cKDTree(xyz)
    deleted = np.zeros(len(parent), dtype=bool)
    n_branches = 0
    for b in sorted(branches[1:], key=lambda b: len(b["nodes"])):
        own = [i for i in b["nodes"][1:] if not deleted[i]]
        if len(own) < 2:
            continue
        dist = path_lengths_from(xyz, parent, own, PARALLEL_PATH_M * 1.01)
        alongside = 0
        for row, i in enumerate(own):
            near = [j for j in kd.query_ball_point(xyz[i], PARALLEL_NEAR_M + radius[i])
                    if not deleted[j] and dist[row, j] > PARALLEL_PATH_M]
            alongside += bool(near)
        if alongside / len(own) >= PARALLEL_FRACTION:
            deleted[own] = True
            n_branches += 1

    ch = children_of(parent)
    for c in range(len(parent)):
        p = parent[c]
        if deleted[c] or p < 0 or not deleted[p]:
            continue
        banned = np.zeros(len(parent), dtype=bool)
        banned[subtree(ch, c)] = True
        ok = np.where(~deleted & ~banned)[0]
        parent[c] = ok[np.argmin(np.linalg.norm(xyz[ok] - xyz[c], axis=1))]
    alive &= ~deleted
    return n_branches, int(deleted.sum())


def plausible_short_link(xyz, radius, parent, c, sub, supported, length):
    """A weakly supported link that the scan itself would join: its longest scan-free run is within the scan's
    link distance, it does not turn back on the wood before it, is not thicker than its parent and its wood
    does not hang below the join."""
    p = parent[c]
    run = best = 0
    for s in supported:
        run = 0 if s else run + 1
        best = max(best, run)
    if best * length / (len(supported) - 1) > BRIDGE_GAP_OK_M:
        return False
    if parent[p] >= 0:
        u, v = xyz[p] - xyz[parent[p]], xyz[c] - xyz[p]
        cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)
        if np.degrees(np.arccos(np.clip(cos, -1, 1))) > BRIDGE_KINK_MAX_DEG:
            return False
    if radius[c] > BRIDGE_RADIUS_INV * radius[p]:
        return False
    seg = np.array([edge_len(xyz, parent, i) for i in sub])
    mid = 0.5 * (xyz[sub, 2] + xyz[parent[sub], 2])
    return seg[mid < xyz[p, 2] - BRIDGE_TOL_M].sum() < BRIDGE_BELOW_SHARE * seg.sum()


def remove_bridges(xyz, radius, parent, alive, ref_kd):
    """Long straight segments with little cloud along them are links drawn across gaps
    through empty air. Remove them with their (small) subtree, unless the gap is one the
    scan itself links and the join is plausible."""
    ch = children_of(parent)
    removed, kept_big, kept_short = 0, 0, 0
    for c in np.where(parent >= 0)[0]:
        if not alive[c]:
            continue
        a, b = xyz[parent[c]], xyz[c]
        length = np.linalg.norm(b - a)
        if length < BRIDGE_MIN_LEN_M:
            continue
        t = np.linspace(0, 1, max(2, int(length / 0.02) + 1))[:, None]
        hits = ref_kd.query_ball_point(a * (1 - t) + b * t, max(radius[c], 0.005) + BRIDGE_TOL_M)
        supported = np.array([len(h) > 0 for h in hits])
        if supported.mean() >= BRIDGE_MIN_SUPPORT:
            continue
        sub = subtree(ch, c)
        sub_len = length + sum(edge_len(xyz, parent, i) for i in sub[1:])
        if sub_len > BRIDGE_MAX_SUBTREE_M:
            kept_big += 1
        elif plausible_short_link(xyz, radius, parent, c, sub, supported, length):
            kept_short += 1
        else:
            alive[sub] = False
            removed += 1
    return removed, kept_big, kept_short


def trunk_profile(xyz, ref_pts, branches):
    """The real trunk outline, up to where it splits into limbs.

    Our circles can't follow the trunk: it's wider than the skeleton radius, not round,
    and widens upward into the crotch. Per level (every TRUNK_LEVEL_M) take the connected
    piece of points around the trunk axis (ground debris and other limbs drop out) and
    measure its outer surface in TRUNK_ANGLES directions from the piece's centre
    (TRUNK_OUTER_PCT percentile of the distance, robust to halo). Stop when the level
    splits into separate limbs or the piece suddenly spreads (a limb leaving sideways).
    Centres and radii are smoothed over height and angle; the mesher lofts them."""
    from scipy import ndimage
    from scipy.ndimage import gaussian_filter1d

    trunk = xyz[branches[0]["nodes"]]
    z0 = trunk[0, 2]
    angles = np.linspace(0, 2 * np.pi, TRUNK_ANGLES, endpoint=False)
    levels, centres, radii = [], [], []
    prev_extent = None
    z = z0 + TRUNK_LEVEL_M / 2
    while z < z0 + TRUNK_MAX_Z_M:
        q = ref_pts[np.abs(ref_pts[:, 2] - z) < TRUNK_LEVEL_M]
        if len(q) < 30:
            break
        axis_xy = np.array([np.interp(z, trunk[:, 2], trunk[:, j]) for j in range(2)])
        cell = np.floor((q[:, :2] - q[:, :2].min(0)) / TRUNK_GRID_M).astype(int)
        grid = np.zeros(cell.max(0) + 1, dtype=bool)
        grid[cell[:, 0], cell[:, 1]] = True
        labels, n = ndimage.label(grid, structure=np.ones((3, 3)))
        lab = labels[cell[:, 0], cell[:, 1]]
        counts = np.bincount(lab, minlength=n + 1)
        if levels and sum(counts[1:] >= TRUNK_SPLIT_SHARE * len(q)) >= 2:
            break  # split into limbs
        # the trunk is a hollow ring around the axis: among the substantial pieces (stray
        # points inside the ring are not), take the one whose centre is nearest the axis
        real = [k for k in range(1, n + 1) if counts[k] >= TRUNK_MIN_PIECE_SHARE * len(q)] or \
            [int(np.argmax(counts[1:])) + 1]
        best = min(real, key=lambda k: np.linalg.norm(q[lab == k, :2].mean(0) - axis_xy))
        piece = q[lab == best, :2]
        c = piece.mean(0)
        v = piece - c
        extent = np.percentile(np.linalg.norm(v, axis=1), TRUNK_OUTER_PCT)
        # a limb leaving sideways, not trunk. Not checked on the first levels: the very base
        # can be a thin partial ring (trunk cut off at ground level, e.g. Tree_006: 113 -> 187 mm)
        if prev_extent is not None and len(levels) >= TRUNK_SPREAD_FROM_LEVEL and \
                extent > TRUNK_MAX_SPREAD * prev_extent:
            break
        ang = np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi)
        dist = np.linalg.norm(v, axis=1)
        bins = np.floor(ang / (2 * np.pi) * TRUNK_ANGLES).astype(int) % TRUNK_ANGLES
        r = np.full(TRUNK_ANGLES, np.nan)
        for k in range(TRUNK_ANGLES):
            if (bins == k).sum() >= 3:
                r[k] = np.percentile(dist[bins == k], TRUNK_OUTER_PCT)
        if np.isnan(r).all():
            break
        r = np.minimum(r, TRUNK_MAX_LOBE * np.nanmedian(r))  # a limb leaving sideways isn't trunk
        ok = ~np.isnan(r)  # fill unseen directions around the circle
        r = np.interp(angles, np.concatenate([angles[ok] - 2 * np.pi, angles[ok], angles[ok] + 2 * np.pi]),
                      np.tile(r[ok], 3))
        levels.append(z)
        centres.append(c)
        radii.append(r)
        prev_extent = extent
        z += TRUNK_LEVEL_M
    if len(levels) < 3:
        return None
    sigma = TRUNK_SMOOTH_Z_M / TRUNK_LEVEL_M
    centres = gaussian_filter1d(np.array(centres), sigma, axis=0, mode="nearest")
    radii = gaussian_filter1d(np.array(radii), sigma, axis=0, mode="nearest")
    radii = gaussian_filter1d(radii, TRUNK_SMOOTH_ANGLE_BINS, axis=1, mode="wrap")
    levels[0] = z0  # flat bottom at ground level
    return {"z": np.round(levels, 4).tolist(), "angles": TRUNK_ANGLES,
            "centre": centres.round(4).tolist(), "radius": radii.round(4).tolist()}


def snap_trunk_to_profile(xyz, radius, branches, profile):
    """Move the trunk line onto the measured trunk's centre line, but only when it is off
    systematically (Tree_006: 4 nodes 13-20 cm off, sticking out 6-13 cm, giving a fat,
    bulging trunk). Good trees have at most one such node, so they are left as they are."""
    if not profile:
        return xyz, 0
    z = np.array(profile["z"]); C = np.array(profile["centre"]); R = np.array(profile["radius"])
    na = profile["angles"]
    trunk_nodes = [i for i in branches[0]["nodes"] if z[0] + SNAP_SKIP_BASE_M < xyz[i, 2] <= z[-1]]
    poking = []
    for i in trunk_nodes:
        lvl = int(np.clip(np.searchsorted(z, xyz[i, 2]), 0, len(z) - 1))
        off = xyz[i, :2] - C[lvl]
        k = int(round((np.arctan2(off[1], off[0]) % (2 * np.pi)) / (2 * np.pi) * na)) % na
        if np.linalg.norm(off) + radius[i] - R[lvl][k] > SNAP_POKE_M:
            poking.append(i)
    if len(poking) < SNAP_MIN_NODES:
        return xyz, 0
    xyz = xyz.copy()
    for i in trunk_nodes:
        xyz[i, :2] = [np.interp(xyz[i, 2], z, C[:, j]) for j in range(2)]
    return xyz, len(trunk_nodes)


def remove_basal(xyz, parent, alive):
    """Short limbs leaving the trunk near the ground: debris or flare, not real shoots."""
    _, branches = split_branches(xyz, parent)
    ch = children_of(parent)
    removed = 0
    for b in branches:
        if b["depth"] != 1 or xyz[b["nodes"][0], 2] > BASAL_Z_M + xyz[:, 2].min():
            continue
        nodes = subtree(ch, b["nodes"][1])
        if np.linalg.norm(np.diff(xyz[[b["nodes"][0]] + b["nodes"][1:]], axis=0), axis=1).sum() < BASAL_MAX_LEN_M:
            alive[nodes] = False
            removed += 1
    return removed


def compact(xyz, radius, parent, alive):
    keep = np.where(alive)[0]
    remap = -np.ones(len(parent), dtype=int)
    remap[keep] = np.arange(len(keep))
    new_parent = np.array([remap[parent[k]] if parent[k] >= 0 else -1 for k in keep])
    return xyz[keep], radius[keep], new_parent


def split_branches(xyz, parent):
    n = len(parent)
    ch = children_of(parent)
    order = topo_order(parent)
    sub_len = np.zeros(n)
    for c in reversed(order):
        if parent[c] >= 0:
            sub_len[parent[c]] += sub_len[c] + edge_len(xyz, parent, c)

    branch_of = -np.ones(n, dtype=int)
    branches = []  # dicts: parent, depth, nodes
    for c in order:
        p = parent[c]
        continues = p >= 0 and max(ch[p], key=lambda k: sub_len[k]) == c
        if continues:
            b = branch_of[p]
        else:
            pb = branch_of[p] if p >= 0 else -1
            b = len(branches)
            branches.append({"parent": int(pb), "depth": 0 if pb < 0 else branches[pb]["depth"] + 1,
                             "nodes": [int(p)] if p >= 0 else []})  # fork node shared with parent
        branch_of[c] = b
        branches[b]["nodes"].append(int(c))
    return branch_of, branches


def isotonic_non_increasing(y, w):
    """Weighted pool-adjacent-violators fit of a non-increasing sequence."""
    blocks = []  # [mean, weight, count]
    for v, wt in zip(y, w):
        blocks.append([v, wt, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.concatenate([[m] * c for m, _, c in blocks])


def clean_radii(xyz, radius, parent, branches):
    """Per branch, base to tip: drop fork slices (they span several limbs), smooth over
    arc length, fit the closest never-thickening taper, cap at the parent's fork radius."""
    r = radius.copy()
    ch = children_of(parent)
    fork = np.array([len(c) >= 2 for c in ch])
    for b in branches:  # created parent-first, so the parent's fork radius is final
        nodes = b["nodes"]
        own = nodes[1:] if b["parent"] >= 0 else nodes
        if not own:
            continue
        pts = xyz[nodes]
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        arc = arc[1:] if b["parent"] >= 0 else arc
        vals = radius[own]

        # slices at or right next to a fork measure several limbs at once
        fork_arc = arc[fork[own]]
        if b["parent"] >= 0:
            fork_arc = np.append(fork_arc, 0.0)
        near_fork = np.zeros(len(own), dtype=bool)
        for fa in fork_arc:
            near_fork |= np.abs(arc - fa) <= np.maximum(vals, MIN_RADIUS_M) * FORK_EXCLUDE_FACTOR
        good = ~near_fork
        if good.sum() >= 2:
            vals = np.interp(arc, arc[good], vals[good])
        elif good.sum() == 1:
            vals = np.full(len(own), vals[good][0])

        # Gaussian smoothing over arc length, in log space (radius errors are multiplicative)
        g = np.exp(-0.5 * ((arc[:, None] - arc[None, :]) / RADIUS_SIGMA_M) ** 2)
        smooth = np.exp((g @ np.log(np.maximum(vals, MIN_RADIUS_M))) / g.sum(axis=1))

        taper = isotonic_non_increasing(smooth, np.ones(len(smooth)))
        cap = r[nodes[0]] if b["parent"] >= 0 else np.inf
        r[own] = np.clip(taper, MIN_RADIUS_M, cap)
    return r


def growth_length(xyz, parent):
    """Length of wood each node carries: its subtree, measured along the edges."""
    gl = np.zeros(len(parent))
    for c in reversed(topo_order(parent)):
        if parent[c] >= 0:
            gl[parent[c]] += gl[c] + edge_len(xyz, parent, c)
    return gl + GL_TIP_M


def pipe_model_radii(xyz, radius, parent):
    """Thin wood below the scan's floor takes the pipe model (growth length), never thicker than measured.
    The factor comes from this tree's thick wood; wood between GL_THIN_M and GL_THICK_M is blended.
    Returns the radii and the fitted factor (None if the tree has too little thick wood)."""
    gl = growth_length(xyz, parent)
    thick = radius >= GL_THICK_M
    if thick.sum() < 5:
        return radius, None
    log_a = float(np.median(np.log(radius[thick]) - GL_EXPONENT * np.log(gl[thick])))
    model = np.maximum(np.exp(log_a) * gl ** GL_EXPONENT, MIN_RADIUS_M)
    w = np.clip((radius - GL_THIN_M) / (GL_THICK_M - GL_THIN_M), 0, 1)
    r = w * radius + (1 - w) * np.minimum(radius, model)
    for n in topo_order(parent):                  # keep the never-thickening rule across forks
        if parent[n] >= 0:
            r[n] = min(r[n], r[parent[n]])
    return r, float(np.exp(log_a))


def branch_start_nodes(xyz, radius, parent):
    """A side branch starts at its own radius: on its first edge, add a node at the parent's surface (one fork
    radius from the fork) with the branch's radius. Without it the first edge is a cone from the parent's full
    radius (mesh, volume). Skipped where the first node already lies within 1.5 fork radii."""
    _, branches = split_branches(xyz, parent)
    new_xyz, new_r, new_par = [xyz], [radius], parent.copy()
    n = len(parent)
    for b in branches:
        if b["parent"] < 0 or len(b["nodes"]) < 2:
            continue
        f, c = b["nodes"][0], b["nodes"][1]
        d, L = radius[f], np.linalg.norm(xyz[c] - xyz[f])
        if L <= 1.5 * d:
            continue
        new_xyz.append((xyz[f] + d / L * (xyz[c] - xyz[f]))[None]); new_r.append([radius[c]])
        new_par = np.append(new_par, f); new_par[c] = n; n += 1
    return np.vstack(new_xyz), np.concatenate(new_r), new_par


def _bark_points(xyz, radius, parent, ref):
    """Each scan point -> the node owning the nearest stretch of axis (the half of each edge next to that node),
    if it lies within the node's reach. Returns, per node, the indices into ref and the distances to the axis."""
    P, own = [], []
    for c, p in enumerate(parent):
        if p >= 0:
            m = max(2, int(np.linalg.norm(xyz[c] - xyz[p]) / 0.01) + 1); f = np.linspace(0, 1, m)
            P.append(xyz[p] + f[:, None] * (xyz[c] - xyz[p])); own.append(np.where(f < 0.5, p, c))
    d, i = cKDTree(np.vstack(P)).query(ref); node = np.concatenate(own)[i]
    ok = np.flatnonzero(d <= np.maximum(RC_REACH * radius[node], radius[node] + RC_REACH_PLUS_M))
    o = ok[np.argsort(node[ok], kind="stable")]; b = np.searchsorted(node[o], np.arange(len(xyz) + 1))
    return [(o[b[n]:b[n + 1]], d[o[b[n]:b[n + 1]]]) for n in range(len(xyz))]


def recentre_once(xyz, radius, parent, ref):
    """Move each node (radius >= RC_MIN_RADIUS_M, not a tip) in the plane across its branch so that its bark points
    lie one radius away (robust fit with the radius held fixed: a half ring seen from one side still centres)."""
    ch = children_of(parent); out = xyz.copy()
    for n, (idx, _) in enumerate(_bark_points(xyz, radius, parent, ref)):
        if parent[n] < 0 or radius[n] < RC_MIN_RADIUS_M or len(idx) < RC_MIN_POINTS or not ch[n]:
            continue
        u = xyz[max(ch[n], key=lambda k: radius[k])] - xyz[parent[n]]; L = np.linalg.norm(u)
        if L < 1e-6:
            continue
        u /= L; v = ref[idx] - xyz[n]; v -= (v @ u)[:, None] * u; s = np.zeros(3)
        for _ in range(25):
            e = v - s; dist = np.maximum(np.linalg.norm(e, axis=1), 1e-6); res = dist - radius[n]
            w = 1 / np.maximum(np.abs(res), 0.004)
            step = ((w * res)[:, None] * e / dist[:, None]).sum(0) / w.sum(); s += step
            if np.linalg.norm(step) < 1e-4:
                break
        lim = radius[n] + RC_MAX_MOVE_PLUS_M; m = np.linalg.norm(s)
        out[n] = xyz[n] + s * min(1.0, lim / max(m, 1e-9))
    return out


def _taubin(xyz, parent, rounds, lam=0.5, mu=-0.53):
    nb = children_of(parent)
    nb = [list(k) + ([parent[i]] if parent[i] >= 0 else []) for i, k in enumerate(nb)]
    movable = np.array([parent[c] >= 0 and len(nb[c]) == 2 for c in range(len(parent))])
    pair = np.array([n if len(n) == 2 else [i, i] for i, n in enumerate(nb)])
    xyz = xyz.copy()
    for k in range(2 * rounds):
        xyz[movable] += (lam if k % 2 == 0 else mu) * (xyz[pair].mean(1) - xyz)[movable]
    return xyz


def recentre(xyz, radius, parent, ref, rounds=2):
    """recentre_once, with the moves averaged with the neighbours' (2 passes: offsets stay, wiggles go), then a
    light non-shrinking smooth. Without the averaging, sharp bends double (docs/notes/photo_analysis.md, version G)."""
    nb = children_of(parent)
    nb = [list(k) + ([parent[i]] if parent[i] >= 0 else []) for i, k in enumerate(nb)]
    x = xyz.copy()
    for _ in range(rounds):
        s = recentre_once(x, radius, parent, ref) - x
        for _ in range(2):
            s = np.array([0.5 * s[i] + 0.5 * np.mean(s[nb[i]], 0) if nb[i] else s[i] for i in range(len(x))])
            s[parent < 0] = 0
        x = x + s
    return _taubin(x, parent, 5)


def radius_from_bark(xyz, radius, parent, ref, pct):
    """Radius of each node = pct-th percentile of its bark points' distance to the axis (raw, before cleaning)."""
    out = radius.copy()
    for n, (idx, d) in enumerate(_bark_points(xyz, radius, parent, ref)):
        if parent[n] >= 0 and len(idx) >= RB_MIN_POINTS:
            out[n] = max(float(np.percentile(d, pct)), MIN_RADIUS_M)
    return out


def resample(xyz, radius, parent, branches):
    keep = np.zeros(len(parent), dtype=bool)
    ch = children_of(parent)
    for b in branches:
        nodes = b["nodes"]
        keep[nodes[0]] = keep[nodes[-1]] = True
        last = nodes[0]
        for i in nodes[1:-1]:
            spacing = np.clip(SPACING_RADIUS_FACTOR * radius[i], MIN_SPACING_M, MAX_SPACING_M)
            if len(ch[i]) != 1 or np.linalg.norm(xyz[i] - xyz[last]) >= spacing:
                keep[i] = True
                last = i
    # re-link kept nodes to their nearest kept ancestor
    new_parent = parent.copy()
    for c in topo_order(parent):
        p = parent[c]
        while p >= 0 and not keep[p]:
            p = parent[p]
        new_parent[c] = p
    return keep, new_parent


def plot(path, cloud_pts, xyz, parent, radius, depth_of_node):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    colours = ["#5b3a1e", "#d1495b", "#2e86ab", "#3bb273", "#edae49", "#8e6c8a"]
    child = np.where(parent >= 0)[0]
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    for ax, (a, b), title in zip(axes, [(0, 2), (1, 2)], ["side X-Z", "side Y-Z"]):
        ax.scatter(cloud_pts[:, a], cloud_pts[:, b], s=0.05, c="0.8")
        segs = np.stack([xyz[parent[child]][:, [a, b]], xyz[child][:, [a, b]]], axis=1)
        cols = [colours[min(depth_of_node[c], len(colours) - 1)] for c in child]
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.4 + 60 * radius[child]))
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_title(f"{title}  (colour = depth: brown trunk, red limb, blue, green, ...)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir", type=Path)
    ap.add_argument("--ref", default="01_clean.ply", help="full-resolution cloud (bridge check, plot)")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--recentre", action="store_true", help="step 3b: move nodes to the centre of their bark points")
    ap.add_argument("--radius-from-bark", type=float, metavar="P", default=RADIUS_FROM_BARK_PCT,
                    help="step 3b: radius = P-th percentile of the bark points' distance to the re-centred axis "
                         "(implies --recentre; 0: off, the run before Dec 16)")
    ap.add_argument("--prune-tip-stubs", dest="keep_tip_stubs", action="store_false",
                    help="step 1 on (the default until Dec 16)")
    ap.add_argument("--keep-tip-stubs", dest="keep_tip_stubs", action="store_true",
                    help="skip step 1 (default: the photos show most stubs are real twigs)")
    ap.set_defaults(keep_tip_stubs=True)
    ap.add_argument("--no-pipe-model", action="store_true", help="thin wood keeps its measured radius")
    args = ap.parse_args()

    raw = json.loads((args.work_dir / "02_skeleton_raw.json").read_text())
    nodes = raw["nodes"]
    xyz = np.array([n["xyz"] for n in nodes])
    radius = np.array([n["radius"] for n in nodes])
    parent = np.array([n["parent"] for n in nodes])
    n_raw = len(parent)

    ref_kd = cKDTree(np.asarray(o3d.io.read_point_cloud(str(args.work_dir / args.ref)).points))
    alive = np.ones(n_raw, dtype=bool)
    bridges_removed, bridges_kept, bridges_kept_short = remove_bridges(xyz, radius, parent, alive, ref_kd)
    xyz, radius, parent = compact(xyz, radius, parent, alive)
    alive = np.ones(len(parent), dtype=bool)
    parallel_branches, parallel_nodes = remove_parallel(xyz, radius, parent, alive)
    xyz, radius, parent = compact(xyz, radius, parent, alive)
    alive = np.ones(len(parent), dtype=bool)
    basal = remove_basal(xyz, parent, alive)
    xyz, radius, parent = compact(xyz, radius, parent, alive)
    alive = np.ones(len(parent), dtype=bool)
    stub_nodes = 0 if args.keep_tip_stubs else prune_stubs(xyz, parent, alive)
    xyz, radius, parent = compact(xyz, radius, parent, alive)

    _, branches = split_branches(xyz, parent)
    radius = clean_radii(xyz, radius, parent, branches)
    if args.recentre or args.radius_from_bark:
        ref_pts = ref_kd.data
        xyz = recentre(xyz, radius, parent, ref_pts)
        for _ in range(2 if args.radius_from_bark else 0):
            radius = clean_radii(xyz, radius_from_bark(xyz, radius, parent, ref_pts, args.radius_from_bark), parent, branches)
            xyz = recentre(xyz, radius, parent, ref_pts, rounds=1)
    pipe_r, pipe_factor = (radius, None) if args.no_pipe_model else pipe_model_radii(xyz, radius, parent)

    keep, parent = resample(xyz, radius, parent, branches)   # spacing from the measured radius, so node density
    xyz, radius, parent = compact(xyz, pipe_r, parent, keep)  # (and the skeleton's shape) does not follow the model
    branch_of, branches = split_branches(xyz, parent)  # re-split on the resampled graph
    trunk = trunk_profile(xyz, ref_kd.data, branches)
    xyz, trunk_snapped = snap_trunk_to_profile(xyz, radius, branches, trunk)
    n_before = len(parent)
    xyz, radius, parent = branch_start_nodes(xyz, radius, parent)   # after the snap: at the final fork
    branch_of, branches = split_branches(xyz, parent)

    order = topo_order(parent)
    depth_of_node = np.array([branches[b]["depth"] for b in branch_of])
    for b in branches:
        pts = xyz[b["nodes"]]
        b["length_m"] = round(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), 3)
    edges = np.array([edge_len(xyz, parent, c) for c in range(len(parent)) if parent[c] >= 0])

    stats = {
        "raw_nodes": n_raw, "bridges": {"removed": bridges_removed, "kept_big_subtree": bridges_kept,
                                         "kept_scan_link": bridges_kept_short},
        "parallel_removed": {"branches": parallel_branches, "nodes": parallel_nodes},
        "basal_stubs_removed": basal, "stub_nodes_removed": int(stub_nodes), "nodes": len(parent),
        "edges": int(len(edges)), "roots": int((parent < 0).sum()), "branches": len(branches),
        "branches_per_depth": {int(d): int(c) for d, c in zip(*np.unique(
            [b["depth"] for b in branches], return_counts=True))},
        "edge_m": {"median": round(float(np.median(edges)), 3), "max": round(float(edges.max()), 3)},
        "radius_m": {"trunk_base": round(float(radius[order[0]]), 3),
                     "median": round(float(np.median(radius)), 4), "max": round(float(radius.max()), 3)},
        "branch_start_nodes": len(parent) - n_before,
        "pipe_model_factor": round(pipe_factor, 4) if pipe_factor else None,
        **({"trunk_line_snapped_nodes": trunk_snapped} if trunk_snapped else {}),
        "trunk_profile": {"levels": len(trunk["z"]) if trunk else 0,
                          "top_z_m": trunk["z"][-1] if trunk else None,
                          "mean_radius_m": round(float(np.mean(trunk["radius"])), 3) if trunk else None},
        "est_triangles": {f"subdiv_{lvl}": int(8 * len(edges) * 4 ** lvl) for lvl in range(3)},
    }
    print(json.dumps(stats, indent=2))

    out = {
        "source": "02_skeleton_raw.json",
        "options": {**{k: getattr(args, k) for k in ("recentre", "radius_from_bark", "keep_tip_stubs", "no_pipe_model")},
                    **({"constants": CONSTANTS_CHANGED} if CONSTANTS_CHANGED else {})},
        "params": {"min_stub_m": MIN_STUB_M, "radius_sigma_m": RADIUS_SIGMA_M, "fork_exclude_factor": FORK_EXCLUDE_FACTOR,
                   "pipe_model": {"thick_m": GL_THICK_M, "thin_m": GL_THIN_M, "exponent": GL_EXPONENT},
                   "spacing": [SPACING_RADIUS_FACTOR, MIN_SPACING_M, MAX_SPACING_M]},
        "stats": stats,
        "nodes": [{"id": int(i), "xyz": xyz[i].round(4).tolist(), "radius": round(float(radius[i]), 4),
                   "parent": int(parent[i]), "branch_id": int(branch_of[i])} for i in range(len(parent))],
        "branches": [{"id": i, **b} for i, b in enumerate(branches)],
        "trunk_profile": trunk,
    }
    (args.work_dir / "02_skeleton.json").write_text(json.dumps(out))
    with open(args.work_dir / "02_skeleton.obj", "w") as f:
        for p in xyz:
            f.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
        for c, p in enumerate(parent):
            if p >= 0:
                f.write(f"l {p + 1} {c + 1}\n")
    if args.plot:
        ref = np.asarray(o3d.io.read_point_cloud(str(args.work_dir / args.ref)).points)[::4]
        plot(args.work_dir / "02_skeleton.png", ref, xyz, parent, radius, depth_of_node)


if __name__ == "__main__":
    main()
