"""Stage 0: extract single trees from a full plot scan (MIR1/2/3).

Memory-light: the plot is read in chunks, never whole.

Steps:
  1. Lowest-surface grid: the lowest point in every GRID_M x GRID_M cell (seen from below,
     this is mostly ground; under crowns, roofs and people it is the object's underside).
  2. CSF (PDAL filters.csf) on that small grid labels which cells are ground. Ground cells
     give the terrain height; the other cells are filled by interpolation (DTM).
  3. Height above ground (HAG) for every point from the DTM; points above MIN_HAG_M are
     kept in 00_above_ground.laz with an extra HeightAboveGround dimension. The ground
     itself is dropped (the VR terrain is made separately).
  4. Objects: VOXEL_M voxels of the above-ground points, split into connected pieces
     (gaps up to LINK_M).
  5. Trunk seeds: narrow 2D clusters (<= TRUNK_MAX_WIDTH_M) in the TRUNK_SLAB_M band.
     A piece with several seeds (touching crowns) is split by geodesic distance from them.
  6. Floating pieces (crown parts cut off by scan gaps) that look branchy are attached to
     the nearest seed group within ATTACH_GAP_M, repeatedly.
  7. A group is a tree if it is tall enough, its crown spreads out, and its shape is
     branch-like: at 15 cm scale, branches are lines while roofs, people and cars are
     surfaces. The shape is judged on the crown (above CROWN_FROM_HAG_M) only, since a thick
     trunk is surface-like at that scale (MIR3), and on line share minus surface share:
     old trees' thick limbs are partly surface-like too, but less so than people. Everything else (carport, cars, people, poles, stumps, stray bits) is dropped.
  8. Trunk bases: the points below MIN_HAG_M inside each trunk footprint are read back
     from the plot (third chunked pass), so every tree reaches down to the soil like the
     hand-cut ones.

Usage:
    python pipeline/00_extract_trees.py <plot.laz> work/<PLOT_ID> [--plot] [--redo-ground] [--ground-only]

Per-plot settings: configs/<PLOT_ID>.json overrides any of the constants below by name
(keys starting with "_" are notes). The values used end up in 00_metadata.json.

Writes into the work dir:
    00_above_ground.laz     every point above MIN_HAG_M, with HeightAboveGround
                            (reused on later runs unless --redo-ground)
    00_dtm.npz              terrain grid (x0, y0, cell size, z), for reuse by later steps
    00_trees_only.laz       the tree points only, with HeightAboveGround and TreeId
    trees/<Tree_ID>/00_tree.laz   one folder per tree, its points in original coordinates (Phase 1
                            input); rewritten only when the points change, so later phases can tell
                            what needs redoing (run_plot.sh)
    tree_ids.json           stable names: each tree id with the trunk position it was given for.
                            On a rerun, a trunk within ID_MATCH_M of a known one keeps its name, new
                            trees get the next free number, and names of trees no longer found are
                            never reused (so reviews/<PLOT>.json stays attached to the right tree)
    rejected/<PLOT_ID>_R<NN>.laz   rejected objects of at least REJECTED_MIN_POINTS, for checking
    00_ground.png           DTM overview (with --plot)
    00_segmentation.png     top view: trees by id, rejected objects in grey (with --plot)
    00_metadata.json        source, parameters, point counts, trees and rejected objects
"""
import argparse
import copy
import json
import subprocess
import tempfile
import time
from pathlib import Path

import laspy
import numpy as np
from scipy.interpolate import NearestNDInterpolator, RegularGridInterpolator, griddata
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

CHUNK_POINTS = 2_000_000
GRID_M = 0.10            # lowest-surface cell size; also the DTM resolution
CSF_RESOLUTION_M = 0.5   # cloth resolution (PDAL default 1.0; orchard ground is smooth)
CSF_THRESHOLD_M = 0.25   # cells within this of the cloth count as ground
CSF_RIGIDNESS = 3        # 3 = flat terrain (1 steep, 2 relief)
MIN_HAG_M = 0.20         # kept points: above this over the ground (drops soil and grass)

VOXEL_M = 0.05           # object analysis runs on voxel centroids
LINK_M = 0.12            # voxels closer than this are the same piece
TRUNK_SLAB_M = (0.3, 0.8)  # trunk seeds are looked for in this HAG band
TRUNK_MAX_WIDTH_M = 0.6  # trunks MIR1 0.16-0.50 m, MIR2 up to ~0.6 m (configs/MIR3.json: 0.9, old trees
                         # up to 0.73 m); people and posts-with-walls are wider
SEED_MIN_VOXELS = 10
SEED_MERGE_M = 0.5       # seeds closer than this are one trunk
FLOAT_MIN_HAG_M = 0.5    # a piece is "floating" (crown part) if it starts above this
ATTACH_GAP_M = 0.6       # floating pieces join the nearest group within this gap
SHAPE_K = 16             # neighbours for the line/surface test (~15 cm at 5 cm voxels)
LINEAR_MIN = 0.7         # voxel is line-like if (l1 - l2) / l1 above this
PLANAR_MIN = 0.5         # voxel is surface-like if (l2 - l3) / l1 above this
TREE_MIN_HEIGHT_M = 1.5  # trees MIR1 2.5-4.4 m, MIR3 2.3-6.2 m, stumps and stakes below; MIR2's young
                         # trees go down to 1.51 m and some objects rejected at 1.43-1.48 m may be young trees
TREE_MIN_BRANCHY = -0.12  # crown line-like minus surface-like share; trees >= -0.05 (MIR3 old
                          # trees; MIR1 >= +0.25), people, bushes, hedges, cars, roofs <= -0.18.
                          # MIR2 has no gap: trees down to -0.118, rejected objects from -0.121
CROWN_FROM_HAG_M = 1.0   # crown = the part above this
TREE_MIN_CROWN_M = 1.0   # crowns MIR1 1.9-3.4 m, MIR3 from 1.4 m, MIR2 young trees down to 1.0 m; a leaning pole 0.39 m
TREE_MIN_ROUNDNESS = 0.15  # crown seen from above, short / long axis (sqrt of PCA eigenvalues): trees
                         # >= 0.20 (MIR2; MIR1 >= 0.63, MIR3 >= 0.34); wires and stakes 0.03-0.14
TREE_MAX_BASE_M = 2.0    # base (BASE_SLAB_M) at most this across; trees <= 1.44 m (MIR2), narrowest
                         # rejected base 2.32 m, a fence 13.5 m
ID_MATCH_M = 0.5         # tree_ids.json: same tree if its trunk is this close to a known one
REJECTED_MIN_POINTS = 20000  # rejected objects this big are also written out, for checking
BRANCHY_MIN_VOXELS = 30  # smaller floating pieces are too small to judge and attach freely
SKIRT_TOP_M = 0.0        # off by default (configs/MIR2.json: 0.45); below this, a tree's points more than SKIRT_MARGIN_M outside its trunk (centre line
SKIRT_MARGIN_M = 0.15    # from TRUNK_SLAB_M, extended down) are dropped: raised discs at 0.2-0.3 m around
                         # MIR2 trunks (basin rims or a doubled ground surface), which also widened the
                         # footprint so a 1.4 m ground disc came back as "trunk base". Off elsewhere: on
                         # MIR3 it cut mound tops and moved MIR3_T46's trunk-base origin by 0.5 m
BASE_SLAB_M = (0.2, 0.4)  # trunk footprint measured here...
BASE_MARGIN_M = 0.05     # ...widened by this, then the dropped points below MIN_HAG_M
BASE_MIN_HAG_M = -0.15   # down to this HAG inside it are added back (trunk base to the soil)


def lowest_surface(path):
    """Lowest z per GRID_M cell over the whole plot, read in chunks.
    Returns (x0, y0, zmin grid with NaN where empty)."""
    with laspy.open(path) as r:
        x0, y0 = r.header.mins[:2]
        nx = int((r.header.maxs[0] - x0) / GRID_M) + 1
        ny = int((r.header.maxs[1] - y0) / GRID_M) + 1
        zmin = np.full(nx * ny, np.inf)
        for ch in r.chunk_iterator(CHUNK_POINTS):
            x, y, z = np.asarray(ch.x), np.asarray(ch.y), np.asarray(ch.z)
            cell = ((x - x0) / GRID_M).astype(np.int64) * ny + ((y - y0) / GRID_M).astype(np.int64)
            np.minimum.at(zmin, cell, z)
    zmin[np.isinf(zmin)] = np.nan
    return x0, y0, zmin.reshape(nx, ny)


def csf_ground_mask(x0, y0, zmin):
    """Run PDAL's CSF on the lowest-surface cells; True where a cell is ground."""
    ix, iy = np.nonzero(~np.isnan(zmin))
    pts = np.column_stack([x0 + (ix + 0.5) * GRID_M, y0 + (iy + 0.5) * GRID_M, zmin[ix, iy]])
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "surface.las", Path(tmp) / "classified.las"
        hdr = laspy.LasHeader(point_format=0, version="1.2")
        hdr.offsets, hdr.scales = pts.min(0), [0.001] * 3
        las = laspy.LasData(hdr)
        las.x, las.y, las.z = pts.T
        # cell index in point_source_id is too small for big plots; keep order instead
        las.write(src)
        pipeline = [str(src),
                    {"type": "filters.csf", "resolution": CSF_RESOLUTION_M,
                     "threshold": CSF_THRESHOLD_M, "rigidness": CSF_RIGIDNESS},
                    {"type": "writers.las", "filename": str(dst)}]
        subprocess.run(["pdal", "pipeline", "--stdin"], input=json.dumps(pipeline),
                       text=True, check=True)
        out = laspy.read(dst)
    if len(out.points) != len(pts):
        raise RuntimeError("CSF changed the point count")
    # PDAL keeps point order through filters.csf
    ground = np.zeros(zmin.shape, bool)
    ground[ix, iy] = np.asarray(out.classification) == 2
    return ground


def build_dtm(zmin, ground):
    """Terrain grid: ground cells as measured, the rest linearly interpolated
    (nearest ground cell outside their hull)."""
    gx, gy = np.nonzero(ground)
    gz = zmin[gx, gy]
    nx, ny = zmin.shape
    qx, qy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    dtm = griddata((gx, gy), gz, (qx, qy), method="linear")
    holes = np.isnan(dtm)
    dtm[holes] = NearestNDInterpolator(np.column_stack([gx, gy]), gz)(qx[holes], qy[holes])
    return dtm


def write_above_ground(path, out_path, x0, y0, dtm):
    """Second chunked pass: HAG for every point, keep those above MIN_HAG_M."""
    nx, ny = dtm.shape
    interp = RegularGridInterpolator(
        (x0 + (np.arange(nx) + 0.5) * GRID_M, y0 + (np.arange(ny) + 0.5) * GRID_M),
        dtm, bounds_error=False, fill_value=None)
    counts = {"total": 0, "kept": 0}
    hag_hist = np.zeros(8, np.int64)  # <0, 0-.1, .1-.2, .2-.5, .5-1, 1-2, 2-4, >4
    edges = [-np.inf, 0, 0.1, 0.2, 0.5, 1, 2, 4, np.inf]
    with laspy.open(path) as r:
        hdr = copy.deepcopy(r.header)
        hdr.add_extra_dim(laspy.ExtraBytesParams(name="HeightAboveGround", type=np.float32))
        with laspy.open(out_path, mode="w", header=hdr) as w:
            for ch in r.chunk_iterator(CHUNK_POINTS):
                x, y, z = np.asarray(ch.x), np.asarray(ch.y), np.asarray(ch.z)
                hag = z - interp(np.column_stack([x, y]))
                hag_hist += np.histogram(hag, edges)[0]
                keep = hag > MIN_HAG_M
                counts["total"] += len(z)
                counts["kept"] += int(keep.sum())
                pts = laspy.ScaleAwarePointRecord.zeros(int(keep.sum()), header=hdr)
                for dim in ch.point_format.dimension_names:
                    pts[dim] = ch[dim][keep]
                pts["HeightAboveGround"] = hag[keep].astype(np.float32)
                w.write_points(pts)
    labels = ["<0", "0-0.1", "0.1-0.2", "0.2-0.5", "0.5-1", "1-2", "2-4", ">4"]
    counts["hag_histogram"] = dict(zip(labels, hag_hist.tolist()))
    return counts


def voxelize(xyz, hag):
    """Voxel centroids. Returns (point -> voxel index, centroids, mean HAG, points per voxel)."""
    key = np.floor((xyz - xyz.min(0)) / VOXEL_M).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    vp = np.zeros((cnt.size, 3))
    np.add.at(vp, inv, xyz)
    vp /= cnt[:, None]
    vh = np.bincount(inv, weights=hag) / cnt
    return inv, vp, vh, cnt


def shape_features(vp):
    """Per voxel: is the neighbourhood line-like (branch) or surface-like (roof, body)?
    From the eigenvalues l1 >= l2 >= l3 of the SHAPE_K-neighbour covariance."""
    _, idx = cKDTree(vp).query(vp, SHAPE_K)
    nb = vp[idx] - vp[idx].mean(1, keepdims=True)
    ev = np.linalg.eigvalsh(np.einsum("nki,nkj->nij", nb, nb))[:, ::-1]
    ev = np.maximum(ev, 1e-12)
    linear = (ev[:, 0] - ev[:, 1]) / ev[:, 0] > LINEAR_MIN
    planar = (ev[:, 1] - ev[:, 2]) / ev[:, 0] > PLANAR_MIN
    return linear, planar


def trunk_seeds(vp, vh, piece):
    """Narrow upright clusters in the trunk band. Returns a list of voxel-index arrays."""
    band = np.flatnonzero((vh > TRUNK_SLAB_M[0]) & (vh < TRUNK_SLAB_M[1]))
    pairs = cKDTree(vp[band, :2]).query_pairs(LINK_M, output_type="ndarray")
    # only link slab voxels of the same piece
    pairs = pairs[piece[band[pairs[:, 0]]] == piece[band[pairs[:, 1]]]]
    n = len(band)
    _, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
                                  directed=False)
    seeds = []
    band_span = TRUNK_SLAB_M[1] - TRUNK_SLAB_M[0]
    for c in np.unique(lab):
        ids = band[lab == c]
        if len(ids) < SEED_MIN_VOXELS:
            continue
        width = np.ptp(vp[ids, :2], 0).max()
        # a trunk crosses the whole band; a drooping branch tip only dips into it
        if width <= TRUNK_MAX_WIDTH_M and np.ptp(vh[ids]) >= 0.6 * band_span:
            seeds.append(ids)
    # several clusters of one trunk (e.g. split by a scan gap) -> one seed
    centres = np.array([vp[s, :2].mean(0) for s in seeds]).reshape(-1, 2)
    close = cKDTree(centres).query_pairs(SEED_MERGE_M, output_type="ndarray")
    n = len(seeds)
    _, slab = connected_components(coo_matrix((np.ones(len(close)), (close[:, 0], close[:, 1])), shape=(n, n)),
                                   directed=False)
    return [np.concatenate([seeds[i] for i in np.flatnonzero(slab == g)]) for g in np.unique(slab)]


def segment(vp, vh):
    """Group voxels into candidate trees. Returns (group per voxel, -1 = none;
    seed voxel lists; attached piece count per group)."""
    pairs = cKDTree(vp).query_pairs(LINK_M, output_type="ndarray")
    n = len(vp)
    w = np.linalg.norm(vp[pairs[:, 0]] - vp[pairs[:, 1]], axis=1)
    graph = coo_matrix((w, (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    n_pieces, piece = connected_components(graph, directed=False)
    seeds = trunk_seeds(vp, vh, piece)
    print(f"pieces: {n_pieces:,}; trunk seeds: {len(seeds)}")

    # pieces with seeds: every voxel goes to the geodesically nearest seed
    group = np.full(n, -1)
    seed_vox = np.concatenate(seeds)
    seed_of = np.repeat(np.arange(len(seeds)), [len(s) for s in seeds])
    lookup = dict(zip(seed_vox.tolist(), seed_of.tolist()))
    dist, _, src = dijkstra(graph, directed=False, indices=seed_vox, min_only=True, return_predecessors=True)
    reached = np.isfinite(dist)
    group[reached] = [lookup[s] for s in src[reached]]

    # floating pieces: attach branchy ones to the nearest group, repeatedly
    linear, planar = shape_features(vp)
    attached = np.zeros(len(seeds), int)
    pending = []
    for p in np.unique(piece[group < 0]):
        ids = np.flatnonzero(piece == p)
        if vh[ids].min() <= FLOAT_MIN_HAG_M:
            continue  # stands on the ground without a trunk: object (person, stump, wall)
        if len(ids) >= BRANCHY_MIN_VOXELS and linear[ids].mean() - planar[ids].mean() < TREE_MIN_BRANCHY:
            continue
        pending.append(ids)
    while pending:
        assigned = np.flatnonzero(group >= 0)
        tree = cKDTree(vp[assigned])
        still = []
        for ids in pending:
            d, j = tree.query(vp[ids], distance_upper_bound=ATTACH_GAP_M)
            if np.isfinite(d).any():
                g = group[assigned[j[np.argmin(d)]]]
                group[ids] = g
                attached[g] += 1
            else:
                still.append(ids)
        if len(still) == len(pending):
            break
        pending = still
    return group, seeds, attached, linear, planar


def judge(vp, vh, group, linear, planar, n_groups):
    """Tree or not, per group, from height, crown spread and branch-like shape."""
    out = []
    for g in range(n_groups):
        ids = group == g
        top = ids & (vh > CROWN_FROM_HAG_M)
        shape = top if top.any() else ids  # crown only: thick trunks look surface-like
        stats = {"height_m": round(float(vh[ids].max()), 2),
                 "linear_share": round(float(linear[shape].mean()), 3),
                 "planar_share": round(float(planar[shape].mean()), 3),
                 "voxels": int(ids.sum())}
        crown = vp[top, :2]
        stats["crown_m"] = round(float(np.ptp(crown, 0).max()), 2) if len(crown) else 0.0
        ev = np.linalg.eigvalsh(np.cov(crown.T)) if len(crown) > 2 else np.ones(2)
        stats["roundness"] = round(float(np.sqrt(max(ev[0], 0) / max(ev[1], 1e-12))), 2)
        base_ids = ids & (vh > BASE_SLAB_M[0]) & (vh < BASE_SLAB_M[1])
        if not base_ids.any():  # trunk not seen that low (sparse scan, MIR2): its lowest 0.2 m
            base_ids = ids & (vh < vh[ids].min() + 0.2)
        base = vp[base_ids, :2]
        stats["base_m"] = round(float(np.ptp(base, 0).max()), 2) if len(base) else 0.0
        reasons = []
        if stats["height_m"] < TREE_MIN_HEIGHT_M:
            reasons.append("too low")
        if stats["crown_m"] < TREE_MIN_CROWN_M:
            reasons.append("no crown")
        if stats["linear_share"] - stats["planar_share"] < TREE_MIN_BRANCHY:
            reasons.append("not branch-like")
        if stats["roundness"] < TREE_MIN_ROUNDNESS:
            reasons.append("crown a line (wire, stake)")
        if stats["base_m"] > TREE_MAX_BASE_M:
            reasons.append("base too wide")
        out.append((not reasons, ", ".join(reasons), stats))
    return out


def copy_points(src, mask, hdr, extra=None):
    """Point record with the masked points of src, in header hdr, plus extra dims."""
    pts = laspy.ScaleAwarePointRecord.zeros(int(mask.sum()), header=hdr)
    for dim in src.point_format.dimension_names:
        pts[dim] = src[dim][mask]
    for name, values in (extra or {}).items():
        pts[name] = values[mask]
    return pts


def trunk_bases(plot_laz, dtm_path, hdr, footprints):
    """Points with BASE_MIN_HAG_M <= HAG <= MIN_HAG_M within a trunk footprint, from the plot.
    footprints: {tree id: (centre xy, radius)}. Returns (records in hdr, tree id per point)."""
    d = np.load(dtm_path)
    nx, ny = d["z"].shape
    interp = RegularGridInterpolator(
        (d["x0"] + (np.arange(nx) + 0.5) * d["cell"], d["y0"] + (np.arange(ny) + 0.5) * d["cell"]),
        d["z"].astype(np.float64), bounds_error=False, fill_value=None)
    ids = np.array(list(footprints), np.uint16)
    centres = np.array([footprints[i][0] for i in ids])
    radii = np.array([footprints[i][1] for i in ids])
    tree = cKDTree(centres)
    recs, tids = [], []
    with laspy.open(plot_laz) as r:
        for ch in r.chunk_iterator(CHUNK_POINTS):
            xy = np.column_stack([ch.x, ch.y])
            dist, j = tree.query(xy, distance_upper_bound=radii.max())
            near = np.isfinite(dist)
            near[near] = dist[near] <= radii[j[near]]
            if not near.any():
                continue
            hag = np.full(len(xy), np.nan)
            hag[near] = np.asarray(ch.z)[near] - interp(xy[near])
            keep = near & (hag >= BASE_MIN_HAG_M) & (hag <= MIN_HAG_M)
            recs.append(copy_points(ch, keep, hdr, {"HeightAboveGround": hag.astype(np.float32)}))
            tids.append(ids[j[keep]])
    n = sum(len(t) for t in tids)
    out = laspy.ScaleAwarePointRecord.zeros(n, header=hdr)
    at = 0
    for rec in recs:
        out.array[at:at + len(rec)] = rec.array
        at += len(rec)
    return out, (np.concatenate(tids) if tids else np.zeros(0, np.uint16))


def base_skirt(xy, h, half_width):
    """Points of one tree in (MIN_HAG_M, SKIRT_TOP_M) farther than half_width + SKIRT_MARGIN_M from its
    trunk centre line (fitted on 10 cm slices of TRUNK_SLAB_M, extended down: trunks lean)."""
    centres = []
    for lo in np.arange(TRUNK_SLAB_M[0], TRUNK_SLAB_M[1] - 1e-9, 0.1):
        m = (h >= lo) & (h < lo + 0.1)
        if m.sum() >= 10:
            centres.append([lo + 0.05, *np.median(xy[m], 0)])
    if not centres:
        return np.zeros(len(h), bool)
    c = np.array(centres)
    hz = np.clip(h, MIN_HAG_M, TRUNK_SLAB_M[1])
    axis = (np.column_stack([np.polyval(np.polyfit(c[:, 0], c[:, j], 1), hz) for j in (1, 2)])
            if len(c) >= 2 else np.tile(c[0, 1:], (len(h), 1)))
    return (h > MIN_HAG_M) & (h < SKIRT_TOP_M) & (np.linalg.norm(xy - axis, axis=1) > half_width + SKIRT_MARGIN_M)


def stable_names(work_dir, plot_id, seeds_xy):
    """Tree names for this run's trunk positions (given in numbering order), from tree_ids.json.
    Without one, it is started from the names of the previous 00_metadata.json, if any."""
    path = work_dir / "tree_ids.json"
    today = time.strftime("%Y-%m-%d")
    if path.exists():
        reg = json.loads(path.read_text())
    else:
        reg = {"plot": plot_id, "digits": max(2, len(str(len(seeds_xy)))), "trees": {}}
        old = work_dir / "00_metadata.json"
        old_trees = json.loads(old.read_text()).get("segmentation", {}).get("trees", []) if old.exists() else []
        if old_trees:
            reg["digits"] = len(old_trees[0]["name"].rsplit("_T", 1)[1])
        for t in old_trees:
            reg["trees"][t["name"]] = {"seed_utm": t["seed_utm"], "first_seen": today}
    known = list(reg["trees"])
    names = [None] * len(seeds_xy)
    if known:
        kxy = np.array([reg["trees"][n]["seed_utm"] for n in known])
        d = np.linalg.norm(seeds_xy[:, None] - kxy[None], axis=2)
        used = set()
        for i, j in zip(*np.unravel_index(np.argsort(d, axis=None), d.shape)):
            if d[i, j] > ID_MATCH_M:
                break
            if names[i] is None and j not in used:
                names[i] = known[j]
                used.add(j)
    nxt = max((int(n.rsplit("_T", 1)[1]) for n in known), default=0) + 1
    new = 0
    for i in range(len(names)):
        if names[i] is None:
            new += 1
            names[i] = f"{plot_id}_T{nxt:0{reg['digits']}d}"
            reg["trees"][names[i]] = {"seed_utm": [round(float(v), 3) for v in seeds_xy[i]], "first_seen": today}
            nxt += 1
    for n, v in reg["trees"].items():
        v["found_last_run"] = n in names
    path.write_text(json.dumps(reg, indent=1))
    print(f"tree ids: {len(names) - new} kept from tree_ids.json, {new} new, "
          f"{sum(not v['found_last_run'] for v in reg['trees'].values())} known but not found")
    return names


def write_if_changed(path, hdr, *parts):
    """Write the point records to path unless it already holds exactly these points. Returns 1 if written."""
    new = np.concatenate([p.array for p in parts])
    if path.exists():
        old = laspy.read(path).points.array
        if old.dtype == new.dtype and np.array_equal(old, new):
            return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with laspy.open(path, mode="w", header=hdr) as w:
        for p in parts:
            w.write_points(p)
    return 1


def extract_trees(above_path, plot_laz, work_dir, plot_id, plot):
    las = laspy.read(above_path)
    xyz = np.column_stack([las.x, las.y, las.z])
    hag = np.asarray(las.HeightAboveGround, dtype=np.float64)
    inv, vp, vh, cnt = voxelize(xyz, hag)
    print(f"voxels: {len(vp):,}")
    group, seeds, attached, linear, planar = segment(vp, vh)
    verdicts = judge(vp, vh, group, linear, planar, len(seeds))

    # names from tree_ids.json (new trees numbered along y then x), drop the rest
    is_tree = [v[0] for v in verdicts]
    centres = np.array([vp[s].mean(0) for s in seeds])
    tree_groups = sorted(np.flatnonzero(is_tree), key=lambda g: (-round(centres[g, 1]), centres[g, 0]))
    names = stable_names(work_dir, plot_id, centres[tree_groups, :2])
    tree_id = np.zeros(len(seeds) + 1, np.uint16)  # last slot: group -1
    for name, g in zip(names, tree_groups):
        tree_id[g] = int(name.rsplit("_T", 1)[1])
    name_of = dict(zip(tree_groups, names))
    pt_tree = tree_id[group[inv]]

    skirt = 0
    for g in (tree_groups if SKIRT_TOP_M > 0 else []):
        pts = np.flatnonzero(pt_tree == tree_id[g])
        cut = base_skirt(xyz[pts, :2], hag[pts], np.ptp(vp[seeds[g], :2], 0).max() / 2)
        pt_tree[pts[cut]] = 0
        skirt += int(cut.sum())
    print(f"base skirts: {skirt:,} points dropped (raised discs around trunks)")

    footprints = {}
    for i in tree_id[tree_groups]:
        low = (pt_tree == i) & (hag > BASE_SLAB_M[0]) & (hag < BASE_SLAB_M[1])
        if not low.any():  # as in judge(): the tree's lowest 0.2 m
            low = (pt_tree == i) & (hag < hag[pt_tree == i].min() + 0.2)
        c = np.median(xyz[low, :2], 0)
        footprints[i] = (c, np.percentile(np.linalg.norm(xyz[low, :2] - c, axis=1), 95) + BASE_MARGIN_M)
    hdr = las.header
    base_pts, base_tree = trunk_bases(plot_laz, work_dir / "00_dtm.npz", hdr, footprints)
    print(f"trunk bases: {len(base_tree):,} points added back below {MIN_HAG_M} m")
    out_hdr = laspy.LasHeader(point_format=copy.deepcopy(hdr.point_format), version=hdr.version)
    out_hdr.offsets, out_hdr.scales = hdr.offsets, hdr.scales
    out_hdr.add_extra_dim(laspy.ExtraBytesParams(name="TreeId", type=np.uint16))
    keep = pt_tree > 0
    with laspy.open(work_dir / "00_trees_only.laz", mode="w", header=out_hdr) as w:
        w.write_points(copy_points(las.points, keep, out_hdr, {"TreeId": pt_tree}))
        w.write_points(copy_points(base_pts, np.ones(len(base_tree), bool), out_hdr, {"TreeId": base_tree}))
    tree_dir = work_dir / "trees"
    tree_dir.mkdir(exist_ok=True)
    rej_dir = work_dir / "rejected"
    rej_dir.mkdir(exist_ok=True)
    for old in rej_dir.glob(f"{plot_id}_R*.laz"):
        old.unlink()
    changed = 0
    pt_group = group[inv]
    trees, rejected = [], []
    for g, (ok, reason, stats) in enumerate(verdicts):
        entry = {"seed_utm": [round(float(v), 3) for v in centres[g, :2]],
                 "trunk_width_m": round(float(np.ptp(vp[seeds[g], :2], 0).max()), 2),
                 "attached_pieces": int(attached[g]), **stats}
        if ok:
            name = name_of[g]
            mask = pt_tree == tree_id[g]
            base = base_tree == tree_id[g]
            changed += write_if_changed(tree_dir / name / "00_tree.laz", hdr, las.points[mask], base_pts[base])
            trees.append({"name": name, "points": int(mask.sum() + base.sum()), "base_points": int(base.sum()),
                          "trunk_base_radius_m": round(float(footprints[tree_id[g]][1]), 3), **entry})
        else:
            rejected.append({"reason": reason, "points": int(cnt[group == g].sum()), **entry})
            if rejected[-1]["points"] >= REJECTED_MIN_POINTS:
                rejected[-1]["file"] = f"rejected/{plot_id}_R{len(rejected):02d}.laz"
                with laspy.open(work_dir / rejected[-1]["file"], mode="w", header=hdr) as w:
                    w.write_points(las.points[pt_group == g])
    trees.sort(key=lambda t: t["name"])
    gone = sorted({p.name for p in tree_dir.iterdir() if p.is_dir()} - {t["name"] for t in trees})
    print(f"tree files: {changed} new or changed, {len(trees) - changed} unchanged"
          + (f"; no longer found (folders left as they are): {', '.join(gone)}" if gone else ""))
    dropped_free = int(cnt[group < 0].sum())
    print(f"trees: {len(trees)}; rejected groups: {len(rejected)}; "
          f"points kept {int(keep.sum()):,} of {len(xyz):,}, ungrouped dropped {dropped_free:,}")
    for t in trees:
        print(f"  {t['name']}: {t['points']:>8,} pts, h {t['height_m']:.2f} m, crown {t['crown_m']:.2f} m, trunk {t['trunk_width_m']:.2f} m, "
              f"base {t['base_points']:,}, +{t['attached_pieces']} pieces, linear {t['linear_share']:.2f}, planar {t['planar_share']:.2f}")
    for r in rejected:
        print(f"  {r.get('file', 'rejected'):>24s} ({r['reason']}): {r['points']:>8,} pts, h {r['height_m']:.2f} m, crown {r['crown_m']:.2f} m, "
              f"linear {r['linear_share']:.2f}, planar {r['planar_share']:.2f}, at {r['seed_utm']}")
    if plot:
        plot_segmentation(work_dir / "00_segmentation.png", vp, group, tree_id, trees, rejected)
    return {"trees": trees, "rejected": rejected, "ungrouped_points_dropped": dropped_free,
            "tree_points": int(keep.sum() + len(base_tree))}


def plot_segmentation(path_png, vp, group, tree_id, trees, rejected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, y0 = vp[:, 0].min(), vp[:, 1].min()
    vid = tree_id[group]
    tab = plt.get_cmap("tab20").colors
    palette = np.array([c for k, c in enumerate(tab) if k not in (14, 15)])  # cycled; no greys (those mean rejected)
    fig, ax = plt.subplots(1, 2, figsize=(24, 11), gridspec_kw={"width_ratios": [1, 1]})
    for a, (i, j, title) in zip(ax, [(0, 1, "top view"), (0, 2, "side view (x-z)")]):
        free = group < 0
        a.scatter(vp[free, i] - (x0 if i == 0 else 0), vp[free, j] - (y0 if j == 1 else 0), s=0.5, c="#dddddd")
        rej = (group >= 0) & (vid == 0)
        a.scatter(vp[rej, i] - x0, vp[rej, j] - (y0 if j == 1 else 0), s=0.5, c="#888888")
        m = vid > 0
        a.scatter(vp[m, i] - x0, vp[m, j] - (y0 if j == 1 else 0), s=0.5, c=palette[(vid[m] - 1) % len(palette)])
        a.set_aspect("equal")
        a.set_title(f"{title}: trees coloured, rejected objects dark grey, dropped strays light grey")
    for t in trees:
        ax[0].text(t["seed_utm"][0] - x0, t["seed_utm"][1] - y0, t["name"].split("_")[-1], fontsize=12, weight="bold")
    for r in rejected:
        ax[0].text(r["seed_utm"][0] - x0, r["seed_utm"][1] - y0, r["reason"], fontsize=8, color="red")
    plt.tight_layout()
    plt.savefig(path_png, dpi=70)
    plt.close(fig)


def plot_overview(path_png, x0, y0, zmin, ground, dtm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nx, ny = dtm.shape
    ext = [0, nx * GRID_M, 0, ny * GRID_M]
    fig, ax = plt.subplots(1, 3, figsize=(21, 7))
    shown = np.where(np.isnan(zmin), np.nan, ground.astype(float))
    ax[0].imshow(shown.T, origin="lower", extent=ext, cmap="RdYlGn", vmin=0, vmax=1)
    ax[0].set_title("CSF on lowest surface: green = ground, red = object")
    im = ax[1].imshow(np.where(np.isnan(zmin), np.nan, dtm).T, origin="lower", extent=ext)
    plt.colorbar(im, ax=ax[1], shrink=0.8)
    ax[1].set_title("DTM (m)")
    im = ax[2].imshow((zmin - dtm).T, origin="lower", extent=ext, vmin=-0.2, vmax=1.0, cmap="magma")
    plt.colorbar(im, ax=ax[2], shrink=0.8)
    ax[2].set_title("lowest surface above DTM (m): objects with no ground seen below")
    for a in ax:
        a.set_xlabel(f"x - {x0:.1f}")
        a.set_ylabel(f"y - {y0:.1f}")
    plt.tight_layout()
    plt.savefig(path_png, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plot_laz", type=Path)
    ap.add_argument("work_dir", type=Path)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--redo-ground", action="store_true", help="recompute 00_above_ground.laz even if present")
    ap.add_argument("--ground-only", action="store_true", help="stop after 00_above_ground.laz (check its size first)")
    args = ap.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    plot_id = args.work_dir.name
    load_config(plot_id)
    above = args.work_dir / "00_above_ground.laz"
    meta_path = args.work_dir / "00_metadata.json"
    t0 = time.time()

    if above.exists() and meta_path.exists() and not args.redo_ground:
        meta = json.loads(meta_path.read_text())
        print(f"reusing {above.name} ({meta['points']['kept']:,} points)")
    else:
        meta = ground_stage(args, above)
    if args.ground_only:
        meta_path.write_text(json.dumps(meta, indent=2))
        return
    meta["params"].update({k.lower(): v for k, v in globals().items()
                           if k.isupper() and k not in ("CHUNK_POINTS",) and k.lower() not in meta["params"]})
    meta["segmentation"] = extract_trees(above, args.plot_laz, args.work_dir, plot_id, args.plot)
    print(f"done ({time.time() - t0:.0f} s)")
    meta_path.write_text(json.dumps(meta, indent=2))


def load_config(plot_id):
    path = Path(__file__).resolve().parents[1] / "configs" / f"{plot_id}.json"
    if not path.exists():
        return
    for k, v in json.loads(path.read_text()).items():
        if k.startswith("_"):
            continue
        assert k in globals() and k.isupper(), f"{path.name}: unknown setting {k}"
        globals()[k] = tuple(v) if isinstance(globals()[k], tuple) else v
        print(f"config {path.name}: {k} = {v}")


def ground_stage(args, above):
    t0 = time.time()
    x0, y0, zmin = lowest_surface(args.plot_laz)
    print(f"lowest surface: {np.count_nonzero(~np.isnan(zmin)):,} cells ({time.time() - t0:.0f} s)")
    ground = csf_ground_mask(x0, y0, zmin)
    print(f"CSF: {ground.sum():,} ground cells ({time.time() - t0:.0f} s)")
    dtm = build_dtm(zmin, ground)
    np.savez_compressed(args.work_dir / "00_dtm.npz", x0=x0, y0=y0, cell=GRID_M, z=dtm.astype(np.float32),
                        observed=~np.isnan(zmin))
    if args.plot:
        plot_overview(args.work_dir / "00_ground.png", x0, y0, zmin, ground, dtm)

    counts = write_above_ground(args.plot_laz, above, x0, y0, dtm)
    print(f"above ground: {counts['kept']:,} of {counts['total']:,} points "
          f"({100 * counts['kept'] / counts['total']:.1f}%) ({time.time() - t0:.0f} s)")
    print("HAG histogram:", counts["hag_histogram"])
    return {"source": str(args.plot_laz.resolve()),
            "params": {"grid_m": GRID_M, "csf_resolution_m": CSF_RESOLUTION_M,
                       "csf_threshold_m": CSF_THRESHOLD_M, "csf_rigidness": CSF_RIGIDNESS,
                       "min_hag_m": MIN_HAG_M},
            "dtm_range_m": [float(dtm.min()), float(dtm.max())],
            "points": counts}


if __name__ == "__main__":
    main()
