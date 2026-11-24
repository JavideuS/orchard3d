"""Trunk diameter D under the crotch: the one definition shared by the labelling tool and the pipeline.

D (reviews/README.md, "Crotch and scaffold labels"): the cloud points from D_FROM_M to D_TO_M below
the crotch, within D_AXIS_R_M of the trunk axis there, seen from above, only the largest connected
piece of them (the trunk, not noise floating next to it); the robust width (5-95th
percentile) along the widest direction and along the one at right angles; D = their mean.
Below the crotch: no root flare / ground debris (lower) and no trunk head widening (higher).
The scaffold rule (definition 2.1) uses it: R = max(D, R_MIN_M); a limb leaving the trunk head counts
when it separates within distance R of the trunk-head centre (the trunk axis at crotch height; any
direction, so near-horizontal limbs count too) and is at least max(D/3, W_MIN_M) wide there.
"""
import numpy as np

D_FROM_M = 0.30      # slice from this far below the crotch...
D_TO_M = 0.10        # ...up to this far below it
D_AXIS_R_M = 0.40    # only points this close (horizontally) to the slice's median: not a neighbour or a low limb
D_SUSPECT_M = 0.35   # wider than this: probably caught a limb or noise (check it)
D_MIN_POINTS = 20
R_MIN_M = 0.15       # scaffold limit radius R = max(D, this): at junctions the scan smears points over ~10-15 cm
                     # whatever the tree size, so on slim trunks (MIR1_T01, D 7 cm) one diameter is inside the blur
W_MIN_M = 0.05       # minimum scaffold width max(D/3, this), same reason
D_CELL_M = 0.06      # the slice is split into connected pieces on a grid of this cell (seen from above)...
D_GAP_CELLS = 0      # ...pieces closer than this many empty cells still join...
D_PIECE_SHARE = 0.5  # ...the trunk = the largest piece plus pieces with this share of its points (a sparse ring
                     # breaks into similar pieces); small blobs of noise next to the trunk (MIR2_T086: D 34 -> 20 cm, MIR2_T098: 45 -> 28 cm;
                     # only these two of the 60 labelled trees change) do not widen D


def trunk_diameter(cloud, crotch_z):
    """{d_m, centre_xy, n_points, suspect, reason} for the trunk under crotch height crotch_z (same frame
    as the cloud). d_m is None when the slice has too few points."""
    s = cloud[(cloud[:, 2] > crotch_z - D_FROM_M) & (cloud[:, 2] < crotch_z - D_TO_M), :2]
    if len(s) < D_MIN_POINTS:
        return {"d_m": None, "centre_xy": None, "n_points": int(len(s)), "suspect": True, "reason": "too few points"}
    c = np.median(s, axis=0)
    s = s[np.linalg.norm(s - c, axis=1) < D_AXIS_R_M]
    if len(s) >= D_MIN_POINTS:
        from scipy import ndimage
        ij = np.floor((s - s.min(axis=0)) / D_CELL_M).astype(int)
        occ = np.zeros(tuple(ij.max(axis=0) + 1), bool); occ[ij[:, 0], ij[:, 1]] = True
        occ_d = ndimage.binary_dilation(occ, np.ones((3, 3), bool), iterations=D_GAP_CELLS) if D_GAP_CELLS > 0 else occ
        lab, _ = ndimage.label(occ_d, structure=np.ones((3, 3), bool))
        pl = lab[ij[:, 0], ij[:, 1]]
        cnt = np.bincount(pl)
        s = s[cnt[pl] >= D_PIECE_SHARE * cnt.max()]
    if len(s) < D_MIN_POINTS:
        return {"d_m": None, "centre_xy": c.round(4).tolist(), "n_points": int(len(s)), "suspect": True, "reason": "too few points"}
    q = s - np.median(s, axis=0)
    v = np.linalg.eigh(np.cov(q.T))[1]
    widths = [float(np.ptp(np.percentile(q @ v[:, k], [5, 95]))) for k in (0, 1)]
    d = float(np.mean(widths))
    ctr = np.median(s, axis=0)
    head = cloud[(cloud[:, 2] > crotch_z - D_TO_M) & (cloud[:, 2] <= crotch_z), :2]
    head = head[np.linalg.norm(head - ctr, axis=1) < D_AXIS_R_M] if len(head) else head
    head_xy = np.median(head, axis=0) if len(head) >= D_MIN_POINTS else ctr   # trunk-head centre (trunks lean)
    return {"d_m": round(d, 3), "r_m": round(max(d, R_MIN_M), 3), "min_width_m": round(max(d / 3, W_MIN_M), 3),
            "head_xy": np.asarray(head_xy).round(4).tolist(),
            "widths_m": [round(w, 3) for w in sorted(widths, reverse=True)],
            "centre_xy": np.median(s, axis=0).round(4).tolist(), "n_points": int(len(s)),
            "suspect": d > D_SUSPECT_M, "reason": "wider than %.2f m: a limb or noise in the slice?" % D_SUSPECT_M if d > D_SUSPECT_M else ""}


# ---------------------------------------------------------------- noise below the crotch (stage 1)
TC_MARGIN_M = 0.05     # clean below the crotch minus this (there the tree is ONE trunk)
TC_ABOVE_M = 0.30      # pieces are built from the points up to this far above the zone top (a piece rising out of
                       # the zone, i.e. going up into the crown, is kept)
TC_LINK = 2.0          # 3D pieces: points linked within this x the cloud spacing (8th neighbour)...
TC_LINK_MIN_M = 0.03   # ...clipped to these bounds (dense MIR1/3 ~3 cm, sparse MIR2 up to 6 cm)
TC_LINK_MAX_M = 0.06
TC_MIN_ZONE_M = 0.30   # no cleaning if the zone is lower than this (nothing to clean, or no trunk found)
TC_SPLIT_MIN_M = 0.50  # the zone also ends where the cloud separates into limbs (cloud_crotch split), when that is
                       # above this (lower: a false split at the base): guards against a crotch far too high (Tree_006)
TC_LOST_SLICES = 2     # the zone ends where the tracked trunk has this many empty slices in a row
TC_NEAR_M = 0.50       # only pieces within this of the trunk axis can be noise (farther: drooping crown, Tree_006)
TC_LIMB_ELONG = 3.0    # a piece this elongated (1st / 2nd PCA spread)...
TC_LIMB_LEN_M = 0.10   # ...and at least this long is a limb broken by a scan gap, not noise (MIR2_T098): kept


def clean_below_crotch(cloud, crotch_z, base_xy=(0.0, 0.0)):
    """Points to keep (bool mask) when cleaning the trunk zone: below the crotch (minus TC_MARGIN_M) the
    tree is ONE trunk, so a piece of points there that touches neither the trunk nor anything going up
    into the crown is noise (MIR2_T086: blobs floating 10-30 cm beside the trunk). Kept: the 3D pieces
    holding trunk points (slices tracked up from the base, as 02c_branches.cloud_crotch does) and
    pieces that rise above the zone (low limbs, shoots, drooping crown). crotch_z: the pipeline's
    crotch (06_qsm crotch rule; the cloud's own widening onset fires far too low on sparse MIR2).
    Returns (keep, info)."""
    import importlib.util
    from pathlib import Path
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    spec = importlib.util.spec_from_file_location("branches", Path(__file__).parent / "02c_branches.py")
    br = importlib.util.module_from_spec(spec); spec.loader.exec_module(br)
    keep = np.ones(len(cloud), bool)
    z0 = float(cloud[:, 2].min())
    res, _, _ = br.cloud_crotch(cloud, np.asarray(base_xy, float))
    split = None if res is None else float(res["split_m"])
    top = min(float(crotch_z), split if split is not None and split - z0 >= TC_SPLIT_MIN_M else np.inf) - TC_MARGIN_M
    info = {"applied": False, "zone_top_m": round(top, 3), "crotch_m": round(float(crotch_z), 3),
            "split_m": None if split is None else round(split, 3)}
    if top - z0 < TC_MIN_ZONE_M:
        info["reason"] = "zone too low"
        return keep, info
    # trunk points: slice tracking up from the base (same grid and rule as cloud_crotch)
    nn = cKDTree(cloud).query(cloud[:: max(1, len(cloud) // 20000)], k=9)[0][:, 8]
    spacing = float(np.median(nn))
    cell = float(np.clip(1.5 * spacing, br.CROTCH_CELL_MIN_M, br.CROTCH_CELL_MAX_M))
    o = cloud[:, :2].min(axis=0) - 3 * cell
    ij = np.floor((cloud[:, :2] - o) / cell).astype(int); shape = tuple(ij.max(axis=0) + 4)
    near = np.linalg.norm(cloud[:, :2] - np.asarray(base_xy), axis=1) <= br.CROTCH_BASE_R_M
    tracked = np.zeros(shape, bool)
    seed = ij[near & (cloud[:, 2] < z0 + 2 * br.CROTCH_SLICE_M)]
    tracked[seed[:, 0], seed[:, 1]] = True
    struct = np.ones((3, 3), bool)
    trunk = np.zeros(len(cloud), bool)
    z, lost = z0, 0
    while z < top:
        m = (cloud[:, 2] >= z) & (cloud[:, 2] < z + br.CROTCH_SLICE_M)
        occ = np.zeros(shape, bool); occ[ij[m, 0], ij[m, 1]] = True
        lab, n = ndimage.label(occ, structure=struct)
        reach = ndimage.binary_dilation(tracked, struct, iterations=br.CROTCH_TRACK_CELLS)
        ks = [k for k in range(1, n + 1) if (reach & (lab == k)).any()]
        if ks:
            pl = lab[ij[m, 0], ij[m, 1]]
            trunk[np.where(m)[0][np.isin(pl, ks)]] = True
            tracked = np.isin(lab, ks); lost = 0
        else:
            lost += 1
            if lost >= TC_LOST_SLICES:                       # the trunk is lost (sparse, leaning: MIR2_T202):
                top = z - (lost - 1) * br.CROTCH_SLICE_M     # above here we do not know where it is
                info.update({"zone_top_m": round(top, 3), "trunk_lost_m": round(top, 3)})
                break
        z += br.CROTCH_SLICE_M
    if top - z0 < TC_MIN_ZONE_M:
        info["reason"] = "trunk lost too low"
        return keep, info
    # 3D pieces of everything below top + TC_ABOVE_M
    sub = np.where(cloud[:, 2] < top + TC_ABOVE_M)[0]
    link = float(np.clip(TC_LINK * spacing, TC_LINK_MIN_M, TC_LINK_MAX_M))
    P = cloud[sub]
    pairs = cKDTree(P).query_pairs(link, output_type="ndarray")
    ncomp, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P))),
                                      directed=False)
    has_trunk = np.bincount(lab, weights=trunk[sub], minlength=ncomp) > 0
    zmax = np.full(ncomp, -np.inf); np.maximum.at(zmax, lab, P[:, 2])
    good = has_trunk | (zmax >= top)            # touches the trunk, or rises out of the zone: kept
    axis = np.median(cloud[trunk, :2], axis=0) if trunk.any() else np.asarray(base_xy, float)
    limbs = 0
    for k in np.where(~good)[0]:
        Q = P[lab == k]
        if np.linalg.norm(Q[:, :2] - axis, axis=1).min() > TC_NEAR_M:
            good[k] = True; continue
        if len(Q) >= 4:
            ev = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov((Q - Q.mean(axis=0)).T)), 0))[::-1]
            if ev[0] > TC_LIMB_ELONG * max(ev[1], 1e-4) and 4 * ev[0] >= TC_LIMB_LEN_M:   # ~ +-2 sd = its length
                good[k] = True; limbs += 1
    drop = ~good[lab] & (P[:, 2] < top)
    keep[sub[drop]] = False
    info.update({"applied": True, "removed": int(drop.sum()), "removed_share": round(float(drop.sum()) / len(cloud), 4),
                 "pieces_removed": int(len(np.unique(lab[drop]))), "limb_fragments_kept": limbs, "link_m": round(link, 3),
                 "trunk_points": int(trunk.sum())})
    return keep, info
