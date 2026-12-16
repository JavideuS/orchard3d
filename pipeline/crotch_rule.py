"""Crotch rule: where the trunk ends (the hand labels' crotch), from the cloud and the skeleton fork.

Used by stage 7 (06_qsm.py: crotch height), trunk_measures.py (trunk zone cleaning, labelling tool),
evaluation/eval_labels.py (scoring and tuning against the hand labels) and the hybrid baseline.

  cloud_crotch(cloud, base_xy)  walks up the trunk in thin slices and finds where the cloud separates
                                into 2+ limbs (split_m) and where the trunk starts widening (widen_m)
  crotch_rule(fork_m, res)      the crotch: the widening onset, or the skeleton fork minus its measured
                                bias when the widening is a false split of a sparse scan

Parameters tuned on the labels: evaluation/eval_labels.py --tune. Until Dec 16 this lived in
pipeline/02c_branches.py (tag hybrid-stage-2c).
"""
import numpy as np
from scipy.spatial import cKDTree

CROTCH_SLICE_M = 0.05   # cloud crotch: slice height...
CROTCH_CELL_MIN_M = 0.03  # ...2D grid cell = 1.5 x the 8th-neighbour spacing, within these bounds
CROTCH_CELL_MAX_M = 0.06
CROTCH_TRACK_CELLS = 2  # a piece is followed if it lies within this many cells of the pieces tracked below
CROTCH_SPLIT_SHARE = 0.15  # 2+ pieces each holding this share of the tracked points = split...
CROTCH_PERSIST = 2      # ...if it stays split this many more slices
CROTCH_BASE_R_M = 0.25  # the trunk is seeded with the lowest points within this of our base node
CROTCH_UNCERTAIN_M = 0.25  # crotch flagged uncertain if the trunk widens this much below the separation
# tuned on 43 hand labels (Nov 18, evaluation/eval_labels.py --tune): MAE 0.09 m fitted; leave-one-plot-out
# MIR1 0.06, MIR3 0.09, given 0.22, MIR2 0.31 (the false-split fallback is only learnable from MIR2)
CROTCH_RULE_PARAMS = {"WIDEN_FACTOR": 1.3, "WIDEN_OFFSET_M": 0.0, "FALSE_SPLIT_M": 0.25, "FORK_BIAS_M": 0.1}
# FORK_BIAS_M 0.2 until Dec 16; 0.1 retuned on the Dec 16 skeleton (eval_labels --tune: fork 13.5 cm off the labels)
from pipeline_paths import apply_constants  # noqa: E402
apply_constants("crotch_rule", globals())   # a variant's own values (pipeline_paths)
WIDEN_FACTOR = CROTCH_RULE_PARAMS["WIDEN_FACTOR"]  # the trunk has forked where a slice is this x wider than below...
WIDEN_DIP = 0.85        # ...and no slice up to the split falls below this share of that width
WIDEN_BASE_M = (0.15, 0.50)  # ...whose width is measured over this height range (above the flare)...
WIDEN_FROM_M = 0.30     # ...looking from this height up (lower: root flare, ground debris)
CROTCH_MAX_Z_M = 2.5    # safety stop (no split found: fall back to the crotch-zone mode)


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
    bias is used. Parameters tuned on the labels: evaluation/eval_labels.py --tune."""
    p = p or CROTCH_RULE_PARAMS
    if res is None or res.get("widen_m") is None:
        return round(fork_m - p["FORK_BIAS_M"], 3)
    est = res["widen_m"] - p["WIDEN_OFFSET_M"]
    if est < fork_m - p["FALSE_SPLIT_M"]:
        return round(fork_m - p["FORK_BIAS_M"], 3)
    return round(est, 3)
