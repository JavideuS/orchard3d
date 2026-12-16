"""Classical limit: where the rule-based pipeline stops working (docs/notes/quality_metric.md, "Classical limit").

    python evaluation/classical_limit.py gaps    [--trees ...] [--rules ...] [--jobs 6]  # test 3: controlled gaps (~10 min)
    python evaluation/classical_limit.py links   [--redo] [--jobs 6]       # separability: the ceiling for rules (~3 min)
    python evaluation/classical_limit.py hanging [--trees ...]             # test 1: evidence at every real hanging part
    python evaluation/classical_limit.py sweep   [--trees ...] [--sweep-rules ...]  # test 2: other link rules in stage 2
    python evaluation/classical_limit.py trial   [--trees ...] [--jobs 3]  # route links through the whole pipeline (~1 h)
    python evaluation/classical_limit.py trialfigs --trees ...             # before / after figures for the visual check
    python evaluation/classical_limit.py report                            # the definition applied

Definition. A JOIN DECISION is any place where the scan has a gap (no points closer than LINK_M) between
a piece of wood and the rest of the tree, so a model has to choose a route across it. Its RELIABILITY is
the share of such decisions a general rule (stage 2's chain + gravity links, or a variant) gets right
where the answer is known: controlled gaps cut into well-scanned limbs. The CLASSICAL LIMIT is the gap
length past which the best rule tested is right less often than wrong (LIMIT_RELIABILITY = 0.5; no gap
length reaches 90%, see docs/notes/quality_metric.md). Scan points whose best path from the base piece needs
a gap past the limit (quality_metric.reach_hop) lie beyond it: rules can join them, but not reliably to
the right limb, and the scan holds no evidence that tells the cases apart (the nearest candidate being
clearly nearest does not make it right).

  gaps     On the dense trees (base piece >= 90% of the scan; usable or given, 46): cut a stretch of length
           L out of a limb (one geodesic band of the intact base piece, widened to the whole limb section),
           run the stage-2 linking on what is left (other fragments kept), follow each cut-off point's new
           route down to where it enters wood still joined to the base: right if that entry is within
           ROUTE_TOL_M of the cut along the intact wood, wrong if on another limb. Scored only where the
           part surely belongs to the cut limb (certain()). Rules: chain links only, stage 2 (gravity 0.5
           m), gravity 1.0 m, bottom-first chain links (chain_bottom), route links (02_skeleton.route_links, with and
           without gravity). Records the gap to the right wood and to the nearest wrong wood. -> gaps.csv
  links    Separability: per cut, every candidate link with features seen on the cut scan (gap, heights,
           local axes, thickness, route from the base); which candidate do nearest / stage 2's cost / a
           logistic rule / boosted trees pick, trained and scored on different trees (needs scikit-learn).
           -> links.csv.gz, links_accuracy.csv, links_report.json
  hanging  Per hanging part of our skeleton (validate_trees rule, 02_skeleton.json), the evidence a rule
           would have: gap from its bottom to wood below, the next wood below on another route, angle of
           the gap to the part's bottom direction, radius ratio. -> hanging.csv
  sweep    Stage 2 + 2b rerun on the trees with hanging wood with the rules of SWEEP (gravity 0.5 / 0.75 /
           1.0 m, bottom-first links), in scratch folders (work/metrics/classical/sweep/<rule>/<tree>/,
           inputs linked), scored with the validator's hanging rule and quality_metric.analyse. -> sweep.csv
  report   The definition applied -> report.json and figs/classical_limit.png.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "evaluation"))
from pipeline_paths import all_plots, plot_trees, tree_dir  # noqa: E402
import validate_trees as vt  # noqa: E402
import quality_metric as qm  # noqa: E402
import hanging_figs as hf  # noqa: E402

_spec = importlib.util.spec_from_file_location("skeleton", ROOT / "pipeline" / "02_skeleton.py")
sk = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(sk)
CHAIN = sk.chain_components    # stage 2's own rule (cmd_stage2 swaps sk.chain_components for a variant)

OUT = ROOT / "work" / "metrics" / "classical"
VOXEL_M = 0.04
CUT_LENGTHS = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
RULES = {"chain": (0.0, "chain"), "stage2": (sk.GRAV_GAP_M, "chain"), "grav1.0": (1.0, "chain"),
         "bottom": (sk.GRAV_GAP_M, "bottom"), "route": (0.0, "route"), "route+grav": (sk.GRAV_GAP_M, "route")}
# name: (gravity gap, how loose pieces are linked: chain = stage 2's chain_components, bottom = chain_bottom,
# route = route_links; a U-turn guard was tried Dec 8 and dropped, docs/notes/quality_metric.md)
BOTTOM_M = 0.1            # "bottom" rule: a piece links from its points within this of its lowest point...
BOTTOM_RISE_M = 0.05      # ...to points of the other piece at most this higher
SITES_PER_TREE = 12
SITE_MIN_GEO_M = 0.4      # cuts start at least this far (along the wood) from the trunk base
SITE_SPACING_M = 0.5      # cut sites at least this far apart
PART_MIN_POINTS = 25      # the cut-off part holds at least this many voxel points (~1 m of thin limb)...
PART_MAX_SHARE = 0.4      # ...and at most this share of the base piece (not the trunk)
ROUTE_TOL_M = 0.5         # an entry within this of the cut along the intact wood counts as right
RIGHT_SHARE = 0.9         # a cut is put back right when this share of its part enters right
DECIDABLE = 0.9
CUT_WIDEN_M = 0.1         # a cut takes the whole limb section: points this close to the cut stretch
DETOUR_M = 0.5            # a part point whose route avoiding the cut is shorter than intact + this is not scored
CERTAIN_SHARE = 0.8       # a cut counts when at least this share of its part is scored           # G90: longest cut put back right in at least this share of the cases


def dense_trees():
    """Usable trees whose base piece holds >= 90% of the scan (quality metric share_base)."""
    out = []
    for p in all_plots():
        for t in plot_trees(p):
            q, v = qm.OUT / f"{t}.json", tree_dir(t) / "validation.json"
            if q.exists() and v.exists() and json.loads(q.read_text())["share_base"] >= 0.9 \
                    and json.loads(v.read_text())["verdict"] == "usable":
                out.append(t)
    return out


def chain_bottom(pts, rows, cols, d):
    """A general variant of stage 2's chain links (sk.chain_components): the link between two pieces starts
    at the BOTTOM of the higher one (its points within BOTTOM_M of its lowest) and goes to a point of the
    other no more than BOTTOM_RISE_M higher. Same cost (gap, more when it leaves sideways) and Kruskal.
    Wood grows up, so a piece hangs from its lowest end; the nearest point anywhere (often a tip touching
    another limb in the crown) is not a candidate."""
    n = len(pts)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    n_comp, labels = sk.connected_components(g, directed=False)
    if n_comp == 1:
        return rows, cols, d
    members = [np.flatnonzero(labels == c) for c in range(n_comp)]
    zmin = np.array([pts[m, 2].min() for m in members])
    lo = np.array([pts[m].min(0) for m in members]); hi = np.array([pts[m].max(0) for m in members])
    trees = {}
    cand = []
    for a in range(n_comp):
        bot = members[a][pts[members[a], 2] <= zmin[a] + BOTTOM_M]
        box_gap = np.linalg.norm(np.maximum(0, np.maximum(lo[a] - hi, lo - hi[a])), axis=1)
        for b in np.flatnonzero((box_gap <= sk.BRIDGE_SEARCH_M) & (zmin <= zmin[a])):
            if b == a:
                continue
            ok = members[b][pts[members[b], 2] <= pts[bot, 2].max() + BOTTOM_RISE_M]
            if not len(ok):
                continue
            key = (b, len(ok))
            if key not in trees:
                trees[key] = cKDTree(pts[ok])
            gap, j = trees[key].query(pts[bot])
            k = int(np.argmin(gap))
            if gap[k] > sk.BRIDGE_SEARCH_M:
                continue
            i1, i2 = bot[k], ok[j[k]]
            v = (pts[i2] - pts[i1]) / max(gap[k], 1e-9)
            align = [abs(e @ v) for e in (sk.end_direction(pts, i1, members[a]),
                                          sk.end_direction(pts, i2, members[b])) if e is not None]
            miss = 1 - np.mean(align) if align else 0.5
            cand.append((gap[k] * (1 + sk.BRIDGE_ANGLE_WEIGHT * miss), gap[k], i1, i2))
    cand.sort()
    root = np.arange(n_comp)

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]; x = root[x]
        return x

    nr, nc, nd = [], [], []
    for _, gap, i1, i2 in cand:
        a, b = find(labels[i1]), find(labels[i2])
        if a != b:
            root[a] = b; nr.append(i1); nc.append(i2); nd.append(gap)
    rows, cols, d = np.r_[rows, nr].astype(int), np.r_[cols, nc].astype(int), np.r_[d, nd]
    if len({find(c) for c in range(n_comp)}) > 1:   # pieces with no piece below in reach: stage 2's rule
        rows, cols, d, _ = CHAIN(pts, rows, cols, d)
    return rows, cols, d


def stage2_graph(pts, gravity_gap, mode="chain"):
    """The graph stage 2 runs its shortest paths on: kNN + links between pieces (+ gravity links)."""
    n = len(pts)
    rows, cols, d = sk.knn_graph(pts, sk.K_NEIGHBOURS, sk.MAX_EDGE_FACTOR * VOXEL_M)
    if mode == "bottom":
        rows, cols, d = chain_bottom(pts, rows, cols, d)
    elif mode == "route":
        rows, cols, d, _ = sk.route_links(pts, rows, cols, d)
    else:
        rows, cols, d, _ = CHAIN(pts, rows, cols, d)
    g = coo_matrix((d, (rows, cols)), shape=(n, n)).tocsr(); g = g.maximum(g.T)
    base, _ = sk.trunk_base(pts, g.tocoo())
    if gravity_gap > 0:
        g, _ = sk.gravity_links(pts, g, base, gravity_gap)
    return g, base


def spt(g, base):
    geo, pred = dijkstra(g, directed=False, indices=base, min_only=True, return_predecessors=True)[:2]
    return geo, pred


def descendants(pred, geo, mask):
    """Points whose shortest path passes through mask (excluding mask)."""
    out = np.zeros(len(pred), bool); through = mask.copy()
    for i in np.argsort(geo):
        p = pred[i]
        if np.isfinite(geo[i]) and p >= 0 and through[p]:
            through[i] = True; out[i] = not mask[i]
    return out


def descent_of(pts, pred, geo):
    maxz = pts[:, 2].copy()
    for i in np.argsort(geo):
        if np.isfinite(geo[i]) and pred[i] >= 0:
            maxz[i] = max(maxz[i], maxz[pred[i]])
    return maxz - pts[:, 2]


def cut(pts, g_ref, geo, pred, c, L):
    """A missing stretch of limb. Band = the connected stretch of the base piece holding c with geodesic
    distance in [geo_c, geo_c + L], widened to the whole limb (points within CUT_WIDEN_M of it and at most
    CUT_WIDEN_M off its geodesic range: a level-set stretch can be one arc of a hollow ring); part =
    everything whose intact route goes through it."""
    in_band = (geo >= geo[c]) & (geo <= geo[c] + L)
    lab = sk.components_within(g_ref.tocoo(), in_band, len(pts))
    band = in_band & (lab == lab[c])
    near = cKDTree(pts[band]).query(pts, distance_upper_bound=CUT_WIDEN_M)[0] <= CUT_WIDEN_M
    band |= near & (geo >= geo[c] - CUT_WIDEN_M) & (geo <= geo[c] + L + CUT_WIDEN_M)
    return band, descendants(pred, geo, band)


def certain(g_ref, base, geo, band, part):
    """Points of the part that surely belong to the cut limb: with the band gone they are cut off, or their
    only other route through the intact scan is longer by DETOUR_M (through the crown). Points with a route
    nearly as short belong to another limb or to an incomplete cut, and are not scored."""
    keep = ~band; idx = np.flatnonzero(keep)
    alt = np.full(len(geo), np.inf)
    alt[idx] = spt(g_ref[keep][:, keep], np.flatnonzero(np.isin(idx, base)))[0]
    return part & (np.isinf(alt) | (alt >= geo + DETOUR_M)), part & np.isinf(alt), np.isfinite(alt)


def route_error(g_ref, band, part):
    """For every base-piece point, how far it is from the cut along the intact wood, not passing through the
    part: 0 at the cut, small on the limb below it and on wood forking off it nearby, metres on another limb
    (reaching it from the cut means going down to where the two limbs fork and up again)."""
    keep = ~part; idx = np.flatnonzero(keep)
    err = np.full(len(part), np.inf)
    err[idx] = dijkstra(g_ref[keep][:, keep], directed=False, indices=np.flatnonzero(band[keep]), min_only=True)
    return err


def entry_right(pred, geo, part, err, base_piece, scored):
    """For each scored point of the part, follow its new route down to the first base-piece point outside
    the part (its entry): right if the entry is within ROUTE_TOL_M of the cut along the intact wood.
    Returns the share right, the share never reached, and the median route error of the entries."""
    entry = np.full(len(pred), -1)
    for i in np.argsort(geo):
        if not part[i] or not np.isfinite(geo[i]):
            continue
        p = pred[i]
        while p >= 0 and (part[p] or not base_piece[p]):
            if part[p] and entry[p] >= 0:
                p = entry[p]; break
            p = pred[p]
        entry[i] = p
    e = entry[scored]
    ok = e >= 0
    ee = np.where(ok, err[np.maximum(e, 0)], np.inf)
    return float((ee <= ROUTE_TOL_M).mean()), float((~ok).mean()), float(np.median(np.minimum(ee, 99)))


def cut_cases(t, rng):
    """The controlled cuts of one tree: yields one dict per (site, length) with the intact base piece P, the
    other fragments, and the masks over P: band (cut out), part (cut off), scored, held (wood still joined
    to the base after the cut), err (route error) and alt (geodesic from the base after the cut)."""
    pts_all = sk.load_points(tree_dir(t) / "01_voxel40mm.ply")
    lab, b, _, _ = qm.fragments(pts_all)
    piece = lab == b
    # the intact reference: shortest paths over the base piece alone (no links needed)
    P = pts_all[piece]; n = len(P)
    rows, cols, d = sk.knn_graph(P, sk.K_NEIGHBOURS, sk.MAX_EDGE_FACTOR * VOXEL_M)
    g_ref = coo_matrix((d, (rows, cols)), shape=(n, n)).tocsr(); g_ref = g_ref.maximum(g_ref.T)
    base, _ = sk.trunk_base(P, g_ref.tocoo())
    geo, pred = spt(g_ref, base)
    desc = descent_of(P, pred, geo)
    cand = np.flatnonzero(np.isfinite(geo) & (geo >= SITE_MIN_GEO_M) & (desc <= sk.GRAV_OK_DESCENT_M))
    rng.shuffle(cand)
    sites = []
    for c in cand:
        if len(sites) >= SITES_PER_TREE:
            break
        if any(np.linalg.norm(P[c] - P[s]) < SITE_SPACING_M for s in sites):
            continue
        band, part = cut(P, g_ref, geo, pred, c, 0.3)
        if PART_MIN_POINTS <= part.sum() <= PART_MAX_SHARE * n and \
                certain(g_ref, base, geo, band, part)[0].sum() >= CERTAIN_SHARE * part.sum():
            sites.append(c)
    rest = pts_all[~piece]
    for s_i, c in enumerate(sites):
        for L in CUT_LENGTHS:
            band, part = cut(P, g_ref, geo, pred, c, L)
            if part.sum() < PART_MIN_POINTS:
                continue
            scored, isolated, held = certain(g_ref, base, geo, band, part)
            held &= ~part     # wood still joined to the base after the cut (crumbs of the cut left out)
            if scored.sum() < CERTAIN_SHARE * part.sum():
                continue
            yield {"tree": t, "site": s_i, "L": L, "c": c, "P": P, "rest": rest, "g_ref": g_ref, "base": base,
                   "geo": geo, "band": band, "part": part, "scored": scored, "isolated": isolated, "held": held,
                   "err": route_error(g_ref, band, part)}


def gaps_tree(t, rng, rules=None):
    rules = rules or list(RULES)
    rows_out = []
    for k in cut_cases(t, rng):
        P, rest, band, part, scored, held, err, geo = (k[x] for x in ("P", "rest", "band", "part", "scored", "held", "err", "geo"))
        keep = ~band
        # cut cloud = base piece minus the band, plus every other fragment (stepping stones, distractors)
        Q = np.vstack([P[keep], rest])
        qpart = np.r_[part[keep], np.zeros(len(rest), bool)]
        qscored = np.r_[scored[keep], np.zeros(len(rest), bool)]
        qerr = np.r_[err[keep], np.full(len(rest), np.inf)]
        qpiece = np.r_[held[keep], np.zeros(len(rest), bool)]
        right_wood = (err <= ROUTE_TOL_M) & held
        gap = float(cKDTree(P[right_wood]).query(P[scored])[0].min())
        other = held & (err > ROUTE_TOL_M)
        wrong_d = float(cKDTree(P[other]).query(P[scored])[0].min()) if other.any() else np.inf
        axis = P[band][np.argmax(geo[band])] - P[band][np.argmin(geo[band])]
        incl = float(np.degrees(np.arccos(abs(axis[2]) / max(np.linalg.norm(axis), 1e-9))))
        row = {"tree": t, "site": k["site"], "L": k["L"], "gap_m": round(gap, 3), "other_m": round(wrong_d, 3),
               "part_points": int(part.sum()), "isolated": round(float(k["isolated"].sum() / part.sum()), 2),
               "band_points": int(band.sum()), "incl_deg": round(incl, 1),
               "site_z_m": round(float(P[k["c"], 2] - P[:, 2].min()), 2)}
        for name in rules:
            gg, mode = RULES[name]
            g, qb = stage2_graph(Q, gg, mode)
            qgeo, qpred = spt(g, qb)
            right, lost, rerr = entry_right(qpred, qgeo, qpart, qerr, qpiece, qscored)
            row[f"right_{name}"] = round(right, 3); row[f"lost_{name}"] = round(lost, 3)
            row[f"err_{name}"] = round(rerr, 2)
        rows_out.append(row)
    return rows_out


def _gaps_job(job):
    i, t, rules = job
    return t, gaps_tree(t, np.random.default_rng(i), rules)


def cmd_gaps(args):
    from multiprocessing import Pool
    all_trees = dense_trees(); trees = args.trees or all_trees
    rules = args.rules or list(RULES)
    print(f"controlled gaps on {len(trees)} trees, rules {rules}, {args.jobs} workers", flush=True)
    rows = []
    with Pool(args.jobs) as pool:      # the tree's index in dense_trees() seeds its sites: same cuts every run
        for t, r in pool.imap_unordered(_gaps_job, [(all_trees.index(t), t, rules) for t in trees]):
            rows += r
            if r:
                df = pd.DataFrame(r)
                print(t, df.site.nunique(), "sites,",
                      " ".join(f"{k}={(df[f'right_{k}'] >= RIGHT_SHARE).mean():.2f}" for k in rules), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values(["tree", "site", "L"])
    if args.rules and (OUT / "gaps.csv").exists():     # add / replace these rules' columns in the full table
        old = pd.read_csv(OUT / "gaps.csv")
        new = [c for c in df.columns if any(c == f"{p}_{k}" for p in ("right", "lost", "err") for k in rules)]
        old = old.drop(columns=[c for c in new if c in old.columns])
        df = old.merge(df[["tree", "site", "L"] + new], on=["tree", "site", "L"], how="left")
    df.to_csv(OUT / "gaps.csv", index=False)
    summarise_gaps(df)


def summarise_gaps(df):
    df = df.copy(); df["gap_bin"] = pd.cut(df["gap_m"], [0, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0, 1.5, 3])
    agg = {f"{k}": (f"right_{k}", lambda s: round(float((s >= RIGHT_SHARE).mean()), 2)) for k in RULES
           if f"right_{k}" in df.columns}
    print(df.groupby("gap_bin", observed=True).agg(n=("tree", "size"), **agg).to_string())
    return df


# ---------------------------------------------------------------- separability: the ceiling for rules

LINK_SEARCH_M = sk.BRIDGE_SEARCH_M   # candidate targets: wood still joined to the base within this of the part
CAND_CELL_M = 0.1         # one candidate per cell of this size (the one nearest to the part)
CAND_MAX = 400            # at most this many candidates per cut, the nearest ones
LOCAL_R_M = 0.2           # local axis / thickness: PCA of the points within this
DIST_FEATURES = ["gap", "gap_rel", "gap_minus"]
FEATURES = DIST_FEATURES + ["p_above_bottom", "dz", "t_above_bottom", "hang", "t_descent", "cos_part", "cos_target",
                            "cos_axes", "lin_part", "lin_target", "thick_p", "thick_t", "thick_ratio", "n_p", "n_t",
                            "t_geo", "t_height"]


def local_pca(cloud, kd, q, r=LOCAL_R_M):
    """Per query point: main axis, linearity, thickness (sqrt of the 2nd eigenvalue) and point count of the
    cloud within r."""
    lists = kd.query_ball_point(q, r)
    lens = np.array([max(len(x), 1) for x in lists])
    idx = np.concatenate([x if len(x) else [kd.query(qq)[1]] for x, qq in zip(lists, q)]).astype(int)
    off = np.r_[0, np.cumsum(lens)[:-1]]
    X = cloud[idx]; mean = np.add.reduceat(X, off) / lens[:, None]
    Xc = X - np.repeat(mean, lens, axis=0)
    C = np.add.reduceat(Xc[:, :, None] * Xc[:, None, :], off) / lens[:, None, None]
    w, v = np.linalg.eigh(C)
    lin = (w[:, 2] - w[:, 1]) / np.maximum(w[:, 2], 1e-12)
    return v[:, :, 2], lin, np.sqrt(np.maximum(w[:, 1], 0)), lens


def link_candidates(k):
    """Candidate links of one cut: every wood cell still joined to the base within LINK_SEARCH_M of the part,
    linked from the nearest part point; features from the cut scan only; label = on the own limb."""
    P, band, part, held, err, base = (k[x] for x in ("P", "band", "part", "held", "err", "base"))
    keep = ~band; idx = np.flatnonzero(keep)
    gc = k["g_ref"][keep][:, keep]
    cgeo, cpred = spt(gc, np.flatnonzero(np.isin(idx, base)))
    geo_cut = np.full(len(P), np.inf); geo_cut[idx] = cgeo
    maxz = np.full(len(P), np.nan); maxz[idx] = P[idx, 2] + descent_of(P[idx], cpred, cgeo)
    pi = np.flatnonzero(part); kp = cKDTree(P[pi])
    hi = np.flatnonzero(held)
    d, j = kp.query(P[hi], distance_upper_bound=LINK_SEARCH_M)
    ok = np.isfinite(d); hi, d, j = hi[ok], d[ok], j[ok]
    if not len(hi):
        return None
    cell = np.floor(P[hi] / CAND_CELL_M).astype(int)
    order = np.lexsort((d, cell[:, 2], cell[:, 1], cell[:, 0]))
    first = np.ones(len(order), bool)
    cs = cell[order]; first[1:] = np.any(cs[1:] != cs[:-1], axis=1)
    sel = order[first]; sel = sel[np.argsort(d[sel])][:CAND_MAX]
    t, gap, p = hi[sel], d[sel], pi[j[sel]]
    zb = P[pi, 2].min()
    kh = cKDTree(P[held])
    ax_p, lin_p, th_p, n_p = local_pca(P[pi], kp, P[p])
    ax_t, lin_t, th_t, n_t = local_pca(P[held], kh, P[t])
    link = (P[t] - P[p]) / np.maximum(gap, 1e-9)[:, None]
    f = pd.DataFrame({
        "gap": gap, "gap_rel": gap / gap.min(), "gap_minus": gap - gap.min(),
        "p_above_bottom": P[p, 2] - zb, "dz": P[t, 2] - P[p, 2], "t_above_bottom": P[t, 2] - zb,
        "hang": np.maximum(maxz[t], P[p, 2]) - zb, "t_descent": maxz[t] - P[t, 2],
        "cos_part": np.abs(np.sum(ax_p * link, 1)), "cos_target": np.abs(np.sum(ax_t * link, 1)),
        "cos_axes": np.abs(np.sum(ax_p * ax_t, 1)), "lin_part": lin_p, "lin_target": lin_t,
        "thick_p": th_p, "thick_t": th_t, "thick_ratio": th_t / np.maximum(th_p, 1e-4), "n_p": n_p, "n_t": n_t,
        "t_geo": geo_cut[t], "t_height": P[t, 2] - P[:, 2].min()})
    f["right"] = err[t] <= ROUTE_TOL_M
    f["tree"], f["site"], f["L"] = k["tree"], k["site"], k["L"]
    return f


def _links_job(job):
    i, t = job
    out = [f for f in (link_candidates(k) for k in cut_cases(t, np.random.default_rng(i))) if f is not None]
    return t, pd.concat(out) if out else None


def cmd_links(args):
    """Separability test: can the scan evidence pick the right limb? Writes links.parquet-like csv and the
    accuracy of: nearest, stage 2's cost, a logistic rule, boosted trees (distance only / all features)."""
    from multiprocessing import Pool
    f_csv = OUT / "links.csv.gz"
    if not f_csv.exists() or args.redo:
        trees = args.trees or dense_trees()
        parts = []
        with Pool(args.jobs) as pool:
            for t, f in pool.imap_unordered(_links_job, list(enumerate(trees))):
                if f is not None:
                    parts.append(f); print(t, f.groupby(["site", "L"]).ngroups, "cuts,", len(f), "candidates", flush=True)
        pd.concat(parts).to_csv(f_csv, index=False)
    separability(pd.read_csv(f_csv))


def separability(f):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    f = f.copy()
    f["case"] = f.groupby(["tree", "site", "L"]).ngroup()
    f[FEATURES] = f[FEATURES].replace([np.inf, -np.inf], np.nan)
    f["t_geo"] = f["t_geo"].fillna(f["t_geo"].max()); f = f.fillna(0)
    cases = f.groupby("case").agg(tree=("tree", "first"), site=("site", "first"), L=("L", "first"),
                                  answerable=("right", "any"), n=("right", "size"))
    print(f"{len(cases)} cuts, {len(f)} candidates ({f.groupby('case').size().median():.0f} per cut); "
          f"right wood among the candidates in {cases.answerable.mean():.0%} of the cuts")
    pick = {}

    def top(score, name):                                    # the highest-scoring candidate of each cut
        s = pd.Series(score, index=f.index)
        pick[name] = f.loc[s.groupby(f["case"]).idxmax(), ["case", "right"]].set_index("case")["right"]

    top(-f["gap"].to_numpy(), "nearest")
    miss = 1 - 0.5 * (f["cos_part"] + f["cos_target"])
    top(-(f["gap"] * (1 + sk.BRIDGE_ANGLE_WEIGHT * miss)).to_numpy(), "stage 2 cost")
    gkf = GroupKFold(n_splits=5)
    models = {
        "logistic, all": (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)), FEATURES),
        "boosted, distance only": (lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05), DIST_FEATURES),
        "boosted, all": (lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05), FEATURES)}
    coefs = []
    for name, (make, cols) in models.items():
        score = np.zeros(len(f))
        for tr, te in gkf.split(f, f["right"], f["tree"]):       # trained and scored on different trees
            m = make().fit(f.iloc[tr][cols], f.iloc[tr]["right"])
            score[te] = m.predict_proba(f.iloc[te][cols])[:, 1]
            if name == "logistic, all":
                coefs.append(m[-1].coef_[0])
        top(score, name)
    acc = pd.DataFrame(pick).astype(float).join(cases)
    g = pd.read_csv(OUT / "gaps.csv").set_index(["tree", "site", "L"])
    acc = acc.join(g[["gap_m", "other_m"]], on=["tree", "site", "L"])
    acc["gap_bin"] = pd.cut(acc["gap_m"], GAP_BINS)
    acc["competition"] = pd.cut(acc["other_m"] / acc["gap_m"], [0, 1 / 1.2, 1.2, np.inf],
                                labels=["another limb nearer", "tie", "own limb nearer"])
    names = list(pick)
    print("\nshare of cuts where the top candidate is on the own limb (scored on held-out trees):")
    print(acc[names].mean().round(3).to_string())
    print(acc.groupby("gap_bin", observed=True)[names].mean().round(2).assign(n=acc.groupby("gap_bin", observed=True).size()).to_string())
    print(acc.groupby("competition", observed=True)[names].mean().round(2).assign(n=acc.groupby("competition", observed=True).size()).to_string())
    c = pd.Series(np.mean(coefs, axis=0), index=FEATURES).sort_values(key=np.abs, ascending=False)
    print("\nlogistic rule, standardised coefficients (+ = more likely the own limb):"); print(c.round(2).to_string())
    acc.to_csv(OUT / "links_accuracy.csv")
    rep = {"cuts": len(acc), "candidates": len(f), "answerable": round(float(cases.answerable.mean()), 3),
           "accuracy": acc[names].mean().round(3).to_dict(),
           "by_gap": {str(k): v for k, v in acc.groupby("gap_bin", observed=True)[names].mean().round(3).to_dict("index").items()},
           "by_competition": {str(k): v for k, v in acc.groupby("competition", observed=True)[names].mean().round(3).to_dict("index").items()},
           "logistic_coef": c.round(3).to_dict()}
    (OUT / "links_report.json").write_text(json.dumps(rep, indent=1))


# ---------------------------------------------------------------- test 1: evidence at the real hanging parts

EVID_BOTTOM_M = 0.1       # the bottom of a hanging part: its scan points within this of its lowest
EVID_RISE_M = 0.05        # wood below = scan points at most this higher than the bottom
EVID_DIR_M = 0.4          # bottom direction: PCA of the part's nodes within this of its lowest node
ALT_ROUTE_M = 0.5         # wood below farther than this from the nearest target along the skeleton: another route


def hanging_parts(nodes):
    """The outermost hanging parts of a skeleton (validate_trees.hanging_of_nodes rule), as node index sets."""
    inside, attach, xyz, par = hf.hanging_nodes(nodes)
    kids = qm.children(par); parts = []
    for c in np.flatnonzero(inside):
        if par[c] >= 0 and not inside[par[c]]:
            sub, stack = [], [c]
            while stack:
                n = stack.pop(); sub.append(n); stack.extend(kids[n])
            parts.append((np.array(sub), int(par[c])))
    return parts, inside, xyz, par


def part_evidence(nodes, vox):
    """Per hanging part, what the scan says about the route a rule should take: the wood below its bottom
    (gap, the nearest = the candidate target), the next-best wood below on another route (competition),
    whether the gap continues the part's own direction (angle) and whether the radius shrinks upward."""
    parts, inside, xyz, par = hanging_parts(nodes)
    if not parts:
        return []
    rad = np.array([n["radius"] for n in nodes])
    _, owner = cKDTree(xyz).query(vox)
    seg = np.where(par >= 0, np.linalg.norm(xyz - xyz[np.maximum(par, 0)], axis=1), 0)
    keep = (par >= 0) & ~inside & ~inside[np.maximum(par, 0)]
    m = len(xyz)
    sg = coo_matrix((np.maximum(seg[keep], 1e-6), (np.flatnonzero(keep), par[keep])), shape=(m, m)).tocsr()
    rows = []
    for nodes_i, att in parts:
        mine = np.isin(owner, nodes_i)
        P = vox[mine] if mine.sum() >= 3 else xyz[nodes_i]
        zb = P[:, 2].min(); bottom = P[P[:, 2] <= zb + EVID_BOTTOM_M]
        below = ~inside[owner] & (vox[:, 2] <= bottom[:, 2].max() + EVID_RISE_M)
        lo = nodes_i[np.argmin(xyz[nodes_i, 2])]
        row = {"part_nodes": len(nodes_i), "part_points": int(mine.sum()),
               "part_len_m": round(float(seg[nodes_i].sum()), 2),
               "drop_m": round(float(xyz[att, 2] - xyz[lo, 2]), 2),
               "bottom_z_m": round(float(zb - vox[:, 2].min()), 2)}
        if not below.any():
            rows.append({**row, "gap_m": np.inf}); continue
        bi = np.flatnonzero(below)
        d, j = cKDTree(vox[bi]).query(bottom); k = int(np.argmin(d)); tgt = bi[j[k]]
        row["gap_m"] = round(float(d[k]), 3)
        # competition: nearest wood below on another route (> ALT_ROUTE_M from the target along the skeleton)
        route = dijkstra(sg, directed=False, indices=owner[tgt])
        other = bi[route[owner[bi]] > ALT_ROUTE_M]
        row["other_m"] = round(float(cKDTree(vox[other]).query(bottom)[0].min()), 3) if len(other) else np.inf
        near = nodes_i[np.linalg.norm(xyz[nodes_i] - xyz[lo], axis=1) <= EVID_DIR_M]
        link = vox[tgt] - bottom[k]
        if len(near) >= 3 and np.linalg.norm(link) > 1e-6:
            q = xyz[near] - xyz[near].mean(0); v = np.linalg.eigh(q.T @ q)[1][:, 2]
            v = -v if v[2] > 0 else v                       # the part's bottom direction, pointing down its limb
            row["angle_deg"] = round(float(np.degrees(np.arccos(np.clip(v @ link / np.linalg.norm(link), -1, 1)))), 1)
        row["radius_ratio"] = round(float(rad[lo] / max(rad[owner[tgt]], 1e-4)), 2)
        rows.append(row)
    return rows


def cmd_hanging(args):
    rows = []
    for p in all_plots():
        for t in args.trees or plot_trees(p):
            if args.trees and not t.startswith(p):
                continue
            w = tree_dir(t)
            if not (w / "02_skeleton.json").exists():
                continue
            nodes = json.loads((w / "02_skeleton.json").read_text())["nodes"]
            vox = sk.load_points(w / "01_voxel40mm.ply")
            for i, r in enumerate(part_evidence(nodes, vox)):
                rows.append({"tree": t, "plot": p, "part": i, **r})
    df = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "hanging.csv", index=False)
    print(f"{len(df)} hanging parts in {df.tree.nunique()} trees")
    print(df.describe().round(2).to_string())


# ---------------------------------------------------------------- test 2: longer / bottom-first links in stage 2

SWEEP = {"g0.5": (0.5, "chain"), "g0.75": (0.75, "chain"), "g1.0": (1.0, "chain"), "bottom": (0.5, "bottom"),
         "route": (0.0, "route"), "route+grav": (0.5, "route")}   # name: (gravity gap, link mode as in RULES)


def cmd_stage2(args):
    """Internal: stage 2 in a scratch folder with the given rule (02_skeleton.main, chain links swapped)."""
    d, gap, mode = args.trees[0], args.trees[1], args.trees[2]
    if mode == "bottom":
        sk.chain_components = lambda pts, r, c, dd: (*chain_bottom(pts, r, c, dd), 0)
    flag = ["--bridge", "route"] if mode == "route" else ["--bridge", "chain"]
    sys.argv = ["02_skeleton.py", d, "--gravity-gap-m", gap] + flag
    sk.main()


def sweep_tree(t, name, gap, mode):
    w = OUT / "sweep" / name / t; w.mkdir(parents=True, exist_ok=True)
    for f in ("01_clean.ply", "01_voxel40mm.ply"):
        if not (w / f).exists():
            (w / f).symlink_to(tree_dir(t) / f)
    py = sys.executable
    subprocess.run([py, __file__, "_stage2", "--trees", str(w), str(gap), mode],
                   check=True, capture_output=True)
    subprocess.run([py, str(ROOT / "pipeline" / "02b_clean_skeleton.py"), str(w)], check=True, capture_output=True)
    return w


def score_skeleton(nodes, cloud, kd, vox):
    h = vt.hanging_of_nodes(nodes)
    r = qm.analyse(qm.graph_model(nodes), cloud, kd); fate = r.pop("fate")
    return {**h, "PCC": round(float((fate == 0).mean()), 4), "D_bad": round(float((fate == 1).mean()), 4),
            "C_bridges": r["C_bridges"], "C_bridges_implausible": r["C_bridges_implausible"],
            "C2_long": r["C2_long"], "C3_kink": r["C3_kink"], "C4_radius": r["C4_radius"],
            "invented_share": r["invented_share"], "hanging_parts_evidence": part_evidence(nodes, vox)}


def cmd_sweep(args):
    trees = args.trees
    if not trees:
        trees = [t for p in all_plots() for t in plot_trees(p) if (tree_dir(t) / "validation.json").exists()
                 and json.loads((tree_dir(t) / "validation.json").read_text())["metrics"].get("hanging_share", 0) > 0]
    rules = args.sweep_rules or list(SWEEP)
    if "g0.5" not in rules and not (OUT / "sweep.csv").exists():
        rules = ["g0.5"] + rules                             # the baseline every rule is compared with
    print(f"sweep on {len(trees)} trees with hanging wood, rules {rules}", flush=True)
    rows = []
    for t in trees:
        cloud = sk.load_points(tree_dir(t) / "01_clean.ply"); vox = sk.load_points(tree_dir(t) / "01_voxel40mm.ply")
        kd = cKDTree(cloud)
        for name in rules:
            gap, mode = SWEEP[name]
            w = sweep_tree(t, name, gap, mode)
            raw = json.loads((w / "02_skeleton_raw.json").read_text())["stats"]
            sc = score_skeleton(json.loads((w / "02_skeleton.json").read_text())["nodes"], cloud, kd, vox)
            ev = sc.pop("hanging_parts_evidence")
            rows.append({"tree": t, "rule": name, "gravity_links": raw["gravity_links"],
                         "gravity_gap_max_m": max(raw["gravity_gap_m"], default=0.0), **sc,
                         "hanging_gaps_m": ";".join(f"{e.get('gap_m', np.inf):.2f}" for e in ev)})
        r = [x for x in rows if x["tree"] == t]
        print(t, " ".join(f"{x['rule']}:{x['hanging_share']:.2f}/{x['C_bridges_implausible']}" for x in r), flush=True)
    df = pd.DataFrame(rows)
    if args.sweep_rules and (OUT / "sweep.csv").exists():   # replace these rules' rows in the full table
        old = pd.read_csv(OUT / "sweep.csv")
        df = pd.concat([old[~(old.rule.isin(rules) & old.tree.isin(trees))], df], ignore_index=True)
    df.to_csv(OUT / "sweep.csv", index=False)
    print(df.groupby("rule")[["hanging_share", "hanging_parts", "PCC", "D_bad", "C_bridges", "C_bridges_implausible",
                              "C2_long", "C3_kink", "C4_radius", "invented_share"]].agg(["mean", "sum"]).round(3).T.to_string())


# ---------------------------------------------------------------- trial: route links through the whole pipeline

TRIAL = {"chain": ["--bridge", "chain"], "route": ["--bridge", "route"]}
# stage 2 flags per variant (chain = the default until Dec 8, route = the default since). A variant whose folder is complete is not rerun (delete it
# to rerun). The guarded variant of Dec 8 is archived in trial/archive_guarded/.
TRIAL_RANDOM = 15         # trees without hanging wood added at random (seeded), to see side effects
ROUTE_DOWN_M = 1.0        # route changed at a point: the spot this far down its skeleton route...
ROUTE_MOVED_M = 0.3       # ...moves more than this between the two variants


def trial_trees():
    from pipeline_paths import SHOWCASE_TREES
    every = [t for p in all_plots() for t in plot_trees(p) if (tree_dir(t) / "validation.json").exists()]
    hang = [t for t in every if json.loads((tree_dir(t) / "validation.json").read_text())["metrics"].get("hanging_share", 0) > 0]
    fixed = list(dict.fromkeys(hang + list(SHOWCASE_TREES) + list(qm.tc.DEFAULT_TREES)))
    rest = [t for t in every if t not in fixed]
    return fixed + [str(x) for x in np.random.default_rng(7).choice(rest, min(TRIAL_RANDOM, len(rest)), replace=False)]


def validate_dir(t, w):
    """validate_trees' metrics and verdict for a scratch folder (no review applied); validation.json there."""
    vox = sk.load_points(w / "01_voxel40mm.ply"); height = float(np.ptp(vox[:, 2]))
    far = max(vt.FAR_GAP_MIN_M, vt.FAR_GAP_FRAC * height)
    m = {"points": int(len(vox)), "height_m": round(height, 2), "far_gap_m": round(far, 2), "wood_m": vt.wood_length(w),
         **vt.continuity(vox, far), **vt.mesh_check(w), **vt.hanging(w)}
    v, reasons = vt.verdict(m)
    (w / "validation.json").write_text(json.dumps({"tree": t, "verdict": v, "reasons": reasons, "metrics": m}, indent=1))
    return v, m


def trial_run(t, variant):
    w = OUT / "trial" / variant / t; w.mkdir(parents=True, exist_ok=True)
    for f in ("01_clean.ply", "01_voxel40mm.ply", "metadata.json"):
        if (tree_dir(t) / f).exists() and not (w / f).exists():
            (w / f).symlink_to(tree_dir(t) / f)
    if (w / "validation.json").exists() and (w / "03_mesh_stats.json").exists():
        return
    py = sys.executable; run = lambda cmd: subprocess.run(cmd, check=True, capture_output=True)
    run([py, str(ROOT / "pipeline" / "02_skeleton.py"), str(w)] + TRIAL[variant])
    run([py, str(ROOT / "pipeline" / "02b_clean_skeleton.py"), str(w)])
    validate_dir(t, w)
    run([py, str(ROOT / "pipeline" / "06_qsm.py"), str(w)])
    run(["blender", "-b", "--factory-startup", "--python", str(ROOT / "pipeline" / "03_mesh_blender.py"), "--", str(w)])
    run([py, str(ROOT / "pipeline" / "check_mesh.py"), str(w)])
    return validate_dir(t, w)                                # again, now with the mesh check (as run_all.sh)


def down_points(nodes, L=ROUTE_DOWN_M):
    """Per skeleton node, the point L down its route to the root (the root if nearer)."""
    xyz = np.array([n["xyz"] for n in nodes]); idx = {n["id"]: i for i, n in enumerate(nodes)}
    par = np.array([idx.get(n["parent"], -1) for n in nodes]); out = np.empty_like(xyz)
    for i in range(len(nodes)):
        j, left = i, L
        while par[j] >= 0:
            seg = np.linalg.norm(xyz[par[j]] - xyz[j])
            if seg >= left:
                out[i] = xyz[j] + (xyz[par[j]] - xyz[j]) * (left / max(seg, 1e-9)); break
            left -= seg; j = par[j]
        else:
            out[i] = xyz[j]
    return xyz, out


def trial_compare(t):
    rows = []
    cloud = sk.load_points(tree_dir(t) / "01_clean.ply"); kd = cKDTree(cloud); vox = sk.load_points(tree_dir(t) / "01_voxel40mm.ply")
    downs = {}
    for variant in TRIAL:
        w = OUT / "trial" / variant / t
        raw = json.loads((w / "02_skeleton_raw.json").read_text())["stats"]
        val = json.loads((w / "validation.json").read_text()); m = val["metrics"]
        q = json.loads((w / "06_qsm_tree.json").read_text()) if (w / "06_qsm_tree.json").exists() else {}
        g = json.loads((w / "06_qsm_graph.json").read_text())
        r = qm.analyse(qm.graph_model(g["nodes"]), cloud, kd); fate = r.pop("fate")
        ms = json.loads((w / "03_mesh_stats.json").read_text()) if (w / "03_mesh_stats.json").exists() else {}
        rows.append({"tree": t, "variant": variant, "verdict": val["verdict"], "links": raw["bridged_components"],
                     "gravity_links": raw["gravity_links"], "wood_m": m.get("wood_m"),
                     "hanging_share": m.get("hanging_share", 0), "hanging_parts": m.get("hanging_parts", 0),
                     "n_scaffolds": g.get("n_scaffolds"), "PCC": round(float((fate == 0).mean()), 4),
                     "D_bad": round(float((fate == 1).mean()), 4), "D_loose": round(float((fate == 2).mean()), 4),
                     "invented_share": r["invented_share"], "C_bridges": r["C_bridges"],
                     "C_bridges_implausible": r["C_bridges_implausible"], "C2_long": r["C2_long"],
                     "C3_kink": r["C3_kink"], "C4_radius": r["C4_radius"], "C5_uturns": r["C5_uturns"],
                     "C5_uturn_share": r["C5_uturn_share"],
                     "mesh_flying_share": m.get("mesh_flying_share"), "mesh_flying_parts": m.get("mesh_flying_parts"),
                     "triangles": ms.get("triangles")})
        sk_nodes = json.loads((w / "02_skeleton.json").read_text())["nodes"]
        xyz, dn = down_points(sk_nodes); downs[variant] = dn[cKDTree(xyz).query(vox)[1]]
    for r in rows:                                           # vs the default (the default: vs the last variant)
        o = list(TRIAL)[-1] if r["variant"] == "chain" else "chain"
        r["route_changed"] = round(float((np.linalg.norm(downs[r["variant"]] - downs[o], axis=1) > ROUTE_MOVED_M).mean()), 4)
    return rows


def _trial_job(t):
    try:
        for variant in TRIAL:
            trial_run(t, variant)
        return t, trial_compare(t), None
    except subprocess.CalledProcessError as e:
        return t, [], f"{' '.join(map(str, e.cmd[:3]))}: {e.stderr.decode()[-300:]}"


def trial_figure(t):
    """Before / after for the visual check: rows = default (chain) and route links, columns = two side views;
    cloud in grey, skeleton (02_skeleton.json) dark, the wood whose route differs between the two in orange."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cloud = sk.load_points(tree_dir(t) / "01_clean.ply")
    cloud = cloud[np.random.default_rng(0).choice(len(cloud), min(len(cloud), 40000), replace=False)]
    tr = pd.read_csv(OUT / "trial" / "trial.csv").set_index(["tree", "variant"])
    sks = {v: json.loads((OUT / "trial" / v / t / "02_skeleton.json").read_text())["nodes"] for v in TRIAL}
    down = {v: down_points(n) for v, n in sks.items()}
    names = {"chain": "default (chain links)", "route": "route links"}
    fig, axs = plt.subplots(len(TRIAL), 2, figsize=(13, 6.2 * len(TRIAL)))
    for row, v in enumerate(TRIAL):
        o = list(TRIAL)[-1] if v == "chain" else "chain"
        xyz, dn = down[v]; oxyz, odn = down[o]
        moved = np.linalg.norm(dn - odn[cKDTree(oxyz).query(xyz)[1]], axis=1) > ROUTE_MOVED_M
        idx = {n["id"]: i for i, n in enumerate(sks[v])}; par = np.array([idx.get(n["parent"], -1) for n in sks[v]])
        r = tr.loc[(t, v)]
        for col, i in enumerate((0, 1)):
            ax = axs[row, col]
            ax.scatter(cloud[:, i], cloud[:, 2], s=2.0, c="#a8a8a8", lw=0, rasterized=True)
            for c in np.flatnonzero(par >= 0):
                ax.plot(xyz[[par[c], c], i], xyz[[par[c], c], 2], c="#f47230" if moved[c] else "#2e4057",
                        lw=1.8 if moved[c] else 0.8)
            ax.set_aspect("equal"); ax.tick_params(labelsize=7)
            ax.set_title(f"{names[v]}, {'x-z' if i == 0 else 'y-z'}: hanging {r.hanging_share:.2f}, PCC {r.PCC:.2f}, "
                         f"U-turns {int(r.C5_uturns)}, invented {r.invented_share:.2f}", fontsize=9, loc="left")
    fig.suptitle(f"{t}: orange = wood whose route to the base differs between the two. "
                 f"Which one follows the real limbs?", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = OUT / "trial" / "figs"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{t}.png", dpi=90); plt.close(fig)
    return out / f"{t}.png"


def cmd_trialfigs(args):
    for t in args.trees:
        print("wrote", trial_figure(t), flush=True)


def cmd_trial(args):
    """Route links through the whole pipeline (stages 2, 2b, validation, 6, mesh, mesh check) next to the
    default, in scratch folders (work/metrics/classical/trial/<chain|route>/<tree>/), compared tree by tree.
    -> trial.csv; trees ranked by how much of their wood changed route, for the visual check."""
    from multiprocessing import Pool
    trees = args.trees or trial_trees()
    print(f"trial on {len(trees)} trees, {args.jobs} at a time", flush=True)
    rows, failed = [], []
    with Pool(args.jobs) as pool:
        for t, r, err in pool.imap_unordered(_trial_job, trees):
            rows += r
            if err:
                failed.append(t); print(t, "FAILED", err, flush=True)
            else:
                print(f"{t}: " + "; ".join(f"{x['variant']} hang {x['hanging_share']:.2f} PCC {x['PCC']:.3f} "
                                           f"changed {x['route_changed']:.1%} {x['verdict']}" for x in r), flush=True)
    df = pd.DataFrame(rows)
    if args.trees and (OUT / "trial" / "trial.csv").exists():
        old = pd.read_csv(OUT / "trial" / "trial.csv"); df = pd.concat([old[~old.tree.isin(df.tree)], df])
    df.to_csv(OUT / "trial" / "trial.csv", index=False)
    trial_summary(df)
    if failed:
        print("failed:", failed)


def trial_summary(df):
    for v in [x for x in TRIAL if x != "chain"]:
        if (df.variant == v).any():
            print(f"\n==================== chain -> {v}"); trial_summary_one(df, v)


def trial_summary_one(df, v):
    cols = ["links", "wood_m", "hanging_share", "hanging_parts", "n_scaffolds", "PCC", "D_bad", "D_loose", "invented_share",
            "C_bridges_implausible", "C2_long", "C3_kink", "C5_uturns", "C5_uturn_share", "mesh_flying_share"]
    a = df[df.variant == "chain"].set_index("tree"); b = df[df.variant == v].set_index("tree")
    a = a.loc[b.index]
    d = (b[cols] - a[cols])
    print(f"\n{len(d)} trees; route changed (share of the scan whose route {ROUTE_DOWN_M} m down moved > {ROUTE_MOVED_M} m): "
          f"median {b.route_changed.median():.1%}, > 5% on {(b.route_changed > 0.05).sum()} trees")
    print(pd.DataFrame({"chain mean": a[cols].mean(), f"{v} mean": b[cols].mean(), "mean change": d.mean(),
                        "trees up": (d > 1e-3).sum(), "trees down": (d < -1e-3).sum()}).round(4).to_string())
    vc = pd.crosstab(a["verdict"], b["verdict"]); print(f"\nverdict chain (rows) -> {v} (columns):"); print(vc.to_string())
    top = b.sort_values("route_changed", ascending=False).head(12)
    print("\nmost changed (visual check candidates):")
    print(pd.DataFrame({"route_changed": top.route_changed, "hang": a.hanging_share[top.index].astype(str) + "->" + top.hanging_share.astype(str),
                        "PCC": a.PCC[top.index].round(3).astype(str) + "->" + top.PCC.round(3).astype(str),
                        "kinks": a.C3_kink[top.index].astype(str) + "->" + top.C3_kink.astype(str)}).to_string())


# ---------------------------------------------------------------- report: the definition applied

GAP_BINS = [0, 0.25, 0.35, 0.5, 0.75, 1.0, 3.0]
LIMIT_RELIABILITY = 0.5   # the limit: the longest gap at which the best rule is still right more often than not
COLORS = {"chain": "#257de0", "stage2": "#f47230", "grav1.0": "#00b894", "bottom": "#f2a600", "route+grav": "#ee7fac"}
LABELS = {"chain": "chain links only", "stage2": "stage 2 now (gravity 0.5 m)", "grav1.0": "gravity 1.0 m",
          "bottom": "bottom-first links", "route+grav": "route links (+ gravity 0.5 m)"}   # the rules in the figure


def reliability(df):
    """Share of controlled cuts put back right, per gap bin (gap to the right wood) and rule."""
    b = pd.cut(df["gap_m"], GAP_BINS)
    out = pd.DataFrame({k: df.groupby(b, observed=True)[f"right_{k}"].apply(lambda x: (x >= RIGHT_SHARE).mean())
                        for k in RULES if f"right_{k}" in df.columns})
    out["n"] = df.groupby(b, observed=True).size()
    return out


def cmd_report(args):
    figs = OUT / "figs"; figs.mkdir(parents=True, exist_ok=True)
    rep = {}
    g = pd.read_csv(OUT / "gaps.csv")
    rel = reliability(g)
    def limit_of(curve):        # longest gap up to which the rule is right at least LIMIT_RELIABILITY of the time
        lim = 0
        for iv, v in curve.items():
            if v < LIMIT_RELIABILITY:
                break
            lim = iv.right
        return lim

    rules_run = [k for k in RULES if k in rel.columns]
    limits = {k: float(limit_of(rel[k])) for k in rules_run}
    best_rule = max(rules_run, key=lambda k: (limits[k], rel[k].mean()))
    limit = limits[best_rule]                # the classical limit: the best general rule's (splits the scan below)
    comp = pd.cut(g["other_m"] / g["gap_m"], [0, 1 / 1.2, 1.2, np.inf], labels=["another limb nearer", "tie", "own limb nearer"])
    rep["controlled"] = {
        "cuts": len(g), "trees": int(g.tree.nunique()),
        "reliability_by_gap": {str(k): {c: round(float(v), 2) for c, v in r.items()} for k, r in rel.iterrows()},
        "reliability_by_competition": {str(k): {c: round(float((g.loc[comp == k, f"right_{c}"] >= RIGHT_SHARE).mean()), 2)
                                                for c in RULES if f"right_{c}" in g.columns} | {"n": int((comp == k).sum())}
                                       for k in comp.cat.categories},
        "limit_m": limits, "share_right": {k: round(float((g[f"right_{k}"] >= RIGHT_SHARE).mean()), 3) for k in rules_run}}
    print(f"controlled cuts: {len(g)} on {g.tree.nunique()} trees; limit (right >= {LIMIT_RELIABILITY}) per rule: {limits}")
    print(rel.round(2).to_string())
    # scan behind decisions, per plot (quality metric reach curves: hop = hardest gap on the best path)
    rows = []
    for f in sorted(qm.OUT.glob("*.json")):
        q = json.loads(f.read_text())
        if "reach_curve" not in q:
            continue
        rc = q["reach_curve"]; v = tree_dir(f.stem) / "validation.json"
        rows.append({"tree": f.stem, "plt": f.stem.split("_")[0], "points": q["points"],
                     "verdict": json.loads(v.read_text())["verdict"] if v.exists() else None,
                     "none": rc["0.12"], "within": rc[str(limit)] - rc["0.12"], "beyond": 1 - rc[str(limit)]})
                     # (limit is one of quality_metric.REACH_HOPS as long as GAP_BINS edges are)
    r = pd.DataFrame(rows); r["plt"] = r["plt"].replace({"Tree": "given"})
    rel_within = float((g.loc[(g.gap_m > 0.12) & (g.gap_m <= limit), "right_stage2"] >= RIGHT_SHARE).mean())
    rel_beyond = float((g.loc[g.gap_m > limit, "right_stage2"] >= RIGHT_SHARE).mean())
    rb_within = float((g.loc[(g.gap_m > 0.12) & (g.gap_m <= limit), f"right_{best_rule}"] >= RIGHT_SHARE).mean())
    rb_beyond = float((g.loc[g.gap_m > limit, f"right_{best_rule}"] >= RIGHT_SHARE).mean())
    per_plot = r.groupby("plt")[["none", "within", "beyond"]].median().round(3)
    pooled = r.assign(**{c: r[c] * r.points for c in ("none", "within", "beyond")}).groupby("plt")[["none", "within", "beyond"]].sum()
    pooled = pooled.div(pooled.sum(axis=1), axis=0).round(3)
    pooled["expected_wrong"] = (pooled.within * (1 - rel_within) + pooled.beyond * (1 - rel_beyond)).round(3)
    pooled[f"expected_wrong_{best_rule}"] = (pooled.within * (1 - rb_within) + pooled.beyond * (1 - rb_beyond)).round(3)
    rep["scan"] = {"split_at_m": limit, "median_per_tree": per_plot.to_dict("index"), "pooled": pooled.to_dict("index"),
                   "stage2_right_within": round(rel_within, 2), "stage2_right_beyond": round(rel_beyond, 2),
                   f"{best_rule}_right_within": round(rb_within, 2), f"{best_rule}_right_beyond": round(rb_beyond, 2)}
    print("\nscan share behind no decision / a decision within the limit / beyond it (pooled points):")
    print(pooled.to_string())
    # real hanging parts
    h = pd.read_csv(OUT / "hanging.csv")
    h["side"] = np.where(h.gap_m <= limit, "within", "beyond")
    rep["hanging"] = {"parts": len(h), "trees": int(h.tree.nunique()),
                      "within_limit": int((h.side == "within").sum()), "beyond_limit": int((h.side == "beyond").sum()),
                      "gap_m_median": round(float(h.gap_m.median()), 2),
                      "second_route_ratio_median": round(float((h.other_m / h.gap_m).median()), 2),
                      "angle_deg_median": round(float(h.angle_deg.median()), 1),
                      "by_plot": h.groupby(["plot", "side"]).size().unstack(fill_value=0).to_dict("index")}
    print(f"\nhanging parts: {len(h)}; gap <= {limit} m: {(h.side == 'within').sum()}, beyond: {(h.side == 'beyond').sum()}")
    # sweep
    if (OUT / "sweep.csv").exists():
        sw = pd.read_csv(OUT / "sweep.csv")
        cols = ["hanging_share", "hanging_parts", "PCC", "D_bad", "C_bridges_implausible", "C2_long", "C3_kink", "invented_share"]
        base = sw[sw.rule == "g0.5"].set_index("tree")[cols]
        delta = {}
        for rule in sw.rule.unique():
            if rule == "g0.5":
                continue
            x = sw[sw.rule == rule].set_index("tree")[cols] - base
            delta[rule] = {"trees": len(x), "mean_delta": x.mean().round(4).to_dict(),
                           "hanging_fixed_trees": int(((x.hanging_share < -0.01)).sum()),
                           "hanging_worse_trees": int(((x.hanging_share > 0.01)).sum()),
                           "more_implausible_trees": int((x.C_bridges_implausible > 0).sum())}
        rep["sweep"] = {"baseline_mean": base.mean().round(4).to_dict(), "vs_g0.5": delta}
        print("\nsweep, mean change vs stage 2 (g0.5):")
        print(pd.DataFrame({k: v["mean_delta"] for k, v in delta.items()}).round(3).to_string())
        print({k: {kk: vv for kk, vv in v.items() if kk != "mean_delta"} for k, v in delta.items()})
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    figure(rel, pooled, limits["stage2"], limit, best_rule)


def figure(rel, pooled, limit, best_limit=None, best_rule=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    x = np.array([0.5 * (iv.left + min(iv.right, 1.5)) for iv in rel.index])
    ends = {k: rel[k].iloc[-1] for k in COLORS}; ys = {}
    for k in sorted(ends, key=ends.get):                       # direct labels at the right end, spread apart
        ys[k] = max(ends[k], max(ys.values(), default=-1) + 0.05)
    for k, mk in zip(COLORS, "osD^v"):
        a.plot(x, rel[k], "-", marker=mk, ms=8, lw=2, c=COLORS[k], mec="white", mew=1.5)
        a.annotate(LABELS[k], (x[-1], ends[k]), xytext=(x[-1] + 0.08, ys[k]), textcoords="data",
                   ha="left", va="center", fontsize=8.5, color=ink,
                   arrowprops=dict(arrowstyle="-", color=COLORS[k], lw=0.8, shrinkA=0, shrinkB=4))
    for xi, n in zip(x, rel["n"]):
        a.annotate(f"n={n}", (xi, 0.02), ha="center", fontsize=7.5, color=ink2)
    a.axhline(0.9, c=ink2, lw=0.8, ls=":"); a.annotate("90%", (2.08, 0.9), va="bottom", ha="right", fontsize=8, color=ink2)
    a.axvline(limit, c=ink, lw=1, ls="--")
    a.annotate(f"stage 2 now:\n{limit} m", (limit, 1.0), xytext=(-6, -2),
               textcoords="offset points", fontsize=8.5, va="top", ha="right", color=ink)
    if best_limit and best_limit > limit:
        a.axvline(best_limit, c=COLORS.get(best_rule, ink), lw=1, ls="--")
        a.annotate(f"classical limit {best_limit} m\n(best rule; right < 50% past it)", (best_limit, 1.0), xytext=(6, -2),
                   textcoords="offset points", fontsize=8.5, va="top", color=ink)
    a.set_xlim(0, 2.1); a.set_ylim(0, 1); a.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    a.set_xlabel("gap to the right wood (m)", color=ink); a.set_ylabel("share of cuts put back on their own limb", color=ink)
    a.set_title("Controlled gaps: a stretch of limb cut out, the rules relink the rest", fontsize=10, loc="left", color=ink)
    split = best_limit or limit
    seg = [("none", "no gap (base piece)", "#9dc8f7"), ("within", f"gap <= {split} m", "#257de0"),
           ("beyond", f"gap > {split} m", "#0e3d7e")]
    left = np.zeros(len(pooled))
    for c, lab, col in seg:
        b.barh(pooled.index, pooled[c], left=left, color=col, edgecolor="white", lw=2, label=lab, height=0.6)
        for i, (l, v) in enumerate(zip(left, pooled[c])):
            if v >= 0.05:
                b.annotate(f"{v:.0%}", (l + v / 2, i), ha="center", va="center", fontsize=8.5,
                           color="white" if c != "none" else ink)
        left += pooled[c].to_numpy()
    b.set_xlim(0, 1); b.invert_yaxis(); b.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    b.set_title("Scan points by the hardest gap on their route to the base", fontsize=10, loc="left", color=ink)
    for ax in (a, b):
        ax.grid(axis="y" if ax is a else "x", color=grid, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=ink2, labelsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "figs" / "classical_limit.png", dpi=130); plt.close(fig)
    print("wrote", OUT / "figs" / "classical_limit.png")


# ---------------------------------------------------------------- blind test: how good is the visual check?

BLIND_PAIRS = 20           # half where stage 2 is right and route links wrong, half the other way round
BLIND_GAP_M = (0.12, 1.0)  # gaps where the rules disagree and a decision is visible
BLIND_RULES = ("stage2", "route+grav")
BLIND_ZOOM_M = 0.8         # close-ups: the cut-off limb's box plus this margin


def blind_skeleton(Q, rule):
    """Stage 2's skeleton (02_skeleton.build_skeleton) of a cut cloud under one rule; nodes as in 02_skeleton.json."""
    from types import SimpleNamespace
    gap, mode = RULES[rule]
    opts = SimpleNamespace(gravity_gap_m=gap, voxel_m=VOXEL_M, no_merge=False, smooth_iters=sk.DEFAULT_SMOOTH_ITERS)
    rows, cols, d = sk.knn_graph(Q, sk.K_NEIGHBOURS, sk.MAX_EDGE_FACTOR * VOXEL_M)
    S = sk.build_skeleton(Q, Q, rows, cols, d, sk.route_links if mode == "route" else sk.chain_components, opts)
    return [{"id": i, "xyz": S.centroids[i].tolist(), "parent": int(S.parent[i])} for i in range(S.n_cl)]


def cmd_blind(args):
    """Blind visual test on controlled cuts (truth known): per pair, the cut tree's skeleton with stage 2 and with
    route links, as A / B in random order. The user picks the one that follows the real limbs; --score checks
    the picks against the truth. -> blind/pair_NN.png, blind/key.json (do not open before answering)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = OUT / "blind"; out.mkdir(parents=True, exist_ok=True)
    if args.score:
        key = json.loads((out / "key.json").read_text())
        picks = {int(x[:-1]): x[-1].upper() for x in args.score.replace(",", " ").split()}
        rows = []
        for k in key:
            pk = picks.get(k["pair"])
            rows.append({**k, "pick": pk, "pick_right": pk == k["right_label"] if pk else None,
                         "picked_rule": (k["A"] if pk == "A" else k["B"]) if pk else None})
        df = pd.DataFrame(rows); df.to_csv(out / "scored.csv", index=False)
        a = df.dropna(subset=["pick"])
        print(f"{len(a)} answered: right {a.pick_right.mean():.0%} ({int(a.pick_right.sum())}/{len(a)})")
        print(a.groupby("right_rule").pick_right.agg(["mean", "size"]).rename(index={"stage2": "truth = stage 2",
              "route+grav": "truth = route links"}).round(2).to_string())
        print(f"picked route links in {(a.picked_rule == 'route+grav').mean():.0%} of pairs")
        print(a[["pair", "tree", "gap_m", "right_rule", "pick", "pick_right"]].to_string(index=False))
        return
    g = pd.read_csv(OUT / "gaps.csv")
    ok = {r: g[f"right_{r}"] >= RIGHT_SHARE for r in BLIND_RULES}
    g = g[(g.gap_m > BLIND_GAP_M[0]) & (g.gap_m <= BLIND_GAP_M[1]) & (ok[BLIND_RULES[0]] != ok[BLIND_RULES[1]])].copy()
    g["right_rule"] = np.where(ok[BLIND_RULES[0]].loc[g.index], BLIND_RULES[0], BLIND_RULES[1])
    rng = np.random.default_rng(11); chosen, used = [], set()
    for r in BLIND_RULES:
        cand = g[g.right_rule == r].sample(frac=1, random_state=int(rng.integers(1e9)))
        n = 0
        for _, row in cand.iterrows():
            if row.tree in used or n >= BLIND_PAIRS // 2:
                continue
            chosen.append(row); used.add(row.tree); n += 1
    chosen = [chosen[i] for i in rng.permutation(len(chosen))]
    all_trees = dense_trees(); key = []
    for i, row in enumerate(chosen, 1):
        k = next(x for x in cut_cases(row.tree, np.random.default_rng(all_trees.index(row.tree)))
                 if x["site"] == row.site and x["L"] == row.L)
        keep = ~k["band"]; Q = np.vstack([k["P"][keep], k["rest"]])
        part = np.r_[k["part"][keep], np.zeros(len(k["rest"]), bool)]
        order = list(BLIND_RULES) if rng.random() < 0.5 else list(BLIND_RULES)[::-1]
        sks = {r: blind_skeleton(Q, r) for r in order}
        down = {r: down_points(n) for r, n in sks.items()}
        fig, axs = plt.subplots(2, 3, figsize=(18, 12), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
        sub = Q[np.random.default_rng(0).choice(len(Q), min(len(Q), 30000), replace=False)]
        lo, hi = Q[part].min(0) - BLIND_ZOOM_M, Q[part].max(0) + BLIND_ZOOM_M
        for rr, (lab, r) in enumerate(zip("AB", order)):
            o = order[1 - rr]
            xyz, dn = down[r]; oxyz, odn = down[o]
            moved = np.linalg.norm(dn - odn[cKDTree(oxyz).query(xyz)[1]], axis=1) > ROUTE_MOVED_M
            idx = {nd["id"]: j for j, nd in enumerate(sks[r])}
            par = np.array([idx.get(nd["parent"], -1) for nd in sks[r]])
            route = np.zeros(len(par), bool)                 # the blue limb's route down to the base
            for j in np.unique(cKDTree(xyz).query(Q[part])[1]):
                while j >= 0 and not route[j]:
                    route[j] = True; j = par[j]
            moved &= route
            for col, (ax_i, zoom) in enumerate(((0, False), (0, True), (1, True))):
                ax = axs[rr, col]
                win = np.all((sub >= lo) & (sub <= hi), axis=1) if zoom else np.ones(len(sub), bool)
                ax.scatter(sub[win, ax_i], sub[win, 2], s=4 if zoom else 1.5, c="#b4b4b4", lw=0, rasterized=True)
                for c in np.flatnonzero(par >= 0):
                    ax.plot(xyz[[par[c], c], ax_i], xyz[[par[c], c], 2], c="#f47230" if moved[c] else "#2e4057",
                            lw=(2.2 if moved[c] else 1.0) if zoom else (1.6 if moved[c] else 0.6), zorder=2)
                ax.scatter(Q[part, ax_i], Q[part, 2], s=10 if zoom else 3, c="#257de0", lw=0, zorder=3, rasterized=True)
                if zoom:
                    ax.set_xlim(lo[ax_i], hi[ax_i]); ax.set_ylim(lo[2], hi[2])
                ax.set_aspect("equal"); ax.tick_params(labelsize=7)
                ax.set_title(f"{lab}: {'whole tree, x-z' if not zoom else ('close-up, x-z' if ax_i == 0 else 'close-up, y-z')}",
                             fontsize=11, loc="left")
        fig.suptitle(f"Pair {i}: the blue limb was cut off by a gap in the scan. Orange = its route down to the trunk, where "
                     f"A and B differ. Which one joins it to its own limb?", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out / f"pair_{i:02d}.png", dpi=85); plt.close(fig)
        key.append({"pair": i, "tree": row.tree, "site": int(row.site), "L": float(row.L), "gap_m": float(row.gap_m),
                    "A": order[0], "B": order[1], "right_rule": row.right_rule,
                    "right_label": "A" if order[0] == row.right_rule else "B"})
        print("wrote pair", i, flush=True)
    (out / "key.json").write_text(json.dumps(key, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gaps", "links", "hanging", "sweep", "trial", "trialfigs", "blind", "report", "_stage2"])
    ap.add_argument("--redo", action="store_true", help="links: recompute the candidates")
    ap.add_argument("--rules", nargs="+", choices=list(RULES), help="gaps: only these rules (merged into gaps.csv)")
    ap.add_argument("--sweep-rules", nargs="+", choices=list(SWEEP), help="sweep: only these rules (merged into sweep.csv)")
    ap.add_argument("--trees", nargs="+")
    ap.add_argument("--score", help='blind: the picks, e.g. "1A 2B 3A ..."')
    ap.add_argument("--jobs", type=int, default=6, help="gaps: trees in parallel")
    args = ap.parse_args()
    {"gaps": cmd_gaps, "links": cmd_links, "trial": cmd_trial, "trialfigs": cmd_trialfigs, "blind": cmd_blind, "hanging": cmd_hanging, "sweep": cmd_sweep, "report": cmd_report,
     "_stage2": cmd_stage2}[args.cmd](args)


if __name__ == "__main__":
    main()
