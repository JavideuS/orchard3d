"""Is a tree usable? Quality gate after the skeleton (Phase 2), before the tree is shared or packaged.

The deciding factor is continuity, not point count: photogrammetry loses thin wood, and
when too much is lost the tree comes out as one main piece plus fragments far from it.
No linking or regrowth turns that into a good tree (chain bridging helps a bit; regrowth by
space colonisation was tried and rejected), so such trees are flagged and left out. Too
small a tree (a young tree with one or two limbs) doesn't read as an orchard tree either.

Measures on the working cloud (01_voxel40mm.ply), the same pieces 02_skeleton.py sees:
  far_share      share of points in fragments farther than FAR_GAP_FRAC x tree height from the
                 main piece (key one; relative, since a 0.6 m gap matters less on a 5.6 m tree)
  wood_m         total branch length of the skeleton (02_skeleton.json): size and branchiness
  gap_median_m   median over fragments of the shortest gap (informative: it counts every twig
                 crumb alike, so big trees looked bad; MIR3_T34)
  main_share     share of points in the main piece (informative only: MIR1_T10 is good at 47%)

Calibrated on the user's checks of 29 trees (6 given and 12 MIR1 trees on 28 Oct 2026, 11
MIR3 trees on 29 Oct; labels in plan.md):
  passed           far_share <= 0.137 (MIR3 T03 0.124, T34 0.137); wood_m >= 20.5 (MIR3_T09)
  borderline       far_share 0.162-0.204 (MIR3 T37, T19 "in doubt", T31 "tree, but scan errors
                   reconnect branches"); wood_m 13.6 (MIR3_T33, "small but a proper tree")
  bad, gaps        far_share >= 0.239 (MIR1 T02, T12; MIR3 T44, T62, ...)
  bad, too small   wood_m 6.0-11.9 (MIR3 T04 "not a tree", T01 "a young tree", MIR1 T05, T11)

Mesh continuity (once the mesh exists: pipeline/check_mesh.py -> 03_mesh_check.json): a tree whose
final mesh has flying pieces (parts more than 2 cm from the rest) over FLYING_BORDERLINE of its
triangles is borderline. Nov 18, 6 test trees: 0-0.35% (tiny specks), so the gate only catches
real breaks; to be calibrated on the whole run.

Hanging wood (report only, does not change the verdict): share of the skeleton's wood in parts that
hang more than HANG_DROP_M below the node they are attached to, i.e. limbs the skeleton reached from
the crown through a scan gap (see hanging()). Nov 19: 83 of 286 trees over 5%, mostly MIR2/MIR3.

Verdicts: usable, borderline (a person decides), young (connected but too small: young trees,
no use for now but kept apart since they may get one, e.g. formation pruning; user, 1 Nov 2026)
and reject (too gappy, or gappy and small).

The user's own verdicts (from the Blender and Unity checks) go in reviews/<PLOT>.json as
{"<Tree_ID>": {"verdict": "usable" | "borderline" | "young" | "reject", "note": "..."}}; they
override the automatic verdict, which is kept as auto_verdict.

Usage:
    python pipeline/validate_trees.py <Tree_ID> [...] | --plot <PLOT> | --all

Writes validation.json in each tree's folder (pipeline_paths.py) and prints a table. 04_package.py --usable-only packages
only trees whose verdict is "usable": a borderline tree needs a review to be passed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pipeline_paths import ROOT, all_plots, apply_constants, plot_of, plot_trees, tree_dir

K_NEIGHBOURS = 10        # as 02_skeleton.py until Dec 16 (the gap check stays on the 4 cm cloud)
LINK_M = 0.12            # as 02_skeleton.py (3 x 40 mm voxel)
FAR_GAP_FRAC = 0.15      # fragments farther than this x tree height from the main piece are "far"...
FAR_GAP_MIN_M = 0.6      # ...but never closer than this (small trees: 15% of 2.6 m is only 0.39 m; MIR3_T33)
FAR_REJECT = 0.22        # far_share: borderline <= 0.204 (MIR3_T31), bad >= 0.239
FAR_BORDERLINE = 0.15    # passed <= 0.137
WOOD_REJECT_M = 16.7     # wood_m: too small <= 11.9 (MIR3 T04, T01; MIR1_T05) on the skeleton before Dec 16...
WOOD_BORDERLINE_M = 21.4  # ...passed >= 20.5; both x 1.336 since Dec 16 (finer skeleton: 12.5 / 16.0 -> 16.7 / 21.4,
                          # median new/old wood length on 121 trees)
FLYING_BORDERLINE = 0.01  # share of mesh triangles in flying pieces above which a tree is borderline
HANG_DROP_M = 0.5        # hanging wood: a part reaching more than this below the node it hangs from...
HANG_MIN_SHARE = 0.03    # ...and holding at least this share of the skeleton's wood (twig droop is smaller)
HANG_BELOW_SHARE = 0.5  # ...with at least this share of its wood below the attachment (it really hangs)
HANG_SHORT_GAP_M = 0.3   # a hanging part whose lowest point is this close to other wood below: short gap
apply_constants("validate_trees", globals())   # a variant's own values (pipeline_paths)


def continuity(pts, far_gap):
    d, idx = cKDTree(pts).query(pts, k=K_NEIGHBOURS + 1)
    rows = np.repeat(np.arange(len(pts)), K_NEIGHBOURS)
    cols = idx[:, 1:].ravel()
    keep = d[:, 1:].ravel() <= LINK_M
    n = len(pts)
    _, lab = connected_components(coo_matrix((np.ones(keep.sum()), (rows[keep], cols[keep])), shape=(n, n)),
                                  directed=False)
    main = lab == np.bincount(lab).argmax()
    if main.all():
        return {"fragments": 0, "main_share": 1.0, "far_share": 0.0, "gap_median_m": 0.0, "gap_max_m": 0.0,
                "far_fragments": 0}
    gap, _ = cKDTree(pts[main]).query(pts[~main])
    others = lab[~main]
    per_frag = np.full(lab.max() + 1, np.inf)
    np.minimum.at(per_frag, others, gap)
    far_share = (per_frag[others] > far_gap).sum() / len(pts)
    per_frag = per_frag[np.isfinite(per_frag)]
    return {"fragments": int(len(per_frag)), "main_share": round(float(main.mean()), 3),
            "far_share": round(float(far_share), 3),
            "gap_median_m": round(float(np.median(per_frag)), 3), "gap_max_m": round(float(per_frag.max()), 3),
            "far_fragments": int((per_frag > far_gap).sum())}


def hanging(work):
    """Hanging wood (report only, no verdict change): where the scan misses a stretch of a limb, stage 2
    reaches the limb from the crown and builds it top-down, so it hangs below the node it is attached
    to (MIR2_T134). Per tree, on 02_skeleton.json: the outermost parts that reach more than HANG_DROP_M
    below their attachment, hold at least HANG_MIN_SHARE of the wood and have HANG_BELOW_SHARE of it
    below the attachment ->
      hanging_share     share of the skeleton's wood in those parts
      hanging_parts     how many; hanging_max_drop_m the deepest
      hanging_short_gap how many have their lowest point within HANG_SHORT_GAP_M of other wood below
                        (candidates for a classic reconnection; longer gaps need completion)"""
    skel = work / "02_skeleton.json"
    if not skel.exists():
        return {}
    return hanging_of_nodes(json.loads(skel.read_text())["nodes"])


def hanging_of_nodes(nodes):
    """hanging() on any skeleton given as nodes {xyz, parent} (also the hybrid's)."""
    xyz = np.array([n["xyz"] for n in nodes]); par = np.array([n["parent"] for n in nodes])
    kids = [[] for _ in nodes]
    for c, p in enumerate(par):
        if p >= 0:
            kids[p].append(c)
    root = int(np.where(par < 0)[0][0]); order, stack = [], [root]
    while stack:
        n = stack.pop(); order.append(n); stack.extend(kids[n])
    low = xyz[:, 2].copy(); lowid = np.arange(len(nodes)); ln = np.zeros(len(nodes))
    for n in reversed(order):
        for c in kids[n]:
            if low[c] < low[n]:
                low[n], lowid[n] = low[c], lowid[c]
            ln[n] += ln[c] + np.linalg.norm(xyz[c] - xyz[n])
    total = max(ln[root], 1e-9)
    parts, inside = [], np.zeros(len(nodes), bool)
    for c in order:                                           # top-down: keep only the outermost parts
        p = par[c]
        if p < 0 or inside[c]:
            continue
        drop = xyz[p][2] - low[c]
        share = (ln[c] + np.linalg.norm(xyz[c] - xyz[p])) / total
        if drop > HANG_DROP_M and share >= HANG_MIN_SHARE:
            sub, stack = [], [c]
            while stack:
                n = stack.pop(); sub.append(n); stack.extend(kids[n])
            # it must really hang: most of its wood below the attachment (a limb growing up with one
            # drooping side branch does not count; MIR3_T02). If not, its sub-parts are checked next.
            seg = np.array([np.linalg.norm(xyz[n] - xyz[par[n]]) for n in sub])
            mid = np.array([0.5 * (xyz[n][2] + xyz[par[n]][2]) for n in sub])
            if seg.sum() <= 0 or seg[mid < xyz[p][2]].sum() < HANG_BELOW_SHARE * seg.sum():
                continue
            inside[sub] = True
            lo = lowid[c]
            below = (~inside) & (xyz[:, 2] <= xyz[lo][2] + 0.05)
            gap = float(np.min(np.linalg.norm(xyz[below] - xyz[lo], axis=1))) if below.any() else float("inf")
            parts.append((drop, share, gap))
    return {"hanging_share": round(float(sum(p[1] for p in parts)), 3), "hanging_parts": len(parts),
            "hanging_max_drop_m": round(max((p[0] for p in parts), default=0.0), 2),
            "hanging_short_gap": sum(p[2] <= HANG_SHORT_GAP_M for p in parts)}


def wood_length(work):
    skel = work / "02_skeleton.json"
    if not skel.exists():
        return None
    return round(sum(b["length_m"] for b in json.loads(skel.read_text())["branches"]), 1)


def mesh_check(work):
    """Flying pieces of the final mesh (check_mesh.py, after stage 03), or None before the mesh exists."""
    f = work / "03_mesh_check.json"
    if not f.exists():
        return {}
    r = json.loads(f.read_text())
    return {"mesh_flying_parts": r["flying_parts"], "mesh_flying_share": r["flying_share"],
            "mesh_flying_max_gap_mm": r["flying_max_gap_mm"]}


def review_of(tree):
    path = ROOT / "reviews" / f"{plot_of(tree)}.json"
    return json.loads(path.read_text()).get(tree) if path.exists() else None


def verdict(m):
    far = f"{m['far_share']:.0%} of points in fragments > {m['far_gap_m']:.2f} m from the tree"
    small = f"small ({m['wood_m']} m of branches)" if m["wood_m"] is not None else ""
    reject = [r for r, bad in ((far, m["far_share"] > FAR_REJECT),
                               (small, m["wood_m"] is not None and m["wood_m"] < WOOD_REJECT_M)) if bad]
    if reject == [small]:  # whole, just too small: "young", kept apart for later use (formation pruning?)
        return "young", reject
    if reject:
        return "reject", reject
    reasons = [r for r, bad in ((f"gappy ({far})", m["far_share"] > FAR_BORDERLINE),
                                (small, m["wood_m"] is not None and m["wood_m"] < WOOD_BORDERLINE_M),
                                ("no skeleton yet, size not checked", m["wood_m"] is None),
                                (f"mesh has flying pieces ({m.get('mesh_flying_parts')} parts, "
                                 f"{m.get('mesh_flying_share', 0):.1%} of the mesh)",
                                 m.get("mesh_flying_share", 0) > FLYING_BORDERLINE)) if bad]
    return ("borderline" if reasons else "usable"), reasons


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trees", nargs="*")
    ap.add_argument("--plot", help="every current tree of this plot (given: the hand-cut trees)")
    ap.add_argument("--all", action="store_true", help="every current tree of every plot")
    args = ap.parse_args()
    plots = all_plots() if args.all else [args.plot] if args.plot else []
    trees = args.trees + [t for p in plots for t in plot_trees(p) if (tree_dir(t) / "01_voxel40mm.ply").exists()]
    if not trees:
        ap.error("give tree ids, --plot or --all")

    print(f"{'tree':10s} {'verdict':10s} {'far':>5s} {'wood':>6s} {'gap med':>8s} {'points':>7s} {'hang':>5s}  why")
    for t in trees:
        work = tree_dir(t)
        pts = np.asarray(o3d.io.read_point_cloud(str(work / "01_voxel40mm.ply")).points)
        height = float(np.ptp(pts[:, 2]))
        m = {"points": int(len(pts)), "height_m": round(height, 2), "far_gap_m": round(max(FAR_GAP_MIN_M, FAR_GAP_FRAC * height), 2),
             "wood_m": wood_length(work), **continuity(pts, max(FAR_GAP_MIN_M, FAR_GAP_FRAC * height)),
             **mesh_check(work), **hanging(work)}
        v, reasons = verdict(m)
        out = {"tree": t, "verdict": v, "reasons": reasons, "auto_verdict": v, "metrics": m,
               "thresholds": {"far_gap_frac": FAR_GAP_FRAC, "far_reject": FAR_REJECT,
                              "far_borderline": FAR_BORDERLINE, "wood_reject_m": WOOD_REJECT_M,
                              "wood_borderline_m": WOOD_BORDERLINE_M, "flying_borderline": FLYING_BORDERLINE,
                              "hang_drop_m": HANG_DROP_M, "hang_min_share": HANG_MIN_SHARE,
                              "hang_below_share": HANG_BELOW_SHARE,
                              "hang_short_gap_m": HANG_SHORT_GAP_M}}
        review = review_of(t)
        if review:
            v = out["verdict"] = review["verdict"]
            out["review"] = review.get("note", "")
        (work / "validation.json").write_text(json.dumps(out, indent=2))
        print(f"{t:10s} {v:10s} {m['far_share']:5.3f} {m['wood_m'] or 0:6.1f} {m['gap_median_m']:8.2f} "
              f"{m['points']:7d} {m.get('hanging_share', 0):5.2f}  {'; '.join(reasons)}{'  [reviewed: ' + review.get('note', '') + ']' if review else ''}")


if __name__ == "__main__":
    main()
