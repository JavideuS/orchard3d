"""Stage 6 (report: stage 7): structure model. Branch order (orchard rule), the tree as a graph, figures by order.

    python pipeline/06_qsm.py work/<...>/trees/<Tree_ID> [--plot]

Order rule (deterministic, written for open-vase orchard trees, not TreeQSM's):
    Crotch height: the first major fork, i.e. the first node on the main path from the base
    where two or more children each carry MIN_SCAFFOLD_SHARE of the tree's branch length.
    (The top of the stage-2 trunk outline was tried first: it is missing on sparse scans
    such as MIR2 and moved by 0.2-1 m between twin cuts of the same tree.)
    Crotch zone: ends CROTCH_ZONE_DIAMETERS trunk diameters above the crotch height, because
    the limbs of a vase tree leave the trunk over a short height, not at one point. The
    crotch = nodes reachable from the base without leaving the zone.
    Trunk (order 0): from the base up to the crotch height (it ends at the node closest to it,
    never continues into the crotch zone above); at each fork the most vertical child among
    those at least TRUNK_RADIUS_TOL times as thick as the thickest.
    Every other child of a crotch node starts an order-1 lineage. Along a lineage, at each
    fork the child carrying the most wood (largest total branch length beyond the fork, all
    twigs counted; not the longest single path, not direction) keeps the order, the others
    get order + 1. 02b's branches and depth are not used.
    Hard limit (CLOUD_SPLIT_LIMIT, off for now): if the cloud separates into 2+ limbs (02c_branches.cloud_crotch) below that fork,
    the crotch is the separation height (the skeleton merged the limbs; the trunk cannot be
    above where the wood is already split).
    Scaffolds (SCAFFOLD_RULE "primary", default): the primary limbs, i.e. the side children of the
    main path up to the skeleton fork + SCAFFOLD_PRIMARY_DIAMETERS trunk diameters, plus the main
    continuation, each carrying at least MIN_SCAFFOLD_SHARE of the tree's total branch length (small
    shoots on the trunk are order 1, not scaffolds); a limb that forks again just above counts once.
    ("zone": edges leaving the crotch zone, the rule before Nov 18.)

Reads  02_skeleton.json (nodes, trunk_profile), 01_clean.ply (figure only)
Writes 06_qsm_tree.json   one row of tree metrics (units in the names), with trust classes
       06_qsm_cylinders.csv one row per edge: ends, length, radii, frustum volume, order
       06_qsm_graph.json  nodes {id, xyz, radius, parent, branch_id, order, qsm_branch}
                          (a tree graph: one edge per node to its parent), branches of this
                          rule with order, length, base radius, attach height and the
                          scaffold flag; scaffolds; summary by order
       06_qsm_order.png   (with --plot) side and top views over the cloud, coloured by order
"""
import argparse
import json
from pathlib import Path

import numpy as np

CROTCH_ZONE_DIAMETERS = 1.0   # R: zone above the trunk outline, in trunk diameters at its top
MIN_SCAFFOLD_SHARE = 0.10     # T: set on the 6 hand-cut trees (scaffolds carry 12-45%, shoots < 3%)
CROTCH_SOURCE = "rule"        # "rule" (default since Nov 18): 02c_branches.crotch_rule = cloud widening onset, or the
                              # fork minus its bias when the widening is a false split (tuned on 43 hand labels:
                              # MAE 0.09 m vs 0.22 m for the fork); "fork": first major fork; "outline": 02b outline top
CLOUD_SPLIT_LIMIT = False     # off: the cloud separation fires far too low on sparse MIR2 (Nov 18: 175/286 crotches
                              # lowered, 113 scaffold counts changed); needs hand labels to tune before use
SCAFFOLD_RULE = "primary"     # "primary" (default since Nov 18): primary limbs off the main path (see label);
                              # "zone": limbs crossing the crotch-zone top (the rule before)
SCAFFOLD_PRIMARY_DIAMETERS = 0.25  # T: primary limbs counted up to the fork + this many trunk diameters (labels)
SCAFFOLD_SHARE_ZONE_M = None  # None: a limb's share = all its wood / the tree's; a number: only its wood up to the
                              # crotch + this many metres, over the candidate limbs' wood there (initial zone only:
                              # wood attached further up, right or wrong, does not change the count)
TRUNK_RADIUS_TOL = 0.8        # T: in the zone the trunk follows the most vertical child at least this thick (vs thickest)
ORDER_COLOURS = ["#5b3a1e", "#d1495b", "#2e86ab", "#3aa66b", "#edae49", "#7b5ea7", "#888888"]
ORDER_NAMES = ["trunk", "order 1 (scaffolds + shoots on the trunk)", "order 2", "order 3", "order 4", "order 5", "order 6+"]

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from pipeline_paths import apply_constants  # noqa: E402
apply_constants("06_qsm", globals())   # a variant's own values (pipeline_paths)


def _children(par):
    kids = [[] for _ in par]
    for c, p in enumerate(par):
        if p >= 0:
            kids[p].append(c)
    return kids


def _subtree_len(xyz, par, kids, root):
    """Length of wood below each node (iterative post-order)."""
    sub = np.zeros(len(par))
    stack, order = [root], []
    while stack:
        n = stack.pop(); order.append(n); stack.extend(kids[n])
    for n in reversed(order):
        for c in kids[n]:
            sub[n] += sub[c] + np.linalg.norm(xyz[c] - xyz[n])
    return sub


def _clipped(a, b, zcut):
    """Length of segment a-b below height zcut."""
    L = float(np.linalg.norm(b - a)); lo, hi = sorted((a[2], b[2]))
    if hi <= zcut:
        return L
    if lo >= zcut:
        return 0.0
    return L * (zcut - lo) / (hi - lo)


def _subtree_len_below(xyz, par, kids, root, zcut):
    """Like _subtree_len, counting only wood below zcut."""
    sub = np.zeros(len(par))
    stack, order = [root], []
    while stack:
        n = stack.pop(); order.append(n); stack.extend(kids[n])
    for n in reversed(order):
        for c in kids[n]:
            sub[n] += sub[c] + _clipped(xyz[n], xyz[c], zcut)
    return sub


def _verticality(xyz, kids, sub, n, steps=3):
    """dz / distance along the main path a few nodes ahead of n (1 = straight up)."""
    a, cur = xyz[n], n
    for _ in range(steps):
        if not kids[cur]:
            break
        cur = max(kids[cur], key=lambda c: sub[c])
    d = xyz[cur] - a
    return d[2] / (np.linalg.norm(d) + 1e-9)


def major_fork(xyz, par, kids, sub, root):
    """First node on the main path from the base where two or more children each carry at
    least MIN_SCAFFOLD_SHARE of the tree's branch length (the tip if there is none)."""
    total = sub[root]
    cur = root
    while kids[cur]:
        big = [c for c in kids[cur] if (sub[c] + np.linalg.norm(xyz[c] - xyz[cur])) >= MIN_SCAFFOLD_SHARE * total]
        if len(big) >= 2:
            return cur
        cur = max(kids[cur], key=lambda c: sub[c])
    return cur


def label(sk, crotch_m=None):
    nodes = sk["nodes"]
    xyz = np.array([n["xyz"] for n in nodes])
    rad = np.array([n["radius"] for n in nodes])
    par = np.array([n["parent"] for n in nodes])
    kids = _children(par)
    root = int(np.where(par < 0)[0][0])
    sub = _subtree_len(xyz, par, kids, root)

    fork = major_fork(xyz, par, kids, sub, root)
    profile = sk.get("trunk_profile")
    if sk.get("crotch"):  # given by the skeleton (02c: where the cloud splits; the trunk is one piece below)
        top = float(sk["crotch"]["height_m"])
        r_top = float(rad[sk["crotch"]["trunk_top_node"]])
        source = sk["crotch"]["source"]
        zone_given = sk["crotch"].get("zone_top_m")
    elif CROTCH_SOURCE == "outline" and profile and profile.get("z"):
        top = max(profile["z"])
        r_top = float(np.mean(profile["radius"][int(np.argmax(profile["z"]))]))  # mean of the outline radii
        source = "outline"
    else:  # the first major fork (default; also the only option on sparse scans without an outline)
        top, r_top, source = float(xyz[fork][2]), float(rad[fork]), "major_fork"
    if crotch_m is not None and not sk.get("crotch"):
        # given from outside (a crotch rule on the cloud, or a hand label for evaluation)
        path, cur = [root], root
        while kids[cur]:
            cur = max(kids[cur], key=lambda c: sub[c]); path.append(cur)
        near = min(path, key=lambda n: abs(xyz[n][2] - crotch_m))
        top, r_top, source = float(crotch_m), float(rad[near]), sk.get("crotch_source", "given")
    split = sk.get("cloud_split_m")
    if CLOUD_SPLIT_LIMIT and split is not None and not sk.get("crotch") and crotch_m is None and split < top:
        # hard limit: the trunk cannot continue above the height where the cloud separates
        path, cur = [root], root
        while kids[cur]:
            cur = max(kids[cur], key=lambda c: sub[c]); path.append(cur)
        near = min(path, key=lambda n: abs(xyz[n][2] - split))
        top, r_top, source = float(split), float(rad[near]), "cloud_split_limit"
    zone = top + CROTCH_ZONE_DIAMETERS * 2 * r_top
    if crotch_m is not None and not sk.get("crotch"):
        # the crotch (trunk end) comes from outside and is usually below the skeleton's fork, where the
        # skeleton still has the limbs merged: the zone (and so the scaffold count) keeps the fork's top
        zone = max(zone, float(xyz[fork][2]) + CROTCH_ZONE_DIAMETERS * 2 * float(rad[fork]))
    if sk.get("crotch") and zone_given:
        zone = max(zone, float(zone_given))

    # crotch region: the part of the tree reachable from the base without leaving the zone
    inside = np.zeros(len(par), dtype=bool)
    stack = [root]
    while stack:
        n = stack.pop(); inside[n] = True
        stack.extend(c for c in kids[n] if xyz[c][2] <= zone)

    order = np.full(len(par), -1)
    qbranch = np.full(len(par), -1)
    starts = []         # first node of each branch (lineage), index = branch id

    def lineage(start, o):
        """Order o from start; at forks the child with the most wood continues, others get o+1.
        Inside the crotch region every child starts its own order-1 lineage."""
        todo = [(start, o)]
        while todo:
            n, oo = todo.pop()
            bid = len(starts); starts.append(n)
            while True:
                order[n], qbranch[n] = oo, bid
                if not kids[n]:
                    break
                ks = sorted(kids[n], key=lambda c: -sub[c])
                todo.extend((c, 1 if inside[n] else oo + 1) for c in ks[1:])
                n = ks[0]

    # trunk: inside the region, the most vertical of the thick children
    starts.append(root)
    cur = root
    while True:
        order[cur], qbranch[cur] = 0, 0
        ks = kids[cur]
        nxt = None
        # the trunk ends at the crotch: continue only while that brings the trunk end closer to
        # the crotch height (the wood above it, still inside the zone, belongs to the limbs)
        cand = [c for c in ks if inside[c]] if xyz[cur][2] < top else []
        if cand:
            rmax = max(rad[c] for c in cand)
            thick = [c for c in cand if rad[c] >= TRUNK_RADIUS_TOL * rmax]
            nxt = max(thick, key=lambda c: _verticality(xyz, kids, sub, c))
            if xyz[nxt][2] > top and abs(xyz[nxt][2] - top) >= abs(xyz[cur][2] - top):
                nxt = None                                   # stepping over would end farther from the crotch
        for c in ks:
            if c != nxt:
                lineage(c, 1)
        if nxt is None:
            break
        cur = nxt

    # scaffold candidates: every edge that leaves the crotch region (a limb crossing the zone top)
    total = float(sub[root])
    trunk_len = float(sum(np.linalg.norm(xyz[c] - xyz[par[c]]) for c in np.where(order == 0)[0] if par[c] >= 0))
    limbs = []
    for c in np.where(~inside)[0]:
        p = par[c]
        if inside[p]:
            limbs.append({"branch": int(qbranch[c]), "node": int(c), "attach_z": round(float(xyz[p][2]), 3),
                          "share": float((sub[c] + np.linalg.norm(xyz[c] - xyz[p])) / total),
                          "base_radius_m": float(rad[c])})
    if SCAFFOLD_RULE == "primary":
        # primary limbs: up the main path (largest subtree) to the skeleton fork + SCAFFOLD_PRIMARY_DIAMETERS
        # trunk diameters, every side child carrying MIN_SCAFFOLD_SHARE of the wood, plus the main
        # continuation; a limb that forks again just above counts once (hand labels: 62% exact vs 56%)
        ztop = float(xyz[fork][2]) + SCAFFOLD_PRIMARY_DIAMETERS * 2 * float(rad[fork])
        limbs, cur, main = [], root, None

        def limb(c, p):
            return {"branch": int(qbranch[c]), "node": int(c), "attach_z": round(float(xyz[p][2]), 3),
                    "share": float((sub[c] + np.linalg.norm(xyz[c] - xyz[p])) / total), "base_radius_m": float(rad[c])}
        while kids[cur]:
            ks = sorted(kids[cur], key=lambda c: -sub[c]); main = ks[0]
            limbs += [limb(c, cur) for c in ks[1:]]
            if xyz[main][2] > ztop:
                break
            cur = main
        if main is not None:
            limbs.append(limb(main, cur))
    if SCAFFOLD_SHARE_ZONE_M is not None and limbs:
        zcut = top + SCAFFOLD_SHARE_ZONE_M
        zl = _subtree_len_below(xyz, par, kids, root, zcut)
        for l in limbs:
            c = l["node"]; l["share_all"] = l["share"]
            l["zone_len"] = float(zl[c] + _clipped(xyz[par[c]], xyz[c], zcut))
        tot = sum(l["zone_len"] for l in limbs) or 1.0
        for l in limbs:
            l["share"] = l["zone_len"] / tot
    scaffolds = sorted((l for l in limbs if l["share"] >= MIN_SCAFFOLD_SHARE), key=lambda l: -l["share"])
    return order, qbranch, starts, {
        "crotch_zone_top_m": round(zone, 3), "crotch_height_m": round(top, 3), "crotch_source": source,
        "major_fork_m": round(float(xyz[fork][2]), 3), "cloud_split_m": split,
        "trunk_radius_at_top_m": round(r_top, 3), "trunk_length_m": round(trunk_len, 3),
        "total_branch_length_m": round(total, 2), "scaffolds": scaffolds}


def summarise(sk, order, qbranch, starts, info):
    """Branches of the order rule (not 02b's): one per lineage, with parent, order, length."""
    nodes = sk["nodes"]
    xyz = np.array([n["xyz"] for n in nodes])
    rad = np.array([n["radius"] for n in nodes])
    par = np.array([n["parent"] for n in nodes])
    scaff = {s["branch"] for s in info["scaffolds"]}
    length = np.zeros(len(starts))
    for c in np.where(par >= 0)[0]:
        length[qbranch[c]] += np.linalg.norm(xyz[c] - xyz[par[c]])
    branches = []
    for b, n in enumerate(starts):
        p = par[n]
        branches.append({"id": b, "parent": int(qbranch[p]) if p >= 0 else -1, "order": int(order[n]),
                         "length_m": round(float(length[b]), 3), "base_radius_m": float(rad[n]),
                         "attach_z_m": round(float(xyz[p][2] if p >= 0 else xyz[n][2]), 3),
                         "scaffold": b in scaff})
    by_order = {}
    for b in branches:
        o = by_order.setdefault(b["order"], {"branches": 0, "length_m": 0.0})
        o["branches"] += 1; o["length_m"] = round(o["length_m"] + b["length_m"], 2)
    return branches, dict(sorted(by_order.items()))


def plot(path, cloud, sk, order, info, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    nodes = sk["nodes"]
    xyz = np.array([n["xyz"] for n in nodes])
    rad = np.array([n["radius"] for n in nodes])
    par = np.array([n["parent"] for n in nodes])
    child = np.where(par >= 0)[0]
    col = [ORDER_COLOURS[min(order[c], len(ORDER_COLOURS) - 1)] for c in child]
    lw = np.maximum(0.6, 45 * rad[child])
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, (a, b), name in zip(axes, [(0, 2), (1, 2), (0, 1)], ["side X-Z", "side Y-Z", "top X-Y"]):
        ax.scatter(cloud[:, a], cloud[:, b], s=0.05, c="0.82", rasterized=True)
        segs = np.stack([xyz[par[child]][:, [a, b]], xyz[child][:, [a, b]]], axis=1)
        draw = np.argsort(xyz[child][:, 2]) if b != 2 else np.arange(len(child))  # top view: high on top
        ax.add_collection(LineCollection(segs[draw], colors=[col[i] for i in draw], linewidths=lw[draw]))
        if b == 2:
            ax.axhline(info["crotch_zone_top_m"], color="k", lw=0.6, ls=":")
        ax.set_aspect("equal")
        ax.autoscale()
        ax.set_title(name, fontsize=10)
        ax.tick_params(labelsize=7)
    present = sorted(set(order.tolist()))
    handles = [Line2D([], [], color=ORDER_COLOURS[min(o, 6)], lw=3, label=ORDER_NAMES[min(o, 6)]) for o in present]
    handles.append(Line2D([], [], color="k", lw=0.6, ls=":", label="top of crotch zone"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=9, frameon=False)
    fig.suptitle(f"{title}: {len(info['scaffolds'])} scaffolds, crotch zone up to "
                 f"{info['crotch_zone_top_m']:.2f} m", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


TCSA_HEIGHT_M = 0.30          # P: orchard convention for trunk cross-sectional area (not DBH at 1.3 m)
ANGLE_PATH_M = 0.30           # P: limb direction = first 30 cm of the limb from its fork
FIT_RADIUS_M = 0.012          # = stage 2 circle-fit minimum: thinner wood has modelled, not fitted, radii


def outline_area(centre, radii):
    """Area of one trunk-outline level (24 directions) by the shoelace formula."""
    a = np.linspace(0, 2 * np.pi, len(radii), endpoint=False)
    x = centre[0] + np.asarray(radii) * np.cos(a)
    y = centre[1] + np.asarray(radii) * np.sin(a)
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _direction(xyz, kids, sub, p, c, path_m=ANGLE_PATH_M):
    """Unit vector from fork node p along the lineage starting at child c, over path_m."""
    n, run = c, np.linalg.norm(xyz[c] - xyz[p])
    while run < path_m and kids[n]:
        nxt = max(kids[n], key=lambda k: sub[k])
        run += np.linalg.norm(xyz[nxt] - xyz[n]); n = nxt
    v = xyz[n] - xyz[p]
    return v / (np.linalg.norm(v) + 1e-12)


def tree_metrics(sk, order, starts, info, cloud, meta, validation):
    """One flat row of tree metrics (units in the names) plus the cylinder table."""
    nodes = sk["nodes"]
    xyz = np.array([n["xyz"] for n in nodes])
    rad = np.array([n["radius"] for n in nodes])
    par = np.array([n["parent"] for n in nodes])
    kids = _children(par)
    root = int(np.where(par < 0)[0][0])
    sub = _subtree_len(xyz, par, kids, root)
    m = {}

    # trunk: outline areas, TCSA, outline volume
    tp = sk.get("trunk_profile")
    top = info["crotch_height_m"]
    outline_top = max(tp["z"]) if tp and tp.get("z") else None
    if tp and tp.get("z"):
        z = np.array(tp["z"])
        areas = np.array([outline_area(c, r) for c, r in zip(tp["centre"], tp["radius"])])
        h = min(TCSA_HEIGHT_M, z.max())
        tcsa = float(np.interp(h, z, areas))
        m["tcsa_cm2"] = round(tcsa * 1e4, 1)
        m["tcsa_height_m"] = round(h, 2)
        m["trunk_diameter_equiv_cm"] = round(200 * np.sqrt(tcsa / np.pi), 1)
        trunk_outline_vol = float(np.trapezoid(areas, z))
        m["tcsa_source"] = "outline"
    else:
        trunk_outline_vol = 0.0
    tn = np.where(order == 0)[0]
    tn = tn[np.argsort(xyz[tn][:, 2])]                      # np.interp needs increasing heights
    r_sk = float(np.interp(TCSA_HEIGHT_M, xyz[tn][:, 2], rad[tn]))
    m["trunk_diameter_skeleton_cm"] = round(200 * r_sk, 1)
    m["tcsa_skeleton_cm2"] = round(np.pi * r_sk ** 2 * 1e4, 1)
    if "tcsa_cm2" not in m:  # sparse scans: no outline, use the skeleton circle (outline/skeleton diameter ~0.94)
        m["tcsa_cm2"] = m["tcsa_skeleton_cm2"]
        m["tcsa_height_m"] = TCSA_HEIGHT_M
        m["trunk_diameter_equiv_cm"] = m["trunk_diameter_skeleton_cm"]
        m["tcsa_source"] = "skeleton_circle"
    m["crotch_height_m"] = top
    m["trunk_outline_top_m"] = round(outline_top, 3) if outline_top else None
    m["crotch_zone_top_m"] = info["crotch_zone_top_m"]

    # crown and size from the cloud (no modelling)
    from scipy.spatial import ConvexHull
    m["height_m"] = round(float(cloud[:, 2].max()), 2)
    crown = cloud[cloud[:, 2] > top]
    xy = crown[:, :2] - crown[:, :2].mean(axis=0)
    ev, vec = np.linalg.eigh(np.cov(xy.T))
    proj = xy @ vec
    w = np.ptp(proj, axis=0)
    m["crown_diameter_max_m"] = round(float(w.max()), 2)
    m["crown_diameter_perp_m"] = round(float(w.min()), 2)
    m["crown_projected_area_m2"] = round(float(ConvexHull(crown[:, :2]).volume), 2)
    m["crown_hull_volume_m3"] = round(float(ConvexHull(crown).volume), 2)
    m["crown_depth_m"] = round(float(crown[:, 2].max() - crown[:, 2].min()), 2)

    # scaffolds
    sc = info["scaffolds"]
    m["n_scaffolds"] = len(sc)
    ang, azi, dia = [], [], []
    for s in sc:
        c = s["node"]; p = par[c]
        v = _direction(xyz, kids, sub, p, c)   # where the limb leaves the crotch zone, over its first 30 cm
        ang.append(np.degrees(np.arccos(np.clip(v[2], -1, 1))))
        azi.append(np.degrees(np.arctan2(v[0], v[1])) % 360)
        dia.append(200 * s["base_radius_m"])
    m["scaffold_angle_from_vertical_deg"] = ";".join(f"{a:.0f}" for a in ang)
    m["scaffold_azimuth_deg"] = ";".join(str(round(a) % 360) for a in azi)
    m["scaffold_diameter_cm"] = ";".join(f"{d:.1f}" for d in dia)
    m["scaffold_angle_mean_deg"] = round(float(np.mean(ang)), 1) if ang else None
    m["scaffold_share"] = ";".join(f"{s['share']:.2f}" for s in sc)

    # lengths and counts by order (orders >= 4 pooled)
    child = np.where(par >= 0)[0]
    elen = np.linalg.norm(xyz[child] - xyz[par[child]], axis=1)
    o_c = order[child]
    m["total_branch_length_m"] = round(float(elen.sum()), 2)
    for o in range(5):
        sel = o_c == o if o < 4 else o_c >= 4
        lab = f"{o}" if o < 4 else "4plus"
        m[f"length_order{lab}_m"] = round(float(elen[sel].sum()), 2)
        if o > 0:
            m[f"n_branches_order{lab}"] = int(sum(1 for n in starts if (order[n] == o if o < 4 else order[n] >= 4)))
    m["max_order"] = int(order.max())

    # volume: frustum per edge; the trunk below the outline top from the outline instead
    if all("branch_id" in n for n in nodes):
        bid = np.array([n["branch_id"] for n in nodes]); side = bid[child] != bid[par[child]]
    else:                                            # hybrid graphs have no branch ids: the longest subtree continues
        reach = lambda k: sub[k] + np.linalg.norm(xyz[k] - xyz[par[k]])
        cont = {max(k, key=reach) for k in kids if len(k)}
        side = np.array([c not in cont for c in child])
    r0, r1 = np.where(side, rad[child], rad[par[child]]), rad[child]   # a side branch starts at its own radius
    vol = np.pi * elen * (r0 ** 2 + r0 * r1 + r1 ** 2) / 3
    in_outline = (o_c == 0) & (xyz[child][:, 2] <= outline_top) if outline_top else np.zeros(len(child), bool)
    vol_trunk = trunk_outline_vol + float(vol[(o_c == 0) & ~in_outline].sum())
    m["volume_total_l"] = round(1e3 * (vol_trunk + float(vol[o_c > 0].sum())), 1)
    m["volume_trunk_l"] = round(1e3 * vol_trunk, 1)
    for o in (1, 2, 3):
        m[f"volume_order{o}_l"] = round(1e3 * float(vol[o_c == o].sum()), 1)
    m["volume_order4plus_l"] = round(1e3 * float(vol[o_c >= 4].sum()), 1)
    thin = (o_c > 0) & ((r0 + r1) / 2 < FIT_RADIUS_M)
    m["volume_thin_wood_l"] = round(1e3 * float(vol[thin].sum()), 2)
    m["length_thin_wood_m"] = round(float(elen[thin].sum()), 1)

    # angles and pipe-model ratio at forks above the crotch zone (diagnostics)
    br_ang, pipe = [], []
    for n in range(len(nodes)):
        if len(kids[n]) < 2 or xyz[n][2] <= info["crotch_zone_top_m"]:
            continue
        ks = sorted(kids[n], key=lambda k: -sub[k])
        main = _direction(xyz, kids, sub, n, ks[0])
        for k in ks[1:]:
            if order[k] == 2:
                br_ang.append(np.degrees(np.arccos(np.clip(main @ _direction(xyz, kids, sub, n, k), -1, 1))))
        pipe.append(rad[n] ** 2 / sum(rad[k] ** 2 for k in ks))
    m["branching_angle_order2_median_deg"] = round(float(np.median(br_ang)), 1) if br_ang else None
    m["pipe_ratio_median"] = round(float(np.median(pipe)), 2) if pipe else None
    m["pipe_ratio_iqr"] = (f"{np.percentile(pipe, 25):.2f}-{np.percentile(pipe, 75):.2f}" if pipe else None)

    # position and validator fields
    base = xyz[root] + np.array(meta.get("offset_xyz", [0, 0, 0]))
    m["base_x"], m["base_y"], m["base_z"] = (round(float(v), 3) for v in base)
    m["crs"] = meta.get("crs")
    if validation:
        m["verdict"] = validation.get("verdict")
        m["auto_verdict"] = validation.get("auto_verdict")
        for k in ("far_share", "fragments", "wood_m", "main_share"):
            m[k] = validation.get("metrics", {}).get(k)

    cyl = np.column_stack([child, par[child], xyz[par[child]], xyz[child], elen, r0, r1, vol, o_c])
    return m, cyl


CYL_COLUMNS = ["node", "parent", "x0", "y0", "z0", "x1", "y1", "z1", "length_m", "radius_start_m",
               "radius_end_m", "volume_m3", "order"]

TRUST = {
    "good": ["tcsa_cm2", "trunk_diameter_equiv_cm", "crotch_height_m", "height_m", "crown_*", "n_scaffolds",
             "scaffold_*", "base_*"],
    "lower_bound": ["total_branch_length_m", "length_order*", "n_branches_order*", "max_order"],
    "modelled": ["volume_*: thick wood fitted, thin wood (radius < 12 mm) modelled; see volume_thin_wood_l",
                 "trunk volume below the outline top from the outline area"],
    "diagnostic": ["branching_angle_order2_median_deg", "pipe_ratio_*", "trunk_diameter_skeleton_cm"],
}


def _branches():
    import importlib.util
    spec = importlib.util.spec_from_file_location("branches", Path(__file__).parent / "02c_branches.py")
    br = importlib.util.module_from_spec(spec); spec.loader.exec_module(br)
    return br


def cloud_split(cloud, sk):
    """Height where the cloud separates into 2+ limbs (02c_branches.cloud_crotch), or None."""
    root = next(n for n in sk["nodes"] if n["parent"] < 0)
    res, _, _ = _branches().cloud_crotch(cloud, np.asarray(root["xyz"][:2], float))
    return None if res is None else round(float(res["split_m"]), 3)


def crotch_by_rule(cloud, sk):
    """(crotch height, diagnostics) from 02c_branches.crotch_rule on this skeleton and cloud."""
    br = _branches()
    root = next(n for n in sk["nodes"] if n["parent"] < 0)
    res, _, _ = br.cloud_crotch(cloud, np.asarray(root["xyz"][:2], float))
    fork = label(sk)[3]["major_fork_m"]
    cm = br.crotch_rule(fork, res)
    diag = {"fork_m": fork, "widen_m": None if res is None else round(res["widen_m"], 3),
            "split_m": None if res is None else round(res["split_m"], 3),
            "fallback_to_fork": res is None or abs(cm - (round(res["widen_m"], 3))) > 1e-6,
            "params": br.CROTCH_RULE_PARAMS}
    return cm, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir", type=Path)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    w = args.work_dir
    sk = json.loads((w / "02_skeleton.json").read_text())
    import open3d as o3d
    cloud = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points)
    sk["cloud_split_m"] = cloud_split(cloud, sk) if CLOUD_SPLIT_LIMIT else None
    if CROTCH_SOURCE == "rule":
        cm, diag = crotch_by_rule(cloud, sk)
        sk["crotch_source"] = "rule_fork_fallback" if diag["fallback_to_fork"] else "rule_widening"
        order, qbranch, starts, info = label(sk, crotch_m=cm)
        info["crotch_rule"] = diag
    else:
        order, qbranch, starts, info = label(sk)
    branches, by_order = summarise(sk, order, qbranch, starts, info)
    out = {
        "source": "02_skeleton.json",
        "params": {"crotch_zone_diameters": CROTCH_ZONE_DIAMETERS, "min_scaffold_share": MIN_SCAFFOLD_SHARE,
                   "trunk_radius_tol": TRUNK_RADIUS_TOL},
        **info,
        "n_scaffolds": len(info["scaffolds"]),
        "by_order": by_order,
        "nodes": [{**n, "order": int(order[n["id"]]), "qsm_branch": int(qbranch[n["id"]])} for n in sk["nodes"]],
        "branches": branches,
    }
    (w / "06_qsm_graph.json").write_text(json.dumps(out))

    meta = json.loads((w / "metadata.json").read_text()) if (w / "metadata.json").exists() else {}
    val = json.loads((w / "validation.json").read_text()) if (w / "validation.json").exists() else None
    m, cyl = tree_metrics(sk, order, starts, info, cloud, meta, val)
    tree = {"tree": w.name, "metrics": m, "trust": TRUST,
            "params": {**out["params"], "tcsa_height_m": TCSA_HEIGHT_M, "angle_path_m": ANGLE_PATH_M,
                       "fit_radius_m": FIT_RADIUS_M}}
    (w / "06_qsm_tree.json").write_text(json.dumps(tree, indent=1))
    np.savetxt(w / "06_qsm_cylinders.csv", cyl, delimiter=",", header=",".join(CYL_COLUMNS), comments="",
               fmt=["%d", "%d"] + ["%.4f"] * 6 + ["%.4f", "%.4f", "%.4f", "%.6f", "%d"])
    print(json.dumps({k: m[k] for k in ("tcsa_cm2", "height_m", "n_scaffolds", "total_branch_length_m",
                                        "volume_total_l")}))
    if args.plot:
        plot(w / "06_qsm_order.png", cloud[::3], sk, order, info, w.name)


if __name__ == "__main__":
    main()
