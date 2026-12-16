"""Shape checks on a tree skeleton: shapes a person rejects at a glance. Any skeleton given as node positions
xyz (N, 3) and parents par (N,) (-1 = a root) works: stage 2 raw nodes, 02_skeleton.json, 06_qsm_graph, the
quality metric's model graphs (TreeQSM / PyTLidar cylinders included).

  U-turn   the wood turns back on itself: the direction over `scale` after a node points more than UTURN_DEG
           away from the direction over `scale` before it, for a branch with at least `scale` (and
           UTURN_MIN_M) of wood beyond. Checked at two scales: UTURN_SCALES_M = 0.2 m (a sharp U-turn,
           MIR2_T193 with route links) and 0.5 m (a curl, the "pretzel" limbs of MIR2_T120 and T158 with the
           default links).

Calibration (Dec 7, 2026; docs/notes/quality_metric.md "Shape checks"): on the 40 dense usable trees (default
skeletons) at least one U-turn in 8% (0.2 m) / 10% (0.5 m) of the trees; on the user's visual check of the
route-links trial the U-turns sided with the user's verdict in 3 of the 4 trees where they differed. Also
tried and dropped, as they did not match the verdicts or fire on most good trees: 3-way splits (>= 3
branches of >= 0.3 m leaving within 0.1 m: 82% of dense trees, missed MIR2_T155), pretzels as 3D proximity
(wood within 8 cm but > 1 m apart along the tree: 32% of dense trees, missed T120) and drooping fork arms
(40% of dense trees).
"""
import numpy as np

UTURN_SCALES_M = (0.2, 0.5)
UTURN_DEG = 135.0
UTURN_MIN_M = 0.3         # a branch needs at least max(this, scale) of wood beyond the node to be checked


def tree_arrays(xyz, par):
    """Children lists, edge lengths (node to parent), top-down order, wood below each node (own edge excluded)."""
    n = len(par)
    kids = [[] for _ in range(n)]
    for c, p in enumerate(par):
        if p >= 0:
            kids[p].append(c)
    seg = np.where(par >= 0, np.linalg.norm(xyz - xyz[np.maximum(par, 0)], axis=1), 0.0)
    order, stack = [], [r for r in range(n) if par[r] < 0]
    while stack:
        v = stack.pop(); order.append(v); stack.extend(kids[v])
    below = np.zeros(n)
    for v in reversed(order):
        for c in kids[v]:
            below[v] += below[c] + seg[c]
    return kids, seg, order, below


def _up(xyz, par, seg, v, length):
    """The point `length` up the route from node v towards its root (the root if nearer)."""
    left = length
    while par[v] >= 0:
        if seg[v] >= left:
            return xyz[v] + (xyz[par[v]] - xyz[v]) * (left / max(seg[v], 1e-9))
        left -= seg[v]; v = par[v]
    return xyz[v]


def _down(xyz, kids, seg, below, v, length):
    """The point `length` down from node v, following the child with the most wood."""
    left = length
    while kids[v]:
        c = max(kids[v], key=lambda k: below[k] + seg[k])
        if seg[c] >= left:
            return xyz[v] + (xyz[c] - xyz[v]) * (left / max(seg[c], 1e-9))
        left -= seg[c]; v = c
    return xyz[v]


def uturns(xyz, par, arrays=None):
    """[(node, child, scale)]: at `node`, the branch starting with `child` turns back by more than UTURN_DEG."""
    xyz = np.asarray(xyz, float); par = np.asarray(par)
    kids, seg, _, below = arrays or tree_arrays(xyz, par)
    cos_max = np.cos(np.radians(UTURN_DEG)); out = []
    for v in range(len(par)):
        if par[v] < 0 or not kids[v]:
            continue
        for scale in UTURN_SCALES_M:
            vin = xyz[v] - _up(xyz, par, seg, v, scale)
            if np.linalg.norm(vin) < 0.5 * scale:              # too little wood before the node at this scale
                continue
            hit = None
            for c in kids[v]:
                if below[c] + seg[c] < max(UTURN_MIN_M, scale):
                    continue
                vout = _down(xyz, kids, seg, below, c, max(scale - seg[c], 0)) - xyz[v]
                if np.linalg.norm(vout) > 1e-6 and vin @ vout / (np.linalg.norm(vin) * np.linalg.norm(vout)) < cos_max:
                    hit = c; break
            if hit is not None:
                out.append((v, hit, scale)); break
    return out


def uturn_summary(xyz, par):
    """Count of U-turns and the wood beyond them: share of the skeleton's wood and the node mask."""
    xyz = np.asarray(xyz, float); par = np.asarray(par)
    arrays = tree_arrays(xyz, par); kids, seg = arrays[0], arrays[1]
    u = uturns(xyz, par, arrays)
    beyond = np.zeros(len(par), bool)
    for _, c, _ in u:
        stack = [c]
        while stack:
            w = stack.pop()
            if not beyond[w]:
                beyond[w] = True; stack.extend(kids[w])
    return {"uturns": len(u), "uturn_share": round(float(seg[beyond].sum() / max(seg.sum(), 1e-9)), 4),
            "nodes": [v for v, _, _ in u], "beyond": beyond}
