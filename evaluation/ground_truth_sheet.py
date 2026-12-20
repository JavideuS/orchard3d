"""Field sheet for ground-truth measurements of one tree: what to measure, where, with what.

    python evaluation/ground_truth_sheet.py MIR1_T08 [MIR1_T03 ...] [--out work/ground_truth]

For each tree, writes work/ground_truth/<tree>/:
  sheet.pdf          2 pages for the field team: (1) the scan from 4 sides + top, grey, with each
                     measurement drawn where it is taken (tape ring, caliper ring, angle, crotch-height
                     arrows), coloured by part of the tree and numbered; (2) location (plot map,
                     UTM + lat/lon, bearing to neighbours) and the measurement table with empty boxes.
  views.png, map.png the same panels as images (for slides / the review page).
  model_values.json  what our pipeline says for each numbered measurement. NOT given to the field
                     team (blind measurement), only used to compare afterwards.

Colour = part of the tree, number = row of the table (also printed, so the sheet works in black and white):
  red    trunk (must): (1) girth at 0.30 m above ground (tape ring), (2) crotch height (arrow from the soil)
  blue   scaffold A, the largest (should): (3) diameter 10 cm above its junction, (4) angle from vertical
         over its first 30 cm, (5) compass bearing it leaves towards
  amber  scaffold B (should): (6) diameter 10 cm above its junction
  grey   (7) number of scaffolds (should, no drawing); optional, an estimate is fine and not drawn:
         (8) total height, (9) crown width max and perpendicular
Side views look 15 deg down, so horizontal rings show as ellipses (front half solid, back half faint).
Each number maps to one output of pipeline/06_qsm.py, so the comparison is one-to-one.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RED, BLUE, AMBER, GREY = "#d7191c", "#2c7bb6", "#e69f00", "#7a7a7a"
ELEV = math.radians(15)                                    # side views look this far down: rings read as rings
# Flight the plot's cloud was made from, printed on the sheet (the field team needs it to judge what was pruned
# since). MIR3: the orbit photos DJI_202602251123_005 behind the Metashape project; MIR1/MIR2 not recorded here.
SCAN_DATES = {"MIR3": "25 Feb 2026"}
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def utm_to_latlon(e, n, zone=30):
    """WGS84 lat/lon from UTM (northern hemisphere), Snyder's series; error well under 1 m."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f); ep2 = e2 / (1 - e2)
    x, y = e - 500000.0, n
    m = y / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    p = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * math.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * math.sin(4 * mu)
         + (151 * e1 ** 3 / 96) * math.sin(6 * mu) + (1097 * e1 ** 4 / 512) * math.sin(8 * mu))
    c1 = ep2 * math.cos(p) ** 2; t1 = math.tan(p) ** 2
    n1 = a / math.sqrt(1 - e2 * math.sin(p) ** 2); r1 = a * (1 - e2) / (1 - e2 * math.sin(p) ** 2) ** 1.5
    d = x / (n1 * k0)
    lat = p - (n1 * math.tan(p) / r1) * (d ** 2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4 / 24
                                         + (61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) * d ** 6 / 720)
    lon = (d - (1 + 2 * t1 + c1) * d ** 3 / 6 + (5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) * d ** 5 / 120) / math.cos(p)
    return math.degrees(lat), (zone - 1) * 6 - 180 + 3 + math.degrees(lon)


def compass(b):
    return COMPASS[int((b % 360) / 22.5 + 0.5) % 16]


def load(t):
    d = ROOT / "work" / t.split("_")[0] / "trees" / t
    cloud = np.asarray(o3d.io.read_point_cloud(str(d / "01_clean.ply")).points)
    g = json.loads((d / "06_qsm_graph.json").read_text())
    m = json.loads((d / "06_qsm_tree.json").read_text())["metrics"]
    return cloud, g, m


def _qsm():
    import importlib.util
    spec = importlib.util.spec_from_file_location("qsm", ROOT / "pipeline" / "06_qsm.py")
    q = importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
    return q


def _ring(c, axis, r, n=64):
    """3D circle of radius r around point c, perpendicular to axis (a tape / caliper position)."""
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    t = np.linspace(0, 2 * math.pi, n)
    return c + r * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2))


def geometry(cloud, g, m):
    """3D measurement lines and the pipeline value behind each numbered mark. Scaffolds come from
    06_qsm.label, so the sheet uses exactly the limbs behind n_scaffolds / scaffold_* in the metrics."""
    q = _qsm()
    crotch = float(m["crotch_height_m"])
    nodes = g["nodes"]
    assert all(n["id"] == i for i, n in enumerate(nodes))
    xyz = np.array([n["xyz"] for n in nodes]); rad = np.array([n["radius"] for n in nodes])
    par = np.array([n["parent"] for n in nodes])
    kids = q._children(par); root = int(np.where(par < 0)[0][0])
    sub = q._subtree_len(xyz, par, kids, root)
    order, _, _, info = q.label({"nodes": nodes, "cloud_split_m": g.get("cloud_split_m")}, crotch_m=crotch)
    sc = info["scaffolds"]                                   # sorted by share, largest first

    def path(c, dist):
        """Nodes from the junction par[c] along the limb (biggest child, as 06_qsm._direction) up to dist metres."""
        out, n, run = [par[c], c], c, float(np.linalg.norm(xyz[c] - xyz[par[c]]))
        while run < dist and kids[n]:
            nxt = max(kids[n], key=lambda k: sub[k]); run += float(np.linalg.norm(xyz[nxt] - xyz[n])); n = nxt; out.append(n)
        return out

    lim = []
    for s in sc[:2]:
        c = s["node"]; p = par[c]
        p10 = path(c, 0.10)[-1]; p30 = path(c, 0.30)[-1]
        v = q._direction(xyz, kids, sub, p, c)
        local = xyz[p10] - xyz[par[p10]]
        lim.append({"junction": xyz[p], "p10": xyz[p10], "d10_cm": 200 * rad[p10], "tip30": xyz[p30],
                    "axis10": local / (np.linalg.norm(local) or 1.0), "centre": xyz[path(c, 0.6)],
                    "angle": float(np.degrees(np.arccos(np.clip(v[2], -1, 1)))),
                    "bearing": float(np.degrees(np.arctan2(v[0], v[1])) % 360), "base_d_cm": 200 * s["base_radius_m"]})

    tn = np.where(order == 0)[0]; tn = tn[np.argsort(xyz[tn][:, 2])]

    def trunk_at(h):
        return np.array([np.interp(h, xyz[tn][:, 2], xyz[tn][:, 0]), np.interp(h, xyz[tn][:, 2], xyz[tn][:, 1]), h])

    r_trunk = m["trunk_diameter_equiv_cm"] / 200
    up = [0, 0, 1.0]
    # each mark: (number, colour, 3D points, kind). kind: ring (tape / caliper), height (arrow from the soil,
    # drawn beside the trunk), axis (dotted limb centreline, to recognise the limb), angle (vertical vs limb)
    lines = [(1, RED, _ring(trunk_at(0.30), up, r_trunk + 0.03), "ring"),
             (2, RED, np.vstack([[trunk_at(h) for h in np.linspace(0, crotch, 12)], [[r_trunk + 0.1, 0, 0]]]), "height")]
    for k, (num, col) in enumerate(((3, BLUE), (6, AMBER))):
        if k < len(lim):
            L = lim[k]
            lines.append((None, col, L["centre"], "axis"))
            lines.append((num, col, _ring(L["p10"], L["axis10"], L["d10_cm"] / 200 + 0.02), "ring"))
    if lim:
        j = lim[0]["junction"]
        lines.append((4, BLUE, np.array([j + [0, 0, 0.35], j, lim[0]["tip30"]]), "angle"))

    model = {}
    model[1] = {"what": "trunk girth at 0.30 m", "unit": "cm", "value": round(math.pi * m["trunk_diameter_equiv_cm"], 1),
                "from": f"trunk_diameter_equiv_cm {m['trunk_diameter_equiv_cm']} (outline) x pi; the skeleton circle gives "
                        f"{m['trunk_diameter_skeleton_cm']} cm -> {math.pi * m['trunk_diameter_skeleton_cm']:.1f} cm"}
    model[2] = {"what": "crotch height", "unit": "m", "value": crotch, "from": "crotch_height_m"}
    for k, num in enumerate((3, 6)):
        if k < len(lim):
            L = lim[k]
            model[num] = {"what": f"scaffold {'AB'[k]} diameter 10 cm above its junction", "unit": "cm", "value": round(L["d10_cm"], 1),
                          "from": f"skeleton radius 10 cm along the limb; at the junction {L['base_d_cm']:.1f} cm (scaffold_diameter_cm)"}
    if lim:
        model[4] = {"what": "scaffold A angle from vertical, first 30 cm", "unit": "deg", "value": round(lim[0]["angle"]),
                    "from": "scaffold_angle_from_vertical_deg"}
        model[5] = {"what": "scaffold A compass bearing", "unit": "deg", "value": round(lim[0]["bearing"]),
                    "from": f"{compass(lim[0]['bearing'])}; scaffold_azimuth_deg"}
    model[7] = {"what": "number of scaffolds", "unit": "", "value": m["n_scaffolds"], "from": "n_scaffolds"}
    model[8] = {"what": "total height", "unit": "m", "value": m["height_m"], "from": "height_m (highest scan point)"}
    model[9] = {"what": "crown width max / perpendicular", "unit": "m",
                "value": f"{m['crown_diameter_max_m']} / {m['crown_diameter_perp_m']}", "from": "crown_diameter_max_m / _perp_m"}

    # crown width lines exactly as 06_qsm: extents along the principal axes of the points above the crotch
    crown = cloud[cloud[:, 2] > crotch][:, :2]; mu = crown.mean(axis=0)
    _, vec = np.linalg.eigh(np.cov((crown - mu).T)); proj = (crown - mu) @ vec
    lo, hi = proj.min(axis=0), proj.max(axis=0); mid = (lo + hi) / 2
    width = []
    for a in (1, 0):                                       # eigh: last axis = widest
        o = 1 - a
        e0 = np.zeros(2); e0[a] = lo[a]; e0[o] = mid[o]
        e1 = e0.copy(); e1[a] = hi[a]
        width.append(np.array([mu + vec @ e0, mu + vec @ e1]))
    return lines, model, lim, width


def _halo(lw):
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=lw + 2.2, foreground="white")]


def _badge(ax, k, xy, txt_xy, col):
    ax.annotate(str(k), xy, txt_xy, fontsize=11, fontweight="bold", ha="center", va="center", color="white", zorder=6,
                bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec="black", lw=0.6),
                arrowprops=dict(arrowstyle="-", color="black", lw=0.8, shrinkA=0, shrinkB=1))


def _project(p, bearing):
    """Screen coordinates for a camera standing at compass `bearing` from the tree, looking at it ELEV down:
    (across, up, depth towards the camera). The trunk base is at the origin, so the soil there stays at 0."""
    b = math.radians(bearing)
    right = np.array([-math.cos(b), math.sin(b), 0.0]); toward = np.array([math.sin(b), math.cos(b), 0.0])
    d = p @ toward
    return p @ right, math.cos(ELEV) * p[:, 2] - math.sin(ELEV) * d, d


def side(ax, cloud, lines, bearing, title, zoom=None, n_pts=140000):
    """Side view from a camera standing at compass `bearing` from the tree, looking 15 deg down at it.
    Grey scan points; each measurement drawn at the exact spot: rings as ellipses (front half solid,
    back half faint), the crotch height as an arrow from the soil beside the trunk.
    zoom=(half_width_m, top_m): close-up of the trunk and crotch; otherwise the whole tree, trunk marks only."""
    u, z, _ = _project(cloud, bearing)
    lo = cloud[:, 2] < 0.5
    cu = float(np.median(u[lo])) if lo.any() else float(np.median(u))
    if zoom:
        hw, top = zoom
        idx = np.where((np.abs(u - cu) < hw * 1.6) & (z < top + 0.1))[0]
        ax.scatter(u[idx], z[idx], s=0.9, c="#a3a3a3", lw=0, rasterized=True, zorder=1)
        span = top
    else:
        idx = np.random.default_rng(0).choice(len(cloud), min(n_pts, len(cloud)), replace=False)
        ax.scatter(u[idx], z[idx], s=0.2, c="#a3a3a3", lw=0, rasterized=True, zorder=1)
        span = max(np.ptp(u), np.ptp(z))
        lines = [ln for ln in lines if ln[0] in (1, 2)]
    slots = {"L": [], "R": []}
    side1 = "R"
    step = (0.1 if zoom else 0.075) * span
    for k, col, pts, kind in lines:
        if kind == "height":                                # pts: trunk centreline soil -> crotch, then (offset, 0, 0)
            pu, pz, _ = _project(pts[:-1], bearing)
        else:
            pu, pz, pd = _project(pts, bearing)
        sidek = "R" if np.median(pu) >= cu else "L"
        if kind == "height":
            sidek = "L" if side1 == "R" else "R"            # away from the girth badge
            sg = 1 if sidek == "R" else -1
            x = (pu.max() if sg > 0 else pu.min()) + sg * pts[-1][0]   # just outside the trunk, even if it leans
            ax.annotate("", (x, pz[-1]), (x, 0), arrowprops=dict(arrowstyle="<|-|>", color=col, lw=2.2), zorder=4)
            ax.plot([pu[-1], x + sg * 0.04], [pz[-1]] * 2, color=col, lw=1.4, zorder=4)
            pu, pz, i = np.array([x]), np.array([0.5 * pz[-1]]), 0
        elif kind == "ring":
            front = pd >= pd.mean()
            ax.plot(pu, pz, color=col, lw=1.0, alpha=0.45, zorder=3)
            ax.plot(np.where(front, pu, np.nan), np.where(front, pz, np.nan), color=col, lw=2.6, zorder=4,
                    path_effects=_halo(2.6), solid_capstyle="round")
            i = int(np.argmax(pu)) if sidek == "R" else int(np.argmin(pu))
            if k == 1:
                side1 = sidek
        elif kind == "axis":
            ax.plot(pu, pz, ls=":", color=col, lw=1.8, zorder=4, path_effects=_halo(1.8))
        elif kind == "angle":                               # vertical reference dashed black, limb axis coloured
            ax.plot(pu[:2], pz[:2], ls="--", color="black", lw=1.2, zorder=4, path_effects=_halo(1.2))
            ax.plot(pu[1:], pz[1:], color=col, lw=2.4, zorder=5, path_effects=_halo(2.4))
            i = 0
        if k is None:
            continue
        ly = max([pz[i]] + [y + step for y in slots[sidek]])
        if zoom and ly > 0.93 * top:
            # high crotch: stacking upwards runs into the title; take the free spot nearest the mark instead,
            # on this side first, above or below
            other = "L" if sidek == "R" else "R"
            cands = [(abs(kk), sd != sidek, pz[i] + kk * step, sd) for kk in np.arange(-8, 8.5, 0.5) for sd in (sidek, other)]
            for _, _, y, sd in sorted(cands):
                if 0.05 * top <= y <= 0.93 * top and all(abs(y - o) >= 0.9 * step for o in slots[sd]):
                    sidek, ly = sd, y
                    break
        slots[sidek].append(ly)
        _badge(ax, k, (pu[i], pz[i]), (cu + (0.78 * hw if zoom else 0.24 * span) * (1 if sidek == "R" else -1), ly), col)
    ax.axhline(0, color="#6b4f2a", lw=1)
    ax.set_aspect("equal"); ax.set_xticks([])
    ax.tick_params(labelsize=7); ax.set_ylabel("m", fontsize=7)
    ax.set_title(title, fontsize=10, loc="left")
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    if zoom:
        ax.set_xlim(cu - hw, cu + hw); ax.set_ylim(-0.12, top); ax.set_yticks(np.arange(0, top, 0.5))
        return
    ax.set_yticks(np.arange(0, z.max() + 0.5, 1.0))


def top_view(ax, cloud, lim):
    """From above: which limb is A and which is B, and the compass direction A leaves towards (5)."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(cloud), min(150000, len(cloud)), replace=False)
    ax.scatter(cloud[idx, 0], cloud[idx, 1], s=0.15, c="#c4c4c4", lw=0, rasterized=True)
    for k, L in enumerate(lim[:2]):
        j = L["junction"][:2]; br = math.radians(L["bearing"]); v = np.array([math.sin(br), math.cos(br)])
        col = BLUE if k == 0 else AMBER
        ax.annotate("", j + 1.3 * v, j, arrowprops=dict(arrowstyle="-|>", color="black", lw=3.6))
        ax.annotate("", j + 1.3 * v, j, arrowprops=dict(arrowstyle="-|>", color=col, lw=2.4))
        ax.text(*(j + 1.5 * v), f"{'AB'[k]}  {compass(L['bearing'])}" if k == 0 else "B", fontsize=11, fontweight="bold",
                ha="center", va="center", color=col, path_effects=_halo(1))
        if k == 0:
            _badge(ax, 5, tuple(j + 0.7 * v), tuple(j + 0.7 * v + 0.45 * np.array([v[1], -v[0]])), BLUE)
    ax.plot(0, 0, "o", ms=7, mfc="#6b4f2a", mec="black", zorder=5)
    x0, y1 = cloud[:, 0].min(), cloud[:, 1].max()
    ax.annotate("N", (x0, y1), (x0, y1 - 0.6), ha="center", fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", lw=1.5))
    ax.plot([x0, x0 + 1], [cloud[:, 1].min()] * 2, color="black", lw=2)
    ax.text(x0 + 0.5, cloud[:, 1].min() + 0.08, "1 m", ha="center", fontsize=8)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("from above, north up: which limb is A and B\n(brown dot = trunk base; arrow = where the limb points)", fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


def _north(ax, frac=0.1):
    xl, yl = ax.get_xlim(), ax.get_ylim()
    xn, top, dy = xl[1] - 0.07 * (xl[1] - xl[0]), yl[1] - 0.03 * (yl[1] - yl[0]), frac * (yl[1] - yl[0])
    ax.annotate("N", (xn, top), (xn, top - dy), ha="center", va="top", fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", lw=1.5))


def plot_map(ax_all, ax_near, t, m, radius=15.0):
    """Two maps, both centred on the tree, in metres east / north of it. Overview: every tree of the plot as a
    dot, this one red, the close-up window as a square (no labels: 200 labels do not read). Close-up: the
    +-radius m around the tree, crowns from the scan and every tree labelled, to find it in the row."""
    plot = t.split("_")[0]
    rows = []
    for f in sorted((ROOT / "work" / plot / "trees").glob("*/06_qsm_tree.json")):
        mm = json.loads(f.read_text())["metrics"]
        rows.append((f.parent.name, mm["base_x"] - m["base_x"], mm["base_y"] - m["base_y"], mm["crown_diameter_max_m"]))
    xy = np.array([[r[1], r[2]] for r in rows])
    ax_all.scatter(xy[:, 0], xy[:, 1], s=5, c="#8a8a8a", lw=0)
    ax_all.plot(0, 0, "o", ms=9, mfc=RED, mec="black", zorder=3)
    ax_all.add_patch(plt.Rectangle((-radius, -radius), 2 * radius, 2 * radius, fill=False, ec=RED, lw=1.2, zorder=2))
    ax_all.set_aspect("equal"); ax_all.margins(0.08); ax_all.autoscale_view()
    ax_all.tick_params(labelsize=7); ax_all.grid(alpha=0.3)
    ax_all.set_xlabel("m east of the tree", fontsize=8); ax_all.set_ylabel("m north", fontsize=8)
    ax_all.set_title(f"plot {plot}: all {len(rows)} trees\n(red = this tree, square = map on the right)", fontsize=10, loc="left")
    _north(ax_all)

    for name, x, y, cd in rows:
        if max(abs(x), abs(y)) > radius + 3:
            continue
        me = name == t
        ax_near.add_patch(plt.Circle((x, y), cd / 2, fc=RED if me else "#e3e3e3", ec="black" if me else "#999999",
                                     lw=1.5 if me else 0.6, alpha=0.9 if me else 1, zorder=2 if me else 1))
        ax_near.text(x, y, name.split("_")[1], ha="center", va="center", fontsize=9 if me else 8,
                     fontweight="bold" if me else "normal", color="white" if me else "black", zorder=3, clip_on=True)
    ax_near.set_xlim(-radius, radius); ax_near.set_ylim(-radius, radius); ax_near.set_aspect("equal")
    ax_near.tick_params(labelsize=7); ax_near.grid(alpha=0.3)
    ax_near.set_xlabel("m east of the tree", fontsize=8)
    ax_near.set_title(f"around the tree, {2 * radius:.0f} m x {2 * radius:.0f} m\n(circle = crown in the scan)", fontsize=10, loc="left")
    _north(ax_near)
    # nearest neighbours: distance and bearing (to check the right tree in the row)
    nb = sorted(((math.hypot(x, y), math.degrees(math.atan2(x, y)) % 360, name) for name, x, y, _ in rows if name != t))[:3]
    return nb


TABLE = [
    # num, priority, colour, what, how, tool, unit
    (1, "Must", RED, "Trunk girth at 30 cm", "Tape around the trunk, level, 30 cm above the soil (red ring)", "tape", "cm"),
    (2, "Must", RED, "Crotch height", "Soil to the point where the first scaffold leaves the trunk, i.e. the bottom of the fork (red arrow)", "tape", "m"),
    (3, "Should", BLUE, "Scaffold A diameter", "Scaffold A is the thickest limb (blue; page 1 shows which). Caliper 10 cm above where it leaves the trunk, across the limb; 2 readings at 90 deg", "caliper", "cm"),
    (4, "Should", BLUE, "Scaffold A angle", "Angle of its first 30 cm from vertical (phone inclinometer laid on the limb; straight up = 0 deg)", "phone", "deg"),
    (5, "Should", BLUE, "Scaffold A direction", "Compass direction the limb points to (stand at the trunk, look along the limb)", "phone compass", "deg"),
    (6, "Should", AMBER, "Scaffold B diameter", "The second limb (amber), caliper 10 cm above where it leaves the trunk, 2 readings", "caliper", "cm"),
    (7, "Should", GREY, "Number of scaffolds", "Main limbs leaving the trunk at the fork. If unsure, write both, e.g. '2 or 3'", "eye", "count"),
    (8, "Optional", GREY, "Total height", "Soil to the highest shoot. An estimate is fine; circle one:  measured / estimated", "pole / eye", "m"),
    (9, "Optional", GREY, "Crown width", "Widest spread of the branches, then across it. An estimate is fine; circle one:  measured / estimated", "tape / eye", "m / m"),
]


def table(ax, plot):
    ax.axis("off")
    y = 1.0
    hdr = ["#", "", "Measurement", "How", "Tool", "Value", "Unit"]
    xs = [0.0, 0.035, 0.105, 0.265, 0.75, 0.84, 0.96]
    for x, h in zip(xs, hdr):
        ax.text(x, y, h, fontsize=8.5, fontweight="bold", va="top", transform=ax.transAxes)
    y -= 0.055
    import textwrap
    for num, pri, col, what, how, tool, unit in TABLE:
        ax.text(xs[0], y, str(num), fontsize=9, fontweight="bold", color="white", va="top", transform=ax.transAxes,
                bbox=dict(boxstyle="circle,pad=0.2", fc=col, ec="black", lw=0.5))
        ax.text(xs[1], y, pri, fontsize=8.5, va="top", transform=ax.transAxes, fontweight="bold" if pri == "Must" else "normal",
                style="italic" if pri == "Optional" else "normal")
        ax.text(xs[2], y, what, fontsize=8, va="top", transform=ax.transAxes)
        ax.text(xs[3], y, "\n".join(textwrap.wrap(how, 90)), fontsize=7.5, va="top", transform=ax.transAxes)
        ax.text(xs[4], y, tool, fontsize=8, va="top", transform=ax.transAxes)
        ax.add_patch(plt.Rectangle((xs[5], y - 0.07), 0.1, 0.075, fill=False, lw=0.8, transform=ax.transAxes))
        ax.text(xs[6], y, unit, fontsize=8, va="top", transform=ax.transAxes)
        y -= 0.1
    when = f"drone flight of {SCAN_DATES[plot]}" if plot in SCAN_DATES else "flight date not recorded here"
    ax.text(0, y - 0.01, f"Notes: note any marked part pruned or broken since the scan ({when}). "
            "Photo of the trunk with the tape at 30 cm, and one of each scaffold with the caliper.", fontsize=7.5,
            va="top", transform=ax.transAxes, style="italic")


def make(t, out):
    cloud, g, m = load(t)
    lines, model, lim, _ = geometry(cloud, g, m)
    od = out / t; od.mkdir(parents=True, exist_ok=True)
    lat, lon = utm_to_latlon(m["base_x"], m["base_y"])

    def page1(fig):
        gs = fig.add_gridspec(2, 12, height_ratios=[1, 1], hspace=0.16, wspace=0.6, left=0.04, right=0.99, top=0.9, bottom=0.03)
        side(fig.add_subplot(gs[0, 0:4]), cloud, lines, 180, "whole tree from the south")
        top_view(fig.add_subplot(gs[0, 4:8]), cloud, lim)
        zoom = (0.6, float(m["crotch_height_m"]) + 0.8)
        views = [(180, "close-up from the south"), (270, "from the west"), (0, "from the north"), (90, "from the east")]
        for c, (bb, ti) in enumerate(views):
            side(fig.add_subplot(gs[1, 3 * c:3 * c + 3]), cloud, lines, bb, ti, zoom=zoom)
        lg = fig.add_subplot(gs[0, 8:12]); lg.axis("off")
        leg = [(RED, "ring", "Trunk (must)\n  1  tape around the trunk at 30 cm"),
               (RED, "arrow", "  2  height of the fork, from the soil"),
               (BLUE, "ring", "Scaffold A, the thickest limb (should)\n  3  caliper 10 cm above the fork"),
               (BLUE, "angle", "  4  angle from vertical (black dashed)\n  5  direction it points (from above)"),
               (AMBER, "ring", "Scaffold B, the second limb (should)\n  6  caliper 10 cm above the fork"),
               (BLUE, ":", "dotted: the limb's first 60 cm, to find it"),
               (GREY, "none", "7 count the scaffolds; 8 height and 9 crown\nwidth are optional: on page 2 only")]
        for k, (c, kind, txt) in enumerate(leg):
            y = 0.93 - 0.115 * k
            if kind == "ring":
                lg.add_patch(matplotlib.patches.Ellipse((0.04, y), 0.07, 0.035, fill=False, ec=c, lw=2.2, transform=lg.transAxes))
            elif kind == "arrow":
                lg.annotate("", (0.04, y + 0.05), (0.04, y - 0.05), xycoords=lg.transAxes,
                            arrowprops=dict(arrowstyle="<|-|>", color=c, lw=2, mutation_scale=14))
            elif kind == "angle":
                lg.plot([0.02, 0.02], [y - 0.03, y + 0.04], ls="--", color="black", lw=1.2, transform=lg.transAxes)
                lg.plot([0.02, 0.07], [y - 0.03, y + 0.03], color=c, lw=2.4, transform=lg.transAxes)
            elif kind == ":":
                lg.plot([0, 0.08], [y] * 2, ls=":", color=c, lw=2.4, transform=lg.transAxes)
            lg.text(0.11, y, txt, fontsize=8.5, va="center", transform=lg.transAxes)
        lg.text(0, 0.0, "Numbers = rows of the table on page 2.\nMeasure where it is drawn.\n"
                "Side views look slightly down, so the rings show as ellipses.\n"
                "The scan may predate pruning: note any marked part that is gone.", fontsize=7.8, transform=lg.transAxes)
        fig.suptitle(f"Ground truth, tree {t}: what to measure", x=0.05, ha="left", fontsize=14, fontweight="bold")

    def page2(fig):
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], width_ratios=[0.85, 1, 1.05], hspace=0.25, wspace=0.18,
                              left=0.06, right=0.97, top=0.88, bottom=0.03)
        nb = plot_map(fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), t, m)
        tx = fig.add_subplot(gs[0, 2]); tx.axis("off")
        s = (f"Tree {t}\n\nUTM 30N (EPSG:25830)\n  E {m['base_x']:.2f}   N {m['base_y']:.2f}\n"
             f"Lat/lon (WGS84, for a phone)\n  {lat:.6f}, {lon:.6f}\n\nNearest trees (to confirm the right one):\n")
        s += "\n".join(f"  {n.split('_')[1]}: {d:.1f} m to the {compass(b)} ({b:.0f} deg)" for d, b, n in nb)
        s += (f"\n\nScaffold A (the thickest limb)\nleaves towards the "
              f"{compass(lim[0]['bearing']) if lim else '?'}.")   # model height, width and count stay off: blind
        s += "\n\nMeasured by: ____________   Date: __________"
        tx.text(0, 1, s, fontsize=9, va="top", family="monospace", transform=tx.transAxes)
        table(fig.add_subplot(gs[1, :]), t.split("_")[0])
        fig.suptitle(f"Ground truth, tree {t}: where it is and the measurement sheet", x=0.07, ha="left", fontsize=14, fontweight="bold")

    with PdfPages(od / "sheet.pdf") as pdf:
        for fn in (page1, page2):
            fig = plt.figure(figsize=(11.69, 8.27)); fn(fig); pdf.savefig(fig, dpi=200); plt.close(fig)
    for fn, name in ((page1, "views.png"), (page2, "map.png")):
        fig = plt.figure(figsize=(11.69, 8.27)); fn(fig); fig.savefig(od / name, dpi=150); plt.close(fig)
    (od / "model_values.json").write_text(json.dumps({"tree": t, "note": "pipeline values, NOT for the field team",
                                                      "values": model}, indent=1))
    print(t, "->", od, {k: v["value"] for k, v in model.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trees", nargs="+")
    ap.add_argument("--out", type=Path, default=ROOT / "work" / "ground_truth")
    a = ap.parse_args()
    for t in a.trees:
        make(t, a.out)


if __name__ == "__main__":
    main()
