"""Field sheet for ground-truth measurements of one tree: what to measure, where, with what.

    python evaluation/ground_truth_sheet.py MIR1_T08 [MIR1_T03 ...] [--out work/ground_truth]

For each tree, writes work/ground_truth/<tree>/:
  sheet.pdf          2 pages for the field team: (1) the scan from 4 sides + top, grey, with each
                     measurement drawn where it is taken (tape ring, caliper ring, angle, height and
                     width arrows), coloured by priority and numbered; (2) location (plot map,
                     UTM + lat/lon, bearing to neighbours) and the measurement table with empty boxes.
  views.png, map.png the same panels as images (for slides / the review page).
  model_values.json  what our pipeline says for each numbered measurement. NOT given to the field
                     team (blind measurement), only used to compare afterwards.

Priorities (colour + number, numbers also printed so the sheet works in black and white):
  P1 red    trunk: (1) girth at 0.30 m above ground, (2) crotch height (where the first scaffold leaves)
  P2 blue   one scaffold, the largest: (3) diameter 10 cm above its junction, (4) angle from vertical
            over its first 30 cm, (5) compass bearing it leaves towards
  P3 amber  extras: (6) second scaffold diameter 10 cm above its junction, (7) number of scaffolds,
            (8) total height, (9) crown width max and perpendicular
Each number maps to one output of pipeline/06_qsm.py, so the comparison is one-to-one.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RED, BLUE, AMBER = "#d7191c", "#2c7bb6", "#e69f00"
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
    # each line: (mark number, colour, 3D polyline, style); the label sits on the first point
    lines = [(1, RED, _ring(trunk_at(0.30), up, r_trunk + 0.03), "-"),
             (2, RED, _ring(trunk_at(crotch), up, r_trunk + 0.03), "--")]
    for k, (num, col) in enumerate(((3, BLUE), (6, AMBER))):
        if k < len(lim):
            L = lim[k]
            lines.append((None, col, L["centre"], ":"))                     # which limb (centreline, first 60 cm)
            lines.append((num, col, _ring(L["p10"], L["axis10"], L["d10_cm"] / 200 + 0.02), "-"))
    if lim:
        j = lim[0]["junction"]
        lines.append((4, BLUE, np.array([j + [0, 0, 0.35], j, lim[0]["tip30"]]), "-."))   # vertical reference vs limb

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


def side(ax, cloud, lines, height, bearing, title, zoom=None, n_pts=140000):
    """Side view from a camera standing at compass `bearing` from the tree, looking at it.
    Grey scan points; each measurement drawn as a line or ring at the exact spot.
    zoom=(half_width_m, top_m): close-up of the trunk and crotch (no height arrow)."""
    b = math.radians(bearing)
    right = np.array([-math.cos(b), math.sin(b), 0.0])
    u, z = cloud @ right, cloud[:, 2]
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
        lines = [ln for ln in lines if ln[0] in (1, 2)]      # full view: trunk marks only, details in the close-ups
    slots = {"L": [], "R": []}
    for k, col, pl, ls in lines:
        pu, pz = pl @ right, pl[:, 2]
        lw = 2.4 if ls in ("-", "--") else 1.8
        ax.plot(pu, pz, ls=ls, color=col if ls != "-." else "black", lw=lw if ls != "-." else 1.2, zorder=4,
                path_effects=_halo(lw), solid_capstyle="round")
        if ls == "-.":                                      # angle: vertical reference dashed black, limb axis coloured
            ax.plot(pu[1:], pz[1:], color=col, lw=2.4, zorder=5, path_effects=_halo(2.4))
        if k is None:
            continue
        i = int(np.argmax(pu)) if np.median(pu) >= cu else int(np.argmin(pu))
        if ls == "-.":
            i = 0
        sidek = "R" if np.median(pu) >= cu else "L"
        ly = max([pz[i]] + [y + (0.1 if zoom else 0.075) * span for y in slots[sidek]])
        slots[sidek].append(ly)
        _badge(ax, k, (pu[i], pz[i]), (cu + (0.78 * hw if zoom else 0.24 * span) * (1 if sidek == "R" else -1), ly), col)
    ax.axhline(0, color="#6b4f2a", lw=1)
    ax.set_aspect("equal"); ax.set_xticks([])
    ax.tick_params(labelsize=7); ax.set_ylabel("m", fontsize=7)
    ax.set_title(title, fontsize=10, loc="left")
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    if zoom:
        ax.set_xlim(cu - hw, cu + hw); ax.set_ylim(-0.05, top); ax.set_yticks(np.arange(0, top, 0.5))
        return
    ax.set_yticks(np.arange(0, z.max() + 0.5, 1.0))
    # total height: dimension line at the right edge of the tree
    x8 = np.percentile(u, 99.5) + 0.06 * span
    ax.annotate("", (x8, height), (x8, 0), arrowprops=dict(arrowstyle="<|-|>", color=AMBER, lw=1.6), zorder=4)
    ax.plot([x8 - 0.04 * span, x8 + 0.01 * span], [height] * 2, color=AMBER, lw=1.2, zorder=4)
    ax.text(x8 + 0.045 * span, height * 0.5, "8", fontsize=11, fontweight="bold", ha="center", va="center", color="white",
            bbox=dict(boxstyle="circle,pad=0.25", fc=AMBER, ec="black", lw=0.6), zorder=6)


def top_view(ax, cloud, lim, width):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(cloud), min(150000, len(cloud)), replace=False)
    ax.scatter(cloud[idx, 0], cloud[idx, 1], s=0.15, c="#a3a3a3", lw=0, rasterized=True)
    for k, w in enumerate(width):                          # crown width (9): widest, then perpendicular
        ax.annotate("", w[1], w[0], arrowprops=dict(arrowstyle="<|-|>", color=AMBER, lw=1.8, ls="-" if k == 0 else "--"))
        if k == 0:
            ax.text(*(w[1] + 0.12 * (w[1] - w[0]) / np.linalg.norm(w[1] - w[0])), "9", fontsize=11, fontweight="bold",
                    ha="center", va="center", color="white", bbox=dict(boxstyle="circle,pad=0.25", fc=AMBER, ec="black", lw=0.6))
    for k, L in enumerate(lim[:2]):
        j = L["junction"][:2]; br = math.radians(L["bearing"]); v = np.array([math.sin(br), math.cos(br)])
        col = BLUE if k == 0 else AMBER
        ax.annotate("", j + 1.3 * v, j, arrowprops=dict(arrowstyle="-|>", color="black", lw=3.2))
        ax.annotate("", j + 1.3 * v, j, arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
        ax.text(*(j + 1.45 * v), "AB"[k], fontsize=10, fontweight="bold", ha="center", va="center", color=col)
        if k == 0:
            _badge(ax, 5, tuple(j + 0.7 * v), tuple(j + 0.7 * v + 0.45 * np.array([v[1], -v[0]])), BLUE)
    x0, y1 = cloud[:, 0].min(), cloud[:, 1].max()
    ax.annotate("N", (x0, y1), (x0, y1 - 0.6), ha="center", fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", lw=1.5))
    ax.plot([x0, x0 + 1], [cloud[:, 1].min()] * 2, color="black", lw=2)
    ax.text(x0 + 0.5, cloud[:, 1].min() + 0.08, "1 m", ha="center", fontsize=8)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("from above, north up\narrows: direction each scaffold leaves", fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


def plot_map(ax, t, m):
    plot = t.split("_")[0]
    rows = []
    for f in sorted((ROOT / "work" / plot / "trees").glob("*/06_qsm_tree.json")):
        mm = json.loads(f.read_text())["metrics"]
        rows.append((f.parent.name, mm["base_x"], mm["base_y"], mm["crown_diameter_max_m"]))
    x0, y0 = min(r[1] for r in rows), min(r[2] for r in rows)
    for name, x, y, cd in rows:
        me = name == t
        ax.add_patch(plt.Circle((x - x0, y - y0), cd / 2, fc=RED if me else "#dddddd", ec="black" if me else "#999999",
                                lw=1.5 if me else 0.5, alpha=0.9 if me else 1, zorder=2 if me else 1))
        ax.text(x - x0, y - y0, name.split("_")[1], ha="center", va="center", fontsize=8,
                fontweight="bold" if me else "normal", color="white" if me else "black", zorder=3)
    ax.set_aspect("equal"); ax.autoscale_view()
    ax.margins(0.08)
    ax.set_xlabel("m east (from the westmost tree)", fontsize=8); ax.set_ylabel("m north", fontsize=8)
    ax.tick_params(labelsize=7); ax.grid(alpha=0.3)
    ax.set_title(f"plot {plot}: tree positions from the scan (circle = crown)", fontsize=10, loc="left")
    xl, yl = ax.get_xlim(), ax.get_ylim()
    ax.annotate("N", (xl[1] - 1, yl[1] - 0.5), (xl[1] - 1, yl[1] - 3), ha="center", fontsize=11, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", lw=1.5))
    # nearest neighbours: distance and bearing (to check the right tree in the row)
    me = next(r for r in rows if r[0] == t)
    nb = sorted(((math.hypot(r[1] - me[1], r[2] - me[2]), math.degrees(math.atan2(r[1] - me[1], r[2] - me[2])) % 360, r[0])
                 for r in rows if r[0] != t))[:3]
    return nb


TABLE = [
    # num, priority, colour, what, how, tool, unit
    (1, "P1", RED, "Trunk girth at 30 cm", "Tape around the trunk, horizontal, 30 cm above the soil on the uphill side", "tape", "cm"),
    (2, "P1", RED, "Crotch height", "Soil to the point where the first scaffold leaves the trunk (lower edge of the fork)", "tape / pole", "m"),
    (3, "P2", BLUE, "Scaffold A diameter", "The largest scaffold (blue; 5 gives its direction). Caliper 10 cm above its junction, perpendicular to the limb; 2 readings at 90 deg", "caliper", "cm"),
    (4, "P2", BLUE, "Scaffold A angle", "Angle from vertical of its first 30 cm (phone inclinometer laid on the limb; vertical = 0 deg)", "phone", "deg"),
    (5, "P2", BLUE, "Scaffold A bearing", "Compass direction the limb leaves towards (stand at the trunk, look along the limb)", "phone compass", "deg"),
    (6, "P3", AMBER, "Scaffold B diameter", "Second scaffold (amber), caliper 10 cm above its junction, 2 readings", "caliper", "cm"),
    (7, "P3", AMBER, "Number of scaffolds", "Limbs leaving the trunk head with their own stem of about one trunk diameter or more", "eye", "count"),
    (8, "P3", AMBER, "Total height", "Soil to the highest shoot", "pole", "m"),
    (9, "P3", AMBER, "Crown width", "On the ground under the crown: widest extent, then perpendicular to it", "tape", "m / m"),
]


def table(ax):
    ax.axis("off")
    y = 1.0
    hdr = ["#", "Pri.", "Measurement", "How", "Tool", "Value", "Unit"]
    xs = [0.0, 0.035, 0.075, 0.24, 0.75, 0.84, 0.96]
    for x, h in zip(xs, hdr):
        ax.text(x, y, h, fontsize=8.5, fontweight="bold", va="top", transform=ax.transAxes)
    y -= 0.055
    for num, pri, col, what, how, tool, unit in TABLE:
        ax.text(xs[0], y, str(num), fontsize=9, fontweight="bold", color="white", va="top", transform=ax.transAxes,
                bbox=dict(boxstyle="circle,pad=0.2", fc=col, ec="black", lw=0.5))
        ax.text(xs[1], y, pri, fontsize=8.5, va="top", transform=ax.transAxes)
        ax.text(xs[2], y, what, fontsize=8, va="top", transform=ax.transAxes, wrap=True)
        import textwrap
        ax.text(xs[3], y, "\n".join(textwrap.wrap(how, 92)), fontsize=7.5, va="top", transform=ax.transAxes)
        ax.text(xs[4], y, tool, fontsize=8, va="top", transform=ax.transAxes)
        ax.add_patch(plt.Rectangle((xs[5], y - 0.07), 0.1, 0.075, fill=False, lw=0.8, transform=ax.transAxes))
        ax.text(xs[6], y, unit, fontsize=8, va="top", transform=ax.transAxes)
        y -= 0.1
    ax.text(0, y - 0.01, "Notes: note any marked part pruned or broken since the scan (scan date: see metadata). "
            "Photo of the trunk with the tape at 30 cm, and one of each scaffold with the caliper.", fontsize=7.5,
            va="top", transform=ax.transAxes, style="italic")


def make(t, out):
    cloud, g, m = load(t)
    lines, model, lim, width = geometry(cloud, g, m)
    od = out / t; od.mkdir(parents=True, exist_ok=True)
    lat, lon = utm_to_latlon(m["base_x"], m["base_y"])

    def page1(fig):
        gs = fig.add_gridspec(2, 12, height_ratios=[1, 1], hspace=0.16, wspace=0.6, left=0.04, right=0.99, top=0.9, bottom=0.03)
        side(fig.add_subplot(gs[0, 0:4]), cloud, lines, m["height_m"], 180, "whole tree from the south")
        top_view(fig.add_subplot(gs[0, 4:8]), cloud, lim, width)
        zoom = (0.6, float(m["crotch_height_m"]) + 0.8)
        views = [(180, "close-up from the south"), (270, "from the west"), (0, "from the north"), (90, "from the east")]
        for c, (bb, ti) in enumerate(views):
            side(fig.add_subplot(gs[1, 3 * c:3 * c + 3]), cloud, lines, m["height_m"], bb, ti, zoom=zoom)
        lg = fig.add_subplot(gs[0, 8:12]); lg.axis("off")
        leg = [(RED, "-", "P1 trunk: tape ring at 30 cm (1),\n     crotch height (2, dashed)"),
               (BLUE, ":", "P2 scaffold A, the largest: dotted = its axis,\n     first 60 cm (to recognise the limb)"),
               (BLUE, "-", "     caliper ring 10 cm above the junction (3),\n     angle vs vertical (4), bearing from above (5)"),
               (AMBER, "-", "P3 scaffold B caliper ring (6); count (7, table);\n     height (8, arrow); crown width (9, from above)"),
               ("#a3a3a3", "o", "scan points")]
        for k, (c, ls, txt) in enumerate(leg):
            y = 0.9 - 0.13 * k
            if ls == "o":
                lg.scatter([0.03], [y + 0.02], s=30, c=c, transform=lg.transAxes)
            else:
                lg.plot([0, 0.06], [y + 0.02] * 2, ls=ls, color=c, lw=2.4, transform=lg.transAxes)
            lg.text(0.09, y + 0.02, txt, fontsize=8.5, va="center", transform=lg.transAxes)
        lg.text(0, 0.02, "Numbers = rows of the table on page 2.\nMeasure where the line is drawn.\nScan = drone photogrammetry: the tree may have been\npruned since, note any marked part that is gone.", fontsize=8, transform=lg.transAxes)
        fig.suptitle(f"Ground truth, tree {t}: what to measure", x=0.05, ha="left", fontsize=14, fontweight="bold")

    def page2(fig):
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1], hspace=0.2, wspace=0.15,
                              left=0.07, right=0.97, top=0.9, bottom=0.03)
        nb = plot_map(fig.add_subplot(gs[0, 0]), t, m)
        tx = fig.add_subplot(gs[0, 1]); tx.axis("off")
        s = (f"Tree {t}\n\nUTM 30N (EPSG:25830)\n  E {m['base_x']:.2f}   N {m['base_y']:.2f}\n"
             f"Lat/lon (WGS84, for a phone)\n  {lat:.6f}, {lon:.6f}\n\nNearest trees (to confirm the right one):\n")
        s += "\n".join(f"  {n.split('_')[1]}: {d:.1f} m to the {compass(b)} ({b:.0f} deg)" for d, b, n in nb)
        s += (f"\n\nScan: height {m['height_m']} m, crown about {m['crown_diameter_max_m']} m wide,\n"
              f"{m['n_scaffolds']} scaffolds; scaffold A leaves towards the "
              f"{compass(lim[0]['bearing']) if lim else '?'}.")
        s += "\n\nMeasured by: ____________   Date: __________"
        tx.text(0, 1, s, fontsize=9, va="top", family="monospace", transform=tx.transAxes)
        table(fig.add_subplot(gs[1, :]))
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
