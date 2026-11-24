"""Hand labels of the trunk end / crotch (a line, two clicks) and the scaffold count, in the browser.

    python tools/label_crotch.py [--plots MIR1 MIR2 MIR3 given] [--n 40] [--trees MIR2_T086 ...]
                                 [--all-verdicts] [--redo] [--zmax 2.5] [--port 8765]

Starts a small local web server (127.0.0.1 only, Python standard library) and prints its address:
open it in any browser. No matplotlib: the four side views are rendered to images here (numpy +
PIL) and the page handles the clicks itself.

The page shows the bottom of the tree's clean cloud (duplicates removed) from four side
directions (0, 45, 90 and 135 degrees around the trunk), in the scan's own colours. Click two
points IN THE SAME PANEL: they form the line where the trunk ends (it may be tilted: a limb can
leave lower on one side). A third click starts a new line. The pipeline's own estimates stay
hidden unless you press h, so they do not bias the label. Every action also has a button.

Keys:  click x2  the trunk-end line              enter / n   save and go to the next tree
       1-9     number of scaffolds              0           clear the scaffold count
       u       toggle "unsure"                  x           "no clear crotch" (saved, no line)
       one click + f (or enter)  a flat line at that height (the common case: one click is enough;
               two clicks are only needed for a tilted line)
       j       toggle "reject" (not a tree / unusable; saved without a line)
       the tree menu at the top jumps to any tree, labelled ones included (to fix a label)
       d       toggle "a limb divides close to the one-trunk-diameter limit" (count by the rule
               in reviews/README.md with 1-9; this flag marks that the count could go either way)
       c       colours: scan RGB / grey         h           show / hide the pipeline's estimates
       r       clear the line                   b / s       back one tree / skip (nothing saved)
       + / -   bigger / smaller panels
       v       3D view of the tree (rotate with the mouse; your crotch shown as a disc and the line)
       k       in 3D: the pipeline's skeleton, one colour per counted scaffold (hidden by default)
       o       "or N": the next 1-9 sets a second acceptable count (the tree allows both; 0 clears it)
       q       toggle "low quality" (too few points to separate the limbs: left out of tuning/scoring)
Once the crotch line is drawn (or after one click, as a preview), the page measures the trunk
diameter D under it (pipeline/trunk_measures.py: 30-10 cm below the crotch) and draws the LIMIT: a
half-circle of radius R = max(D, 15 cm) around the trunk-head centre at crotch height (orange, every
side view; a dome in 3D), D as a bracket on the trunk where it is measured, and the minimum width
max(D/3, 5 cm) as a bar. The scaffold rule (reviews/README.md, definition 2.1) is read off the
screen: a limb counts when it separates from the rest inside the limit and is at least that wide.
Labels go to reviews/crotch_labels.json, saved by the server on every "save" (close the page or
stop the server anytime; labelled trees are skipped next time unless --redo). Per tree:
    line          {azimuth_deg, p1: [u, z], p2: [u, z], p1_xyz, p2_xyz}: u = horizontal position
                  along the view (m from the trunk base axis), z = height; *_xyz the same points in
                  the tree frame (on the vertical plane through the trunk base: depth unknown)
    crotch_low_m, crotch_high_m, angle_deg (0 = horizontal)
    crotch_m      the standard trunk height = the line's LOW end (HEIGHT_RULE): the trunk ends
                  where the first limb starts to leave
    n_scaffolds   int or null: PRIMARY limbs leaving the trunk at the crotch
    reject        not a tree / unusable (no line needed)
    near_split    a primary limb forks again close above (06_qsm may count its two arms as
                  separate scaffolds when that fork is inside its crotch zone)
    n_scaffolds_alt   int or null: a second acceptable count ("or N"; either scores as right)
    low_quality   too few points to separate the limbs (excluded from tuning and scoring)
    trunk_d_m, limit_r_m, min_width_m   D, the limit radius and the minimum width shown while labelling
    definition    "2.1" (2: the flat line at crotch + D, 2026-11-24 morning)
    unsure, no_crotch, date
Heights are in the tree's local frame (base at 0), the same as 06_qsm's crotch_height_m.
Tree order: usable trees, the plots interleaved and shuffled with a fixed seed, so the first N
labels cover every plot evenly. The page lists the already labelled trees plus the next N
unlabelled ones and opens at the first unlabelled (--redo: at the first tree).
"""
import argparse
import datetime
import importlib.util
import io
import json
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import open3d as o3d
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from pipeline_paths import all_plots, plot_trees, tree_dir  # noqa: E402
from trunk_measures import trunk_diameter  # noqa: E402

OUT = ROOT / "reviews" / "crotch_labels.json"
AZIMUTHS = (0, 45, 90, 135)
HEIGHT_RULE = "low"         # crotch_m = the line's low end ("high": its high end, "mid": its middle)
U_HALF_M = 1.0              # each panel shows -1..1 m around the trunk axis
PX_PER_M = 300              # render resolution (the page scales the images)
MAX_POINTS = 80000          # points drawn per panel (random subset of the bottom of the tree)
Z3D_M = 3.5                 # the 3D view shows the cloud up to this height (scaffolds need some crown)
MAX_3D_POINTS = 250000      # points sent to the 3D view


# ---------------------------------------------------------------- labels and trees
def load_labels():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def is_v2(rec):
    """Labelled with definition 2 (the measured limit line, 2026-11-24)."""
    return bool(rec) and (rec.get("definition") in (2, "2.1") or "trunk_d_m" in rec)


def save_labels(labels):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(sorted(labels.items())), indent=1))
    tmp.replace(OUT)


def tree_list(args):
    if args.trees:
        return args.trees
    per = []
    for p in args.plots or all_plots():
        ts = []
        for t in plot_trees(p):
            v = tree_dir(t) / "validation.json"
            if not (tree_dir(t) / "01_clean.ply").exists():
                continue
            if args.all_verdicts or (v.exists() and json.loads(v.read_text()).get("verdict") == "usable"):
                ts.append(t)
        random.Random(18).shuffle(ts)
        per.append(ts)
    out = []
    for k in range(max(map(len, per), default=0)):          # interleave the plots
        out += [ts[k] for ts in per if k < len(ts)]
    return out


def line_fields(az, p1, p2, base):
    """Derived numbers of a two-point line drawn on the panel at azimuth az."""
    a = np.radians(az)
    xyz = [[round(float(base[0] + u * np.cos(a)), 3), round(float(base[1] + u * np.sin(a)), 3), round(float(z), 3)]
           for u, z in (p1, p2)]
    lo, hi = sorted((p1[1], p2[1]))
    du = abs(p2[0] - p1[0])
    return {"line": {"azimuth_deg": az, "p1": [round(p1[0], 3), round(p1[1], 3)], "p2": [round(p2[0], 3), round(p2[1], 3)],
                     "p1_xyz": xyz[0], "p2_xyz": xyz[1]},
            "crotch_low_m": round(lo, 3), "crotch_high_m": round(hi, 3),
            "angle_deg": round(float(np.degrees(np.arctan2(hi - lo, du))), 1),
            "crotch_m": round({"low": lo, "high": hi, "mid": 0.5 * (lo + hi)}[HEIGHT_RULE], 3)}


def estimates(t, cloud):
    """The pipeline's own crotch estimates for this tree (only shown when asked for)."""
    w = tree_dir(t)
    est = {}
    g = w / "06_qsm_graph.json"
    if g.exists():
        est["fork (ours, 06)"] = json.loads(g.read_text())["crotch_height_m"]
    try:
        spec = importlib.util.spec_from_file_location("branches", ROOT / "pipeline" / "02c_branches.py")
        br = importlib.util.module_from_spec(spec); spec.loader.exec_module(br)
        sk = json.loads((w / "02_skeleton.json").read_text())
        root = next(n for n in sk["nodes"] if n["parent"] < 0)
        res, _, _ = br.cloud_crotch(cloud, np.asarray(root["xyz"][:2], float))
        if res:
            est["separation (cloud)"] = round(res["split_m"], 3); est["widening (cloud)"] = round(res["widen_m"], 3)
    except Exception as e:                                   # estimates are a help, never a blocker
        print("  (estimates:", e, ")", flush=True)
    h = ROOT / "work" / "hybrid" / t / "06_qsm_graph.json"
    if h.exists():
        est["hybrid crotch"] = json.loads(h.read_text())["crotch_height_m"]
    return est


# ---------------------------------------------------------------- rendering
class TreeView:
    """One tree: the cloud bottom and its four rendered panels (cached)."""

    def __init__(self, t, zmax):
        pc = o3d.io.read_point_cloud(str(tree_dir(t) / "01_clean.ply"))
        xyz = np.asarray(pc.points); rgb = np.asarray(pc.colors) if pc.has_colors() else np.full((len(xyz), 3), 0.5)
        xyz, idx = np.unique(xyz, axis=0, return_index=True); rgb = rgb[idx]   # the raw data has duplicates
        self.full, self.full_rgb, self.tree = xyz, rgb, t
        self.base = np.median(xyz[xyz[:, 2] < xyz[:, 2].min() + 0.3, :2], axis=0)
        m = xyz[:, 2] <= zmax
        xyz, rgb = xyz[m], rgb[m]
        if len(xyz) > MAX_POINTS:
            k = np.random.default_rng(0).choice(len(xyz), MAX_POINTS, replace=False); xyz, rgb = xyz[k], rgb[k]
        self.xyz, self.rgb = xyz, rgb
        self.zmin, self.zmax = min(0.0, float(xyz[:, 2].min())), zmax
        self.w = int(2 * U_HALF_M * PX_PER_M); self.h = int((self.zmax - self.zmin) * PX_PER_M)
        self.png, self.est = {}, None
        self.splat = 2 if len(xyz) > 30000 else 3

    def diameter(self, crotch_z):
        """Trunk diameter D under this crotch height (pipeline/trunk_measures.py), centre relative to the base axis."""
        r = trunk_diameter(self.full, float(crotch_z))
        if r["centre_xy"] is not None:
            r["centre_rel"] = [round(r["centre_xy"][0] - float(self.base[0]), 4), round(r["centre_xy"][1] - float(self.base[1]), 4)]
        r["crotch_m"] = round(float(crotch_z), 3)
        r["limit_m"] = None if r["d_m"] is None else round(float(crotch_z) + r["d_m"], 3)
        if r.get("head_xy") is not None:
            r["head_rel"] = [round(r["head_xy"][0] - float(self.base[0]), 4), round(r["head_xy"][1] - float(self.base[1]), 4)]
        return r

    def meta(self):
        return {"base": [round(float(v), 4) for v in self.base], "u_min": -U_HALF_M, "u_max": U_HALF_M,
                "z_min": self.zmin, "z_max": self.zmax, "width": self.w, "height": self.h, "azimuths": AZIMUTHS}

    def points3d(self):
        """The cloud up to Z3D_M for the 3D view: uint32 n, then n x 3 float32 (m, relative to the trunk
        base axis, z up), then n x 3 uint8 colours."""
        m = self.full[:, 2] <= Z3D_M
        xyz, rgb = self.full[m], self.full_rgb[m]
        if len(xyz) > MAX_3D_POINTS:
            k = np.random.default_rng(0).choice(len(xyz), MAX_3D_POINTS, replace=False); xyz, rgb = xyz[k], rgb[k]
        rel = (xyz - [self.base[0], self.base[1], 0.0]).astype(np.float32)
        col = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        return np.uint32(len(rel)).tobytes() + rel.tobytes() + col.tobytes()

    def skeleton3d(self):
        """Stage-6 skeleton for the 3D view: segments [x1, y1, z1, x2, y2, z2, cls] relative to the base
        axis; cls 0 = trunk, k = k-th counted scaffold (with all its wood), -1 = other wood."""
        f = tree_dir(self.tree) / "06_qsm_graph.json"
        if not f.exists():
            return {"segments": [], "n_scaffolds": None, "crotch_m": None}
        g = json.loads(f.read_text())
        nodes = g["nodes"]; par = [n["parent"] for n in nodes]
        kids = [[] for _ in nodes]
        for c, p in enumerate(par):
            if p >= 0:
                kids[p].append(c)
        cls = [0 if n["order"] == 0 else -1 for n in nodes]
        for k, sc in enumerate(g["scaffolds"]):
            stack = [sc["node"]]
            while stack:
                n = stack.pop(); cls[n] = k + 1; stack.extend(kids[n])
        b = [self.base[0], self.base[1], 0.0]
        seg = [[round(nodes[p]["xyz"][j] - b[j], 4) for j in range(3)] + [round(nodes[c]["xyz"][j] - b[j], 4) for j in range(3)]
               + [cls[c]] for c, p in enumerate(par) if p >= 0 and min(nodes[c]["xyz"][2], nodes[p]["xyz"][2]) <= Z3D_M]
        return {"segments": seg, "n_scaffolds": g["n_scaffolds"], "crotch_m": g["crotch_height_m"]}

    def panel(self, az, grey):
        key = (az, grey)
        if key not in self.png:
            a = np.radians(az)
            dx, dy = self.xyz[:, 0] - self.base[0], self.xyz[:, 1] - self.base[1]
            u = dx * np.cos(a) + dy * np.sin(a)
            d = -dx * np.sin(a) + dy * np.cos(a)
            img = np.full((self.h, self.w, 3), 255, np.uint8)
            px = ((u + U_HALF_M) * PX_PER_M).astype(int)
            py = ((self.zmax - self.xyz[:, 2]) * PX_PER_M).astype(int)
            col = np.full((len(u), 3), 110, np.uint8) if grey else (np.clip(self.rgb, 0, 1) * 255).astype(np.uint8)
            o = np.argsort(d)                                # far first, near points overwrite
            px, py, col = px[o], py[o], col[o]
            for ox in range(self.splat):
                for oy in range(self.splat):
                    x, y = px + ox, py + oy
                    ok = (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h)
                    img[y[ok], x[ok]] = col[ok]
            buf = io.BytesIO(); Image.fromarray(img).save(buf, "PNG")
            self.png[key] = buf.getvalue()
        return self.png[key]


# ---------------------------------------------------------------- server
class App:
    def __init__(self, trees, zmax):
        self.trees, self.zmax = trees, zmax
        self.labels = load_labels()
        self.views, self.lock = {}, threading.Lock()
        self.start = 0
        self.relabel = False      # --trees given: enter walks through every listed tree (relabelling)

    def view(self, t):
        with self.lock:
            if t not in self.views:
                if len(self.views) > 6:                      # keep memory small
                    self.views.pop(next(iter(self.views)))
                self.views[t] = TreeView(t, self.zmax)
            return self.views[t]

    def save(self, t, body):
        v = self.view(t)
        rec = {"unsure": bool(body.get("unsure")), "no_crotch": bool(body.get("no_crotch")),
               "reject": bool(body.get("reject")),
               "near_split": bool(body.get("near_split")),
               "n_scaffolds": body.get("n_scaffolds"), "n_scaffolds_alt": body.get("n_scaffolds_alt"),
               "low_quality": bool(body.get("low_quality")), "definition": "2.1", "date": datetime.date.today().isoformat()}
        ln = body.get("line")
        if rec["no_crotch"] or not ln:
            if not (rec["no_crotch"] or rec["reject"]):
                raise ValueError("a line is needed unless the tree is rejected or has no clear crotch")
            rec["crotch_m"] = None
        else:
            rec.update(line_fields(int(ln["azimuth_deg"]), tuple(ln["p1"]), tuple(ln["p2"]), v.base))
            dm = v.diameter(rec["crotch_m"])
            rec["trunk_d_m"] = dm["d_m"]; rec["limit_r_m"] = dm.get("r_m"); rec["min_width_m"] = dm.get("min_width_m")
        with self.lock:
            self.labels[t] = rec
            save_labels(self.labels)
        print(f"saved {t}: crotch {rec['crotch_m']}, scaffolds {rec['n_scaffolds']}{', REJECT' if rec['reject'] else ''}"
              f"{', unsure' if rec['unsure'] else ''}", flush=True)
        return rec


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):                           # quiet
            pass

        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)

        def js(self, obj, code=200):
            self.send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            p = [unquote(x) for x in urlparse(self.path).path.strip("/").split("/") if x]
            try:
                if not p:
                    self.send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif p == ["api", "trees"]:
                    self.js({"trees": app.trees, "start": app.start, "labels": {t: app.labels[t] for t in app.trees if t in app.labels},
                             "height_rule": HEIGHT_RULE, "labels_file": str(OUT), "relabel": app.relabel})
                elif len(p) == 4 and p[:2] == ["api", "tree"] and p[3] == "meta":
                    self.js(app.view(p[2]).meta())
                elif len(p) == 4 and p[:2] == ["api", "tree"] and p[3] == "estimates":
                    v = app.view(p[2])
                    if v.est is None:
                        v.est = estimates(p[2], v.full)
                    self.js(v.est)
                elif len(p) == 4 and p[:2] == ["api", "tree"] and p[3] == "points3d.bin":
                    self.send(200, app.view(p[2]).points3d(), "application/octet-stream")
                elif len(p) == 5 and p[:2] == ["api", "tree"] and p[3] == "diameter":
                    self.js(app.view(p[2]).diameter(float(p[4])))
                elif len(p) == 4 and p[:2] == ["api", "tree"] and p[3] == "skeleton3d":
                    self.js(app.view(p[2]).skeleton3d())
                elif len(p) == 5 and p[:2] == ["api", "tree"] and p[3] == "panel":
                    name = p[4].removesuffix(".png"); grey = name.endswith("g")
                    self.send(200, app.view(p[2]).panel(int(name.rstrip("g")), grey), "image/png")
                else:
                    self.js({"error": "not found"}, 404)
            except Exception as e:
                print("error:", self.path, repr(e), flush=True)
                self.js({"error": repr(e)}, 500)

        def do_POST(self):
            p = [unquote(x) for x in urlparse(self.path).path.strip("/").split("/") if x]
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if len(p) == 3 and p[:2] == ["api", "label"] and p[2] in app.trees:
                    self.js(app.save(p[2], body))
                else:
                    self.js({"error": "not found"}, 404)
            except Exception as e:
                print("error:", self.path, repr(e), flush=True)
                self.js({"error": repr(e)}, 500)
    return H


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Crotch labels</title>
<style>
  :root { --bg:#f6f6f4; --fg:#1d1d1b; --muted:#6b6b66; --line:#111; --band:rgba(0,0,0,.14); --accent:#2e86ab; --card:#fff; }
  body { margin:0; font:14px/1.4 system-ui, sans-serif; background:var(--bg); color:var(--fg); }
  header { position:sticky; top:0; background:var(--bg); padding:10px 16px; border-bottom:1px solid #ddd; z-index:2; }
  h1 { font-size:18px; margin:0 12px 0 0; display:inline; }
  .state { font-weight:600; } .muted { color:var(--muted); }
  .bar { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-top:8px; }
  button { font:inherit; padding:4px 10px; border:1px solid #bbb; background:var(--card); border-radius:6px; cursor:pointer; }
  button.on { background:var(--fg); color:#fff; border-color:var(--fg); }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  #panels { display:flex; gap:8px; padding:12px 16px; overflow-x:auto; }
  .panel { position:relative; flex:0 0 auto; background:#fff; border:1px solid #ddd; }
  .panel .title { position:absolute; top:4px; left:6px; font-size:12px; color:var(--muted); background:rgba(255,255,255,.8); padding:0 4px; }
  .panel img { display:block; user-select:none; -webkit-user-drag:none; }
  .panel svg { position:absolute; inset:0; width:100%; height:100%; cursor:crosshair; }
  button.on kbd, button.primary kbd { background:transparent; color:inherit; border-color:rgba(255,255,255,.6); }
  kbd { border:1px solid #bbb; border-bottom-width:2px; border-radius:4px; padding:0 4px; font-size:12px; background:#fff; }
  #log { font-size:12px; color:var(--muted); margin-left:8px; }
  #view3d { display:none; position:relative; margin:0 16px 16px; height:58vh; background:#fff; border:1px solid #ddd; }
  #view3d canvas { display:block; width:100%; height:100%; }
  #v3dhint { position:absolute; left:8px; top:6px; font-size:12px; color:var(--muted); background:rgba(255,255,255,.85); padding:2px 6px; pointer-events:none; }
</style></head><body>
<header>
  <h1 id="tree">…</h1><span id="progress" class="muted"></span>
  <select id="jump" title="jump to any tree (✓ = labelled, ✓✓ = labelled with the limit line)" style="margin-left:12px"></select>
  <div class="state" id="state"></div>
  <div class="muted" style="font-size:12px">Crotch C = where the first limb starts to leave (line's low end) · D = trunk width 30–10 cm below C (bracket) ·
    <b style="color:#e07000">limit = half-circle of radius R = max(D, 15 cm)</b> around the trunk head · a limb is a scaffold if it separates from the rest <b>inside the limit</b> (any direction) and is
    <b>≥ max(D/3, 5 cm)</b> wide there (orange bar) · two limbs still joined at the limit = one scaffold · details: reviews/README.md</div>
  <div class="bar">
    <span class="muted">scaffolds:</span>
    <span id="scaf"></span>
    <span class="muted">or:</span><span id="scafalt"></span>
    <button id="lowq" title="too few points to separate the limbs: left out of tuning and scoring">low quality <kbd>q</kbd></button>
    <button id="near" title="a limb divides close to the one-trunk-diameter limit: the count could go either way">splits close to the limit <kbd>d</kbd></button>
    <button id="unsure">unsure <kbd>u</kbd></button>
    <button id="nocrotch">no clear crotch <kbd>x</kbd></button>
    <button id="flat" title="after one click: a flat line at that height">flat line <kbd>f</kbd></button>
    <button id="clear">clear line <kbd>r</kbd></button>
    <button id="reject" title="not a tree / unusable">reject <kbd>j</kbd></button>
    <button id="grey">grey <kbd>c</kbd></button>
    <button id="est">estimates <kbd>h</kbd></button>
    <button id="b3d" title="3D view of the tree to rotate">3D <kbd>v</kbd></button>
    <button id="bskel" title="in 3D: the pipeline's skeleton, coloured by counted scaffold">skeleton <kbd>k</kbd></button>
    <button id="smaller">− <kbd>-</kbd></button><button id="bigger">+ <kbd>+</kbd></button>
    <button id="back">back <kbd>b</kbd></button>
    <button id="skip">skip <kbd>s</kbd></button>
    <button id="save" class="primary">save + next <kbd>enter</kbd></button>
    <span id="log"></span>
  </div>
</header>
<div id="panels"></div>
<div id="view3d"><div id="v3dhint">3D: drag to rotate, right-drag to pan, wheel to zoom ·
  black disc = your crotch height · <b style="color:#e07000">orange dome = limit R</b> · <b>k</b> skeleton by scaffold (brown trunk, one colour per counted scaffold, grey other wood)</div></div>
<script>
const ESTC = {"fork (ours, 06)":"#d1495b","separation (cloud)":"#2e86ab","widening (cloud)":"#3aa66b","hybrid crotch":"#7b5ea7"};
let relabel=false, trees=[], labels={}, i=0, meta=null, S=null, est=null, scale=1.0, show3d=false, showSkel=false;
window.addEventListener("resize", ()=>{ if(meta){ build(); render(); } });
const $ = id => document.getElementById(id);
function fresh(t){ const L=labels[t]||{}; return {pts: L.line?[L.line.p1,L.line.p2]:[], panel: L.line?L.line.azimuth_deg:null,
  unsure:!!L.unsure, no_crotch:!!L.no_crotch, reject:!!L.reject, near_split:!!L.near_split, n_scaffolds:(L.n_scaffolds??null),
  n_alt:(L.n_scaffolds_alt??null), low_quality:!!L.low_quality, altMode:false, D:null, dFor:null, grey:false, showEst:false}; }
function lim3d(){ return (S.D && S.D.r_m) ? {r:S.D.r_m, z:S.D.crotch_m, xy:S.D.head_rel||[0,0]} : null; }
function crotchZ(){ return S.pts.length===2 ? Math.min(S.pts[0][1],S.pts[1][1]) : (S.pts.length===1 ? S.pts[0][1] : null); }   // one click: preview
async function ensureD(){                                  // measure D under the current crotch (once per height)
  const c=crotchZ(); if(c===null){ S.D=null; S.dFor=null; return; }
  const key=c.toFixed(3); if(S.dFor===key) return; S.dFor=key; const t=trees[i];
  const r=await (await fetch(`/api/tree/${t}/diameter/${key}`)).json();
  if(trees[i]!==t || S.dFor!==key) return; S.D=r; render();
}
function log(m){ $("log").textContent=m; }
async function init(){
  const r = await (await fetch("/api/trees")).json(); trees=r.trees; labels=r.labels; relabel=!!r.relabel;
  const sc=$("scaf"); for(let k=1;k<=9;k++){ const b=document.createElement("button"); b.textContent=k; b.onclick=()=>setScaf(k); sc.appendChild(b); }
  const z=document.createElement("button"); z.textContent="?"; z.title="clear (0)"; z.onclick=()=>setScaf(null); sc.appendChild(z);
  const sa=$("scafalt"); for(let k=1;k<=9;k++){ const b=document.createElement("button"); b.textContent=k; b.onclick=()=>{S.n_alt=(S.n_alt===k?null:k); render();}; sa.appendChild(b); }
  await load(r.start||0);
}
function fillJump(){
  const J=$("jump"); J.innerHTML="";
  trees.forEach((t,k)=>{ const o=document.createElement("option"); o.value=k;
    const L=labels[t]; o.textContent=(L?(L.reject?"✗ ":(isV2(t)?"✓✓ ":"✓ ")):"· ")+t; J.appendChild(o); });
  J.value=i;
}
async function load(k){
  i=Math.max(0,Math.min(k,trees.length-1)); const t=trees[i]; S=fresh(t); est=null;
  $("tree").textContent=t; fillJump(); log("loading…");
  meta = await (await fetch(`/api/tree/${t}/meta`)).json();
  build(); render(); log("");
  if(show3d && window.V3D) V3D.load(t, label3d(), lim3d());
}
function label3d(){                                       // the drawn line in the tree frame (relative to the base axis)
  if(S.pts.length!==2 || S.panel===null) return null;
  const a=S.panel*Math.PI/180;
  return S.pts.map(([u,z])=>[u*Math.cos(a), u*Math.sin(a), z]);
}
function toggle3d(){
  show3d=!show3d; $("view3d").style.display=show3d?"block":"none"; $("b3d").classList.toggle("on",show3d);
  build(); render();
  if(show3d){ if(!window.V3D){ log("3D viewer still loading (needs internet for three.js)…"); return; } V3D.load(trees[i], label3d(), lim3d()); V3D.skeleton(showSkel); }
}
function toggleSkel(){ showSkel=!showSkel; $("bskel").classList.toggle("on",showSkel); if(show3d && window.V3D) V3D.skeleton(showSkel); }
function u2x(u){ return (u-meta.u_min)/(meta.u_max-meta.u_min)*meta.width; }
function z2y(z){ return (meta.z_max-z)/(meta.z_max-meta.z_min)*meta.height; }
function build(){
  const P=$("panels"); P.innerHTML=""; const t=trees[i];
  for(const az of meta.azimuths){
    const d=document.createElement("div"); d.className="panel"; d.dataset.az=az;
    const fitH=Math.max(260, (window.innerHeight-document.querySelector("header").offsetHeight-40)*(show3d?0.38:1));
    const fitW=(window.innerWidth-90)/meta.azimuths.length;
    d.style.width=(Math.min(fitW, fitH*meta.width/meta.height)*scale)+"px";
    const img=document.createElement("img"); img.src=`/api/tree/${t}/panel/${az}${S.grey?"g":""}.png`; img.style.width="100%"; img.draggable=false;
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg"); svg.setAttribute("viewBox",`0 0 ${meta.width} ${meta.height}`);
    svg.setAttribute("preserveAspectRatio","none");
    svg.addEventListener("click", ev=>click(ev, az, svg));
    const ttl=document.createElement("div"); ttl.className="title"; ttl.textContent=az+"°";
    d.append(img, svg, ttl); P.appendChild(d);
  }
}
function click(ev, az, svg){
  const r=svg.getBoundingClientRect();
  const x=(ev.clientX-r.left)/r.width*meta.width, y=(ev.clientY-r.top)/r.height*meta.height;
  const u=meta.u_min + x/meta.width*(meta.u_max-meta.u_min), z=meta.z_max - y/meta.height*(meta.z_max-meta.z_min);
  if(S.pts.length!==1 || S.panel!==az){ S.pts=[]; S.panel=az; }
  S.pts.push([+u.toFixed(4), +z.toFixed(4)]); S.no_crotch=false;
  log(`point ${S.pts.length}: ${az}°, u=${u.toFixed(2)} m, z=${z.toFixed(2)} m`); render();
}
function render(){
  const t=trees[i], done=trees.filter(x=>labels[x]).length;
  $("progress").textContent=`  ${i+1}/${trees.length} · labelled ${done}` + (labels[t]?" · (already labelled: editing)":"");
  let st;
  if(S.reject && S.pts.length!==2) st="REJECT (not a tree / unusable)";
  else if(S.no_crotch) st="NO CLEAR CROTCH";
  else if(S.pts.length===2){ const lo=Math.min(S.pts[0][1],S.pts[1][1]), hi=Math.max(S.pts[0][1],S.pts[1][1]);
    st=`line ${lo.toFixed(2)}–${hi.toFixed(2)} m → crotch ${lo.toFixed(2)} m (low end)`; }
  else if(S.pts.length===1) st=`point at ${S.pts[0][1].toFixed(2)} m: f / enter = flat line there, or click a second point for a tilted line`;
  else st="click two points: the line where the trunk ends";
  ensureD();
  let dtxt="";
  if(S.D){ dtxt = S.D.d_m===null ? "   ·   D: not measurable ("+S.D.reason+")"
      : `   ·   D = ${(S.D.d_m*100).toFixed(0)} cm → limit R ${(S.D.r_m*100).toFixed(0)} cm` + (S.D.r_m>S.D.d_m?" (15 cm floor)":"")
        + `, min width ${(S.D.min_width_m*100).toFixed(0)} cm` + (S.D.suspect?`  ⚠ ${S.D.reason}`:""); }
  $("state").textContent = st + dtxt + `   ·   scaffolds: ${S.n_scaffolds??"?"}` + (S.n_alt?` or ${S.n_alt}`:"") + (S.altMode?" (type the second count…)":"")
    + (S.near_split?" (a division close to the limit)":"") + (S.low_quality?"   ·   LOW QUALITY":"") + (S.unsure?"   ·   UNSURE":"");
  $("lowq").classList.toggle("on",S.low_quality);
  [...$("scafalt").children].forEach((b,k)=>b.classList.toggle("on", S.n_alt===k+1));
  $("near").classList.toggle("on",S.near_split); $("reject").classList.toggle("on",S.reject);
  if(S.reject) $("state").textContent += "   ·   REJECT";
  $("unsure").classList.toggle("on",S.unsure); $("nocrotch").classList.toggle("on",S.no_crotch);
  $("grey").classList.toggle("on",S.grey); $("est").classList.toggle("on",S.showEst);
  [...$("scaf").children].forEach((b,k)=>b.classList.toggle("on", (k<9 && S.n_scaffolds===k+1)));
  for(const d of document.querySelectorAll(".panel")){
    const az=+d.dataset.az, svg=d.querySelector("svg"); svg.innerHTML="";
    const ns="http://www.w3.org/2000/svg", el=(n,a)=>{const e=document.createElementNS(ns,n); for(const k in a) e.setAttribute(k,a[k]); svg.appendChild(e); return e;};
    for(let z=Math.ceil(meta.z_min*2)/2; z<=meta.z_max; z+=0.5){ el("line",{x1:0,x2:meta.width,y1:z2y(z),y2:z2y(z),stroke:"#000","stroke-opacity":.12});
      el("text",{x:6,y:z2y(z)-5,"font-size":24,fill:"#888"}).textContent=z.toFixed(1)+" m"; }
    el("line",{x1:u2x(0),x2:u2x(0),y1:0,y2:meta.height,stroke:"#000","stroke-opacity":.08});
    if(S.showEst && est) for(const [n,z] of Object.entries(est)){ el("line",{x1:0,x2:meta.width,y1:z2y(z),y2:z2y(z),stroke:ESTC[n]||"#999","stroke-width":2,"stroke-opacity":.8});
      if(az===meta.azimuths[meta.azimuths.length-1]) el("text",{x:meta.width-6,y:z2y(z)-4,"text-anchor":"end","font-size":20,fill:ESTC[n]||"#999"}).textContent=`${n} ${(+z).toFixed(2)}`; }
    if(S.D && S.D.d_m!==null && S.pts.length>=1){            // limit line C + D, the D bracket, the D/3 bar
      const a=az*Math.PI/180, O="#e07000", D=S.D.d_m, R=S.D.r_m, W=S.D.min_width_m, C=S.D.crotch_m;
      const uc=S.D.centre_rel?S.D.centre_rel[0]*Math.cos(a)+S.D.centre_rel[1]*Math.sin(a):0;
      const uh=S.D.head_rel?S.D.head_rel[0]*Math.cos(a)+S.D.head_rel[1]*Math.sin(a):uc;
      const rx=u2x(uh+R)-u2x(uh), ry=z2y(C)-z2y(C+R);          // the limit: half-circle of radius R around the trunk head
      el("path",{d:`M ${u2x(uh-R)} ${z2y(C)} A ${rx} ${ry} 0 0 1 ${u2x(uh+R)} ${z2y(C)}`,fill:O,"fill-opacity":.07,stroke:O,"stroke-width":3,"stroke-dasharray":"14 8"});
      el("text",{x:u2x(uh+R)+6,y:z2y(C+R*0.7),"font-size":20,fill:O,"font-weight":"bold"}).textContent=`R ${(R*100).toFixed(0)} cm`;
      el("line",{x1:u2x(uh-W/2),x2:u2x(uh+W/2),y1:z2y(C+R)-8,y2:z2y(C+R)-8,stroke:O,"stroke-width":9});
      el("text",{x:u2x(uh-W/2)-6,y:z2y(C+R)-2,"text-anchor":"end","font-size":18,fill:O}).textContent=`min ${(W*100).toFixed(0)} cm`;
      const y=z2y(C-0.20), t=8;
      el("line",{x1:u2x(uc-D/2),x2:u2x(uc+D/2),y1:y,y2:y,stroke:O,"stroke-width":3});
      for(const e of [uc-D/2,uc+D/2]) el("line",{x1:u2x(e),x2:u2x(e),y1:y-t,y2:y+t,stroke:O,"stroke-width":3});
      el("text",{x:u2x(uc+D/2)+6,y:y+7,"font-size":18,fill:O}).textContent=`D ${(D*100).toFixed(0)} cm`;
    }
    if(S.pts.length && az===S.panel){
      if(S.pts.length===2) el("line",{x1:u2x(S.pts[0][0]),y1:z2y(S.pts[0][1]),x2:u2x(S.pts[1][0]),y2:z2y(S.pts[1][1]),stroke:"#111","stroke-width":4,"stroke-dasharray":S.unsure?"10 6":""});
      for(const p of S.pts) el("circle",{cx:u2x(p[0]),cy:z2y(p[1]),r:7,fill:"#111"});
    } else if(S.pts.length===2){ const lo=Math.min(S.pts[0][1],S.pts[1][1]), hi=Math.max(S.pts[0][1],S.pts[1][1]);
      el("rect",{x:0,width:meta.width,y:z2y(hi),height:Math.max(3,z2y(lo)-z2y(hi)),fill:"#000","fill-opacity":.14}); }
  }
}
function setScaf(k){ S.n_scaffolds=k; render(); }
const _render=render; render=function(){ _render(); if(show3d && window.V3D) V3D.setLabel(label3d(), lim3d()); };
async function save(){
  const t=trees[i];
  if(S.pts.length===1) makeFlat();                       // one click + enter = flat line
  const hasLine = !S.no_crotch && S.pts.length===2;
  if(!hasLine && !S.no_crotch && !S.reject){ log("no line yet: click once (+ f/enter) or twice, x = no clear crotch, j = reject, s = skip"); return false; }
  const body={unsure:S.unsure, no_crotch:S.no_crotch, reject:S.reject, n_scaffolds:S.n_scaffolds, near_split:S.near_split,
              n_scaffolds_alt:S.n_alt, low_quality:S.low_quality,
              line: hasLine?{azimuth_deg:S.panel, p1:S.pts[0], p2:S.pts[1]}:null};
  const r=await fetch(`/api/label/${t}`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(!r.ok){ log("save FAILED: "+(await r.text())); return false; }
  labels[t]=await r.json(); fillJump(); log(`saved ${t}`); return true;
}
function makeFlat(){ if(S.pts.length!==1) return; const [u,z]=S.pts[0];
  S.pts=[[+(u-0.15).toFixed(4), z], [+(u+0.15).toFixed(4), z]]; render(); }
const isV2=t=>!!labels[t] && (labels[t].definition===2 || labels[t].definition==="2.1" || "trunk_d_m" in labels[t]);
const doneNow=new Set();                                   // trees saved in this session
async function next(){                                      // save, then the next tree not yet done in this session
  if(!(await save())) return; doneNow.add(trees[i]);        // (unlabelled or labelled before: relabelling works too)
  const todo=t=>!doneNow.has(t) && (relabel ? !isV2(t) : !labels[t]);   // --trees: not yet done by definition 2; else unlabelled
  let k=trees.findIndex((t,j)=>j>i && todo(t)); if(k<0) k=trees.findIndex(todo);
  if(k<0){ render(); log("every tree in this list saved in this session — fix any from the menu, or close the page"); } else load(k); }
async function toggleEst(){ S.showEst=!S.showEst; if(S.showEst && !est){ log("computing estimates…"); est=await (await fetch(`/api/tree/${trees[i]}/estimates`)).json(); log(""); } render(); }
$("save").onclick=next; $("flat").onclick=makeFlat; $("jump").onchange=ev=>load(+ev.target.value);
$("reject").onclick=()=>{S.reject=!S.reject; render();}; $("skip").onclick=()=>load(i+1); $("back").onclick=()=>load(i-1);
$("unsure").onclick=()=>{S.unsure=!S.unsure; render();}; $("near").onclick=()=>{S.near_split=!S.near_split; render();}; $("nocrotch").onclick=()=>{S.no_crotch=!S.no_crotch; if(S.no_crotch) S.pts=[]; render();};
$("clear").onclick=()=>{S.pts=[]; render();}; $("lowq").onclick=()=>{S.low_quality=!S.low_quality; render();}; $("grey").onclick=()=>{S.grey=!S.grey; build(); render();};
$("est").onclick=toggleEst; $("b3d").onclick=toggle3d; $("bskel").onclick=toggleSkel; $("bigger").onclick=()=>{scale*=1.2; build(); render();}; $("smaller").onclick=()=>{scale/=1.2; build(); render();};
document.addEventListener("keydown", ev=>{
  if(ev.ctrlKey||ev.metaKey||ev.altKey||ev.target.tagName==="SELECT") return; const k=ev.key;
  if(k==="Enter"||k==="n") next(); else if(k==="s") load(i+1); else if(k==="b") load(i-1);
  else if(k==="f") makeFlat(); else if(k==="j") $("reject").click();
  else if(k==="u") $("unsure").click(); else if(k==="d") $("near").click(); else if(k==="x") $("nocrotch").click(); else if(k==="r") $("clear").click();
  else if(k==="c") $("grey").click(); else if(k==="h") toggleEst(); else if(k==="v") toggle3d(); else if(k==="k") toggleSkel(); else if(k==="+"||k==="=") $("bigger").click(); else if(k==="-") $("smaller").click();
  else if(k==="q") $("lowq").click(); else if(k==="o"){ S.altMode=!S.altMode; render(); }
  else if(S.altMode && k>="0"&&k<="9"){ S.n_alt=(k==="0"?null:+k); S.altMode=false; render(); }
  else if(k>="1"&&k<="9") setScaf(+k); else if(k==="0") setScaf(null); else return;
  ev.preventDefault();
});
init();
</script>
<script type="importmap">{"imports": {"three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
<script type="module">
// 3D view: the cloud in its own colours, your crotch as a disc (+ the drawn line), optional skeleton
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
const box = document.getElementById("view3d");
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio); renderer.setClearColor(0xffffff);
box.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.02, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
const P = (x, y, z) => new THREE.Vector3(x, z, -y);          // tree frame (z up) -> three.js (y up)
let limitDisc = null, cloud = null, skel = null, disc = null, line = null, tree = null, skelOn = false, crotchPipe = null;
function draw() { renderer.render(scene, camera); }
function resize() { const w = box.clientWidth, h = box.clientHeight; if (!w || !h) return;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); draw(); }
new ResizeObserver(resize).observe(box);
controls.addEventListener("change", draw);
(function loop() { requestAnimationFrame(loop); if (controls.update()) draw(); })();
function clear(o) { if (o) { scene.remove(o); o.traverse(c => { c.geometry?.dispose(); c.material?.dispose?.(); }); } }
async function load(t, lbl, limitZ) {
  tree = t; clear(cloud); clear(skel); skel = null;
  const buf = await (await fetch(`/api/tree/${t}/points3d.bin`)).arrayBuffer();
  if (t !== tree) return;
  const n = new Uint32Array(buf, 0, 1)[0];
  const xyz = new Float32Array(buf, 4, n * 3), rgb = new Uint8Array(buf, 4 + n * 12, n * 3);
  const pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  let zmax = 0;
  for (let k = 0; k < n; k++) {
    pos[3 * k] = xyz[3 * k]; pos[3 * k + 1] = xyz[3 * k + 2]; pos[3 * k + 2] = -xyz[3 * k + 1];
    col[3 * k] = rgb[3 * k] / 255; col[3 * k + 1] = rgb[3 * k + 1] / 255; col[3 * k + 2] = rgb[3 * k + 2] / 255;
    zmax = Math.max(zmax, xyz[3 * k + 2]);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  cloud = new THREE.Points(g, new THREE.PointsMaterial({ size: n > 100000 ? 0.008 : 0.014, vertexColors: true, sizeAttenuation: true }));
  scene.add(cloud);
  const h = Math.min(zmax, 3.5);
  controls.target.set(0, h * 0.42, 0);
  camera.position.set(h * 0.78, h * 0.55, h * 0.78);
  controls.update(); setLabel(lbl, limitZ); if (skelOn) await skeleton(true); resize(); draw();
}
function setLabel(lbl, limitZ) {
  clear(disc); clear(line); clear(limitDisc); disc = line = limitDisc = null;
  if (limitZ) {                                               // the limit: dome of radius R on the trunk head
    const L = limitZ, g = new THREE.SphereGeometry(L.r, 32, 12, 0, 2 * Math.PI, 0, Math.PI / 2);
    limitDisc = new THREE.Group();
    limitDisc.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0xe07000, transparent: true, opacity: 0.10, side: THREE.DoubleSide, depthWrite: false })));
    limitDisc.add(new THREE.LineSegments(new THREE.WireframeGeometry(g), new THREE.LineBasicMaterial({ color: 0xe07000, transparent: true, opacity: 0.6 })));
    limitDisc.position.copy(P(L.xy[0], L.xy[1], L.z)); scene.add(limitDisc);
  }
  if (lbl) {
    const z = Math.min(lbl[0][2], lbl[1][2]);                 // the standard trunk height: the line's low end
    disc = new THREE.Mesh(new THREE.CircleGeometry(0.7, 64), new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false }));
    disc.rotation.x = -Math.PI / 2; disc.position.set(0, z, 0); scene.add(disc);
    const a = P(...lbl[0]), b = P(...lbl[1]), len = a.distanceTo(b);
    line = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, Math.max(len, 0.01), 8), new THREE.MeshBasicMaterial({ color: 0x111111 }));
    line.position.copy(a.clone().add(b).multiplyScalar(0.5));
    line.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize()); scene.add(line);
  }
  draw();
}
const SCAF = [0x5b3a1e, 0x1f77b4, 0xff7f0e, 0x2ca02c, 0x9467bd, 0xd62728, 0x17becf, 0xbcbd22];
async function skeleton(on) {
  skelOn = on; clear(skel); skel = null; clear(crotchPipe); crotchPipe = null;
  if (on && tree) {
    const s = await (await fetch(`/api/tree/${tree}/skeleton3d`)).json();
    const pos = [], col = [], c = new THREE.Color();
    for (const [x1, y1, z1, x2, y2, z2, k] of s.segments) {
      pos.push(x1, z1, -y1, x2, z2, -y2);
      c.setHex(k < 0 ? 0x9a9a9a : SCAF[k % SCAF.length]); col.push(c.r, c.g, c.b, c.r, c.g, c.b);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    skel = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, depthTest: false }));
    skel.renderOrder = 2; scene.add(skel);
    document.getElementById("v3dhint").innerHTML = `3D: drag to rotate, right-drag to pan, wheel to zoom · black disc = your crotch height · <b style="color:#e07000">orange dome = limit R</b> · ` +
      `<b>skeleton</b>: pipeline counts <b>${s.n_scaffolds}</b> scaffolds (one colour each), brown trunk, grey other wood`;
  } else {
    document.getElementById("v3dhint").innerHTML = "3D: drag to rotate, right-drag to pan, wheel to zoom · black disc = your crotch height · <b style=\"color:#e07000\">orange dome = limit R</b> · <b>k</b> skeleton by scaffold";
  }
  draw();
}
window.V3D = { load, setLabel, skeleton };
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots", nargs="+")
    ap.add_argument("--trees", nargs="+")
    ap.add_argument("--n", type=int, default=40, help="trees to show (after the already labelled are removed)")
    ap.add_argument("--all-verdicts", action="store_true", help="not only usable trees")
    ap.add_argument("--redo", action="store_true", help="open at the first tree instead of the first unlabelled")
    ap.add_argument("--zmax", type=float, default=2.5, help="show the cloud up to this height (m)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    labels = load_labels()
    order = tree_list(args)
    if not args.trees:                                       # labelled ones (to fix) + the next N unlabelled
        todo = set([t for t in order if t not in labels][: args.n])
        order = [t for t in order if t in labels or t in todo]
    if not order:
        print("no trees"); return
    app = App(order, args.zmax)
    first = next((k for k, t in enumerate(order) if t not in labels), 0)
    app.start = 0 if args.redo else first
    app.relabel = bool(args.trees)
    if app.relabel and not args.redo:                       # relabelling: open at the first tree not yet done by definition 2
        app.start = next((k for k, t in enumerate(order) if not is_v2(labels.get(t))), 0)
    n_new = sum(t not in labels for t in order)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    print(f"{n_new} trees to label, {len(order) - n_new} already labelled (editable); labels -> {OUT}\nopen  http://127.0.0.1:{args.port}/  (Ctrl+C here to stop)",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print(f"\n{len(load_labels())} labels in {OUT}")


if __name__ == "__main__":
    main()
