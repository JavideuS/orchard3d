"""Hand-labelled check of the photo tree masks. You click a stratified sample of pixels as tree / not
tree in a browser; any mask (colour rule, ground parallax, SAM, ...) is then scored against the clicks.
Scoring a mask against the scan rewards masks that look like the scan; this does not.

    python evaluation/photo_label.py sample <photo_dir> [--plot MIR3] [--trees ...] [--per-photo 250] [--seed 0]
    python evaluation/photo_label.py serve [--plot MIR3] [--port 8765]        # then open http://127.0.0.1:8765
    python evaluation/photo_label.py score <photo_dir> [--plot MIR3] [--mask colour parallax sam <png dir> ...]

sample: per tree (default pipeline_paths.SHOWCASE_TREES) two photos, one against the sun (backlit: dark
  limbs, the parallax mask's weak case) and one with the sun behind the camera; among the photos within
  30 deg of each, the one with the least of the scored region taken by neighbouring trees. Pixels (at the
  masks' scale S) are drawn inside photo_compare's evaluation region, stratified so the disagreements get
  most of the clicks:
      P  in the parallax mask                                   35 %
      C  in the colour mask only                                20 %
      E  within EDGE_PX of either mask, in neither              15 %
      K  near the scan or a model silhouette, in no mask        15 %
      B  the rest of the region                                 15 %
  Each click stands for its stratum's area / clicks in it, so the estimates are unbiased for any mask,
  also masks made after the sample (SAM). Needs compare/views.csv (photo_compare.py) and masks/.
  Writes work/photos/<plot>/labels/: points.csv, photos.json, img/<photo>.jpg (full-resolution crop).
serve: a local page (127.0.0.1 only) showing each point blind, without any mask: a close-up, the branch
  around it and the whole tree. Keys 1 tree, 2 not tree, 3 unsure, Backspace back. Every click is
  appended to labels/labels.csv at once (latest answer per point wins), so you can stop any time.
score: weighted recall / precision / F1 of each mask with 95 % bootstrap intervals, overall, per tree and
  per lighting; unsure points are left out. Writes labels/score.csv.
"""
import argparse
import csv
import datetime as dt
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(ROOT / "pipeline"))
from pipeline_paths import SHOWCASE_TREES  # noqa: E402

S = 0.5                        # mask scale (as photo_compare / photo_segment)
EDGE_PX = 4                    # stratum E: band around the masks (px at S)
NEAR_PX = 3                    # stratum K: around the scan and model silhouettes (photo_compare.TOL)
SHARE = {"P": 0.35, "C": 0.20, "E": 0.15, "K": 0.15, "B": 0.15}
SUN_WINDOW = 30                # deg: candidates for "backlit" / "front-lit"
PAD = 200                      # full-res px around the region in the saved crop
LABELS = ("tree", "not", "unsure")
FIELDS = ["id", "photo", "tree", "light", "order", "x", "y", "cx", "cy", "stratum", "stratum_px", "stratum_n"]


def out_dir(plot):
    return ROOT / "work" / "photos" / plot / "labels"


# ---------------------------------------------------------------- sample

def sun_azimuth(lat, lon, t_utc):
    """Solar azimuth (deg from north, clockwise), NOAA approximation (~0.5 deg)."""
    doy = t_utc.timetuple().tm_yday; hour = t_utc.hour + t_utc.minute / 60 + t_utc.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    ha = math.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    lat = math.radians(lat)
    az = math.degrees(math.atan2(math.sin(ha), math.cos(ha) * math.sin(lat) - math.tan(decl) * math.cos(lat)))
    return (az + 180) % 360


def pick_photos(tree, views, meta, utc_offset):
    """(photo, light, angle to the sun) for the backlit and the front-lit view of one tree."""
    cand = []
    for r in views:
        if r["tree"] != tree or r["model"] != "scan" or r["flag"] == "check":
            continue
        m = meta[r["photo"]]
        t = dt.datetime.strptime(m["DateTimeOriginal"], "%Y:%m:%d %H:%M:%S") - dt.timedelta(hours=utc_offset)
        look = (float(r["bearing"]) + 180) % 360            # bearing = tree -> camera; the camera looks back
        rel = abs((look - sun_azimuth(m["GPSLatitude"], m["GPSLongitude"], t) + 180) % 360 - 180)
        cand.append((r["photo"], rel, float(r["excluded_share"])))
    out = []
    for light, target in (("backlit", 0), ("front-lit", 180)):
        near = [c for c in cand if abs(c[1] - target) <= SUN_WINDOW] or sorted(cand, key=lambda c: abs(c[1] - target))[:1]
        p, rel, _ = min(near, key=lambda c: (c[2], abs(c[1] - target)))
        out.append((p, light, rel))
    return out


def strata(par, col, region, near):
    from photo_compare import dilate
    either = par | col
    st = {"P": par, "C": col & ~par, "E": dilate(either, EDGE_PX) & ~either}
    st["K"] = dilate(near, NEAR_PX) & ~either & ~st["E"]
    st["B"] = ~(either | st["E"] | st["K"])
    return {k: v & region for k, v in st.items()}


def cmd_sample(a):
    import photo_compare as pc
    from photo_cameras import folder, load_poses, photo_camera
    from photo_pose import tree_mask
    from photo_trees import load_trees, read_meta
    od = out_dir(a.plot); (od / "img").mkdir(parents=True, exist_ok=True)
    if (od / "labels.csv").exists() and not a.force:
        sys.exit(f"{od / 'labels.csv'} exists: a new sample would orphan those clicks (--force to do it anyway)")
    pdir = ROOT / "work" / "photos" / a.plot
    poses = load_poses(a.plot); src = next(iter(poses.values()))["_source"]
    views = list(csv.DictReader(open(pdir / folder("compare", src) / "views.csv")))
    meta = {r["FileName"]: r for r in read_meta(a.photo_dir)}
    trees_all = load_trees(a.plot)
    rng = np.random.default_rng(a.seed)
    photos, points = [], []
    for t in a.trees:
        tree = pc.load_tree(t); neighbours = [v for k, v in trees_all.items() if k != t]
        for name, light, rel in pick_photos(t, views, meta, a.utc_offset):
            cam = photo_camera(meta[name], poses[name])
            full = Image.open(a.photo_dir / name).convert("RGB")
            par = np.asarray(Image.open(pdir / folder("masks", src) / (name[:-4] + ".png")), bool)
            col, _ = tree_mask(None, S, image=full)
            ev = pc.evaluation_region(cam, tree, neighbours, par.shape)
            st = strata(par, col, ev["region"], ev["allm"])
            ys, xs = np.where(ev["region"])
            x0, y0 = max(0, int(xs.min() / S) - PAD), max(0, int(ys.min() / S) - PAD)
            x1, y1 = min(full.width, int((xs.max() + 1) / S) + PAD), min(full.height, int((ys.max() + 1) / S) + PAD)
            img = name[:-4] + ".jpg"
            full.crop((x0, y0, x1, y1)).save(od / "img" / img, quality=92)
            photos.append({"photo": name, "tree": t, "light": light, "sun_angle": round(rel, 1), "img": img,
                           "crop": [x0, y0, x1, y1], "shape": list(par.shape)})
            mine = []
            for k, m in st.items():
                yx = np.argwhere(m); n = min(len(yx), round(a.per_photo * SHARE[k]))
                for y, x in yx[rng.choice(len(yx), n, replace=False)] if n else []:
                    mine.append({"photo": name, "tree": t, "light": light, "x": int(x), "y": int(y),
                                 "cx": int(x / S) - x0, "cy": int(y / S) - y0,
                                 "stratum": k, "stratum_px": int(m.sum()), "stratum_n": n})
            rng.shuffle(mine)
            for i, p in enumerate(mine):
                p.update(id=f"{name[:-6]}_{i:03d}", order=len(points) + i)
            points += mine
            print(f"{t} {light:9s} {name}  sun {rel:5.1f} deg  " + "  ".join(f"{k} {v.sum():7d}" for k, v in st.items()))
    with open(od / "points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(points)
    (od / "photos.json").write_text(json.dumps(photos, indent=1))
    print(f"{len(points)} points on {len(photos)} photos -> {od}")


# ---------------------------------------------------------------- serve

def read_points(od):
    return list(csv.DictReader(open(od / "points.csv")))


def read_labels(od):
    """Latest answer per point ('' = cleared)."""
    lab = {}
    if (od / "labels.csv").exists():
        for r in csv.DictReader(open(od / "labels.csv")):
            lab[r["id"]] = r["label"]
    return {k: v for k, v in lab.items() if v}


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Tree or not</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#1b1b1d;color:#e6e6e6;font:15px/1.4 system-ui,sans-serif}
header{padding:12px 18px 6px}
h1{font-size:17px;margin:0 0 4px}
.help{color:#a8a8a8;font-size:13px;max-width:1450px}
.bar{height:4px;background:#333;margin:8px 18px 0}.bar div{height:4px;background:#e6e6e6;width:0}
#prog{padding:6px 18px;color:#a8a8a8;font-size:13px}
main{display:flex;gap:14px;padding:4px 18px;flex-wrap:wrap}
figure{margin:0}figcaption{font-size:12px;color:#8c8c8c;margin-top:4px}
canvas{display:block;background:#000;width:480px;height:480px}
.keys{display:flex;gap:10px;padding:12px 18px;align-items:center}
button{font:inherit;padding:10px 20px;border-radius:6px;border:1px solid #555;background:#2a2a2d;color:#eee;cursor:pointer}
button:hover{background:#353539}
kbd{font:12px ui-monospace,monospace;border:1px solid #666;border-radius:3px;padding:0 4px;margin-right:6px}
#last{color:#a8a8a8;font-size:13px;margin-left:12px}
#done{display:none;padding:40px 18px;font-size:18px}
</style></head><body>
<header><h1>Is the pixel in the box part of a tree?</h1>
<div class="help">Tree = trunk, branch, twig, bark with lichen, of any tree. Not tree = grass, weeds, soil, road,
shadows on the ground, posts, pipes, wires, sky. The box is one mask pixel (2&times;2 photo pixels). If the box sits
on an edge and you can't tell, press 3: unsure points are left out of the score.</div></header>
<div class="bar"><div id="fill"></div></div>
<div id="prog"></div>
<main id="views">
<figure><canvas id="zoom" width="480" height="480"></canvas><figcaption>Close-up (5&times;)</figcaption></figure>
<figure><canvas id="mid" width="480" height="480"></canvas><figcaption>Around it (1&times;, the dashed square is the close-up)</figcaption></figure>
<figure><canvas id="whole" width="480" height="480"></canvas><figcaption>Whole tree (the square is the middle view)</figcaption></figure>
</main>
<div class="keys">
<button data-l="tree"><kbd>1</kbd>Tree</button>
<button data-l="not"><kbd>2</kbd>Not tree</button>
<button data-l="unsure"><kbd>3</kbd>Unsure</button>
<button id="back"><kbd>&#9003;</kbd>Back</button>
<span id="last"></span>
<span id="hint" style="color:#8c8c8c;font-size:12px;margin-left:auto">hold <kbd>H</kbd> to hide the markers &middot; <kbd>S</kbd> smooth/sharp close-up</span>
</div>
<div id="done">All points are labelled. Run <code>photo_label.py score</code>. You can still go back with &#9003;.</div>
<script>
const Z = 96, M = 480;                    // close-up and middle windows, in photo pixels
let D, P, cur = 0, smooth = false, hide = false; const imgs = {};
const NAME = {tree: "tree", not: "not tree", unsure: "unsure"};
fetch("/data").then(r => r.json()).then(d => {
  D = d; P = d.points; cur = P.findIndex(p => !p.label); if (cur < 0) cur = P.length; show();
});
function image(photo) {
  if (!imgs[photo]) { const im = new Image(); im.src = "/img/" + encodeURIComponent(D.photos[photo].img); imgs[photo] = im; }
  return imgs[photo];
}
function ring(c, x, y, w, h, dash) {      // two-tone outline: visible on bark and on sky
  c.setLineDash(dash || []); c.lineWidth = 3; c.strokeStyle = "rgba(0,0,0,.85)"; c.strokeRect(x, y, w, h);
  c.lineWidth = 1.2; c.strokeStyle = "#fff"; c.strokeRect(x, y, w, h); c.setLineDash([]);
}
function ticks(c, x, y, s, gap, len) {    // four ticks pointing at a square, leaving it uncovered
  const cx = x + s / 2, cy = y + s / 2, r = s / 2 + gap;
  for (const [lw, col] of [[3, "rgba(0,0,0,.85)"], [1.2, "#fff"]]) {
    c.lineWidth = lw; c.strokeStyle = col; c.beginPath();
    c.moveTo(cx - r - len, cy); c.lineTo(cx - r, cy); c.moveTo(cx + r, cy); c.lineTo(cx + r + len, cy);
    c.moveTo(cx, cy - r - len); c.lineTo(cx, cy - r); c.moveTo(cx, cy + r); c.lineTo(cx, cy + r + len); c.stroke();
  }
}
function show() {
  const n = P.length, done = P.filter(p => p.label).length;
  document.getElementById("fill").style.width = (100 * done / n) + "%";
  document.getElementById("done").style.display = cur >= n ? "block" : "none";
  document.getElementById("views").style.visibility = cur >= n ? "hidden" : "visible";
  const prev = P[cur - 1];
  document.getElementById("last").textContent = prev && prev.label ? "previous: " + NAME[prev.label] : "";
  if (cur >= n) { document.getElementById("prog").textContent = done + " of " + n + " labelled"; return; }
  const p = P[cur], ph = D.photos[p.photo], im = image(p.photo);
  const onPhoto = P.filter(q => q.photo === p.photo), k = onPhoto.indexOf(p) + 1;
  const pi = Object.keys(D.photos).indexOf(p.photo) + 1, np = Object.keys(D.photos).length;
  document.getElementById("prog").textContent =
    `Photo ${pi} of ${np} (${ph.tree.replace("MIR3_", "")}, ${ph.light}) · point ${k} of ${onPhoto.length} · ${done} of ${n} labelled in all`;
  const nxt = P.slice(cur).find(q => q.photo !== p.photo); if (nxt) image(nxt.photo);
  if (!im.complete) { im.onload = show; return; }
  const cx = +p.cx + 1, cy = +p.cy + 1;   // centre of the 2x2 block
  // close-up
  let c = document.getElementById("zoom").getContext("2d"); c.imageSmoothingEnabled = smooth;
  const s = 480 / Z; c.fillStyle = "#000"; c.fillRect(0, 0, 480, 480);
  c.drawImage(im, cx - Z / 2, cy - Z / 2, Z, Z, 0, 0, 480, 480);
  if (!hide) { const b = 2 * s; ring(c, 240 - b / 2 - 1, 240 - b / 2 - 1, b + 2, b + 2); ticks(c, 240 - b / 2, 240 - b / 2, b, 8, 22); }
  // middle
  c = document.getElementById("mid").getContext("2d"); c.imageSmoothingEnabled = true;
  c.fillStyle = "#000"; c.fillRect(0, 0, 480, 480);
  c.drawImage(im, cx - M / 2, cy - M / 2, M, M, 0, 0, 480, 480);
  if (!hide) { ticks(c, 238, 238, 4, 6, 16); ring(c, 240 - Z / 2, 240 - Z / 2, Z, Z, [4, 4]); }
  // whole
  c = document.getElementById("whole").getContext("2d"); c.fillStyle = "#000"; c.fillRect(0, 0, 480, 480);
  const f = Math.min(480 / im.width, 480 / im.height), ox = (480 - im.width * f) / 2, oy = (480 - im.height * f) / 2;
  c.imageSmoothingEnabled = true; c.drawImage(im, ox, oy, im.width * f, im.height * f);
  if (!hide) { const w = Math.max(M * f, 8); ring(c, ox + cx * f - w / 2, oy + cy * f - w / 2, w, w); ticks(c, ox + cx * f - 2, oy + cy * f - 2, 4, w / 2 + 2, 14); }
}
function label(l) {
  if (cur >= P.length) return;
  const p = P[cur]; p.label = l;
  fetch("/label", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({id: p.id, label: l})})
    .then(r => { if (!r.ok) throw new Error(r.status); })
    .catch(e => { p.label = ""; alert("Not saved (" + e.message + "): is photo_label.py serve still running?"); });
  cur++; show();
}
document.querySelectorAll("button[data-l]").forEach(b => b.onclick = () => label(b.dataset.l));
document.getElementById("back").onclick = () => { if (cur > 0) { cur--; show(); } };
document.addEventListener("keydown", e => {
  if (e.repeat && e.key !== "h") return;
  if (e.key === "1") label("tree"); else if (e.key === "2") label("not"); else if (e.key === "3") label("unsure");
  else if (e.key === "Backspace") { e.preventDefault(); if (cur > 0) { cur--; show(); } }
  else if (e.key === "ArrowRight" && cur < P.length) { cur++; show(); }
  else if (e.key === "ArrowLeft" && cur > 0) { cur--; show(); }
  else if (e.key === "s") { smooth = !smooth; show(); }
  else if (e.key === "h" && !hide) { hide = true; show(); }
});
document.addEventListener("keyup", e => { if (e.key === "h") { hide = false; show(); } });
</script></body></html>
"""


def cmd_serve(a):
    od = out_dir(a.plot)
    if not (od / "points.csv").exists():
        sys.exit(f"no sample in {od}: run photo_label.py sample first")
    points = read_points(od); ids = {p["id"] for p in points}
    photos = {p["photo"]: p for p in json.loads((od / "photos.json").read_text())}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body=b"", ctype="text/plain", cache=False):
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store"); self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/data":
                lab = read_labels(od)
                pts = [{k: p[k] for k in ("id", "photo", "cx", "cy")} | {"label": lab.get(p["id"], "")}
                       for p in sorted(points, key=lambda p: int(p["order"]))]
                self.send(200, json.dumps({"photos": photos, "points": pts}).encode(), "application/json")
            elif self.path.startswith("/img/"):
                f = od / "img" / Path(unquote(self.path[5:])).name
                self.send(200, f.read_bytes(), "image/jpeg", cache=True) if f.is_file() else self.send(404)
            else:
                self.send(404)

        def do_POST(self):
            if self.path != "/label":
                return self.send(404)
            try:
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            except (ValueError, TypeError):
                return self.send(400)
            if d.get("id") not in ids or d.get("label") not in LABELS + ("",):
                return self.send(400)
            with lock:
                new = not (od / "labels.csv").exists()
                with open(od / "labels.csv", "a", newline="") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(["id", "label", "time"])
                    w.writerow([d["id"], d["label"], dt.datetime.now().isoformat(timespec="seconds")])
            self.send(204)

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    done = len(read_labels(od))
    print(f"{done} of {len(points)} points labelled. Open http://127.0.0.1:{a.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print(f"\n{len(read_labels(od))} of {len(points)} labelled, in {od / 'labels.csv'}")


# ---------------------------------------------------------------- score

def load_mask(spec, name, photo_dir, plot, cache):
    if spec == "colour":
        from photo_pose import tree_mask
        if name not in cache:
            cache[name] = tree_mask(None, S, image=Image.open(photo_dir / name).convert("RGB"))[0]
        return cache[name]
    from photo_cameras import default_source, folder
    named = {"parallax": "masks", "sam": "masks_sam"}
    d = ROOT / "work" / "photos" / plot / folder(named[spec], default_source(plot)) if spec in named else Path(spec)
    f = d / (name[:-4] + ".png")
    return np.asarray(Image.open(f), bool) if f.exists() else None


def estimate(groups, reps, rng):
    """Weighted TP/FP/FN over strata groups -> recall, precision, F1 and bootstrap 95 % intervals.
    groups: list of (area, y tree bool[n], m mask bool[n])."""
    def stats(tp, fp, fn):
        rec = tp / np.maximum(tp + fn, 1e-9); prec = tp / np.maximum(tp + fp, 1e-9)
        return rec, prec, 2 * rec * prec / np.maximum(rec + prec, 1e-9)
    tp = fp = fn = 0.0; TP = np.zeros(reps); FP = np.zeros(reps); FN = np.zeros(reps)
    for area, y, m in groups:
        n = len(y); w = area / n
        tp += w * (y & m).sum(); fp += w * (~y & m).sum(); fn += w * (y & ~m).sum()
        i = rng.integers(0, n, (reps, n)); yb, mb = y[i], m[i]
        TP += w * (yb & mb).sum(1); FP += w * (~yb & mb).sum(1); FN += w * (yb & ~mb).sum(1)
    est = stats(tp, fp, fn); boot = stats(TP, FP, FN)
    return [(float(e), *np.percentile(b, [2.5, 97.5]).tolist()) for e, b in zip(est, boot)]


def cmd_score(a):
    od = out_dir(a.plot); lab = read_labels(od); points = read_points(od)
    pts = [p | {"label": lab[p["id"]]} for p in points if lab.get(p["id"]) in ("tree", "not")]
    unsure = sum(1 for p in points if lab.get(p["id"]) == "unsure")
    print(f"{len(pts)} points labelled tree / not, {unsure} unsure, {len(points) - len(pts) - unsure} not yet labelled")
    if not pts:
        return
    # what the strata hold (unweighted)
    print("\nstratum   points  tree share")
    for k in SHARE:
        s = [p for p in pts if p["stratum"] == k]
        if s:
            print(f"   {k}      {len(s):5d}  {np.mean([p['label'] == 'tree' for p in s]):9.2f}")
    rng = np.random.default_rng(0); cache = {}; rows = []
    scopes = [("all", lambda p: True)]
    scopes += [(t, lambda p, t=t: p["tree"] == t) for t in dict.fromkeys(p["tree"] for p in pts)]
    scopes += [(l, lambda p, l=l: p["light"] == l) for l in ("backlit", "front-lit")]
    print(f"\n{'mask':12s} {'scope':10s} {'points':>6s}  {'recall':>18s}  {'precision':>18s}  {'F1':>18s}")
    for spec in a.mask:
        name = spec if spec in ("parallax", "colour", "sam") else Path(spec).name
        val = {}
        for p in pts:
            m = load_mask(spec, p["photo"], a.photo_dir, a.plot, cache)
            if m is None:
                continue
            val[p["id"]] = bool(m[int(p["y"]), int(p["x"])])
        missing = {p["photo"] for p in pts if p["id"] not in val}
        if missing:
            print(f"{name}: no mask for {len(missing)} photo(s), scored without them")
        for scope, keep in scopes:
            sel = [p for p in pts if keep(p) and p["id"] in val]
            groups = {}
            for p in sel:
                groups.setdefault((p["photo"], p["stratum"]), []).append(p)
            g = [(int(v[0]["stratum_px"]), np.array([p["label"] == "tree" for p in v]), np.array([val[p["id"]] for p in v]))
                 for v in groups.values()]
            if not g:
                continue
            (r, rl, rh), (pr, pl, ph), (f, fl, fh) = estimate(g, a.reps, rng)
            fmt = lambda e, l, h: f"{e:.2f} [{l:.2f}-{h:.2f}]"
            print(f"{name:12s} {scope:10s} {len(sel):6d}  {fmt(r, rl, rh):>18s}  {fmt(pr, pl, ph):>18s}  {fmt(f, fl, fh):>18s}")
            rows.append({"mask": name, "scope": scope, "points": len(sel), "recall": round(r, 3), "recall_lo": round(rl, 3),
                         "recall_hi": round(rh, 3), "precision": round(pr, 3), "precision_lo": round(pl, 3),
                         "precision_hi": round(ph, 3), "f1": round(f, 3), "f1_lo": round(fl, 3), "f1_hi": round(fh, 3)})
    with open(od / "score.csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", od / "score.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("photo_dir", type=Path)
    s.add_argument("--trees", nargs="+", default=SHOWCASE_TREES)
    s.add_argument("--per-photo", type=int, default=250)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--utc-offset", type=float, default=1.0, help="photo clock vs UTC, hours (Spain in winter: 1)")
    s.add_argument("--force", action="store_true")
    v = sub.add_parser("serve"); v.add_argument("--port", type=int, default=8765)
    c = sub.add_parser("score"); c.add_argument("photo_dir", type=Path)
    c.add_argument("--mask", nargs="+", default=["colour", "parallax"],
                   help="colour, parallax, sam (the current pose source's masks), or a folder of <photo>.png masks at scale S")
    c.add_argument("--reps", type=int, default=1000)
    for p in (s, v, c):
        p.add_argument("--plot", default="MIR3")
    a = ap.parse_args()
    {"sample": cmd_sample, "serve": cmd_serve, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
