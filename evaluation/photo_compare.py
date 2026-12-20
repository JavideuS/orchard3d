"""Compare the scan and every model with the drone photos: overlays for the eye, silhouette and
branch-width numbers for the tables. Ground truth = the photo (docs/notes/photo_analysis.md, step 2-4).

    python evaluation/photo_compare.py <photo_dir> [--trees MIR3_T51 ...] [--plot MIR3] [--every N]
        [--views 4] [--jobs 4] [--poses metashape|refined] [--tol 3]

Default trees: pipeline_paths.SHOWCASE_TREES (the four photo-orbit trees, the report's showcase).
Needs work/photos/<plot>/photo_poses.csv (evaluation/photo_pose.py) for the main tree of each photo. Cameras from
evaluation/photo_cameras.py: the Metashape alignment the cloud was made from (default when the plot has its
project), or --poses refined, the angles fitted against the scan (reads masks*_refined/, writes compare*_refined/).
--tol other than TOL writes compare*_tol<N>/.

Per photo whose main tree is one of --trees (every N-th photo), at 1/2 scale:
  - photo mask, the reference wood: --mask sam (default) = ground parallax cleaned by SAM 2
    (evaluation/photo_sam.py, masks_sam/; results in compare/; recall 0.78 / precision 0.76 against hand labels),
    --mask parallax = what stands above the ground (evaluation/photo_segment.py, masks/; compare_parallax/),
    --mask colour = non-green pixels (photo_pose.tree_mask; compare_colour/).
  - each representation drawn as a silhouette with the photo's own camera and lens distortion:
    scan = every 01_clean point as a disc of SPLAT_M; models = each wood edge as a tapered capsule of
    its radius (ours: 06_qsm_graph, PyTLidar: raw cylinders, hybrid: work/hybrid; as quality_metric).
  - evaluation region: around the tree (hull of everything drawn + ROI_M), minus the zones of the
    neighbouring trees (their points + NEIGH_M), so other trees in the background count for nobody.
  - recall    = photo wood within TOL px of the silhouette / photo wood    (what the model misses)
    precision = silhouette within TOL px of photo wood / silhouette        (wood it invents, or too thick)
    area      = silhouette area / photo wood area
  - branch width: at sites on every wood edge of ours and PyTLidar (no radius filter, so no model is
    favoured), the excess-green profile across the branch at full resolution; width = run below half-way between bark and grass.
    Kept only with grass on both ends of the profile and no scan point in front (z-buffer). The photo
    diameter per site = median over views (>= MIN_VIEWS); each model's diameter there = its nearest wood
    within max(5 cm, 1.5 r) (view-independent).
Branch widths are EXPERIMENTAL (Dec 7 visual check of 40 single measurements on T51: ~60 % right;
failures are forks, twigs next to the site's branch, two touching branches): not for the report yet.
The photo shows more fine wood than any scan-based model (1 px = 1.6 mm at 6 m), so recall has a
ceiling well below 1 for all of them: compare models with each other and with the scan's own recall.

Writes work/photos/<plot>/compare/: views.csv (photo x model), widths.csv (site x view), sites.csv,
summary.csv (tree x model), figs/<tree>_overlays.jpg (--views bearings, rows = views, columns = photo |
scan | ours | PyTLidar | hybrid on the photo), figs/<tree>_errors.jpg (same views: the photo's tree mask,
then each representation scored against it), figs/<tree>_zoom.jpg (one view + a close-up where the models
differ most), figs/views/ (one view per file, for slides), figs/widths.png.
--figs-only redraws the figures from the last views.csv (~1 min).
"""
import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(ROOT / "pipeline"))
from photo_trees import load_trees, read_meta  # noqa: E402
from photo_cameras import SOURCES, default_source, folder, load_poses, photo_camera  # noqa: E402
from photo_pose import excess_green, tree_mask  # noqa: E402
from pipeline_paths import SHOWCASE_TREES, WORK, tree_dir  # noqa: E402

S = 0.5               # working scale of masks and silhouettes (1 px = 3.2 mm at 6 m)
TOL = 3               # px at S: pose residual + mask edge (--tol)
SPLAT_M = 0.01        # scan point drawn as a disc of this radius (m)
ROI_M = 0.25          # evaluation region: margin around everything drawn (m)
NEIGH_M = 0.15        # neighbour tree zone: their points dilated by this (m)
OCCL_M = 0.15         # a scan point this much nearer than a width site occludes it
THICK_M = 0.12        # photo mask blobs thicker than 2 x this (road, dry soil) are not wood, unless drawn
CROP_ASPECT = 1.0     # figure tiles: width / height
D_CLASSES = [0, 0.02, 0.05, 0.10, 1.0]   # photo diameter classes for the width table (m)
GRASS_EXG = 0.12      # width profiles: grass is at least this green (excess green); bark/grass contrast too
MIN_VIEWS = 3         # a site's photo diameter = median over at least this many views
MODELS = ["scan", "ours", "pytlidar", "hybrid"]
MASKS = {"sam": ("masks_sam", "compare"), "parallax": ("masks", "compare_parallax"), "colour": (None, "compare_colour")}   # --mask: folder, results
LABEL = {"scan": "scan points", "ours": "ours", "pytlidar": "PyTLidar", "hybrid": "hybrid"}
# categorical slots 1-3 of the dataviz reference palette (all-pairs CVD-safe); scan neutral
COLOUR = {"scan": (255, 255, 255), "ours": (0xF4, 0x72, 0x30), "pytlidar": (0x25, 0x7D, 0xE0),
          "hybrid": (0x00, 0xB8, 0x94)}
ERR = {"hit": (255, 255, 255), "invented": (0xEC, 0x46, 0x47), "missed": (0xF2, 0xA6, 0x00)}
OUT_FIELDS = ["photo", "tree", "bearing", "flag", "model", "photo_px", "model_px", "recall", "precision", "area",
              "excluded_share"]


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def dilate(m, r):
    """Dilation by a disc of radius r px (distance transform: fast for any r)."""
    if r < 0.5 or not m.any():
        return m.copy()
    return ndi.distance_transform_edt(~m) <= r


# ---------------------------------------------------------------- data

def load_tree(t):
    import quality_metric as qm                     # heavy imports, only where needed
    d = tree_dir(t); off = np.array(json.loads((d / "metadata.json").read_text())["offset_xyz"])
    scan = np.asarray(o3d.io.read_point_cloud(str(d / "01_clean.ply")).points) + off
    segs = {}
    for k, m in qm.load_models(t, ["ours", "pytlidar", "hybrid"]).items():
        w = np.where(m["wood"])[0]
        segs[k] = {"a": m["xyz"][m["par"][w]] + off, "b": m["xyz"][w] + off, "r": m["er"][w]}
    return {"base": off, "scan": scan, "segs": segs}


def sample_wood(seg, step=0.01):
    """Points every `step` along each wood edge, with that edge's radius (for nearest-wood lookups)."""
    P, R = [], []
    for a, b, r in zip(seg["a"], seg["b"], seg["r"]):
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        P.append(a + np.linspace(0, 1, n)[:, None] * (b - a)); R.append(np.full(n, r))
    return np.vstack(P), np.concatenate(R)


def width_sites(tree):
    """Width sites = every wood edge of ours and of PyTLidar (no radius filter: choosing sites by one
    model's own radius would bias that model's ratio), + each model's diameter there (NaN: no wood of
    that model nearby). Results are binned by the diameter measured in the photo, not by any model."""
    src = [m for m in ("ours", "pytlidar") if m in tree["segs"]]
    cat = lambda k: np.concatenate([tree["segs"][m][k] for m in src])
    sites = {"a": cat("a"), "b": cat("b"), "r": cat("r"),
             "source": np.concatenate([[m] * len(tree["segs"][m]["r"]) for m in src])}
    sites["mid"] = 0.5 * (sites["a"] + sites["b"])
    for m, seg in tree["segs"].items():
        P, R = sample_wood(seg); d, i = cKDTree(P).query(sites["mid"])
        sites["D_" + m] = np.where(d <= np.maximum(0.05, 1.5 * sites["r"]), 2 * R[i], np.nan)
    return sites


# ---------------------------------------------------------------- drawing

def project(cam, X):
    uv, z = cam.project(X)
    return uv * S, z


def capsules(seg, cam, shape):
    """Silhouette of tapered capsules (one per wood edge), boolean image at S."""
    h, w = shape; f = cam.fx * S
    ua, za = project(cam, seg["a"]); ub, zb = project(cam, seg["b"])
    ok = np.isfinite(ua).all(1) & np.isfinite(ub).all(1) & (za > 0.3) & (zb > 0.3)
    ok &= (np.minimum(ua[:, 0], ub[:, 0]) > -w) & (np.maximum(ua[:, 0], ub[:, 0]) < 2 * w)
    ok &= (np.minimum(ua[:, 1], ub[:, 1]) > -h) & (np.maximum(ua[:, 1], ub[:, 1]) < 2 * h)
    ra, rb = seg["r"] * f / za, seg["r"] * f / zb
    img = Image.new("1", (w, h), 0); dr = ImageDraw.Draw(img)
    for i in np.flatnonzero(ok):
        pa, pb = ua[i], ub[i]; d = pb - pa; L = math.hypot(*d)
        if max(ra[i], rb[i]) < 1.0:                 # thinner than 2 px: a 1-px line
            dr.line([tuple(pa), tuple(pb)], fill=1, width=1); continue
        if L > 1e-6:
            n = np.array([-d[1], d[0]]) / L
            dr.polygon([tuple(pa + n * ra[i]), tuple(pb + n * rb[i]), tuple(pb - n * rb[i]), tuple(pa - n * ra[i])], fill=1)
        for p, r in ((pa, ra[i]), (pb, rb[i])):
            dr.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=1)
    return np.array(img, bool)


def splat(cam, X, shape, radius_m):
    """Points as discs of radius_m (radius in px from the median depth); also the z-buffer."""
    h, w = shape; uv, z = project(cam, X)
    ok = np.isfinite(uv).all(1) & (z > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    m = np.zeros(shape, bool); zb = np.full(shape, np.inf, np.float32)
    if not ok.any():
        return m, zb
    u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int); m[v, u] = True
    np.minimum.at(zb, (v, u), z[ok].astype(np.float32))
    r = radius_m * cam.fx * S / float(np.median(z[ok]))
    return dilate(m, r), ndi.minimum_filter(zb, size=2 * int(round(r)) + 1)


def splat_zone(cam, X, shape, radius_m):
    """Points as discs of radius_m at their own depth (radii grouped in bins of x1.4: few transforms)."""
    h, w = shape; uv, z = project(cam, X)
    ok = np.isfinite(uv).all(1) & (z > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    out = np.zeros(shape, bool)
    if not ok.any():
        return out
    r = radius_m * cam.fx * S / z[ok]; b = np.floor(np.log(np.maximum(r, 1)) / np.log(1.4)).astype(int)
    u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
    for k in np.unique(b):
        m = np.zeros(shape, bool); m[v[b == k], u[b == k]] = True
        out |= dilate(m, float(r[b == k].max()))
    return out


def grey(photo, keep=0.35, gain=1.0):
    """Photo with most of its colour taken out (keep = share of colour kept), so drawn colours stand out."""
    a = photo.astype(np.float32); g = a.mean(2, keepdims=True)
    return np.clip(gain * (keep * a + (1 - keep) * g), 0, 255)


def outline(mask, width=1):
    return mask & ~ndi.binary_erosion(mask, iterations=width)


def overlay(photo, mask, colour, alpha=0.5, edge=1):
    """Model on the photo: photo mostly grey, model a see-through fill with a solid outline, so the real
    branch stays visible under the drawn one."""
    a = grey(photo); c = np.array(colour, np.float32)
    a[mask] = (1 - alpha) * a[mask] + alpha * c
    a[outline(mask, edge)] = c
    return a.astype(np.uint8)


def error_map(photo, wood, sil, region):
    """Grey photo; white = photo tree the model covers, yellow = photo tree missed, red = model where the
    photo shows no tree; outside the scored region the photo is dark."""
    a = grey(photo, keep=0.0, gain=0.55); a[~region] *= 0.35
    pd = dilate(wood, TOL); md = dilate(sil, TOL)
    for key, m in (("missed", wood & ~md & region), ("hit", wood & md & region), ("invented", sil & ~pd & region)):
        a[m] = ERR[key]
    return a.astype(np.uint8)


def mask_map(photo, wood, region):
    """What the check takes as the tree in the photo: white inside the scored region, grey outside."""
    a = grey(photo, keep=0.0, gain=0.55); a[~region] *= 0.35
    a[wood & region] = 255; a[wood & ~region] = 110
    a[outline(region, 2)] = (150, 150, 150)
    return a.astype(np.uint8)


def zoom_box(sils, region, frac=0.34):
    """Window with the crop's aspect (height = frac of the crop height, at S) where the models disagree most: pixels drawn
    by some models but not all, in the upper 80 % of the crop (the trunk's width would win otherwise)."""
    h, w = region.shape; k = max(16, int(frac * h)); kx = min(w, max(16, int(k * w / h)))
    stack = np.stack([sils[m] for m in sils if m != "scan"]).sum(0)
    dis = ((stack > 0) & (stack < len(sils) - 1) & region).astype(np.float32)
    dis[int(0.8 * h):] = 0
    score = ndi.uniform_filter(dis, (k, kx), mode="constant")
    hiy, hix = h - k // 2 - 1, w - kx // 2 - 1
    if hiy <= k // 2 or hix <= kx // 2:
        return 0, min(k, h), 0, kx
    sub = score[k // 2:hiy, kx // 2:hix]; y0, x0 = np.unravel_index(np.argmax(sub), sub.shape)
    return y0, y0 + k, x0, x0 + kx


def upscale_mask(m, size):
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.BILINEAR)) > 127


# ---------------------------------------------------------------- one photo

def fixed_aspect(y0, y1, x0, x1, shape, aspect=CROP_ASPECT):
    """Grow a box to width/height = aspect around its centre, shifted (then cut) to stay in the image."""
    h, w = y1 - y0, x1 - x0
    if w < aspect * h:
        w = int(round(aspect * h))
    else:
        h = int(round(w / aspect))
    h, w = min(h, shape[0]), min(w, shape[1])
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    y0 = int(np.clip(cy - h / 2, 0, shape[0] - h)); x0 = int(np.clip(cx - w / 2, 0, shape[1] - w))
    return y0, y0 + h, x0, x0 + w


def _dark_run(e, t, core, bg):
    """Sub-pixel run of bark (low excess green) around the darkest core sample, or None if it is not
    cleanly bounded by grass on both sides."""
    i0 = np.flatnonzero(core)[np.argmin(e[core])]; lo = e[i0]
    if bg - lo < GRASS_EXG:
        return None
    thr = 0.5 * (lo + bg); l, r = i0, i0
    while l > 0 and e[l - 1] < thr:
        l -= 1
    while r < len(e) - 1 and e[r + 1] < thr:
        r += 1
    sh = 8                                           # shoulders: 4 px beyond each edge must be clearly grass
    if l - sh < 0 or r + sh > len(e) - 1 or min(e[l - sh], e[r + sh]) < 0.5 * (thr + bg):
        return None
    tl = t[l - 1] + (thr - e[l - 1]) / (e[l] - e[l - 1]) * 0.5     # sub-pixel crossings
    tr = t[r] + (e[r] - thr) / (e[r] - e[r + 1]) * 0.5
    return tl, tr


def branch_widths(exg, zbuf, cam, sites, detail=False):
    """Photo diameter (m) at each site in this view, NaN where it cannot be measured.
    A profile across the branch at the site must find a bark run cleanly bounded by grass (shoulders),
    near the site. Two more profiles +-step along the axis are checks: where they find a run, its width
    must agree within 40 %, and the drift of the run centres gives the branch's own direction in the
    photo, so the width is corrected for the angle between branch and profile (cos)."""
    H, W = exg.shape; out = np.full(len(sites["r"]), np.nan); info = {}
    ua, za = cam.project(sites["a"]); ub, zb = cam.project(sites["b"])
    for i in range(len(out)):
        if not (np.isfinite(ua[i]).all() and np.isfinite(ub[i]).all()) or min(za[i], zb[i]) < 0.5:
            continue
        d = ub[i] - ua[i]; L = math.hypot(*d)
        if L < 8:                                   # axis points at the camera
            continue
        u = d / L; n = np.array([-u[1], u[0]]); m = 0.5 * (ua[i] + ub[i]); z = 0.5 * (za[i] + zb[i])
        rpx = sites["r"][i] * cam.fx / z; half = max(6 * rpx, 40); step = max(6.0, min(0.4 * L, 2 * rpx + 6))
        t = np.arange(-half, half + 0.25, 0.5); core = np.abs(t) <= 2 * rpx + 10
        runs = {}
        for s_off in (0.0, -step, step):            # the centre profile is required, the side ones are checks
            P = m + s_off * u + t[:, None] * n
            if P[:, 0].min() < 0 or P[:, 1].min() < 0 or P[:, 0].max() > W - 1 or P[:, 1].max() > H - 1:
                continue
            zc = ndi.map_coordinates(zbuf, [P[core, 1] * S, P[core, 0] * S], order=0)
            if (zc < z - OCCL_M).any():             # other wood in front
                continue
            e = ndi.map_coordinates(exg, [P[:, 1], P[:, 0]], order=1)
            bg = min(np.median(e[t < -0.7 * half]), np.median(e[t > 0.7 * half]))
            run = _dark_run(e, t, core, bg) if bg >= GRASS_EXG else None
            if run is not None:
                runs[s_off] = run
            if s_off == 0.0 and run is None:
                break
        if 0.0 not in runs:
            continue
        w = {k: r - l for k, (l, r) in runs.items()}; c = {k: (l + r) / 2 for k, (l, r) in runs.items()}
        if w[0.0] < 2 or abs(c[0.0]) > max(3 * rpx, 25):
            continue
        if any(not (w[0.0] / 1.4 <= w[k] <= 1.4 * w[0.0]) for k in w):   # a side profile disagrees
            continue
        sides = sorted(k for k in c if k != 0.0)
        slope = (c[sides[-1]] - c[sides[0]]) / (sides[-1] - sides[0]) if len(sides) == 2 else \
            (c[sides[0]] - c[0.0]) / sides[0] if sides else 0.0
        if abs(slope) > 1.0:                        # more than 45 deg off: a different branch
            continue
        wpx = float(np.median(list(w.values()))) / math.sqrt(1 + slope ** 2)
        out[i] = wpx * z / cam.fx
        if detail:
            info[i] = {"m": m, "u": u, "n": n, "c": c[0.0], "w_px": wpx, "slope": slope, "profiles": len(w)}
    return (out, info) if detail else out


def evaluation_region(cam, tree, neighbours, shape):
    """Silhouettes of the scan and every model, and the region scored around the tree: hull of everything
    drawn + ROI_M, minus the zones of the neighbouring trees. None if the tree is barely in the photo.
    Shared with evaluation/photo_label.py, so hand labels are sampled where the comparison scores."""
    sil = {}
    sil["scan"], zbuf = splat(cam, tree["scan"], shape, SPLAT_M)
    for m, seg in tree["segs"].items():
        sil[m] = capsules(seg, cam, shape)
    allm = np.logical_or.reduce(list(sil.values())); yx = np.argwhere(allm)
    if len(yx) < 100:
        return None
    sub = yx[:: max(1, len(yx) // 20000)]; hull = sub[ConvexHull(sub).vertices]
    roi_img = Image.new("1", shape[::-1], 0); ImageDraw.Draw(roi_img).polygon([(x, y) for y, x in hull], fill=1)
    _, zt = cam.project(tree["base"][None]); fz = cam.fx * S / max(float(zt[0]), 1.0)
    roi = dilate(np.array(roi_img, bool), ROI_M * fz)
    near = [nb["pts"] for nb in neighbours if np.linalg.norm(nb["base"][:2] - cam.c[:2]) < 30]
    excl = splat_zone(cam, np.vstack(near), shape, NEIGH_M) if near else np.zeros(shape, bool)
    return {"sil": sil, "zbuf": zbuf, "allm": allm, "roi": roi, "excl": excl, "region": roi & ~excl, "fz": fz}


def analyse_photo(name, rec, pose, tree, sites, neighbours, photo_dir, keep_images=False, mask_dir=None):
    cam = photo_camera(rec, pose)
    full = Image.open(photo_dir / name).convert("RGB")
    exg = excess_green(full)
    if mask_dir is None:                             # non-green rule
        wood, _ = tree_mask(None, S, image=full)
    else:                                            # evaluation/photo_sam.py or evaluation/photo_segment.py
        wood = np.asarray(Image.open(mask_dir / (name[:-4] + ".png")), bool)
    small = np.asarray(full.resize(wood.shape[::-1], Image.BILINEAR)); shape = wood.shape
    ev = evaluation_region(cam, tree, neighbours, shape)
    if ev is None:
        return None
    sil, zbuf, allm, roi, excl, region, fz = (ev[k] for k in ("sil", "zbuf", "allm", "roi", "excl", "region", "fz"))
    # thick non-green blobs (road, dry soil, a car) are not wood: no branch is 24 cm wide; the trunk is
    # kept because the scan and the models draw it
    core = ndi.distance_transform_edt(wood) > THICK_M * fz
    wood = wood & ~(dilate(core, THICK_M * fz) & ~dilate(allm, TOL))
    pw = wood & region; pd = dilate(wood, TOL)
    b = math.degrees(math.atan2(cam.c[0] - tree["base"][0], cam.c[1] - tree["base"][1])) % 360
    rows = []
    for m in MODELS:
        if m not in sil:
            continue
        ms = sil[m] & region; md = dilate(sil[m], TOL)
        rows.append({"photo": name, "model": m, "bearing": round(b, 1), "photo_px": int(pw.sum()), "model_px": int(ms.sum()),
                     "recall": round(float((pw & md).sum() / max(pw.sum(), 1)), 4),
                     "precision": round(float((ms & pd).sum() / max(ms.sum(), 1)), 4),
                     "area": round(float(ms.sum() / max(pw.sum(), 1)), 3),
                     "excluded_share": round(float((roi & excl).sum() / max(roi.sum(), 1)), 3)})
    widths = branch_widths(exg, zbuf, cam, sites)
    imgs = None
    if keep_images:
        ys, xs = np.where(roi); y0, y1, x0, x1 = fixed_aspect(ys.min(), ys.max() + 1, xs.min(), xs.max() + 1, shape)
        crop = lambda a: a[y0:y1, x0:x1]
        k = 1 / S                                    # full-resolution crop, for the zooms
        imgs = {"photo": crop(small), "region": crop(region), "wood": crop(wood),
                "sil": {m: crop(v) for m, v in sil.items()},
                "full": np.asarray(full)[int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)]}
    return rows, widths, imgs


# ---------------------------------------------------------------- one tree

def pick_views(rows, n, window=25):
    """One photo per target bearing (n evenly spaced): among unflagged photos within `window` deg of it,
    the one with the least of the tree's region taken by neighbouring trees (cleanest background)."""
    out = []
    for tb in np.arange(n) * 360 / n:
        diff = lambda r: abs((r["bearing"] - tb + 180) % 360 - 180)
        cand = [r for r in rows if r["flag"] != "check" and diff(r) <= window] or sorted(rows, key=diff)[:1]
        best = min(cand, key=lambda r: (r["excluded_share"], diff(r)))["photo"] if cand else None
        if best and best not in out:
            out.append(best)
    return out


def bearing(rec, pose, base):
    cam = photo_camera(rec, pose)
    return math.degrees(math.atan2(cam.c[0] - base[0], cam.c[1] - base[1])) % 360


def tile_grid(rows_of_tiles, col_titles, row_titles, legend=None, tile_h=520, title=None, notes=(), captions=None):
    """rows_of_tiles: list of rows, each a list of HxWx3 arrays (same crop per row). captions: same shape,
    a line of text under each tile (or None). title / notes: lines above the column titles."""
    ink, sub = (25, 25, 25), (102, 102, 102)
    rows = []
    for tiles in rows_of_tiles:
        ims = [Image.fromarray(t).resize((int(t.shape[1] * tile_h / t.shape[0]), tile_h), Image.LANCZOS) for t in tiles]
        rows.append(ims)
    gap, left = 8, (150 if any(row_titles) else 20)
    W = max(sum(im.width for im in r) + gap * (len(r) - 1) for r in rows)
    ft, fn, f, fs = font(36), font(22), font(28), font(22)
    top = (64 if title else 0) + 34 * len(notes)
    head = top + 56; cap = 38 if captions else 0
    foot = 0
    if legend:                                      # legend rows, wrapped to the figure width
        lines, cur, x = [], [], 0
        for lab, col in legend:
            wl = 60 + ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(lab, font=fs)
            if cur and x + wl > W:
                lines.append(cur); cur, x = [], 0
            cur.append((lab, col)); x += wl
        lines.append(cur); foot = 20 + 38 * len(lines)
    out = Image.new("RGB", (W + left + 20, head + len(rows) * (tile_h + cap + gap) + foot), "white")
    dr = ImageDraw.Draw(out)
    y = 14
    if title:
        dr.text((left, y), title, fill=ink, font=ft); y += 64
    for n in notes:
        dr.text((left, y), n, fill=sub, font=fn); y += 34
    x = left
    for k, t in enumerate(col_titles):
        w = rows[0][k].width
        dr.text((x + w / 2, top + 30), t, fill=ink, font=f, anchor="mm"); x += w + gap
    for j, r in enumerate(rows):
        y = head + j * (tile_h + cap + gap); x = left
        if row_titles[j]:
            dr.text((left / 2, y + tile_h / 2), row_titles[j], fill=sub, font=fs, anchor="mm")
        for k, im in enumerate(r):
            out.paste(im, (x, y))
            if captions and captions[j][k]:
                dr.text((x + im.width / 2, y + tile_h + cap / 2), captions[j][k], fill=ink, font=fs, anchor="mm")
            x += im.width + gap
    if legend:
        y = out.height - foot + 14
        for line in lines:
            x = left
            for lab, col in line:
                dr.rectangle([x, y + 4, x + 22, y + 26], fill=col, outline=ink)
                dr.text((x + 32, y + 15), lab, fill=ink, font=fs, anchor="lm"); x += 60 + dr.textlength(lab, font=fs)
            y += 38
    return out


TITLE = {"photo": "Drone photo", "mask": "Tree found in the photo", "scan": "Photogrammetry scan",
         "ours": "Our QSM", "pytlidar": "PyTLidar QSM", "hybrid": "Hybrid QSM"}
HYBRID_NOTE = "Hybrid = our trunk and crotch + PyTLidar's branches."
MASK_NOTE = {"masks_sam": "Tree in the photo = found by parallax between neighbouring photos, completed by SAM 2; "
                          "no scan or model used.",
             "colour": "Tree in the photo = pixels that are not green (bark against grass).",
             "masks": "Tree in the photo = pixels that stand above the ground (they shift against the ground "
                         "between neighbouring photos) and are not grass-green."}
SAME_CAMERA = {"metashape": "Every model is drawn with the photo's own camera (position, angles and lens from the "
                             "photogrammetry alignment the scan was made from), so it lands on the same pixels as the real tree.",
               "refined": "Every model is drawn with the photo's own camera (position, refined angles, lens distortion), "
                          "so it lands on the same pixels as the real tree."}


def within():
    """The tolerance in words: TOL px at S, ~1.6 mm per photo pixel at the orbits' 6 m."""
    mm = TOL * 1.6 / S
    return "within 1 cm" if 9 <= mm < 11 else f"within {mm:.0f} mm"


def make_figures(t, rows, tree, sites, neighbours, meta, poses, photo_dir, n_views, out, mask_dir=None):
    """Report / slide figures of one tree from the per-photo rows (metrics pass or views.csv)."""
    views = pick_views([x for x in rows if x["model"] == "scan"], n_views)
    imgs = {}
    for n in views:                                  # the chosen views again, with images
        res = analyse_photo(n, meta[n], poses[n], tree, sites, neighbours, photo_dir, keep_images=True, mask_dir=mask_dir)
        if res:
            imgs[n] = res[2]
    figs = out / "figs"; (figs / "views").mkdir(parents=True, exist_ok=True)
    same_camera = SAME_CAMERA[poses[views[0]]["_source"]] if views else ""
    for old in (figs / "views").glob(f"{t}_*.jpg"):  # this tool's own earlier views of the tree
        old.unlink()
    have = [m for m in MODELS if m == "scan" or m in imgs[next(iter(imgs))]["sil"]] if imgs else []
    by_b = {r["photo"]: float(r["bearing"]) for r in rows}
    num = {(r["photo"], r["model"]): r for r in rows}
    vrows = [v for v in views if v in imgs]
    if not vrows:
        return
    rt = [f"{by_b[v]:.0f}°" for v in vrows]
    name = t.replace("_", " ")
    cols = ["photo"] + have

    def ov(v, m):
        return imgs[v]["photo"] if m == "photo" else overlay(imgs[v]["photo"], imgs[v]["sil"][m], COLOUR[m])

    # 1. overlays: rows = views around the tree, columns = photo | each representation on the photo
    tile_grid([[ov(v, m) for m in cols] for v in vrows], [TITLE[m] for m in cols], rt,
              title=f"{name}: the scan and each model drawn on the drone photo",
              notes=[same_camera, "Rows: photos from four sides of the tree (bearing of the drone from the tree). "
                     + HYBRID_NOTE]).save(figs / f"{t}_overlays.jpg", quality=88)

    # 2. errors: what the photo counts as tree, then each representation scored against it
    def err_caption(v, m):
        r = num.get((v, m))
        return f"recall {float(r['recall']):.0%}  ·  precision {float(r['precision']):.0%}" if r else ""
    tile_grid([[mask_map(imgs[v]["photo"], imgs[v]["wood"], imgs[v]["region"])]
               + [error_map(imgs[v]["photo"], imgs[v]["wood"], imgs[v]["sil"][m], imgs[v]["region"]) for m in have]
               for v in vrows],
              [TITLE["mask"]] + [TITLE[m] for m in have], rt,
              captions=[[""] + [err_caption(v, m) for m in have] for v in vrows],
              title=f"{name}: where each model agrees with the tree in the photo",
              notes=[MASK_NOTE["colour" if mask_dir is None else mask_dir.name.removesuffix("_refined")],
                     f"Recall = share of the photo's tree the model covers; precision = share of the model on it ({within()}).",
                     "The scan column is the reference level: what it misses or adds comes from the scan or the mask, not the models."],
              legend=[("tree in the photo, covered by the model", ERR["hit"]),
                      ("tree in the photo, missed by the model", ERR["missed"]),
                      ("model where the photo shows no tree", ERR["invented"]),
                      ("not scored (neighbouring trees, far background)", (40, 40, 40))]).save(figs / f"{t}_errors.jpg", quality=88)

    # 3. zoom: the cleanest view, whole tree with the zoom box, then the box at full photo resolution
    v = vrows[0]; im = imgs[v]
    y0, y1, x0, x1 = zoom_box(im["sil"], im["region"])
    k = im["full"].shape[0] / im["photo"].shape[0]; Zh = 700; Z = (int(Zh * (x1 - x0) / (y1 - y0)), Zh)
    zfull = im["full"][int(y0 * k):int(y1 * k), int(x0 * k):int(x1 * k)]
    zphoto = np.asarray(Image.fromarray(zfull).resize(Z, Image.LANCZOS))

    def boxed(a):
        a = a.copy(); lw = max(2, a.shape[0] // 250)
        for yy in (slice(y0, y0 + lw), slice(y1 - lw, y1)):
            a[yy, x0:x1] = 255
        for xx in (slice(x0, x0 + lw), slice(x1 - lw, x1)):
            a[y0:y1, xx] = 255
        return a

    zrow = [zphoto] + [overlay(zphoto, upscale_mask(im["sil"][m][y0:y1, x0:x1], Z), COLOUR[m], alpha=0.3, edge=2)
                       for m in have]
    tile_grid([[boxed(ov(v, m)) for m in cols], zrow], [TITLE[m] for m in cols], ["whole tree", "zoom"],
              title=f"{name}, photo from {by_b[v]:.0f}°: close-up where the models differ most",
              notes=[same_camera, "Zoom: the white box above, at the photo's full resolution; each model as a "
                     "see-through fill with an outline, so the real branch shows underneath. " + HYBRID_NOTE],
              tile_h=600).save(figs / f"{t}_zoom.jpg", quality=90)

    for v in vrows:                                  # single views at full tile size, for slides
        tile_grid([[ov(v, m) for m in cols]], [TITLE[m] for m in cols], [""], tile_h=800,
                  title=f"{name}, photo from {by_b[v]:.0f}°", notes=[same_camera]
                  ).save(figs / "views" / f"{t}_{by_b[v]:03.0f}_{v[:-4]}.jpg", quality=90)


def run_tree(t, plot, photo_dir, every, n_views, out, figs_only=False, mask_dir=None, source=None, tol=TOL):
    global TOL
    TOL = tol                                        # set here, not in main: the worker may not share main's globals
    poses = load_poses(plot, source)
    meta = {r["FileName"]: r for r in read_meta(photo_dir)}
    tree = load_tree(t); sites = width_sites(tree)
    missing = [m for m in ("ours", "pytlidar", "hybrid") if m not in tree["segs"]]
    neighbours = [v for k, v in load_trees(plot).items() if k != t]
    rows, W = [], {}
    if figs_only:                                    # numbers from the last full run
        for r in csv.DictReader(open(out / "views.csv")):
            if r["tree"] == t:
                r.update(bearing=float(r["bearing"]), excluded_share=float(r["excluded_share"])); rows.append(r)
    else:
        names = sorted(n for n, p in poses.items() if p["tree"] == t)
        for n in names[::every]:                     # numbers on every N-th photo
            res = analyse_photo(n, meta[n], poses[n], tree, sites, neighbours, photo_dir, mask_dir=mask_dir)
            if res is None:
                continue
            r, w, _ = res
            for x in r:
                x.update(tree=t, flag=poses[n]["flag"]); rows.append(x)
            W[n] = w
    make_figures(t, rows, tree, sites, neighbours, meta, poses, photo_dir, n_views, out, mask_dir)
    return t, rows, sites, W, missing


# ---------------------------------------------------------------- summary

def summarise(results, out):
    views, wrows, srows, summ = [], [], [], []
    for t, rows, sites, W, missing in results:
        views += rows
        Wm = np.array(list(W.values())) if W else np.zeros((0, len(sites["r"])))
        for n, w in W.items():
            for i in np.flatnonzero(np.isfinite(w)):
                wrows.append({"tree": t, "photo": n, "site": i, "D_photo_m": round(float(w[i]), 4)})
        nvalid = np.isfinite(Wm).sum(0)
        Dp = np.where(nvalid >= MIN_VIEWS, np.nanmedian(np.where(np.isfinite(Wm), Wm, np.nan), 0) if len(Wm) else np.nan, np.nan)
        for i in range(len(sites["r"])):
            srows.append({"tree": t, "site": i, "source": str(sites["source"][i]), "x": round(float(sites["mid"][i][0]), 3), "y": round(float(sites["mid"][i][1]), 3),
                          "z": round(float(sites["mid"][i][2]), 3), "views": int(nvalid[i]),
                          "D_photo_m": round(float(Dp[i]), 4) if np.isfinite(Dp[i]) else "",
                          **{f"D_{m}_m": (round(float(sites['D_' + m][i]), 4) if np.isfinite(sites['D_' + m][i]) else "")
                             for m in ("ours", "pytlidar", "hybrid") if "D_" + m in sites}})
        for m in MODELS:
            r = [x for x in rows if x["model"] == m and x["flag"] != "check"]
            if not r:
                continue
            s = {"tree": t, "model": m, "views": len(r)}
            for k in ("recall", "precision", "area"):
                s[k] = round(float(np.median([x[k] for x in r])), 3)
            s["f1"] = round(float(np.median([2 * x["recall"] * x["precision"] / max(x["recall"] + x["precision"], 1e-9) for x in r])), 3)
            if m != "scan" and "D_" + m in sites:
                ok = np.isfinite(Dp) & np.isfinite(sites["D_" + m])
                s["width_sites"] = int(ok.sum())
                if ok.any():
                    s["D_ratio_median"] = round(float(np.median(sites["D_" + m][ok] / Dp[ok])), 3)
                    s["D_abs_err_mm"] = round(float(np.median(np.abs(sites["D_" + m][ok] - Dp[ok]))) * 1000, 1)
                    for lo, hi in zip(D_CLASSES[:-1], D_CLASSES[1:]):
                        k = ok & (Dp >= lo) & (Dp < hi)
                        lab = f"D_ratio_{lo * 100:.0f}-{hi * 100:.0f}cm" if hi < 1 else f"D_ratio_{lo * 100:.0f}cm+"
                        s[lab] = round(float(np.median(sites["D_" + m][k] / Dp[k])), 3) if k.sum() >= 5 else ""
                        s["n_" + lab[8:]] = int(k.sum())
            summ.append(s)
    def write(path, rows):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    write(out / "views.csv", views); write(out / "widths.csv", wrows); write(out / "sites.csv", srows)
    write(out / "summary.csv", summ)
    return summ, srows


def width_figure(srows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in ("ours", "pytlidar", "hybrid") if any(r.get(f"D_{m}_m") not in (None, "") for r in srows)]
    fig, axs = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 4.4), sharex=True, sharey=True, squeeze=False)
    for ax, m in zip(axs[0], ms):
        pr = [(float(r["D_photo_m"]) * 100, float(r[f"D_{m}_m"]) * 100) for r in srows
              if r["D_photo_m"] != "" and r.get(f"D_{m}_m") not in (None, "")]
        if pr:
            x, y = np.array(pr).T
            ax.scatter(x, y, s=14, color=np.array(COLOUR[m]) / 255, alpha=0.6, edgecolors="none")
            ax.set_title(f"{LABEL[m]}  (n = {len(x)}, median ratio {np.median(y / x):.2f})", fontsize=10, color="#191919")
        lim = 30
        ax.plot([0, lim], [0, lim], color="#999999", lw=1, zorder=0)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
        ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("branch diameter in the photos (cm)", color="#666666")
    axs[0][0].set_ylabel("model diameter (cm)", color="#666666")
    fig.suptitle("Experimental: on a visual check about 60 % of single photo measurements are right (forks and "
                 "neighbouring twigs fail)", fontsize=9, color="#666666")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo_dir", type=Path); ap.add_argument("--plot", default="MIR3")
    ap.add_argument("--trees", nargs="+", default=SHOWCASE_TREES)
    ap.add_argument("--every", type=int, default=1, help="use every N-th photo of an orbit for the numbers")
    ap.add_argument("--views", type=int, default=4, help="bearings shown in the figures")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--figs-only", action="store_true", help="only redraw the figures (numbers from views.csv)")
    ap.add_argument("--mask", choices=list(MASKS), default="sam",
                    help="photo tree mask: SAM 2 (evaluation/photo_sam.py), ground parallax (evaluation/photo_segment.py) or non-green")
    ap.add_argument("--poses", choices=SOURCES, default=None, help="cameras (default: metashape if the plot has its project)")
    ap.add_argument("--tol", type=int, default=TOL, help=f"px at scale {S}: hit distance for recall and precision")
    a = ap.parse_args()
    source = a.poses or default_source(a.plot)
    mfolder, res = MASKS[a.mask]; pdir = ROOT / "work" / "photos" / a.plot
    mask_dir = pdir / folder(mfolder, source) if mfolder else None
    if mask_dir is not None:
        todo = [n for n, r in load_poses(a.plot, source).items()
                if r["tree"] in a.trees and not (mask_dir / (n[:-4] + ".png")).exists()]
        if todo:
            sys.exit(f"{len(todo)} photos have no mask in {mask_dir}: run evaluation/photo_segment.py, then evaluation/photo_sam.py"
                     + (" with --poses refined" if source == "refined" else ""))
    res = folder(res, source) + (f"_tol{a.tol}" if a.tol != TOL else "")
    out = WORK / "photos" / a.plot / res      # a variant (ORCHARD_WORK) writes into its own folder
    out.mkdir(parents=True, exist_ok=True)
    n = len(a.trees)
    with ProcessPoolExecutor(min(a.jobs, n)) as ex:
        results = list(ex.map(run_tree, a.trees, [a.plot] * n, [a.photo_dir] * n, [a.every] * n, [a.views] * n,
                              [out] * n, [a.figs_only] * n, [mask_dir] * n, [source] * n, [a.tol] * n))
    if a.figs_only:
        print("figures redrawn in", out / "figs"); return
    for t, *_, missing in results:
        if missing:
            print(f"{t}: no {', '.join(missing)} model")
    summ, srows = summarise(results, out)
    width_figure(srows, out / "figs" / "widths.png")
    print(f"{'tree':9s} {'model':9s} {'views':>5s} {'recall':>6s} {'prec':>6s} {'f1':>6s} {'area':>6s} {'sites':>5s} {'D ratio':>7s} {'|dD| mm':>7s}")
    for s in summ:
        print(f"{s['tree']:9s} {s['model']:9s} {s['views']:5d} {s['recall']:6.3f} {s['precision']:6.3f} {s['f1']:6.3f} "
              f"{s['area']:6.2f} {s.get('width_sites', ''):>5} {s.get('D_ratio_median', ''):>7} {s.get('D_abs_err_mm', ''):>7}")
    cls = [k for k in summ[0] if k.startswith("D_ratio_") and k != "D_ratio_median"] if summ else []
    cls = list(dict.fromkeys(k for s in summ for k in s if k.startswith("D_ratio_") and k != "D_ratio_median"))
    print("\nmodel / photo diameter, median per photo-diameter class (n sites)")
    print(f"{'tree':9s} {'model':9s} " + " ".join(f"{c[8:]:>14s}" for c in cls))
    for s in summ:
        if s["model"] != "scan":
            print(f"{s['tree']:9s} {s['model']:9s} " + " ".join(f"{str(s.get(c, '')):>8s} ({s.get('n_' + c[8:], 0):3d})" for c in cls))
    print("wrote", out)


if __name__ == "__main__":
    main()
