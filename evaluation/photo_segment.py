"""Tree mask of each drone photo: the non-green mask, corrected by ground-plane parallax (docs/notes/photo_analysis.md,
"Segmentation").

    python evaluation/photo_segment.py <photo_dir> [--plot MIR3] [--trees MIR3_T51 ...] [--jobs 4] [--debug]
        [--poses metashape|refined]

Default trees: pipeline_paths.SHOWCASE_TREES. Needs work/photos/<plot>/photo_poses.csv (evaluation/photo_pose.py) for
the photos of each orbit; cameras from evaluation/photo_cameras.py (Metashape poses by default; --poses refined: the
angles fitted against the scan, results in masks_refined/).

The non-green rule (photo_pose.tree_mask) takes dry grass, bare soil and the road for tree and loses sunlit
lichen-yellow bark. Parallax tells them apart without any model or scan: every pixel is sent along its ray to
the ground (a plane through the bases of the trees within 25 m, residual ~8 cm) and the K nearest photos of
the orbit are warped onto the photo through that plane. Ground lands on itself in every neighbour; anything
above it lands elsewhere (a branch 2 m up moves tens of px between photos 1-2 m apart).
Grass blades are resolved (~3 mm / px) and look different from every viewpoint, and a branch hides different
ground in every neighbour, so single neighbours and single pixels are not trusted:
  - per neighbour: blurred (BLUR), gain-matched to the photo, smallest L1 RGB difference over +-SHIFT px
    shifts; pixels where the neighbour shows grass (excess green > GREEN_J) and differs by more than TLO
    are left out (it sees the ground there; the photo's own pixel is something else in front).
  - score = KTH-smallest difference over the K neighbours (not the smallest: the inside of a thick limb
    seen along its length matches itself in the nearest neighbours). Needs KTH valid neighbours.
  - tree = score > TLO and not grass-green in the photo (excess green < TE: lichen-yellow bark ~0.2 in,
    grass 0.4-0.55 out), in regions of >= MIN_PX that hold >= SEED_SHARE of confident pixels (score > THI);
    then closed.
  - trunk foot (rays meeting the ground within BASE_R of the base: no parallax there): the colour mask's
    regions there that touch the tree; pixels seen by fewer than KTH neighbours: the colour mask.
  - final trim: G may not exceed R by GR_MAX (bark and lichen pass; grass in the gaps of a dense crown,
    sunlit or shaded, does not); regions < MIN_TRIM px dropped.
  - rays that never meet the ground (far background, horizon): not tree.
Known faults (Dec 8): thick limbs partly lost in backlit views, clutter around the trunk foot, dark grey
shadow gaps in dense crowns. Scored against hand labels with evaluation/photo_label.py.
Writes work/photos/<plot>/masks/<photo>.png (1-bit, at S, whole image; False outside the box) and
masks/params.json; --debug also writes masks/debug/<photo>.jpg (photo | non-green mask | this mask).
~25 s per photo (4 jobs: ~35 min for the four orbits).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(ROOT / "pipeline"))
from photo_trees import read_meta  # noqa: E402
from photo_cameras import SOURCES, default_source, folder, load_poses, photo_camera  # noqa: E402
from photo_pose import excess_green, tree_mask  # noqa: E402
from pipeline_paths import SHOWCASE_TREES, tree_dir  # noqa: E402

S = 0.5            # mask scale (as photo_compare.S)
K = 8              # neighbouring orbit photos warped onto each photo
KTH = 3            # score = KTH-smallest difference: ground must match in >= KTH neighbours
MIN_BASE, MAX_BASE = 0.4, 8.0   # neighbour baseline range (m)
BLUR = 1.0         # px at S, before differencing
SHIFT = 1          # +- px tolerance of the warp (pose + ground-plane residual)
TLO, THI = 30, 60  # score thresholds (L1 over RGB, 0-255): candidate / strong
TE = 0.30          # candidates: excess green below this (lichen-yellow bark ~0.2, grass 0.4-0.55)
GREEN_J = 0.2      # a neighbour that shows this green at the ground point sees the ground there (not occluded)
SEED_SHARE = 0.1   # a candidate region needs this share of strong pixels
MIN_PX = 150       # smallest region kept (px at S)
GR_MAX = 0.03      # final trim: (G - R) / (R + G + B) below this (bark, lichen; not grass, sunlit or shaded)
MIN_TRIM = 30      # smallest piece kept after the trim (px at S)
BASE_R = 0.8       # trunk foot: rays meeting the ground this close to the tree base (m)
GROUND_R = 25.0    # ground plane fitted to the tree bases within this distance (m)
BOX_M = 0.5        # box around the tree's points (m at the tree's depth)
PARAMS = {k: globals()[k] for k in ("S", "K", "KTH", "MIN_BASE", "MAX_BASE", "BLUR", "SHIFT", "TLO", "THI", "TE", "GREEN_J",
                                    "SEED_SHARE", "MIN_PX", "GR_MAX", "MIN_TRIM", "BASE_R", "GROUND_R", "BOX_M")}


def bases(plot):
    out = {}
    for d in sorted((ROOT / "work" / plot / "trees").glob(f"{plot}_*")):
        if (d / "metadata.json").exists():
            out[d.name] = np.array(json.loads((d / "metadata.json").read_text())["offset_xyz"])
    return out


def ground_plane(tree, B):
    """z = a + b (x - x0) + g (y - y0) through the tree bases within GROUND_R; (x0, y0, z0) = the tree's base."""
    P = np.array(list(B.values())); c = B[tree]
    n = np.linalg.norm(P[:, :2] - c[:2], axis=1) < GROUND_R
    A = np.c_[np.ones(n.sum()), P[n, 0] - c[0], P[n, 1] - c[1]]
    coef, *_ = np.linalg.lstsq(A, P[n, 2], rcond=None)
    return c, coef


def rays(cam, box):
    """World directions of the pixels of box (y0, y1, x0, x1) at S, through the lens distortion (inverted
    by fixed-point iteration)."""
    y0, y1, x0, x1 = box
    v, u = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    xd = ((u + 0.5) / S - 0.5 - cam.cx) / cam.fx; yd = ((v + 0.5) / S - 0.5 - cam.cy) / cam.fy
    x, y = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = x * x + y * y; rad = 1 + cam.k1 * r2 + cam.k2 * r2 ** 2 + cam.k3 * r2 ** 3
        dx = 2 * cam.p1 * x * y + cam.p2 * (r2 + 2 * x * x); dy = cam.p1 * (r2 + 2 * y * y) + 2 * cam.p2 * x * y
        x = (xd - dx) / rad; y = (yd - dy) / rad
    return np.stack([x, y, np.ones_like(x)], -1) @ cam.R


def ground_points(cam, D, c, coef):
    a, b, g = coef
    num = a + b * (cam.c[0] - c[0]) + g * (cam.c[1] - c[1]) - cam.c[2]
    t = num / (D[..., 2] - b * D[..., 0] - g * D[..., 1])
    t[(t <= 0) | (t > 80)] = np.nan
    return cam.c + t[..., None] * D


def small(path):
    im = Image.open(path).convert("RGB")
    return im, np.asarray(im.resize((int(im.width * S), int(im.height * S)), Image.BILINEAR)).astype(np.float32)


def warp(cam, img, X):
    h, w = X.shape[:2]
    uv, _ = cam.project(X.reshape(-1, 3)); uv = uv * S
    uu, vv = uv[:, 0].reshape(h, w), uv[:, 1].reshape(h, w)
    ok = np.isfinite(uu) & (uu >= 0) & (uu < img.shape[1] - 1) & (vv >= 0) & (vv < img.shape[0] - 1)
    uu, vv = np.where(ok, uu, 0), np.where(ok, vv, 0)
    out = np.stack([ndi.map_coordinates(img[..., k], [vv, uu], order=1) for k in range(3)], -1)
    return out, ok


def min_diff(a, b, ok):
    best = np.full(a.shape[:2], np.inf, np.float32)
    for dy in range(-SHIFT, SHIFT + 1):
        for dx in range(-SHIFT, SHIFT + 1):
            bs = np.roll(b, (-dy, -dx), (0, 1)); oks = np.roll(ok, (-dy, -dx), (0, 1))
            best = np.where(oks, np.minimum(best, np.abs(a - bs).sum(2)), best)
    return best


def tree_box(cam, pts, base, shape):
    uv, z = cam.project(pts); ok = np.isfinite(uv).all(1)
    if ok.sum() < 50:
        return None
    uv = uv[ok] * S; _, zb = cam.project(base[None])
    m = BOX_M * cam.fx * S / max(float(zb[0]), 1.0)
    h, w = shape
    x0, y0 = uv.min(0) - m; x1, y1 = uv.max(0) + m
    box = int(max(0, y0)), int(min(h, y1)), int(max(0, x0)), int(min(w, x1))
    return box if box[1] - box[0] > 20 and box[3] - box[2] > 20 else None


def keep_big(m, min_px, seeds=None, share=0.0):
    lab, n = ndi.label(m, np.ones((3, 3)))
    ok = np.bincount(lab.ravel(), minlength=n + 1) >= min_px
    if seeds is not None:
        ok &= np.bincount(lab[seeds], minlength=n + 1) >= share * np.bincount(lab.ravel(), minlength=n + 1)
    ok[0] = False
    return ok[lab]


def segment(name, tree, ctx, photo_dir):
    """Mask of one photo (whole image at S) + the box and the non-green mask (for --debug)."""
    meta, poses, orbit, pts, B = ctx["meta"], ctx["poses"], ctx["orbit"], ctx["pts"], ctx["bases"]
    cam = photo_camera(meta[name], poses[name])
    full, I = small(photo_dir / name)
    colour, _ = tree_mask(None, S, image=full)
    shape = I.shape[:2]
    out = np.zeros(shape, bool)
    box = tree_box(cam, pts, B[tree], shape)
    if box is None:
        return out, None, colour
    y0, y1, x0, x1 = box
    cb = colour[y0:y1, x0:x1]
    Ib = ndi.gaussian_filter(I, (BLUR, BLUR, 0))[y0:y1, x0:x1]
    c, coef = ground_plane(tree, B)
    X = ground_points(cam, rays(cam, box), c, coef)
    hit = np.isfinite(X[..., 0])
    cams = {n: photo_camera(meta[n], poses[n]) for n in orbit if n != name}     # K nearest orbit photos
    near = sorted((float(np.linalg.norm(cj.c - cam.c)), n) for n, cj in cams.items())
    near = [n for d, n in near if MIN_BASE <= d <= MAX_BASE][:K]
    diffs = []
    for n in near:
        _, J = small(photo_dir / n)
        Jw, ok = warp(cams[n], ndi.gaussian_filter(J, (BLUR, BLUR, 0)), X)
        if ok.sum() < 1000:
            continue
        Jw *= np.median(Ib[ok], 0) / np.maximum(np.median(Jw[ok], 0), 1)             # exposure
        d = min_diff(Ib, Jw, ok)
        gj = (2 * Jw[..., 1] - Jw[..., 0] - Jw[..., 2]) / (Jw.sum(-1) + 1e-6)
        diffs.append(np.where(ok & ~((gj < GREEN_J) & (d > TLO)), d, np.nan))      # occluded: no vote
    if len(diffs) < KTH:
        out[y0:y1, x0:x1] = cb & hit
        return out, box, colour
    st = np.stack(diffs); seen = np.isfinite(st).sum(0) >= KTH
    score = np.sort(np.where(np.isfinite(st), st, np.inf), 0)[KTH - 1]
    a = I[y0:y1, x0:x1]; tot = a.sum(2) + 1e-6
    e = (2 * a[..., 1] - a[..., 0] - a[..., 2]) / tot
    m = keep_big(seen & (score > TLO) & (e < TE), MIN_PX, seen & (score > THI) & (e < TE), SEED_SHARE)
    m |= ndi.binary_closing(m)
    foot = np.linalg.norm(np.where(hit[..., None], X[..., :2], np.inf) - c[:2], axis=-1) < BASE_R
    lab, _ = ndi.label(cb & foot)                     # trunk foot (no parallax): colour pieces touching the tree
    touch = np.unique(lab[ndi.binary_dilation(m) & (lab > 0)])
    m |= np.isin(lab, touch[touch > 0])
    m |= cb & ~seen                                   # too few voting neighbours: colour mask
    # trim: parallax says where the tree is, colour says where its edge is (grass between branches,
    # sunlit or shaded, has G well above R; bark and lichen do not)
    m &= cb | ((a[..., 1] - a[..., 0]) / tot < GR_MAX)
    out[y0:y1, x0:x1] = keep_big(m, MIN_TRIM) & hit
    return out, box, colour


def run_tree(tree, plot, photo_dir, debug, source):
    t0 = time.time()
    poses = load_poses(plot, source)
    meta = {r["FileName"]: r for r in read_meta(photo_dir)}
    B = bases(plot)
    d = tree_dir(tree)
    pts = np.asarray(o3d.io.read_point_cloud(str(d / "01_clean.ply")).points)[::10] + B[tree]
    orbit = sorted(n for n, p in poses.items() if p["tree"] == tree)
    ctx = {"meta": meta, "poses": poses, "orbit": orbit, "pts": pts, "bases": B}
    out = ROOT / "work" / "photos" / plot / folder("masks", source); (out / "debug").mkdir(parents=True, exist_ok=True)
    for n in orbit:
        m, box, colour = segment(n, tree, ctx, photo_dir)
        Image.fromarray(m).save(out / (n[:-4] + ".png"))
        if debug and box:
            y0, y1, x0, x1 = box
            ph = np.asarray(Image.open(photo_dir / n).convert("RGB").resize(m.shape[::-1], Image.BILINEAR))[y0:y1, x0:x1]
            def show(k):
                a = (ph * 0.4).astype(np.uint8); a[k[y0:y1, x0:x1]] = 255; return a
            comp = np.concatenate([ph, show(colour), show(m)], 1)
            Image.fromarray(comp).resize((comp.shape[1] // 2, comp.shape[0] // 2), Image.LANCZOS).save(
                out / "debug" / (n[:-4] + ".jpg"), quality=85)
    return tree, len(orbit), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo_dir", type=Path); ap.add_argument("--plot", default="MIR3")
    ap.add_argument("--trees", nargs="+", default=SHOWCASE_TREES)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--debug", action="store_true", help="masks/debug/<photo>.jpg: photo | non-green mask | this mask")
    ap.add_argument("--poses", choices=SOURCES, default=None, help="cameras (default: metashape if the plot has its project)")
    a = ap.parse_args()
    source = a.poses or default_source(a.plot)
    out = ROOT / "work" / "photos" / a.plot / folder("masks", source); out.mkdir(parents=True, exist_ok=True)
    (out / "params.json").write_text(json.dumps({**PARAMS, "poses": source}, indent=1))
    with ProcessPoolExecutor(min(a.jobs, len(a.trees))) as ex:
        for t, n, s in ex.map(run_tree, a.trees, [a.plot] * len(a.trees), [a.photo_dir] * len(a.trees),
                              [a.debug] * len(a.trees), [source] * len(a.trees)):
            print(f"{t}: {n} photos, {s / 60:.1f} min", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
