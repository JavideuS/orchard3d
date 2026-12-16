"""Refine each drone photo's camera rotation against the tree it shows, so the scan (and any model
built from it) lines up with the photo to a few pixels. Needs work/photos/<plot>/photo_trees.csv
(evaluation/photo_trees.py) for the main tree of each photo.

    python evaluation/photo_pose.py <photo_dir> --plot MIR3 [--trees MIR3_T51 ...] [--overlay N]

Why: the EXIF pose (RTK position, gimbal angles) puts the right tree in the photo, but the gimbal yaw
drifts by up to ~6 deg during the flight (25 Feb 2026 flight: ~0 at the first orbit, -2 to -6 deg
later), a sideways error of tens of cm at 6 m. The RTK position is cm-level and is kept.

Method, per orbit (photos whose main tree is the same tree):
  - tree mask per photo: chromatic excess green (2G-R-B)/(R+G+B) < 0.10 (bark, lichen, soil and road
    are not green; grass is), opened, components under 150 px dropped (grass speckle); at 1/4 scale.
  - cost: mean distance from the tree's projected scan points to the nearest mask pixel, truncated at
    20 px (1/4 scale), so points over clutter or missing mask don't dominate.
  - global (dyaw, dpitch, droll) for the orbit: grid over yaw/pitch, then Powell; then per photo, Powell
    from the global value. Only angles are corrected: a free translation finds false minima (camera
    moved metres onto other mask regions), and a small one on top of the rotation gains nothing.
The scan is the reference: photos are aligned to the cloud, not the cloud to the world. The models are
not used in the fit, so the alignment does not favour any of them.

Output work/photos/<plot>/photo_poses.csv: photo, tree, exif angles, corrections (deg), refined angles,
cost and hit share (points within 2 px of the mask at 1/4 scale) before and after, flag (check if the
refined hit share is under 0.6). refined_camera() rebuilds the refined photo_trees.Camera for renders.
With --overlay N, N photos per orbit get an EXIF | refined overlay in pose_overlays/.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from photo_trees import Camera, read_meta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCALE = 0.25          # mask resolution (1/4 of 5280 x 3956)
EXG_THR = 0.10        # chromatic excess green below this = not grass
MIN_COMP = 150        # px at SCALE: smaller mask components are grass speckle
TAU = 20.0            # px at SCALE: cost truncation
N_PTS = 6000          # scan points per tree used in the fit
ANGLES = ("GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree")


def excess_green(im):
    """Chromatic excess green (2G-R-B)/(R+G+B) of a PIL RGB image."""
    a = np.asarray(im).astype(np.float32) / 255
    return (2 * a[..., 1] - a[..., 0] - a[..., 2]) / (a.sum(-1) + 1e-6)


def tree_mask(path, scale=SCALE, image=None):
    """Non-green mask and its distance transform, at `scale` (component size limit scaled with it)."""
    im = image if image is not None else Image.open(path).convert("RGB")
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
    m = ndi.binary_opening(excess_green(im) < EXG_THR)
    lab, n = ndi.label(m)
    size = ndi.sum(m, lab, np.arange(1, n + 1))
    m = np.isin(lab, 1 + np.flatnonzero(size >= MIN_COMP * (scale / SCALE) ** 2))
    return m, ndi.distance_transform_edt(~m).astype(np.float32)


def corrected(r, d):
    r = dict(r)
    for k, v in zip(ANGLES, d):
        r[k] = float(r[k]) + float(v)
    return Camera(r)


def refined_camera(record, pose_row):
    """photo_trees.Camera with the refined angles of one photo_poses.csv row."""
    return corrected(record, [float(pose_row[k]) for k in ("dyaw", "dpitch", "droll")])


def cost(r, d, X, dt, tau=TAU):
    uv, _ = corrected(r, d).project(X)
    uv = uv * SCALE; h, w = dt.shape
    ok = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    if ok.sum() < 50:
        return tau, 0.0
    dd = ndi.map_coordinates(dt, [uv[ok, 1], uv[ok, 0]], order=1)
    return float(np.minimum(dd, tau).mean()), float((dd <= 2).mean())


def tree_points(plot, tree, n=N_PTS, seed=0):
    d = ROOT / "work" / plot / "trees" / tree
    off = np.array(json.loads((d / "metadata.json").read_text())["offset_xyz"])
    p = np.asarray(o3d.io.read_point_cloud(str(d / "01_clean.ply")).points)
    if len(p) > n:
        p = p[np.random.default_rng(seed).choice(len(p), n, replace=False)]
    return p + off


def fit_orbit(recs, X, dts):
    total = lambda d, tau=TAU: np.mean([cost(r, d, X, dt, tau)[0] for r, dt in zip(recs, dts)])
    grid = [(total([y, p, 0], tau=2 * TAU), y, p) for y in np.arange(-8, 8.01, 0.5) for p in np.arange(-4, 4.01, 0.5)]
    _, y0, p0 = min(grid)
    g = minimize(total, [y0, p0, 0], method="Powell", options={"xtol": 0.02, "ftol": 1e-3}).x
    per = [minimize(lambda d: cost(r, d, X, dt)[0], g, method="Powell", options={"xtol": 0.02, "ftol": 1e-3}).x
           for r, dt in zip(recs, dts)]
    return g, np.array(per)


def overlay(photo, r, d, X, out):
    from PIL import ImageDraw, ImageFont
    im = Image.open(photo).convert("RGB")
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
    uvs = [corrected(r, dd).project(X)[0] for dd in (np.zeros(3), d)]
    uvs = [uv[np.isfinite(uv).all(1)] for uv in uvs]
    allp = np.vstack(uvs)
    lo = np.maximum(np.percentile(allp, 1, 0) - 250, 0).astype(int)
    hi = np.minimum(np.percentile(allp, 99, 0) + 250, [im.width, im.height]).astype(int)
    tiles = []
    for uv, tag in zip(uvs, ("EXIF", f"refined: dyaw {d[0]:+.2f} dpitch {d[1]:+.2f} droll {d[2]:+.2f} deg")):
        t = im.crop((*lo, *hi)); s = 0.5
        t = t.resize((int(t.width * s), int(t.height * s))); dr = ImageDraw.Draw(t)
        for u, v in (uv - lo) * s:
            dr.point((u, v), fill=(255, 0, 255))
        dr.text((10, 10), tag, fill=(255, 255, 255), font=font, stroke_width=3, stroke_fill=(0, 0, 0))
        tiles.append(t)
    o = Image.new("RGB", (2 * tiles[0].width + 10, tiles[0].height), "white")
    o.paste(tiles[0], (0, 0)); o.paste(tiles[1], (tiles[0].width + 10, 0))
    o.thumbnail((2400, 1400)); o.save(out, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo_dir", type=Path); ap.add_argument("--plot", required=True)
    ap.add_argument("--trees", nargs="*"); ap.add_argument("--overlay", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or ROOT / "work" / "photos" / a.plot
    main_tree = {row["photo"]: row["tree"] for row in csv.DictReader(open(out / "photo_trees.csv")) if row["main"] == "1"}
    meta = {r["FileName"]: r for r in read_meta(a.photo_dir)}
    trees = a.trees or sorted(set(main_tree.values()), key=lambda t: list(main_tree.values()).count(t), reverse=True)
    fields = ["photo", "tree", "yaw_exif", "pitch_exif", "roll_exif", "dyaw", "dpitch", "droll", "yaw", "pitch", "roll",
              "cost_exif", "cost", "hit_exif", "hit", "flag"]
    rows = []
    pose_csv = out / "photo_poses.csv"
    if pose_csv.exists() and a.trees:          # refit only the given trees, keep the others
        rows = [r for r in csv.DictReader(open(pose_csv)) if r["tree"] not in trees]
    for tree in trees:
        names = sorted(n for n, t in main_tree.items() if t == tree)
        if len(names) < 3:
            print(f"{tree}: {len(names)} photos, skipped"); continue
        recs = [meta[n] for n in names]; X = tree_points(a.plot, tree)
        dts = [tree_mask(a.photo_dir / n)[1] for n in names]
        g, per = fit_orbit(recs, X, dts)
        before = [cost(r, np.zeros(3), X, dt) for r, dt in zip(recs, dts)]
        after = [cost(r, d, X, dt) for r, d, dt in zip(recs, per, dts)]
        for n, r, d, b, f in zip(names, recs, per, before, after):
            e = [float(r[k]) for k in ANGLES]
            rows.append(dict(zip(fields, [n, tree, *e, *np.round(d, 3), *np.round(np.add(e, d), 3),
                                          round(b[0], 2), round(f[0], 2), round(b[1], 3), round(f[1], 3),
                                          "check" if f[1] < 0.6 else ""])))
        print(f"{tree}: {len(names)} photos | global dyaw {g[0]:+.2f} dpitch {g[1]:+.2f} droll {g[2]:+.2f} deg | "
              f"per photo dyaw {per[:, 0].min():+.2f}..{per[:, 0].max():+.2f} | cost {np.mean([b[0] for b in before]):.2f} -> "
              f"{np.mean([f[0] for f in after]):.2f} px, hit {np.mean([b[1] for b in before]):.2f} -> {np.mean([f[1] for f in after]):.2f}")
        if a.overlay:
            (out / "pose_overlays").mkdir(exist_ok=True)
            for i in np.linspace(0, len(names) - 1, a.overlay).astype(int):
                overlay(a.photo_dir / names[i], recs[i], per[i], tree_points(a.plot, tree, 30000, 1),
                        out / "pose_overlays" / names[i].replace(".JPG", ".jpg"))
    rows.sort(key=lambda r: r["photo"])
    with open(pose_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print("wrote", pose_csv, f"({len(rows)} photos, {sum(r['flag'] == 'check' for r in rows)} flagged)")


if __name__ == "__main__":
    main()
