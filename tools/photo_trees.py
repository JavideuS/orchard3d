"""Which trees does each drone photo show? Projects every extracted tree of a plot into each photo
using only the photo's own metadata (RTK position, gimbal angles, DJI lens calibration).

    python tools/photo_trees.py <photo_dir> --plot MIR3 [--overlay N] [--out work/photos/<plot>]

Pose: DJI XMP GPSLatitude/Longitude (RTK), AbsoluteAltitude, GimbalYaw/Pitch/RollDegree.
Lens: DewarpData (fx, fy, cx/cy offsets from the image centre, k1 k2 p1 p2 k3, OpenCV model).
Trees: work/<plot>/trees/<tree>/01_clean.ply + offset_xyz from metadata.json (UTM 30N, absolute height),
so the photo and the cloud are compared in the same frame without any alignment step.

Visibility: each tree's points (subsampled) are projected; a z-buffer on a coarse pixel grid keeps the
nearest tree per cell, so a tree hidden behind another gets few cells. Per photo and tree, writes
work/photos/<plot>/photo_trees.csv: photo, tree, visible_cells (on the grid), visible_share (of the
photo), in_frame (share of the tree's points inside the photo), dist_m (camera to trunk base),
bbox (pixels) and main (the tree with most visible cells). With --overlay N, N evenly spaced photos
get an overlay (projected points coloured by tree, labels) in overlays/, to check the registration.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
GRID = 16            # z-buffer cell, pixels
PTS_PER_TREE = 4000


def latlon_to_utm(lat, lon, zone=30):
    """WGS84 -> UTM (northern hemisphere), Snyder's series (inverse in tools/ground_truth_sheet.py)."""
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f); ep2 = e2 / (1 - e2)
    phi, lam = math.radians(lat), math.radians(lon - ((zone - 1) * 6 - 180 + 3))
    n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2); t = math.tan(phi) ** 2; c = ep2 * math.cos(phi) ** 2
    A = math.cos(phi) * lam
    m = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * phi
             - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * phi)
             + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * phi) - (35 * e2 ** 3 / 3072) * math.sin(6 * phi))
    x = k0 * n * (A + (1 - t + c) * A ** 3 / 6 + (5 - 18 * t + t ** 2 + 72 * c - 58 * ep2) * A ** 5 / 120) + 500000.0
    y = k0 * (m + n * math.tan(phi) * (A ** 2 / 2 + (5 - t + 9 * c + 4 * c ** 2) * A ** 4 / 24
                                        + (61 - 58 * t + t ** 2 + 600 * c - 330 * ep2) * A ** 6 / 720))
    return x, y


def read_meta(photo_dir):
    tags = ["FileName", "GPSLatitude", "GPSLongitude", "AbsoluteAltitude", "GimbalYawDegree", "GimbalPitchDegree",
            "GimbalRollDegree", "DewarpData", "ImageWidth", "ImageHeight", "DateTimeOriginal"]
    out = subprocess.run(["exiftool", "-n", "-json", *[f"-{t}" for t in tags], str(photo_dir)],
                         capture_output=True, text=True, check=True).stdout
    return sorted(json.loads(out), key=lambda r: r["FileName"])


class Camera:
    def __init__(self, r):
        e, n = latlon_to_utm(r["GPSLatitude"], r["GPSLongitude"])
        self.c = np.array([e, n, float(r["AbsoluteAltitude"])])
        yaw, pitch, roll = (math.radians(float(r[k])) for k in ("GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree"))
        f = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
        rt = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
        dn = np.cross(f, rt)
        if roll:                                   # roll about the optical axis
            rt, dn = math.cos(roll) * rt + math.sin(roll) * dn, -math.sin(roll) * rt + math.cos(roll) * dn
        self.R = np.stack([rt, dn, f])             # rows: camera x (right), y (down), z (forward)
        d = [float(v) for v in str(r["DewarpData"]).split(";")[1].split(",")]
        self.fx, self.fy = d[0], d[1]
        self.w, self.h = int(r["ImageWidth"]), int(r["ImageHeight"])
        self.cx, self.cy = self.w / 2 + d[2], self.h / 2 + d[3]
        self.k1, self.k2, self.p1, self.p2, self.k3 = d[4:9]

    def project(self, X):
        P = (X - self.c) @ self.R.T
        z = P[:, 2]; x = P[:, 0] / np.where(z > 0, z, np.nan); y = P[:, 1] / np.where(z > 0, z, np.nan)
        # the distortion polynomial is only valid near the image: points far outside the field of view
        # would fold back into it, so drop them before distorting
        out = (np.abs(x) > 0.65 * self.w / self.fx) | (np.abs(y) > 0.65 * self.h / self.fy)
        x = np.where(out, np.nan, x); y = np.where(out, np.nan, y)
        r2 = x * x + y * y; rad = 1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3
        xd = x * rad + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
        yd = y * rad + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
        return np.stack([self.fx * xd + self.cx, self.fy * yd + self.cy], 1), z


def load_trees(plot):
    trees = {}
    rng = np.random.default_rng(0)
    for d in sorted((ROOT / "work" / plot / "trees").glob(f"{plot}_*")):
        if not (d / "01_clean.ply").exists():
            continue
        off = np.array(json.loads((d / "metadata.json").read_text())["offset_xyz"])
        p = np.asarray(o3d.io.read_point_cloud(str(d / "01_clean.ply")).points)
        if len(p) > PTS_PER_TREE:
            p = p[rng.choice(len(p), PTS_PER_TREE, replace=False)]
        v = json.loads((d / "validation.json").read_text()).get("verdict") if (d / "validation.json").exists() else None
        trees[d.name] = {"pts": p + off, "base": off.copy(), "verdict": v}
    return trees


def visibility(cam, trees):
    gw, gh = cam.w // GRID + 1, cam.h // GRID + 1
    depth = np.full(gw * gh, np.inf); owner = np.full(gw * gh, -1)
    names = list(trees); stats = {}
    for i, t in enumerate(names):
        uv, z = cam.project(trees[t]["pts"])
        ok = (z > 0.5) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.w) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.h)
        stats[t] = {"in_frame": float(ok.mean()), "uv": uv[ok], "z": z[ok]}
        if not ok.any():
            continue
        cell = (uv[ok, 1] // GRID).astype(int) * gw + (uv[ok, 0] // GRID).astype(int)
        closer = z[ok] < depth[cell]
        # nearest point per cell wins (process far to near so the nearest is written last)
        o = np.argsort(-z[ok][closer]); c = cell[closer][o]
        depth[c] = z[ok][closer][o]; owner[c] = i
    rows = []
    for i, t in enumerate(names):
        cells = int((owner == i).sum())
        if cells == 0:
            continue
        uv = stats[t]["uv"]
        rows.append({"tree": t, "visible_cells": cells, "visible_share": round(cells / (gw * gh), 4),
                     "in_frame": round(stats[t]["in_frame"], 3),
                     "dist_m": round(float(np.linalg.norm(trees[t]["base"][:2] - cam.c[:2])), 2),
                     "bbox": [int(v) for v in (*uv.min(0), *uv.max(0))], "verdict": trees[t]["verdict"]})
    rows.sort(key=lambda r: -r["visible_cells"])
    return rows, stats


def overlay(photo, cam, rows, stats, out):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(photo).convert("RGB"); s = 0.3
    im = im.resize((int(cam.w * s), int(cam.h * s))); dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    pal = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212)]
    for k, r in enumerate(rows[:10]):
        col = pal[k % len(pal)]; uv = stats[r["tree"]]["uv"] * s
        for u, v in uv[:: max(1, len(uv) // 1500)]:
            dr.point((u, v), fill=col)
        lab = f"{r['tree'].split('_')[1]} {r['dist_m']:.0f}m"
        x, y = np.median(uv, 0)
        dr.text((x, y), lab, fill=col, font=font, stroke_width=3, stroke_fill=(0, 0, 0))
    im.save(out, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo_dir", type=Path); ap.add_argument("--plot", required=True)
    ap.add_argument("--overlay", type=int, default=0); ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    out = a.out or ROOT / "work" / "photos" / a.plot; out.mkdir(parents=True, exist_ok=True)
    meta = read_meta(a.photo_dir); trees = load_trees(a.plot)
    print(f"{len(meta)} photos, {len(trees)} trees in {a.plot}")
    pick = set(np.linspace(0, len(meta) - 1, a.overlay).astype(int)) if a.overlay else set()
    lines = ["photo,tree,visible_cells,visible_share,in_frame,dist_m,bbox,verdict,main"]
    for k, r in enumerate(meta):
        cam = Camera(r); rows, stats = visibility(cam, trees)
        for j, row in enumerate(rows):
            lines.append(f"{r['FileName']},{row['tree']},{row['visible_cells']},{row['visible_share']},{row['in_frame']},"
                         f"{row['dist_m']},\"{row['bbox']}\",{row['verdict']},{int(j == 0)}")
        if k in pick:
            (out / "overlays").mkdir(exist_ok=True)
            overlay(a.photo_dir / r["FileName"], cam, rows, stats, out / "overlays" / r["FileName"].replace(".JPG", ".jpg"))
    (out / "photo_trees.csv").write_text("\n".join(lines) + "\n")
    print("wrote", out / "photo_trees.csv")


if __name__ == "__main__":
    main()
