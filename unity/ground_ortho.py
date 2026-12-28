"""Ground colour from the scan: a top-down photo (orthophoto) of the plot's floor for the Unity terrain.

The full plot cloud still has the ground points that Stage 0 drops. For the area of the Unity
environment (Assets/Environments/<PLOT>/environment.json: origin + terrain grid) this streams the
plot LAZ in chunks, keeps points less than --max-hag above the terrain (00_dtm.npz: bare soil
plus low weeds; trunk bases are a few pixels), and averages their colour per --px cell.
Empty cells (under dense wood, scan gaps) are filled from the nearest measured cells and blurred;
so are foreign objects on the ground (strongly red or blue / purple: never soil or plants).
The survey day's shadows (trees, fences) are softened: pixels darker than their surroundings
(~3 m blur) are lifted towards them (--shadow-lift), keeping their hue, so they don't fight the
scene's own lighting; then areas still darker than --area-floor (75 %) of the plot's median (large shadows of
hedges or buildings, MIR1) are lifted towards that. The alpha channel is the scan coverage (1 inside, fading to 0 over a few m
outside; small gaps inside count as covered), so the builder blends to its own ground colour where the scan doesn't reach (the plot
is rotated against the UTM grid, so the corners of the area are outside it).
Also writes a vegetation map (share of points 3-25 cm up that are green-ish) for grass placement.

Writes:
    work/<PLOT>/00_ground_ortho.png    RGBA (A = scan coverage), north up (row 0 = max y), one pixel per --px metres
    work/<PLOT>/00_ground_veg.png      grey: vegetation share 0-255, same grid
    work/<PLOT>/00_ground_ortho.json   extent (UTM and relative to the environment origin), px,
                                       counts
and copies them to Assets/Environments/<PLOT>/ground_ortho.png / .json (+ ground_veg.png) for the
builder (the next scene build drapes the photo over the terrain).

Usage:
    python unity/ground_ortho.py MIR3 [--px 0.05] [--max-hag 0.2] [--area-floor 0.75]
        [--unity-project ../My_VR_tree/My_VR_tree]
"""
import argparse
import json
import shutil
from pathlib import Path

import laspy
import numpy as np
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # shared pipeline_paths module
from pipeline_paths import UNITY_PROJECT, plot_cloud, plot_dir

CHUNK = 5_000_000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plot")
    ap.add_argument("--px", type=float, default=0.05)
    ap.add_argument("--max-hag", type=float, default=0.2)
    ap.add_argument("--shadow-lift", type=float, default=0.9, help="0 keeps the survey shadows, 1 lifts them fully")
    ap.add_argument("--area-floor", type=float, default=0.75,
                    help="large-shadow lift target, x the plot's median brightness (MIR1: 0.9)")
    ap.add_argument("--unity-project", type=Path, default=UNITY_PROJECT, help="default: UNITY_PROJECT (pipeline_paths)")
    ap.add_argument("--laz", type=Path, help="plot cloud (default: <ORCHARD_DATA>/<PLOT>.laz, pipeline_paths.plot_cloud)")
    args = ap.parse_args()

    env_dir = args.unity_project / "Assets" / "Environments" / args.plot
    env = json.loads((env_dir / "environment.json").read_text())
    ox, oy, _ = env["origin_utm"]
    t = env["terrain"]
    half = t["cell"] / 2
    # terrain grid points span x0 .. x0 + (nx-1)*cell; the photo covers the cells around them
    ex0, ey0 = ox + t["x0"] - half, oy + t["y0"] - half
    ew, eh = t["nx"] * t["cell"], t["ny"] * t["cell"]
    W, H = int(round(ew / args.px)), int(round(eh / args.px))

    dtm = np.load(plot_dir(args.plot) / "00_dtm.npz")
    z, c0, x0, y0 = dtm["z"], float(dtm["cell"]), float(dtm["x0"]), float(dtm["y0"])
    interp = RegularGridInterpolator((x0 + (np.arange(z.shape[0]) + 0.5) * c0, y0 + (np.arange(z.shape[1]) + 0.5) * c0),
                                     z, bounds_error=False, fill_value=None)

    rgb_sum = np.zeros((W * H, 3))
    count = np.zeros(W * H)
    veg_n = np.zeros(W * H)
    low_n = np.zeros(W * H)
    laz = args.laz or plot_cloud(args.plot)
    total = kept = 0
    scale = None
    with laspy.open(laz) as r:
        for ch in r.chunk_iterator(CHUNK):
            x, y = np.asarray(ch.x), np.asarray(ch.y)
            inside = (x >= ex0) & (x < ex0 + ew) & (y >= ey0) & (y < ey0 + eh)
            total += len(x)
            if not inside.any():
                continue
            x, y, zz = x[inside], y[inside], np.asarray(ch.z)[inside]
            hag = zz - interp(np.column_stack([x, y]))
            rgb = np.column_stack([np.asarray(ch.red)[inside], np.asarray(ch.green)[inside],
                                   np.asarray(ch.blue)[inside]]).astype(np.float64)
            if scale is None:
                scale = 65535.0 if rgb.max() > 255 else 255.0
            rgb /= scale
            ix = ((x - ex0) / args.px).astype(np.int64)
            iy = ((ey0 + eh - y) / args.px).astype(np.int64)  # row 0 = north (max y)
            cell = np.clip(iy, 0, H - 1) * W + np.clip(ix, 0, W - 1)
            ground = (hag > -0.15) & (hag < args.max_hag)
            kept += int(ground.sum())
            np.add.at(count, cell[ground], 1)
            for k in range(3):
                np.add.at(rgb_sum[:, k], cell[ground], rgb[ground, k])
            low = (hag > 0.03) & (hag < 0.25)
            green = low & (rgb[:, 1] > rgb[:, 0] * 1.02) & (rgb[:, 1] > rgb[:, 2] * 1.08)
            np.add.at(low_n, cell[low], 1)
            np.add.at(veg_n, cell[green], 1)
            print(f"  {total / 1e6:.0f} M points read, {kept / 1e6:.1f} M ground in the area", flush=True)

    measured = count > 0
    img = np.zeros((W * H, 3))
    img[measured] = rgb_sum[measured] / count[measured, None]
    img = img.reshape(H, W, 3)
    holes = ~measured.reshape(H, W)
    # foreign objects lying on the ground (MIR1: a red one) are not soil or plants: strongly red or
    # blue / purple pixels (orange litter, brown soil, green and straw are kept) and a 10 cm rim
    # around them are treated as gaps, filled from the ground around them
    r_, g_, b_ = img[..., 0], img[..., 1], img[..., 2]
    mx, mn = img.max(-1), img.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    hue = np.degrees(np.arctan2(np.sqrt(3) * (g_ - b_), 2 * r_ - g_ - b_)) % 360
    foreign = ~holes & ((((hue < 12) | (hue > 330)) & (sat > 0.35)) | ((hue > 190) & (hue <= 330) & (sat > 0.3)))
    foreign = binary_dilation(foreign, iterations=max(1, int(round(0.1 / args.px))))
    holes = holes | foreign
    if holes.any():
        _, (ri, ci) = distance_transform_edt(holes, return_indices=True)
        filled = img[ri, ci]
        soft = np.stack([gaussian_filter(filled[..., k], 3) for k in range(3)], -1)
        img = np.where(holes[..., None], soft, img)
    # soften the survey's shadows: lift pixels darker than their surroundings, keep the hue
    lum = img.mean(-1)
    sig = 3.0 / args.px / 2  # crown shadows are 2-3 m wide
    w = gaussian_filter((~holes).astype(float), sig)
    surround = gaussian_filter(np.where(holes, 0, lum), sig) / np.maximum(w, 1e-6)
    gain = np.clip(surround / np.maximum(lum, 1e-3), 1.0, 3.0)
    img = img * (1 + (gain - 1) * args.shadow_lift)[..., None]
    # large shadows (hedges, buildings, a low sun: wider than the local surround) are left after
    # that: lift areas (~1 m blur) darker than 75 % of the plot's median brightness towards it
    lum = img.mean(-1)
    cov = ~holes
    area = gaussian_filter(lum, 1.0 / args.px)  # over filled gaps too (sparse scan fringes)
    floor = args.area_floor * np.median(lum[cov])
    gain = np.clip(floor / np.maximum(area, 1e-3), 1.0, 2.5)
    img = img * (1 + (gain - 1) * args.shadow_lift)[..., None]
    # scan coverage -> alpha
    # judged at a 2 m scale, so small gaps inside the scan (under dense crowns) count as inside
    cover = gaussian_filter((count.reshape(H, W) >= 2).astype(float), 2.0 / args.px)
    alpha = np.clip((cover - 0.15) / 0.3, 0, 1)
    veg = np.where(low_n > 0, veg_n / np.maximum(low_n, 1), 0).reshape(H, W)
    veg = gaussian_filter(veg, 2)

    out = plot_dir(args.plot)
    rgba = np.concatenate([np.clip(img, 0, 1), alpha[..., None]], -1)
    Image.fromarray((rgba * 255).astype(np.uint8), "RGBA").save(out / "00_ground_ortho.png")
    Image.fromarray((np.clip(veg, 0, 1) * 255).astype(np.uint8)).save(out / "00_ground_veg.png")
    meta = {"plot": args.plot, "px": args.px, "width": W, "height": H, "max_hag": args.max_hag,
            "extent_utm": [ex0, ey0, ex0 + ew, ey0 + eh],
            "extent_rel_origin": [ex0 - ox, ey0 - oy, ex0 + ew - ox, ey0 + eh - oy],
            "points_read": total, "ground_points": kept,
            "measured_share": round(float(measured.mean()), 3),
            "foreign_share": round(float(foreign.mean()), 4)}
    (out / "00_ground_ortho.json").write_text(json.dumps(meta, indent=1))
    for f in ("00_ground_ortho.png", "00_ground_veg.png", "00_ground_ortho.json"):
        shutil.copy2(out / f, env_dir / f.replace("00_", ""))
    print(f"{out / '00_ground_ortho.png'}: {W} x {H} px at {args.px} m, "
          f"{100 * measured.mean():.0f} % measured, {kept / 1e6:.1f} M ground points")


if __name__ == "__main__":
    main()
