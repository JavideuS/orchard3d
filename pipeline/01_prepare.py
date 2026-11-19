"""Phase 1: recentre, clean and voxel-downsample a single-tree LAZ cloud.

A ground/grass patch left in the cloud is removed first, but only when clearly present
(see remove_ground).

Usage:
    python pipeline/01_prepare.py <tree.laz> <work_dir> [--no-clean] [--voxel-mm 40 20 ...]

Exact duplicate points (20-50% of the raw plot clouds) are removed after the cleaning, whose
thresholds were set with them present (--keep-duplicates: not removed).

Writes into <work_dir>:
    01_clean.ply            full-resolution coloured cloud, trunk base at (0, 0, 0);
                            the colour reference for later phases
    01_voxel<N>mm.ply       downsampled working cloud, colour averaged per voxel
    metadata.json           source file, original offset, point counts
"""
import argparse
import json
from pathlib import Path

import laspy
import numpy as np
import open3d as o3d

SOR_NEIGHBOURS = 12
SOR_STD = 2.0
RADIUS_M = 0.015
RADIUS_MIN_POINTS = 4
TRUNK_BASE_SLICE_M = 0.10  # lowest slice used to locate the trunk base
DEFAULT_VOXEL_MM = [40]  # 4 cm still traces the thin top shoots of Tree_002
GROUND_BAND_M = 0.15     # ground check: points this close to the lowest point...
GROUND_TRUNK_SLAB_M = (0.20, 0.40)  # ...compared with the trunk measured at this height above it
GROUND_FAR_FACTOR = 1.8  # "far": more than this x the trunk radius from the trunk centre
GROUND_DETECT_SHARE = 0.25  # only filter if this share of the low band is far (Tree_006: 70%, good trees <= 4%)
MOUND_TOP_M = 0.35       # when ground was found: also clear soil heaped against the trunk below this...
MOUND_TRUNK_SLAB_M = (0.35, 0.60)  # ...using the clean trunk measured here (centre line extended down)
MOUND_FAR_FACTOR = 1.6   # ...removing points farther than this x that trunk radius from its centre line


def load_laz(path):
    las = laspy.read(path)
    xyz = np.vstack([las.x, las.y, las.z]).T  # float64, real-world UTM
    rgb = np.vstack([las.red, las.green, las.blue]).T.astype(np.float64)
    rgb /= 65535.0 if rgb.max() > 255 else 255.0
    return xyz, rgb


def remove_ground(xyz, rgb):
    """Drop a ground/grass patch left in the tree cloud (e.g. Tree_006).

    Only acts when it is clearly there: if at least GROUND_DETECT_SHARE of the points in the
    lowest GROUND_BAND_M lie farther than GROUND_FAR_FACTOR x the trunk radius from the trunk
    centre (both measured on the trunk at GROUND_TRUNK_SLAB_M), those far low points are
    removed, plus soil heaped against the trunk up to MOUND_TOP_M (see below). Otherwise
    nothing changes."""
    z_min = xyz[:, 2].min()
    slab = xyz[(xyz[:, 2] > z_min + GROUND_TRUNK_SLAB_M[0]) & (xyz[:, 2] < z_min + GROUND_TRUNK_SLAB_M[1])]
    info = {"detected": False, "removed": 0}
    if len(slab) < 30:
        return xyz, rgb, info
    centre = np.median(slab[:, :2], axis=0)
    trunk_r = np.median(np.linalg.norm(slab[:, :2] - centre, axis=1))
    low = xyz[:, 2] < z_min + GROUND_BAND_M
    far = low & (np.linalg.norm(xyz[:, :2] - centre, axis=1) > GROUND_FAR_FACTOR * trunk_r)
    share = far.sum() / max(low.sum(), 1)
    info.update({"far_share_of_low_band": round(float(share), 3), "trunk_radius_m": round(float(trunk_r), 3)})
    if share < GROUND_DETECT_SHARE:
        return xyz, rgb, info
    info.update({"detected": True, "removed": int(far.sum())})
    xyz, rgb = xyz[~far], rgb[~far]

    # Soil heaped against one side of the trunk rises above the low band (Tree_006: up to
    # ~25 cm). Measure the trunk where it is clean, extend its centre line down (trunks lean),
    # and drop points below MOUND_TOP_M clearly outside it.
    zs = np.linspace(z_min + MOUND_TRUNK_SLAB_M[0], z_min + MOUND_TRUNK_SLAB_M[1], 6)
    centres, radii = [], []
    for lo, hi in zip(zs[:-1], zs[1:]):
        sl = xyz[(xyz[:, 2] >= lo) & (xyz[:, 2] < hi), :2]
        if len(sl) >= 30:
            c = np.median(sl, axis=0)
            centres.append([(lo + hi) / 2, *c])
            radii.append(np.median(np.linalg.norm(sl - c, axis=1)))
    if len(centres) >= 3:
        centres = np.array(centres)
        fit = [np.polyfit(centres[:, 0], centres[:, j], 1) for j in (1, 2)]
        r_up = float(np.median(radii))
        below = xyz[:, 2] < z_min + MOUND_TOP_M
        axis = np.stack([np.polyval(fit[0], xyz[:, 2]), np.polyval(fit[1], xyz[:, 2])], axis=1)
        mound = below & (np.linalg.norm(xyz[:, :2] - axis, axis=1) > MOUND_FAR_FACTOR * r_up)
        info.update({"mound_removed": int(mound.sum()), "upper_trunk_radius_m": round(r_up, 3)})
        xyz, rgb = xyz[~mound], rgb[~mound]
    return xyz, rgb, info


def trunk_base(xyz):
    z_min = xyz[:, 2].min()
    base = xyz[xyz[:, 2] < z_min + TRUNK_BASE_SLICE_M]
    return np.array([np.median(base[:, 0]), np.median(base[:, 1]), z_min])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("laz", type=Path)
    ap.add_argument("work_dir", type=Path)
    ap.add_argument("--no-clean", action="store_true", help="only recentre")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="keep exact duplicate points (the behaviour before Nov 18)")
    ap.add_argument("--voxel-mm", type=int, nargs="*", default=DEFAULT_VOXEL_MM,
                    help="voxel sizes in mm for downsampled copies (none: skip)")
    args = ap.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    xyz, rgb = load_laz(args.laz)
    n_input = len(xyz)
    xyz, rgb, ground = remove_ground(xyz, rgb)
    offset = trunk_base(xyz)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz - offset)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    counts = {"input": n_input}
    if ground["detected"]:
        counts["after_ground"] = len(pcd.points)

    if not args.no_clean:
        pcd, _ = pcd.remove_statistical_outlier(SOR_NEIGHBOURS, SOR_STD)
        counts["after_sor"] = len(pcd.points)
        pcd, _ = pcd.remove_radius_outlier(RADIUS_MIN_POINTS, RADIUS_M)
        counts["after_radius"] = len(pcd.points)

    if not args.keep_duplicates:
        # AFTER the cleaning: the outlier filters' thresholds were set on clouds that hold the duplicates
        # (removing them first made the filters drop ~78% of the real points on MIR2: Nov 18). Duplicates
        # are removed for the later stages, where they doubled the point counts of the radius fits.
        _, idx = np.unique(np.asarray(pcd.points), axis=0, return_index=True)
        pcd = pcd.select_by_index(np.sort(idx).tolist())
        counts["after_dedup"] = len(pcd.points)

    o3d.io.write_point_cloud(str(args.work_dir / "01_clean.ply"), pcd)

    for mm in args.voxel_mm:
        down = pcd.voxel_down_sample(mm / 1000.0)  # averages position and colour per voxel
        o3d.io.write_point_cloud(str(args.work_dir / f"01_voxel{mm}mm.ply"), down)
        counts[f"voxel_{mm}mm"] = len(down.points)

    meta = {
        "source": str(args.laz.resolve()),
        "crs": "EPSG:25830",
        "offset_xyz": offset.tolist(),
        "point_counts": counts,
        "cleaning": None if args.no_clean else {
            "sor_neighbours": SOR_NEIGHBOURS, "sor_std": SOR_STD,
            "radius_m": RADIUS_M, "radius_min_points": RADIUS_MIN_POINTS,
        },
    }
    if ground["detected"]:  # only recorded when the filter ran, so other trees' metadata is unchanged
        meta["ground_filter"] = {**ground, "band_m": GROUND_BAND_M, "far_factor": GROUND_FAR_FACTOR}
    (args.work_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
