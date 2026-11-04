"""Shareable tree clouds: Stage 0's trees with the sky tint replaced by the mesh colours.

Photogrammetry paints thin crown wood with the sky behind it (MIR1: up to 98% of the top
twigs blue). Phase 3 rebuilds those colours on the skeleton: a mostly tinted node takes its
parent branch's hue at the brightness of untinted bark at the same height, since brightness
changes with height (in the most tinted MIR1 trees it roughly doubles from base to top). This writes the same colours back onto the cloud: every tinted
point takes the colour of its nearest skeleton node (03_node_colours.npz in the tree's folder). Untinted
points and all geometry are left exactly as scanned. The originals in work/ are not touched.

Usage:
    python pipeline/05_export_clouds.py MIR1 [--usable-only]

Reads work/<PLOT>/00_trees_only.laz. Writes exports/<PLOT>/:
    <PLOT>_trees_only.laz    every tree, with TreeId and Recoloured (1 = colour rebuilt)
    trees/<PLOT>_T<NN>.laz   one file per tree, same dimensions
    manifest.json            per tree: points, share recoloured, validator verdict, brightness by height
    README.md                what was changed and why, for whoever receives the files
--usable-only leaves out trees the validator rejected or called young (validate_trees.py).
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree

from pipeline_paths import ROOT, plot_dir, tree_dir
SKY_BLUE_MARGIN = 0.02  # as 03_mesh_blender.py
TINTED_TREE_PCT = 20    # README quotes the brightness profile of trees at least this tinted


def sky_tinted(rgb):
    return rgb[:, 2] - np.maximum(rgb[:, 0], rgb[:, 1]) > SKY_BLUE_MARGIN


def recolour(xyz, rgb16, tree_id):
    """New 16-bit RGB for one tree's points and the mask of points changed (None: tree not meshed)."""
    work = tree_dir(tree_id)
    if not (work / "03_node_colours.npz").exists():
        return rgb16, np.zeros(len(xyz), bool), None
    nc = np.load(work / "03_node_colours.npz")
    offset = np.array(json.loads((work / "metadata.json").read_text())["offset_xyz"])
    dist, owner = cKDTree(nc["xyz"]).query(xyz - offset)
    tinted = sky_tinted(rgb16 / 65535.0)
    out = rgb16.copy()
    out[tinted] = np.round(nc["rgb"][owner[tinted]] * 65535).astype(np.uint16)
    lum = nc["lum"]
    info = {"node_dist_median_m": round(float(np.median(dist)), 3),
            "bark_brightness_low": round(float(lum[0]), 3), "bark_brightness_top": round(float(lum[-1]), 3)}
    return out, tinted, info


def write_subset(las, keep, path):
    sub = laspy.LasData(copy.deepcopy(las.header))
    sub.points = las.points[keep].copy()
    sub.write(path)


README = """# {plot}: tree point clouds

Trees extracted from the photogrammetry scan `{source}`: ground, grass and non-tree objects
removed, every tree a separate `TreeId`. `{plot}_trees_only.laz` holds all of them;
`trees/` has one file per tree. Coordinates are the scan's own ({crs}), unchanged.

## Colours were partly reconstructed

Against the sky, thin branches pick up its colour in photogrammetry: in this plot
{tinted_pct:.0f}% of the tree points came out sky-blue, mostly in the crown. Those points (blue
above both red and green by more than {margin}) got a new colour; the extra dimension
`Recoloured` is 1 for them and 0 for points that keep their scanned colour. Geometry is
untouched and no points were added or removed.

The new colour cannot come from the neighbouring points, since in the crown they are tinted
too. It comes from the tree's structure instead. Each tree was reduced to a skeleton (its
branches and which branch grows from which). A tinted branch takes the bark colour of the
branch it grows from, at the brightness of untinted bark at the same height. Height
matters because brightness changes along the tree with the light: in the most tinted trees
({bright_trees}) the median untinted brightness rises from {lum_low:.2f} at the base to {lum_top:.2f}
at the top (0 to 1 scale), so the parent's colour alone made their crowns too dark. Each tree
uses its own profile; the table gives its base and top values.

The same colours are used on the 3D meshes made from these trees.

## Files

| tree | points | recoloured | bark brightness base / top | usable for meshing |
|---|---:|---:|---:|---|
{rows}

"Usable for meshing" is the pipeline's continuity check. Rejected trees lost too much thin
wood in the scan to be rebuilt as meshes, but their points are as valid as the others.
"Young" trees are whole but too small for the current use (few, short branches).
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plot")
    ap.add_argument("--usable-only", action="store_true", help="leave out trees the validator rejected or called young")
    args = ap.parse_args()

    src = plot_dir(args.plot) / "00_trees_only.laz"
    names = {int(t["name"].rsplit("_T", 1)[1]): t["name"]  # TreeId -> tree name (00_extract_trees.py)
             for t in json.loads((plot_dir(args.plot) / "00_metadata.json").read_text())["segmentation"]["trees"]}
    las = laspy.read(src)
    tree = np.asarray(las.TreeId)
    xyz = np.vstack([las.x, las.y, las.z]).T
    rgb = np.vstack([las.red, las.green, las.blue]).T
    flag = np.zeros(len(xyz), np.uint8)
    keep = np.ones(len(xyz), bool)
    rows = []
    for t in np.unique(tree):
        tid = names[int(t)]
        m = tree == t
        rgb[m], changed, info = recolour(xyz[m], rgb[m], tid)
        flag[np.flatnonzero(m)[changed]] = 1
        val = tree_dir(tid) / "validation.json"
        verdict = json.loads(val.read_text())["verdict"] if val.exists() else "not checked"
        if args.usable_only and verdict in ("reject", "young"):
            keep[m] = False
        rows.append({"tree": tid, "points": int(m.sum()), "recoloured_pct": round(float(changed.mean() * 100), 1),
                     "verdict": verdict, "meshed": info is not None, **(info or {})})
        print(f"{tid}  {m.sum():8d} pts  {rows[-1]['recoloured_pct']:5.1f}% recoloured  {verdict}")

    las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    las.add_extra_dim(laspy.ExtraBytesParams(name="Recoloured", type=np.uint8,
                                             description="1: colour rebuilt from skeleton"))
    las.Recoloured = flag

    out = ROOT / "exports" / args.plot
    if (out / "trees").exists():
        shutil.rmtree(out / "trees")
    (out / "trees").mkdir(parents=True)
    write_subset(las, keep, out / f"{args.plot}_trees_only.laz")
    shared = [r for r in rows if not (args.usable_only and r["verdict"] in ("reject", "young"))]
    for r in shared:
        write_subset(las, tree == int(r["tree"][-2:]), out / "trees" / f"{r['tree']}.laz")

    meshed = [r for r in shared if r["meshed"]]
    tinted = [r for r in meshed if r["recoloured_pct"] >= TINTED_TREE_PCT] or meshed
    (out / "manifest.json").write_text(json.dumps(
        {"source": str(src.relative_to(ROOT)), "usable_only": args.usable_only, "trees": shared}, indent=2))
    (out / "README.md").write_text(README.format(
        plot=args.plot, source=f"{args.plot}.laz", crs=json.loads((tree_dir(meshed[0]["tree"]) /
                                                                   "metadata.json").read_text())["crs"],
        tinted_pct=flag[keep].mean() * 100, margin=SKY_BLUE_MARGIN,
        bright_trees=", ".join(r["tree"] for r in tinted), lum_low=np.mean([r["bark_brightness_low"] for r in tinted]),
        lum_top=np.mean([r["bark_brightness_top"] for r in tinted]),
        rows="\n".join(f"| {r['tree']} | {r['points']:,} | {r['recoloured_pct']}% | "
                       f"{r.get('bark_brightness_low', '-')} / {r.get('bark_brightness_top', '-')} | "
                       f"{'no' if r['verdict'] == 'reject' else 'yes' if r['verdict'] == 'usable' else r['verdict']} |"
                       for r in shared)))
    print(f"wrote {out} ({len(shared)} trees, {keep.sum():,} points, {flag[keep].mean() * 100:.1f}% recoloured)")


if __name__ == "__main__":
    main()
