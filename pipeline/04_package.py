"""Phases 5-6: package finished trees for the simulator's RuntimeTreePackageLoader.

Usage:
    python pipeline/04_package.py Tree_002 [Tree_003 ...] [--out packages/TreePackages] [--id-prefix TP_]

For the headset (merged into the team's manifest), use unique names:
    python pipeline/04_package.py Tree_001 ... --id-prefix TP_ --out packages/quest/TreePackages
    unity/quest_trees.sh push

Per tree, from its folder work/<PLOT>/trees/<Tree_ID>/ (outputs of 01-03):
    <out>/<Tree_ID>/tree.glb         the mesh (04_tree.glb)
    <out>/<Tree_ID>/branches.json    branch hierarchy: id, parent, children, depth, length,
                                     radii, polyline (so a cut can remove a whole subtree)
    <out>/<Tree_ID>/colliders.json   grab/cut capsules along the skeleton, each with its
                                     branch id (thin shoots get a minimum radius)
    <out>/<Tree_ID>/tree_info.json   provenance and stats (NOT metadata.json: the loader
                                     overwrites that file after it exports its point cloud)
and <out>/tree_manifest.json (entries added or updated, other trees kept).

Coordinates in branches.json / colliders.json are in the tree's Unity-local frame, the same
frame as the mesh once glTFast has loaded tree.glb: metres, Y up, trunk base at the origin.
Blender/pipeline (x, y, z; Z up) -> Unity (-x, z, -y). Verified with glTFast 6.20.

Mesh vertex data in Unity (also verified): uv2 = (branch id, depth), uv3 = (distance along the
branch from its fork in m, local radius in m), colors = scan colour.
"""
import argparse
import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np

from pipeline_paths import ROOT, tree_dir
CAPSULE_MAX_LEN_M = 0.30     # a capsule covers at most this much branch...
CAPSULE_MAX_BEND_DEG = 25.0  # ...and starts a new one when the branch bends more than this
CAPSULE_MIN_RADIUS_M = 0.015  # thin shoots are the main pruning targets: keep them grabbable
SPECIES = "pistachio (Pistacia vera)"


def to_unity(p):
    p = np.asarray(p, dtype=float)
    return np.stack([-p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def r4(a):
    return np.round(np.asarray(a, dtype=float), 4).tolist()


def trunk_radius_fn(profile):
    """Mean measured trunk radius at a height (the lofted trunk is wider than the skeleton)."""
    if not profile:
        return lambda z: 0.0
    z = np.array(profile["z"])
    r = np.array(profile["radius"]).mean(axis=1)
    return lambda q: float(np.interp(q, z, r, left=0.0, right=0.0))


def capsules_for_branch(b, xyz, radius, trunk_r):
    ids = b["nodes"]
    pts = xyz[ids]
    rad = radius[ids].copy()
    if b["parent"] < 0:  # trunk: use the measured outline where it is wider
        rad = np.maximum(rad, [trunk_r(p[2]) for p in pts])
    caps = []
    start = 0
    while start < len(ids) - 1:
        end = start + 1
        span_dir = pts[end] - pts[start]
        span_dir /= max(np.linalg.norm(span_dir), 1e-9)
        while end < len(ids) - 1:
            nxt = pts[end + 1] - pts[end]
            nxt_len = np.linalg.norm(nxt)
            total = np.linalg.norm(pts[end + 1] - pts[start])
            bend = np.degrees(np.arccos(np.clip(nxt @ span_dir / max(nxt_len, 1e-9), -1, 1)))
            if total > CAPSULE_MAX_LEN_M or bend > CAPSULE_MAX_BEND_DEG:
                break
            end += 1
        r = max(float(rad[start:end + 1].mean()), CAPSULE_MIN_RADIUS_M)
        caps.append((pts[start], pts[end], r))
        start = end
    return caps


def package_tree(tree_id, out_root, id_prefix=""):
    work = tree_dir(tree_id)
    package_id = id_prefix + tree_id  # unique name in a shared manifest (e.g. TP_Tree_002)
    skel = json.loads((work / "02_skeleton.json").read_text())
    meta = json.loads((work / "metadata.json").read_text())
    mesh_stats = json.loads((work / "03_mesh_stats.json").read_text())
    nodes, branches = skel["nodes"], skel["branches"]
    xyz = np.array([n["xyz"] for n in nodes])
    radius = np.array([n["radius"] for n in nodes])
    trunk_r = trunk_radius_fn(skel.get("trunk_profile"))

    dst = out_root / package_id
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "tree.glb").unlink(missing_ok=True)   # a hard link to 04_tree.glb (old copies) would be the same file
    shutil.copy(work / "04_tree.glb", dst / "tree.glb")

    children = {b_id: [] for b_id in range(len(branches))}
    for i, b in enumerate(branches):
        if b["parent"] >= 0:
            children[b["parent"]].append(i)
    branch_rows = []
    for i, b in enumerate(branches):
        ids = b["nodes"]
        branch_rows.append({
            "id": i, "parent": b["parent"], "children": children[i], "depth": b["depth"],
            "length_m": round(float(b["length_m"]), 3),
            "base_radius_m": round(float(radius[ids[1] if b["parent"] >= 0 and len(ids) > 1 else ids[0]]), 4),
            "tip_radius_m": round(float(radius[ids[-1]]), 4),
            "fork_point": r4(to_unity(xyz[ids[0]])),
            "points": r4(to_unity(xyz[ids])),
            "radii": r4(radius[ids]),
        })
    (dst / "branches.json").write_text(json.dumps({
        "treeId": package_id,
        "frame": "tree-local Unity: metres, Y up; pipeline (x,y,z) -> (-x,z,-y); same as the loaded tree.glb",
        "notes": [
            "points[0] is the fork the branch shares with its parent (for the trunk: its base).",
            "depth: 0 trunk, 1 main limb, 2 secondary, 3+ shoots.",
            "Mesh: uv2 = (branch id, depth), uv3 = (distance along the branch from points[0] in m, radius in m).",
            "Cutting branch b at distance d: remove triangles with uv2.x == b and uv3.x > d, "
            "plus every triangle whose uv2.x is a descendant of b (follow children).",
        ],
        "branches": branch_rows,
    }))

    caps = []
    for i, b in enumerate(branches):
        for p0, p1, r in capsules_for_branch(b, xyz, radius, trunk_r):
            caps.append({"branch": i, "p0": r4(to_unity(p0)), "p1": r4(to_unity(p1)), "radius": round(r, 4)})
    (dst / "colliders.json").write_text(json.dumps({
        "treeId": package_id,
        "frame": "tree-local Unity: metres, Y up (same as branches.json and the loaded tree.glb)",
        "notes": [
            "One capsule per straight-ish stretch of a branch (<= %.2f m, bends <= %.0f deg)."
            % (CAPSULE_MAX_LEN_M, CAPSULE_MAX_BEND_DEG),
            "radius = mean branch radius over the stretch, at least %.3f m so thin shoots stay grabbable."
            % CAPSULE_MIN_RADIUS_M,
            "Unity CapsuleCollider: centre = (p0+p1)/2, direction along p1-p0, height = |p1-p0| + 2*radius.",
        ],
        "capsules": caps,
    }))

    height = float(xyz[:, 2].max() - xyz[:, 2].min())
    info = {
        "treeId": package_id, "pipelineTreeId": tree_id, "species": SPECIES, "generated": date.today().isoformat(),
        "source": {"laz": meta["source"], "crs": meta.get("crs"), "offset_xyz": meta["offset_xyz"],
                   "point_counts": meta["point_counts"]},
        "tree": {"height_m": round(height, 2), "branches": len(branches),
                 "branches_per_depth": skel["stats"]["branches_per_depth"],
                 "trunk_base_radius_m": round(float(radius[branches[0]["nodes"][0]]), 3)},
        "mesh": {k: mesh_stats.get(k) for k in ("triangles", "vertices", "mesher", "loose_parts",
                                                 "boundary_edges", "non_manifold_edges")},
        "colliders": len(caps),
        "pipeline": "tree-pipeline 01_prepare -> 02_skeleton -> 02b_clean_skeleton -> 03_mesh_blender -> 04_package",
    }
    (dst / "tree_info.json").write_text(json.dumps(info, indent=2))

    return {
        "treeId": package_id,
        "displayName": f"Pistachio {tree_id.split('_')[-1]}" + (" (pipeline)" if id_prefix else ""),
        "modelObjPath": "",
        "modelGlbPath": f"{package_id}/tree.glb",
        "pointCloudPath": f"{package_id}/pointcloud.ply",   # written by the loader from the mesh
        "metadataPath": f"{package_id}/metadata.json",      # written/overwritten by the loader
        "annotationPath": f"{package_id}/annotations.json",
    }, {"tree": package_id, "branches": len(branches), "capsules": len(caps), "height_m": round(height, 2),
        "glb_mb": round((dst / "tree.glb").stat().st_size / 1e6, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trees", nargs="+")
    ap.add_argument("--out", type=Path, default=ROOT / "packages" / "TreePackages")
    ap.add_argument("--id-prefix", default="",
                    help="prefix for tree ids/folders, to avoid clashes in a shared manifest (e.g. TP_)")
    ap.add_argument("--usable-only", action="store_true",
                    help="only trees validate_trees.py (or a review) passed as usable; drop the rest from this manifest")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    manifest_path = args.out / "tree_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.setdefault("datasetName", "CSIC pistachio orchard (MIR3), tree-pipeline")
    manifest["coordinateFrame"] = "tree-local Unity: metres, Y up, trunk base at origin"
    manifest["note"] = ("Generated by orchard3d pipeline/04_package.py. Per tree: tree.glb (uv2 = branch id/depth, "
                        "uv3 = distance along branch/radius), branches.json, colliders.json, tree_info.json.")
    trees = {t["treeId"]: t for t in manifest.get("trees", [])}

    for tree_id in args.trees:
        val = tree_dir(tree_id) / "validation.json"
        if args.usable_only:
            if not val.exists():
                raise SystemExit(f"{tree_id}: no validation.json, run pipeline/validate_trees.py first")
            v = json.loads(val.read_text())["verdict"]
            if v != "usable":
                pkg_id = f"{args.id_prefix}{tree_id}"
                if trees.pop(pkg_id, None) is not None:
                    shutil.rmtree(args.out / pkg_id, ignore_errors=True)
                print(json.dumps({"tree": tree_id, "skipped": f"{v} (validate_trees.py / review)"}))
                continue
        entry, summary = package_tree(tree_id, args.out, args.id_prefix)
        trees[entry["treeId"]] = entry
        print(json.dumps(summary))
    manifest["trees"] = [trees[k] for k in sorted(trees)]
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"manifest: {manifest_path} ({len(manifest['trees'])} trees)")


if __name__ == "__main__":
    main()
