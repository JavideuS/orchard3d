"""Shape-check scene: finished trees in a grid, spread apart, each labelled (runs inside Blender).

Usage:
    blender -b --factory-startup --python pipeline/make_check_scene.py -- <out.blend> <Tree_ID> [...]
        [--cols 4] [--compare backups/regression/<name>] [--by-verdict]

Each tree is 04_tree.glb in its folder (pipeline_paths.py). With --compare, the same tree's 04_tree.glb from
<compare>/<Tree_ID>/ is placed just behind it (+Y), labelled "<Tree_ID> before", so old and
new can be judged side by side. With --by-verdict, trees are grouped by the validator's
verdict (validation.json): one block of rows and one collection per group
(usable, borderline, young, reject), so a group can be hidden from the outliner.
Open the .blend in Solid shading for a plain shape check.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))  # Blender doesn't add the script's folder
from pipeline_paths import ROOT, tree_dir  # noqa: E402

GAP_M = 0.8  # free space between neighbouring crowns
GROUPS = ["usable", "borderline", "young", "reject", "not checked"]


def import_glb(path, name):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    for o in set(bpy.data.objects) - before - set(objs):
        bpy.data.objects.remove(o)  # glTF import adds empty nodes; keep only meshes
    for o in objs:
        o.name = name
    return objs


def footprint(objs):
    xs, ys = [], []
    for o in objs:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            xs.append(w.x)
            ys.append(w.y)
    return max(xs) - min(xs), max(ys) - min(ys)


def verdict(tree):
    val = tree_dir(tree) / "validation.json"
    return json.loads(val.read_text())["verdict"] if val.exists() else "not checked"


def move_to(objs, coll):
    for o in objs:
        for c in o.users_collection:
            c.objects.unlink(o)
        coll.objects.link(o)


def label(text, x, y, size=0.25):
    curve = bpy.data.curves.new(text, "FONT")
    curve.body = text
    curve.size = size
    curve.align_x = "CENTER"
    obj = bpy.data.objects.new(f"label_{text}", curve)
    obj.location = (x, y, 0.0)
    bpy.context.collection.objects.link(obj)
    return obj


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("trees", nargs="+")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--compare", type=Path, help="folder with <Tree_ID>/04_tree.glb of an older version")
    ap.add_argument("--by-verdict", action="store_true", help="group rows and collections by validator verdict")
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    placed = []  # (tree id, new objs, old objs)
    for t in args.trees:
        new = import_glb(tree_dir(t) / "04_tree.glb", t)
        old = []
        if args.compare:
            src = (ROOT / args.compare if not args.compare.is_absolute() else args.compare) / t / "04_tree.glb"
            if src.exists():
                old = import_glb(src, f"{t}_before")
        placed.append((t, new, old))

    cell = max(max(footprint(objs)) for _, n, o in placed for objs in (n, o) if objs) + GAP_M
    row_depth = cell * (2 if args.compare else 1) + GAP_M
    groups = {}
    for item in placed:
        groups.setdefault(verdict(item[0]) if args.by_verdict else "", []).append(item)
    row = 0
    for g in sorted(groups, key=lambda g: GROUPS.index(g) if g in GROUPS else -1):
        coll = bpy.context.scene.collection
        if g:
            coll = bpy.data.collections.new(f"{g} ({len(groups[g])})")
            bpy.context.scene.collection.children.link(coll)
            move_to([label(g.upper(), -cell, -row * row_depth, 0.5)], coll)
        for i, (t, new, old) in enumerate(groups[g]):
            x, y = (i % args.cols) * cell, -(row + i // args.cols) * row_depth
            for o in new:
                o.location = (x, y, 0)
            objs = new + old + [label(t, x, y - cell / 2)]
            for o in old:
                o.location = (x, y + cell, 0)
            if old:
                objs.append(label(f"{t} before", x, y + cell / 2))
            move_to(objs, coll)
        row += -(-len(groups[g]) // args.cols) + (1 if g else 0)  # an empty row between groups

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out.resolve()))
    print(f"saved {args.out} ({len(placed)} trees, cell {cell:.2f} m)")


main()
