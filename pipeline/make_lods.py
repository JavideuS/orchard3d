"""Lighter versions of each tree for distance (LOD), run inside Blender.

Per tree folder: 04_tree.glb (60k triangles: the cuttable tree) ->
    04_tree_lod0.glb   --lod0 share of the tree's triangles (default 0.42: 25k of a 60k tree): near,
                       for scenery trees (never cut; at 5-8 m 60k, 30k and 20k looked the same on
                       MIR3_T16 and T40)
    04_tree_lod1.glb   --lod1 share (default 0.2: 12k of 60k): mid distance
    04_tree_lod2.glb   --lod2 share (default 0.042: 2.5k of 60k, at least --lod2-min 600): far; twig
                       parts thinner than
                       --lod2-min-radius (default 8 mm) are dropped first, so the triangles go to
                       the real branches instead of decimating twigs into flat shards (compared on
                       MIR3_T16 against plain 2500 and 5000: cleanest at the same cost)
Shares, not fixed counts: 04_tree.glb's own budget already follows the tree's size (03_mesh_blender
adaptive budget), so a young 15k tree gets 6.3k / 3k / 630.
Decimate (collapse) keeps the shape and the vertex colours (the bark colour from the scan).
Bright background bleed in the crown (white / grey sky, not caught by the mesher's blue sky-tint
rule; MIR2's crown tops came out twice as bright as their trunk bases, so the twig tips looked
white) is capped: no vertex brighter than --max-brightness (default 1.4) times the median of the
lowest 30 % of the tree, hue kept. MIR3's trees, even top to base, are barely touched. Only these
scenery versions; 04_tree.glb (the cuttable tree) keeps its colours.
The UV channels (branch ids for cutting) are dropped: LODs are scenery only, never cut, and
the bark shader is triplanar (no UVs needed). Skipped when both LODs are newer than 04_tree.glb
(--force redoes them).

Usage:
    blender -b --factory-startup --python pipeline/make_lods.py -- <tree dir> [<tree dir> ...]
        [--lod0 0.42] [--lod1 0.2] [--lod2 0.042] [--lod2-min 600] [--lod2-min-radius 0.008] [--max-brightness 1.4]
        [--force]
    (or: python pipeline/pipeline_paths.py trees MIR3 | xargs ... ; unity_environment.py
     --lods runs it for the trees it places)
"""
import argparse
import json
import sys
from pathlib import Path

import bpy


def glb_triangles(path):
    import struct
    b = path.read_bytes()
    n, = struct.unpack_from("<I", b, 12)
    j = json.loads(b[20:20 + n])
    return sum(j["accessors"][p["indices"]]["count"] // 3 for m in j["meshes"] for p in m["primitives"])


def tris(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def drop_thin(obj, min_radius):
    """Delete faces whose vertices are all thinner than min_radius (UV 'branch_pos' V = local
    radius, m): the finest twig tips, which are sub-pixel at LOD distance and otherwise decimate
    into flat shards. Twig tubes aren't welded to their parents, so this leaves no holes in the
    wood, only shortened twigs."""
    import bmesh
    # the glTF importer renames the channels (UVMap, UVMap.001, UVMap.002): branch_pos is the third
    uv_name = "branch_pos" if "branch_pos" in obj.data.uv_layers else (
        obj.data.uv_layers[2].name if len(obj.data.uv_layers) > 2 else None)
    if uv_name is None or min_radius <= 0:
        return 0
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv = bm.loops.layers.uv[uv_name]
    doomed = [f for f in bm.faces if all(l[uv].uv.y < min_radius for l in f.loops)]
    bmesh.ops.delete(bm, geom=doomed, context="FACES")
    bm.to_mesh(obj.data)
    bm.free()
    return len(doomed)


def cap_brightness(obj, factor):
    """Scale down vertex colours brighter than factor x the trunk-base median (luminance), keeping
    the hue. Returns the share of colour entries changed."""
    import numpy as np
    me = obj.data
    attr = me.color_attributes.active_color if me.color_attributes else None
    if attr is None or factor <= 0:
        return 0.0
    n = len(attr.data)
    col = np.empty(n * 4, np.float32)
    attr.data.foreach_get("color", col)
    col = col.reshape(n, 4)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    z = co.reshape(-1, 3)[:, 2]  # Blender: z up
    if attr.domain == "CORNER":
        vi = np.empty(len(me.loops), np.int64)
        me.loops.foreach_get("vertex_index", vi)
        z = z[vi]
    lum = col[:, :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    h = (z - z.min()) / max(1e-6, float(np.ptp(z)))
    base = float(np.median(lum[h < 0.3])) if (h < 0.3).any() else float(np.median(lum))
    cap = factor * base
    over = lum > cap
    col[over, :3] *= (cap / lum[over])[:, None]
    attr.data.foreach_set("color", col.ravel())
    return float(over.mean())


def make(src, dst, target, min_radius=0.0, max_brightness=0.0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(meshes) != 1:
        raise RuntimeError(f"{src}: expected one mesh, found {len(meshes)}")
    obj = meshes[0]
    before = tris(obj)
    cap_brightness(obj, max_brightness)
    drop_thin(obj, min_radius)
    kept = tris(obj)
    for uv in list(obj.data.uv_layers):
        obj.data.uv_layers.remove(uv)
    mod = obj.modifiers.new("decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = min(1.0, target / max(1, kept))
    mod.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    after = tris(obj)
    for o in bpy.context.scene.objects:
        o.select_set(o == obj)
    bpy.ops.export_scene.gltf(
        filepath=str(dst), export_format="GLB", use_selection=True, export_texcoords=False,
        export_normals=True, export_vertex_color="ACTIVE", export_all_vertex_colors=False,
        export_yup=True, export_apply=True)
    return before, after


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("trees", nargs="+", type=Path)
    ap.add_argument("--lod0", type=float, default=0.42, help="share of the tree's triangles")
    ap.add_argument("--lod1", type=float, default=0.2)
    ap.add_argument("--lod2", type=float, default=0.042)
    ap.add_argument("--lod2-min", type=int, default=600, help="LOD2 triangles at least")
    ap.add_argument("--lod2-min-radius", type=float, default=0.008)
    ap.add_argument("--max-brightness", type=float, default=1.4,
                    help="cap vertex brightness at this x the trunk base's (0: off)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    done = skipped = 0
    for d in args.trees:
        src = d / "04_tree.glb"
        if not src.exists():
            print(f"skip {d.name}: no 04_tree.glb")
            continue
        n = glb_triangles(src)
        outs = [(d / "04_tree_lod0.glb", int(n * args.lod0), 0.0), (d / "04_tree_lod1.glb", int(n * args.lod1), 0.0),
                (d / "04_tree_lod2.glb", max(args.lod2_min, int(n * args.lod2)), args.lod2_min_radius)]
        if not args.force and all(o.exists() and o.stat().st_mtime >= src.stat().st_mtime for o, _, _ in outs):
            skipped += 1
            continue
        stats = {}
        for dst, target, min_radius in outs:
            before, after = make(src, dst, target, min_radius, args.max_brightness)
            stats[dst.stem] = {"triangles": after, "kb": round(dst.stat().st_size / 1024)}
        print(f"lods {d.name}: {before} -> " + ", ".join(f"{k[-4:]} {v['triangles']} tris ({v['kb']} KB)"
                                                     for k, v in stats.items()))
        done += 1
    print(f"lods done: {done} made, {skipped} up to date")


main()
