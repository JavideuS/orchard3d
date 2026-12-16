"""Render one or more tree meshes (.glb, or .ply with vertex colours) side by side, for figures.

    blender -b --factory-startup --python figures/render_glb.py -- <out.png> <a.glb> [<b.glb> ...]
        [--gap-m 0.6] [--size 1400] [--azim -60] [--elev 15] [--stats out.json]

Each mesh is placed next to the previous one along x (base at the origin, same frame as the
skeleton). Workbench, studio light, vertex colours from the scan (COLOR_0), white background,
orthographic camera with the same azimuth/elevation convention as figures/report_figures.py, so
mesh panels line up with the point-cloud panels. One shared camera, so meshes keep their relative
size (used for the LOD panel of the overview figure).
"""
import argparse
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("glbs", type=Path, nargs="+")
    ap.add_argument("--gap-m", type=float, default=0.6)
    ap.add_argument("--size", type=int, default=1400)
    ap.add_argument("--azim", type=float, default=-60.0, help="degrees, as report_figures.project")
    ap.add_argument("--elev", type=float, default=15.0, help="degrees above the horizon")
    ap.add_argument("--stats", type=Path, help="write the triangle count of each mesh here (JSON)")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    x_next, objs, tris = 0.0, [], {}
    for glb in args.glbs:
        before = set(bpy.data.objects)
        if glb.suffix.lower() == ".ply":   # z-up tube meshes with vertex colours (baselines/treeqsm)
            bpy.ops.wm.ply_import(filepath=str(glb))
        else:
            bpy.ops.import_scene.gltf(filepath=str(glb))
        new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        bb = np.array([o.matrix_world @ Vector(c) for o in new for c in o.bound_box])
        shift = x_next - bb[:, 0].min()
        for o in [o for o in bpy.data.objects if o not in before and o.parent is None]:
            o.location.x += shift
        bpy.context.view_layer.update()
        for o in new:
            if o.data.color_attributes:
                o.data.color_attributes.active_color = o.data.color_attributes[0]
        objs += new
        tris[glb.name] = sum(len(p.vertices) - 2 for o in new for p in o.data.polygons)
        x_next = bb[:, 0].max() + shift + args.gap_m

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "VERTEX"
    scene.display.shading.show_cavity = True
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("World")
    scene.world.color = (1, 1, 1)
    a, e = np.radians(args.azim), np.radians(args.elev)
    right = np.array([np.cos(a), np.sin(a), 0.0])
    view = np.cos(e) * np.array([-np.sin(a), np.cos(a), 0.0]) - np.sin(e) * np.array([0, 0, 1.0])
    up = np.cross(right, view)
    verts = np.array([o.matrix_world @ v.co for o in objs for v in o.data.vertices])
    u, v = verts @ right, verts @ up
    w, h = np.ptp(u) * 1.04, np.ptp(v) * 1.04
    scene.render.resolution_y = args.size
    scene.render.resolution_x = int(args.size * w / h)
    scene.render.film_transparent = False
    centre = verts.mean(axis=0)
    centre += right * ((u.max() + u.min()) / 2 - centre @ right) + up * ((v.max() + v.min()) / 2 - centre @ up)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = float(max(w, h))
    cam.data.clip_end = 1000
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.location = Vector(centre - view * 50)
    cam.rotation_euler = Vector(view).to_track_quat("-Z", "Y").to_euler()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.out)
    bpy.ops.render.render(write_still=True)
    if args.stats:
        import json
        args.stats.write_text(json.dumps(tris, indent=1))


main()
