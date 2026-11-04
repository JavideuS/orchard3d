"""Render grey close-ups of twig junctions from one or more .blend files (runs inside Blender).

Usage:
    blender -b --factory-startup --python tools/render_closeups.py -- work/<Tree_ID> out.png a.blend [b.blend ...]
Views are picked from 02_skeleton.json: twigs leaving wood of 2-5 cm radius, spread over the tree.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
work, out, blends = Path(argv[0]), Path(argv[1]), argv[2:]
skel = json.loads((work / "02_skeleton.json").read_text())
nodes = skel["nodes"]
cands = []
for b in skel["branches"]:
    if b["parent"] < 0 or len(b["nodes"]) < 3:
        continue
    fork, first = nodes[b["nodes"][0]], nodes[b["nodes"][1]]
    if 0.02 <= fork["radius"] <= 0.05 and first["radius"] < 0.01:
        cands.append((fork["xyz"], first["xyz"]))
rng = np.random.default_rng(3)
picks = [cands[i] for i in rng.choice(len(cands), size=min(4, len(cands)), replace=False)]

tiles = []
for bi, blend in enumerate(blends):
    bpy.ops.wm.open_mainfile(filepath=str(Path(blend).resolve()))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.render.resolution_x = scene.render.resolution_y = 600
    for o in [o for o in scene.objects if o.type == "CAMERA"]:
        bpy.data.objects.remove(o)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 50
    scene.collection.objects.link(cam)
    scene.camera = cam
    for vi, (f, t) in enumerate(picks):
        f, t = Vector(f), Vector(t)
        target = f + (t - f).normalized() * 0.05
        side = (t - f).cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-6 else Vector((1, 0, 0))
        cam.location = target + side * 0.45 + Vector((0, 0, 0.12))
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        path = work / f"_closeup_{bi}_{vi}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        tiles.append((bi, vi, path))

# assemble a grid: one row per .blend
import bpy as _  # noqa: F401  (keep Blender's image API)
rows, cols, size = len(blends), len(picks), 600
grid = np.zeros((rows * size, cols * size, 4), dtype=np.float32)
for bi, vi, path in tiles:
    img = bpy.data.images.load(str(path))
    px = np.array(img.pixels[:], dtype=np.float32).reshape(size, size, 4)[::-1]
    grid[bi * size:(bi + 1) * size, vi * size:(vi + 1) * size] = px
    bpy.data.images.remove(img)
    path.unlink()
img = bpy.data.images.new("grid", cols * size, rows * size, alpha=True)
img.pixels = grid[::-1].ravel()
img.filepath_raw = str(out)
img.file_format = "PNG"
img.save()
print("saved", out)
