"""Render a tree mesh coloured by branch order (stage 6 labels), for figures.

    blender -b --factory-startup --python figures/render_order.py -- work/<...>/trees/<Tree_ID>

Reads 04_tree.glb (same frame as the skeleton) and 06_qsm_graph.json. Each vertex takes the
order of the nearest skeleton edge (edges sampled every 1 cm). Writes 06_render_order.png:
an oblique perspective view, Workbench, white background, same palette as 06_qsm_order.png.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

COLOURS = ["#5b3a1e", "#d1495b", "#2e86ab", "#3aa66b", "#edae49", "#7b5ea7", "#888888"]
STEP_M = 0.01


def rgb(h):
    return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] + [1.0]


def main():
    w = Path(sys.argv[sys.argv.index("--") + 1])
    g = json.loads((w / "06_qsm_graph.json").read_text())
    nodes = g["nodes"]
    xyz = np.array([n["xyz"] for n in nodes])

    samples, labels = [xyz[0]], [0]
    for n in nodes:
        if n["parent"] < 0:
            continue
        a, b = xyz[n["parent"]], xyz[n["id"]]
        k = max(1, int(np.linalg.norm(b - a) / STEP_M))
        for t in np.linspace(0, 1, k + 1)[1:]:
            samples.append(a + t * (b - a)); labels.append(n["order"])
    kd = KDTree(len(samples))
    for i, p in enumerate(samples):
        kd.insert(p, i)
    kd.balance()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(w / "04_tree.glb"))
    obj = next(o for o in bpy.data.objects if o.type == "MESH")
    mesh = obj.data
    pal = [rgb(c) for c in COLOURS]
    vcol = np.array([pal[min(labels[kd.find(obj.matrix_world @ v.co)[1]], len(pal) - 1)] for v in mesh.vertices],
                    dtype=np.float32)
    attr = mesh.color_attributes.new(name="order", type="BYTE_COLOR", domain="POINT")
    attr.data.foreach_set("color_srgb", vcol.ravel())
    mesh.color_attributes.active_color = attr

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "VERTEX"
    scene.display.shading.show_cavity = True
    scene.view_settings.view_transform = "Standard"
    scene.world = bpy.data.worlds.new("World")
    scene.world.color = (1, 1, 1)
    scene.render.resolution_x, scene.render.resolution_y = 1400, 1400
    scene.render.film_transparent = False

    bb = np.array([obj.matrix_world @ Vector(c) for c in obj.bound_box])
    centre = bb.mean(axis=0)
    size = float(np.linalg.norm(bb.max(axis=0) - bb.min(axis=0)))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 50
    scene.collection.objects.link(cam)
    scene.camera = cam
    d = np.array([1.0, -1.3, 0.35]); d /= np.linalg.norm(d)
    cam.location = Vector(centre + d * size * 1.25)
    cam.rotation_euler = (Vector(centre) - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(w / "06_render_order.png")
    bpy.ops.render.render(write_still=True)


main()
