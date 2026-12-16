"""3D render of one tree: the scan points (scan colours or grey) and optionally our stage-2 skeleton as
tubes, hanging parts in red with a black ball where each is attached (same rule as validate_trees.hanging). Runs inside Blender (Cycles, GPU if any).

    blender -b --factory-startup --python figures/render_scene.py -- <out.png> <TREE>
        [--cloud rgb|grey|none] [--model] [--scale 5.5] [--azim -60] [--elev 12] [--size 900 1300]
        [--focus hang | x,y,z] [--pt 0.009] [--samples 48]

Orthographic camera with a fixed --scale (metres across the frame width... height for portrait), so
renders of different trees at the same --scale share one pixel scale and can be set side by side.
--focus hang centres the frame on the hanging wood (use a smaller --scale for a close-up).
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
WOOD, HANG = (0.36, 0.25, 0.16, 1), (0.84, 0.10, 0.11, 1)


def tree_dir(t):
    return ROOT / "work" / t.split("_")[0] / "trees" / t


def read_ply(path):
    """Binary little-endian PLY with vertex x y z (+ optional red green blue), as Open3D writes it."""
    raw = path.read_bytes(); end = raw.index(b"end_header\n") + len(b"end_header\n")
    hdr = raw[:end].decode("ascii", "replace").splitlines()
    n = int(next(h for h in hdr if h.startswith("element vertex")).split()[-1])
    tmap = {"double": "<f8", "float": "<f4", "uchar": "u1", "float64": "<f8", "float32": "<f4"}
    fields = [(h.split()[2], tmap[h.split()[1]]) for h in hdr if h.startswith("property")]
    a = np.frombuffer(raw, dtype=np.dtype(fields), count=n, offset=end)
    xyz = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float32)
    rgb = np.stack([a["red"], a["green"], a["blue"]], 1).astype(np.float32) / 255 if "red" in a.dtype.names else None
    return xyz, rgb


def hang_consts():
    src = (ROOT / "pipeline" / "validate_trees.py").read_text()
    return {k: float(re.search(rf"^{k}\s*=\s*([\d.]+)", src, re.M).group(1)) for k in ("HANG_DROP_M", "HANG_MIN_SHARE", "HANG_BELOW_SHARE")}


def hanging(nodes):
    """Same rule as tools/hanging_figs.hanging_nodes / validate_trees.hanging."""
    c = hang_consts()
    xyz = np.array([n["xyz"] for n in nodes]); par = np.array([n["parent"] for n in nodes])
    kids = [[] for _ in nodes]
    for i, p in enumerate(par):
        if p >= 0:
            kids[p].append(i)
    root = int(np.where(par < 0)[0][0]); order, stack = [], [root]
    while stack:
        n = stack.pop(); order.append(n); stack.extend(kids[n])
    low = xyz[:, 2].copy(); ln = np.zeros(len(nodes))
    for n in reversed(order):
        for k in kids[n]:
            low[n] = min(low[n], low[k]); ln[n] += ln[k] + np.linalg.norm(xyz[k] - xyz[n])
    total = max(ln[root], 1e-9); inside = np.zeros(len(nodes), bool); attach = []
    for i in order:
        p = par[i]
        if p < 0 or inside[i]:
            continue
        if xyz[p][2] - low[i] > c["HANG_DROP_M"] and (ln[i] + np.linalg.norm(xyz[i] - xyz[p])) / total >= c["HANG_MIN_SHARE"]:
            sub, stack = [], [i]
            while stack:
                n = stack.pop(); sub.append(n); stack.extend(kids[n])
            seg = np.array([np.linalg.norm(xyz[n] - xyz[par[n]]) for n in sub])
            mid = np.array([0.5 * (xyz[n][2] + xyz[par[n]][2]) for n in sub])
            if seg.sum() > 0 and seg[mid < xyz[p][2]].sum() >= c["HANG_BELOW_SHARE"] * seg.sum():
                inside[sub] = True; attach.append(int(p))
    return inside, xyz, par, attach


def material(name, rgba=None, attr=None, rough=0.75):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]; bsdf.inputs["Roughness"].default_value = rough
    if attr:
        a = m.node_tree.nodes.new("ShaderNodeAttribute"); a.attribute_name = attr; a.attribute_type = "GEOMETRY"
        m.node_tree.links.new(a.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = rgba
    return m


def add_points(xyz, rgb, radius, mat):
    me = bpy.data.meshes.new("cloud"); me.vertices.add(len(xyz)); me.vertices.foreach_set("co", xyz.ravel())
    col = me.attributes.new("col", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([rgb, np.ones((len(rgb), 1), np.float32)], 1)
    col.data.foreach_set("color", rgba.ravel())
    ob = bpy.data.objects.new("cloud", me); bpy.context.collection.objects.link(ob)
    ng = bpy.data.node_groups.new("pts", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
    mp = ng.nodes.new("GeometryNodeMeshToPoints"); mp.inputs["Radius"].default_value = radius
    sm = ng.nodes.new("GeometryNodeSetMaterial"); sm.inputs["Material"].default_value = mat
    ng.links.new(gi.outputs[0], mp.inputs["Mesh"]); ng.links.new(mp.outputs["Points"], sm.inputs["Geometry"])
    ng.links.new(sm.outputs["Geometry"], go.inputs[0])
    mod = ob.modifiers.new("pts", "NODES"); mod.node_group = ng
    return ob


def add_tubes(name, xyz, par, rad, sel, mat):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 1.0; cu.bevel_resolution = 3
    cu.use_fill_caps = True
    for c in np.where(sel & (par >= 0))[0]:
        p = par[c]; sp = cu.splines.new("POLY"); sp.points.add(1)
        for k, n in enumerate((p, c)):
            sp.points[k].co = (*xyz[n], 1.0); sp.points[k].radius = max(float(rad[n]), 0.004)
    ob = bpy.data.objects.new(name, cu); ob.data.materials.append(mat); bpy.context.collection.objects.link(ob)
    return ob


def setup_render(size, samples):
    sc = bpy.context.scene; sc.render.engine = "CYCLES"; sc.cycles.samples = samples; sc.cycles.use_denoising = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dev; prefs.get_devices()
                if any(d.type == dev for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = d.type == dev
                    sc.cycles.device = "GPU"; break
            except TypeError:
                continue
    except Exception as e:  # noqa: BLE001
        print("GPU setup failed, CPU:", e)
    sc.render.resolution_x, sc.render.resolution_y = size; sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Standard"
    # white background for the camera, soft grey sky for the lighting
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree
    bg_cam, bg_light = nt.nodes["Background"], nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (1, 1, 1, 1); bg_cam.inputs["Strength"].default_value = 1.0
    bg_light.inputs["Color"].default_value = (0.85, 0.88, 0.92, 1); bg_light.inputs["Strength"].default_value = 0.9
    lp, mix = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); nt.links.new(bg_light.outputs[0], mix.inputs[1])
    nt.links.new(bg_cam.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], nt.nodes["World Output"].inputs["Surface"])
    sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.0; sun.angle = math.radians(8)
    so = bpy.data.objects.new("sun", sun); bpy.context.collection.objects.link(so)
    so.rotation_euler = (math.radians(40), 0, math.radians(-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path); ap.add_argument("tree")
    ap.add_argument("--cloud", default="rgb", choices=["rgb", "grey", "none"])
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--scale", type=float, default=5.5); ap.add_argument("--azim", type=float, default=-60.0)
    ap.add_argument("--elev", type=float, default=12.0); ap.add_argument("--size", type=int, nargs=2, default=[900, 1300])
    ap.add_argument("--focus"); ap.add_argument("--pt", type=float, default=0.009); ap.add_argument("--samples", type=int, default=48)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    d = tree_dir(a.tree)
    xyz, rgb = read_ply(d / "01_clean.ply")
    base = np.array([np.median(xyz[xyz[:, 2] < 0.3, 0]), np.median(xyz[xyz[:, 2] < 0.3, 1]), 0.0], np.float32) \
        if (xyz[:, 2] < 0.3).any() else np.r_[np.median(xyz[:, :2], 0), 0].astype(np.float32)
    xyz = xyz - base
    if a.cloud != "none":
        if a.cloud == "grey" or rgb is None:
            rgb = np.full((len(xyz), 3), 0.55 if not a.model else 0.72, np.float32)
        add_points(xyz, rgb, a.pt, material("cloud", attr="col"))
    focus = np.array([0, 0, (xyz[:, 2].max()) / 2])
    stats = {"tree": a.tree, "points": int(len(xyz))}
    if a.model:
        nodes = json.loads((d / "02_skeleton.json").read_text())["nodes"]
        hang, nx, par, attach = hanging(nodes); nx = nx - base
        rad = np.array([n.get("radius", 0.01) for n in nodes])
        add_tubes("wood", nx, par, rad, ~hang, material("wood", WOOD, rough=0.6))
        if hang.any():
            add_tubes("hang", nx, par, rad, hang, material("hang", HANG, rough=0.5))
            dark = material("attach", (0.05, 0.05, 0.05, 1), rough=0.4)
            for k in attach:                           # where each hanging part is attached (from above)
                bpy.ops.mesh.primitive_uv_sphere_add(radius=0.06, location=tuple(nx[k]))
                bpy.context.object.data.materials.append(dark)
        seg = np.array([np.linalg.norm(nx[c] - nx[p]) if p >= 0 else 0 for c, p in enumerate(par)])
        stats["hanging_share"] = round(float(seg[hang].sum() / max(seg.sum(), 1e-9)), 3)
        if a.focus == "hang" and hang.any():
            focus = nx[hang].mean(0)
    if a.focus and a.focus != "hang":
        focus = np.array([float(v) for v in a.focus.split(",")])

    setup_render(a.size, a.samples)
    cam = bpy.data.cameras.new("cam"); cam.type = "ORTHO"; cam.ortho_scale = a.scale
    co = bpy.data.objects.new("cam", cam); bpy.context.collection.objects.link(co); bpy.context.scene.camera = co
    az, el = math.radians(a.azim), math.radians(a.elev)
    view = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    co.location = Vector(focus.tolist()) + 30 * view
    co.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler()
    cam.clip_end = 100
    bpy.context.scene.render.filepath = str(a.out.resolve())
    bpy.ops.render.render(write_still=True)
    print("STATS", json.dumps(stats))


main()
