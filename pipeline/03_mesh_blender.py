"""Phase 3: one connected tree mesh from the cleaned skeleton (runs inside Blender).

Usage:
    blender -b --factory-startup --python pipeline/03_mesh_blender.py -- work/<Tree_ID>
        [--mesher fuse|skin] [--target-tris 60000] [--fixed-budget] [--tag _x] [--debug]
        fuse: [--fuse-min-radius 0.01] [--voxel 0.004] [--fuse-smooth 4] [--post-smooth 3]
        skin: [--subdiv 1] [--skin-fork-split]

Steps:
  1-2 (fuse, default). Wood with radius >= --fuse-min-radius: a sphere per node and a
     tapered cylinder per segment, fused into one closed surface by voxel remesh, lightly
     smoothed, decimated. Thinner wood: one smooth round tube (NURBS + round bevel) per
     branch tail, starting inside its parent. Each twig gets a collar: a flared cone
     fused into the wood, then the tube eases down to the twig radius and tapers to a
     fine tip. Wood and tubes are joined into one mesh (not welded).
  1-2 (skin). Skeleton -> Skin modifier (+ optional extra nodes near forks) + Subdivision,
     applied. Skin's junction hull sometimes fails at forks: small holes are filled and
     scraps dropped. Smooth shading, then decimate (collapse) to --target-tris.
  3. Branch ID per mesh vertex = branch of the nearest skeleton segment; stored in
     UV channel 2 ("branch_id": U = branch id, V = depth) -> glTF TEXCOORD_1 -> Unity uv2,
     and UV channel 3 ("branch_pos": U = distance along that branch from its fork (m),
     V = local radius (m)) -> glTF TEXCOORD_2 -> Unity uv3.
  4. Vertex colour from the full-resolution cloud (01_clean.ply), robust to background
     bleed on thin twigs: darkest half of the k nearest points; per skeleton node a robust
     colour (twigs partly inherit their parent's); thin parts use the node colour, thick
     wood keeps per-vertex detail. Sky tint (blue above red and green: bark never is) is
     left out of every sample; a node whose points are mostly tinted takes its parent's
     colour (hue), so tinted upper crowns are painted with the bark of the limbs they grow
     on, at the brightness of untinted bark at that height (brightness follows the light:
     tinted MIR1 trees go from ~0.2 at the base to ~0.4 at the top, sunlit ones the other
     way). The node colours are saved to 03_node_colours.npz for 05_export_clouds.py.
  Budget (default since 2026-11-03; --fixed-budget gives every tree --target-tris): scaled by how
     much wood the skeleton has: target x mean(branch length / REF_LENGTH_M, wood area / REF_AREA_M2), between
     MIN_ADAPTIVE_TRIS and target. The references are a full-size MIR3 tree (~39 m of branches,
     ~6.3 m2 of bark), so every tree gets about that tree's triangles per metre of branch; length
     counts thin twigs (each needs a minimum of segments), area thick limbs (more around).
     Side-by-side checks against the fixed 60k (MIR2 young trees ~15k, usable 30-60k) looked the
     same, thin twigs included (Unity side-by-side scenes, Nov 3).
  5. Export 04_tree.glb. With --debug, also save 03_tree.blend and render the previews
     03_preview_{colour,branches}.png (debug output: ~5 MB per tree).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

SEGMENT_SAMPLES = 5      # points per skeleton segment for the branch-ID lookup
SKIN_BRANCH_SMOOTHING = 0.5
MAX_HOLE_SIDES = 24      # Skin sometimes fails at forks and leaves small holes; fill up to this size
MIN_PART_VERTS = 10      # loose scraps smaller than this are deleted
DARK_KEEP = 0.5          # colour from the darkest half of nearby points (background bleed is bright)
SKY_BLUE_MARGIN = 0.02   # point is sky-tinted if blue exceeds red and green by this (MIR1: up to 98% of top twigs)
SKY_NODE_SHARE = 0.5     # node with at least this share of tinted points inherits its parent's colour
SKY_LUM_BINS = 10        # ...at the median brightness of untinted points in its height band (of this many)
SKY_LUM_MIN_POINTS = 30  # bands with fewer untinted points use the band below
TWIG_RADIUS_M = 0.008    # nodes thinner than this blend towards their parent's colour...
TWIG_INHERIT = 0.5       # ...by this much (compounds along a twig)
DETAIL_RADIUS_M = 0.03   # at and above this radius, per-vertex colour detail; below, fade to node colour
FORK_SPLIT_FACTOR = 1.0  # skin --skin-fork-split: extra node this x fork radius along each fork edge...
FORK_SPLIT_MAX_SHARE = 0.4  # ...but at most this share of the edge length
REF_LENGTH_M = 39.0      # --adaptive-budget: a full-size MIR3 tree's total branch length...
REF_AREA_M2 = 6.3        # ...and bark area (median of MIR3's usable trees), which get --target-tris
MIN_ADAPTIVE_TRIS = 15000
FUSE_SPHERE_SUBDIV = 2   # icosphere detail for node spheres in the fuse mesher
FUSE_CYL_SEGMENTS = 16   # sides of the segment cylinders in the fuse mesher
SPECK_MAX_VERTS = 50     # loose bits of the remeshed wood up to this size are remesh debris (4 mm specks)
TWIG_BEVEL_RES = 1       # twig tube profile resolution (1 -> 6 sides)
TWIG_CURVE_RES = 2       # twig tube samples per spline span
COLLAR_LEN_M = 0.03      # collar reaches this far beyond the parent's surface
COLLAR_FACTOR = 2.5      # collar base radius = this x twig radius...
COLLAR_PARENT_SHARE = 0.8  # ...but at most this share of the parent's radius
COLLAR_END_VOXELS = 1.25   # collar end radius >= this x voxel size (so the remesh can resolve it)
THIN_FLARE_FACTOR = 2.0  # twig leaving a thin (unfused) parent: start radius = this x twig radius
FLARE_LEN_M = 0.03       # tube radius eases from the collar end to the twig radius over this length
TIP_FACTOR = 0.35        # twig tips taper to this share of their radius
LOFT_ANGLES = 72         # trunk loft: directions per ring after smooth interpolation
LOFT_SHOULDER = (0.9, 0.72, 0.5)  # rings above the measured top, as a share of its radius...
LOFT_SHOULDER_M = 0.12   # ...spread over this height (narrows into the limbs, no shelf)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir", type=Path)
    ap.add_argument("--skeleton", default="02_skeleton.json")
    ap.add_argument("--ref", default="01_clean.ply", help="full-resolution coloured cloud")
    ap.add_argument("--mesher", choices=["fuse", "skin"], default="fuse",
                    help="fuse: cylinders+spheres fused by voxel remesh, twigs as tubes; skin: Skin modifier")
    ap.add_argument("--subdiv", type=int, default=1, help="skin only")
    ap.add_argument("--skin-fork-split", action="store_true",
                    help="skin only: insert extra nodes close to every fork")
    ap.add_argument("--fuse-min-radius", type=float, default=0.01, help="fuse: thinner wood becomes twig tubes")
    ap.add_argument("--voxel", type=float, default=0.004, help="fuse: voxel remesh size (m)")
    ap.add_argument("--fuse-smooth", type=int, default=4, help="fuse: smoothing passes after remesh")
    ap.add_argument("--post-smooth", type=int, default=3, help="fuse: smoothing passes after decimation")
    ap.add_argument("--no-trunk-envelope", dest="trunk_envelope", action="store_false",
                    help="fuse: don't fuse the cloud-based trunk outline")
    ap.add_argument("--trunk-tris", type=int, default=0,
                    help="fuse: triangle budget for the trunk zone, part of --target-tris (0: no separate budget)")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _skin")
    ap.add_argument("--target-tris", type=int, default=60000, help="decimate down to this (0: off)")
    ap.add_argument("--fixed-budget", dest="adaptive_budget", action="store_false",
                    help="every tree gets --target-tris (default: scaled by branch length and bark area, see Budget)")
    ap.add_argument("--colour-k", type=int, default=16)
    ap.add_argument("--debug", action="store_true", help="also save 03_tree.blend and render preview PNGs")
    return ap.parse_args(argv)


def read_ply_points(path):
    """Minimal binary little-endian PLY vertex reader (x, y, z, red, green, blue)."""
    data = Path(path).read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode().splitlines()
    assert "format binary_little_endian 1.0" in header, "expected binary little-endian PLY"
    types = {"double": "<f8", "float": "<f4", "uchar": "u1", "uint8": "u1", "int": "<i4"}
    n, fields, in_vertex = 0, [], False
    for line in header:
        parts = line.split()
        if parts[:2] == ["element", "vertex"]:
            n, in_vertex = int(parts[2]), True
        elif parts[0] == "element":
            in_vertex = False
        elif parts[0] == "property" and in_vertex:
            fields.append((parts[2], types[parts[1]]))
    arr = np.frombuffer(data, dtype=np.dtype(fields), count=n, offset=end)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
    rgb = np.stack([arr["red"], arr["green"], arr["blue"]], axis=1).astype(np.float64) / 255.0
    return xyz, rgb


def build_skeleton_object(nodes):
    xyz = [n["xyz"] for n in nodes]
    edges = [(n["parent"], n["id"]) for n in nodes if n["parent"] >= 0]
    me = bpy.data.meshes.new("tree_skeleton")
    me.from_pydata(xyz, edges, [])
    obj = bpy.data.objects.new("tree", me)
    bpy.context.scene.collection.objects.link(obj)

    skin = obj.modifiers.new("Skin", "SKIN")
    skin.branch_smoothing = SKIN_BRANCH_SMOOTHING
    skin.use_smooth_shade = True
    if len(me.skin_vertices) == 0:
        me.skin_vertices.new()
    sv = me.skin_vertices[0].data
    for n in nodes:
        sv[n["id"]].radius = (n["radius"], n["radius"])
        sv[n["id"]].use_root = n["parent"] < 0
    return obj


def split_forks(nodes):
    """Skin helper: insert a node close to the fork on every edge touching a fork, so the
    junction hull Skin builds is small and compact. Geometry only; IDs use the original."""
    out = [dict(n) for n in nodes]
    children = [[] for _ in nodes]
    for n in nodes:
        if n["parent"] >= 0:
            children[n["parent"]].append(n["id"])

    def insert(a, b, near):  # new node on edge a(parent)->b(child), close to `near`
        pa, pb = np.array(out[a]["xyz"]), np.array(out[b]["xyz"])
        length = np.linalg.norm(pb - pa)
        fork_r = out[near]["radius"]
        d = min(FORK_SPLIT_FACTOR * fork_r, FORK_SPLIT_MAX_SHARE * length)
        if d < 1e-4:
            return
        t = d / length if near == a else 1 - d / length
        new = {"id": len(out), "xyz": (pa + t * (pb - pa)).tolist(),
               "radius": (1 - t) * out[a]["radius"] + t * out[b]["radius"],
               "parent": a, "branch_id": out[b]["branch_id"]}
        out.append(new)
        out[b]["parent"] = new["id"]

    for f in [n["id"] for n in nodes if len(children[n["id"]]) >= 2]:
        for c in children[f]:
            insert(f, c, near=f)
        if nodes[f]["parent"] >= 0:
            insert(out[f]["parent"], f, near=f)
    return out


def bake_object(obj):
    """Apply all modifiers (and curves) into a plain mesh on the same object."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
    if obj.type == "MESH":
        old = obj.data
        obj.modifiers.clear()
        obj.data = mesh
        bpy.data.meshes.remove(old)
        return obj
    new_obj = bpy.data.objects.new(obj.name + "_mesh", mesh)
    bpy.context.scene.collection.objects.link(new_obj)
    bpy.data.objects.remove(obj)
    return new_obj


def tri_count(mesh, zmax=None):
    if zmax is None:
        return sum(len(p.vertices) - 2 for p in mesh.polygons)
    vz = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", vz)
    vz = vz[2::3]
    return sum(len(p.vertices) - 2 for p in mesh.polygons if vz[list(p.vertices)].max() <= zmax)


def decimate_to(obj, target_tris, group=None, invert=False):
    """Collapse-decimate to target_tris in total. With a vertex group, Blender collapses
    only inside the group (or only outside it, inverted); the ratio is still on the total."""
    tris = tri_count(obj.data)
    if target_tris <= 0 or tris <= target_tris:
        return 1.0
    dec = obj.modifiers.new("Decimate", "DECIMATE")
    dec.decimate_type = "COLLAPSE"
    dec.ratio = target_tris / tris
    if group:
        dec.vertex_group = group
        dec.invert_vertex_group = invert
    bake_object(obj)
    return target_tris / tris


def mesh_parts(bm):
    """Vertex lists of the connected parts of a bmesh."""
    seen, parts = set(), []
    for v in bm.verts:
        if v in seen:
            continue
        part, stack = [v], [v]
        seen.add(v)
        while stack:
            for e in stack.pop().link_edges:
                for w in e.verts:
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
                        part.append(w)
        parts.append(part)
    return parts


def count_parts(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    parts = len(mesh_parts(bm))
    bm.free()
    return parts


def drop_specks(mesh):
    """Delete loose parts of at most SPECK_MAX_VERTS vertices; returns how many."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    parts = mesh_parts(bm)
    specks = [p for p in parts if len(p) <= SPECK_MAX_VERTS] if len(parts) > 1 else []
    if specks:
        bmesh.ops.delete(bm, geom=[v for p in specks for v in p], context="VERTS")
        bm.to_mesh(mesh)
    bm.free()
    return len(specks)


def twig_chains(nodes, branches, min_r):
    """Per branch, its thin tail, starting at the last thick node or the fork (buried in the parent)."""
    chains = []
    for b in branches:
        ids = b["nodes"]
        first = 1 if b["parent"] >= 0 else 0
        k = next((i for i in range(first, len(ids)) if nodes[ids[i]]["radius"] < min_r), None)
        if k is not None and len(ids) - max(k - 1, 0) >= 2:
            chains.append(ids[max(k - 1, 0):])
    return chains


def twig_profile(nodes, chain, min_r, voxel):
    """Tube control points and radii for one twig, plus the collar cone fused into the wood.

    Radius along the twig: limb -> collar (fused cone, base min(2.5 x twig, 0.8 x parent))
    -> eases down to the twig radius over FLARE_LEN_M -> skeleton taper -> fine tip."""
    P = np.array([nodes[i]["xyz"] for i in chain])
    R = np.array([nodes[i]["radius"] for i in chain])
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if cum[-1] < 1e-4:
        return None
    rp, rt = R[0], R[1]

    def point(s):
        return np.array([np.interp(s, cum, P[:, j]) for j in range(3)])

    collar = None
    if rp >= min_r:
        s0 = min(rp + COLLAR_LEN_M, 0.8 * cum[-1])
        r_start = max(rt, COLLAR_END_VOXELS * voxel)
        r_base = min(COLLAR_PARENT_SHARE * rp, COLLAR_FACTOR * rt)
        if r_base > r_start:
            collar = (P[0], point(s0), r_base, r_start)
    else:
        s0 = min(rp, 0.5 * cum[-1])
        r_start = max(rt, min(COLLAR_PARENT_SHARE * rp, THIN_FLARE_FACTOR * rt))

    extra = [x for x in (s0, s0 + FLARE_LEN_M / 2, s0 + FLARE_LEN_M) if 0 < x < cum[-1]]
    s_all = np.unique(np.concatenate([cum, extra]))
    base_r = R.copy()
    base_r[0] = rt  # the buried start takes the twig's radius, not the parent's
    flare = r_start + (rt - r_start) * np.clip((s_all - s0) / FLARE_LEN_M, 0, 1)
    radii = np.maximum(np.interp(s_all, cum, base_r), flare)
    radii[-1] *= TIP_FACTOR
    return np.array([point(x) for x in s_all]), radii, collar


def nurbs_curve(P, n=200):
    """The curve Blender draws for an endpoint-clamped order-3 NURBS through control points P
    (uniform knots, unit weights): a quadratic B-spline that passes through the ends but cuts the
    corners at the interior points."""
    P = np.asarray(P, float)
    k = min(3, len(P)) - 1
    if k < 1:
        return P
    m = len(P)
    t = np.concatenate([[0.0] * (k + 1), np.linspace(0, 1, m - k + 1)[1:-1], [1.0] * (k + 1)])
    u = np.linspace(0, 1, n)
    # de Boor via the Cox-de Boor basis (k <= 2, small): N[i] for each u
    N = np.zeros((n, m))
    for i in range(m):
        N[:, i] = ((t[i] <= u) & (u < t[i + 1])).astype(float)
    N[-1, :] = 0.0; N[-1, m - 1] = 1.0
    for d in range(1, k + 1):
        N2 = np.zeros_like(N)
        for i in range(m):
            a = (u - t[i]) / (t[i + d] - t[i]) * N[:, i] if t[i + d] > t[i] else 0.0
            b = ((t[i + d + 1] - u) / (t[i + d + 1] - t[i + 1]) * N[:, i + 1]
                 if i + 1 < m and t[i + d + 1] > t[i + 1] else 0.0)
            N2[:, i] = a + b
        N2[-1, :] = 0.0; N2[-1, m - 1] = 1.0
        N = N2
    return N @ P


def attach_twigs_to_parent_tubes(chains, profiles, nodes, min_r):
    """A twig that leaves a THIN parent (itself a tube) starts at its fork node, but the parent's
    tube is a smooth curve that does not pass through that node (it cuts the corner, by up to
    ~3 cm on sparse zigzag branches), so the twig could start outside it: a flying piece. Start
    such twigs on the parent's drawn curve instead (the nearest point), so the tubes always
    overlap. A twig that leaves THICK wood also starts one skeleton node further back, inside it.
    Returns the number of twigs moved."""
    owner, curves = {}, {}
    for k, (c, pr) in enumerate(zip(chains, profiles)):
        if pr is None:
            continue
        curves[k] = nurbs_curve(pr[0])
        for n in c[1:]:
            owner.setdefault(n, k)
    moved = 0
    by_id = {n["id"]: n for n in nodes}
    for k, (c, pr) in enumerate(zip(chains, profiles)):
        if pr is None:
            continue
        if nodes[c[0]]["radius"] >= min_r:
            # starts in THICK wood at the last thick node: smoothing shrinks thin limb ends (~1-2 cm
            # radius), which can leave that point outside; also start one node further back, inside
            p = by_id[c[0]]["parent"]
            if p >= 0:
                pts, radii, collar = pr
                profiles[k] = (np.vstack([by_id[p]["xyz"], pts]), np.concatenate([[radii[0]], radii]), collar)
                moved += 1
            continue
        if c[0] not in owner or owner[c[0]] == k:
            continue
        C = curves[owner[c[0]]]
        q = C[int(np.argmin(np.linalg.norm(C - pr[0][0], axis=1)))]
        if np.linalg.norm(q - pr[0][0]) > 1e-4:
            pts, radii, collar = pr
            profiles[k] = (np.vstack([q, pts]), np.concatenate([[radii[0]], radii]), collar)
            moved += 1
    return moved


def upsample_periodic(r, n):
    """Smooth periodic (Fourier) interpolation of a closed outline to n directions."""
    spec = np.fft.rfft(r)
    out = np.zeros(n // 2 + 1, dtype=complex)
    out[:len(spec)] = spec
    return np.fft.irfft(out, n) * n / len(r)


def add_trunk_loft(bm, profile):
    """Closed lofted solid through the trunk outlines, interpolated smoothly around the
    circle, with a rounded shoulder on top so it narrows into the limbs (no shelf)."""
    n = LOFT_ANGLES
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    zs = list(profile["z"])
    cs = [np.asarray(c) for c in profile["centre"]]
    rs = [upsample_periodic(np.asarray(r), n) for r in profile["radius"]]
    for k, f in enumerate(LOFT_SHOULDER, start=1):
        zs.append(zs[-1] + LOFT_SHOULDER_M / len(LOFT_SHOULDER) if k > 1 else profile["z"][-1] + LOFT_SHOULDER_M / len(LOFT_SHOULDER))
        cs.append(cs[len(profile["z"]) - 1])
        rs.append(rs[len(profile["z"]) - 1] * f)
    rings = []
    for z, c, r in zip(zs, cs, rs):
        rings.append([bm.verts.new((c[0] + r[k] * np.cos(ang[k]), c[1] + r[k] * np.sin(ang[k]), z))
                      for k in range(n)])
    for lo, hi in zip(rings[:-1], rings[1:]):
        for k in range(n):
            bm.faces.new((lo[k], lo[(k + 1) % n], hi[(k + 1) % n], hi[k]))
    bm.faces.new(list(reversed(rings[0])))  # bottom cap, facing down
    bm.faces.new(rings[-1])                 # top cap


def build_fused_wood(nodes, min_r, voxel, smooth_iters, collars, trunk=None):
    """Thick wood: a sphere per node and a tapered cylinder per segment, plus the twig
    collars, fused by voxel remesh."""
    from mathutils import Matrix
    bm = bmesh.new()

    def cone(a, b, ra, rb):
        a, b = Vector(a), Vector(b)
        axis = b - a
        if axis.length < 1e-5:
            return
        rot = axis.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
        # create_cone: radius1 at -depth/2, radius2 at +depth/2 along local Z
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=FUSE_CYL_SEGMENTS,
                              radius1=ra, radius2=rb, depth=axis.length,
                              matrix=Matrix.Translation((a + b) / 2) @ rot)

    thick = {n["id"] for n in nodes if n["radius"] >= min_r}
    ground = min(n["xyz"][2] for n in nodes)
    for n in nodes:
        if n["id"] in thick and n["xyz"][2] - n["radius"] >= ground - 1e-3:  # no blobs below ground
            bmesh.ops.create_icosphere(bm, subdivisions=FUSE_SPHERE_SUBDIV, radius=n["radius"],
                                       matrix=Matrix.Translation(n["xyz"]))
    for n in nodes:
        p = n["parent"]
        if p >= 0 and n["id"] in thick and p in thick:
            cone(nodes[p]["xyz"], n["xyz"], nodes[p]["radius"], n["radius"])
    for a, b, ra, rb in collars:
        cone(a, b, ra, rb)
    me = bpy.data.meshes.new("wood_primitives")
    bm.to_mesh(me)
    bm.free()
    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    if trunk:
        add_trunk_loft(bm, trunk)
    me = bpy.data.meshes.new("wood_primitives")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("wood", me)
    bpy.context.scene.collection.objects.link(obj)
    rem = obj.modifiers.new("Remesh", "REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = voxel
    rem.adaptivity = 0.0
    if smooth_iters > 0:
        sm = obj.modifiers.new("Smooth", "SMOOTH")
        sm.factor = 0.5
        sm.iterations = smooth_iters
    return bake_object(obj), len(thick)


def build_twig_tubes(profiles):
    """Thin wood: one smooth round tube per twig (NURBS through the profile points)."""
    cu = bpy.data.curves.new("twigs", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_mode = "ROUND"
    cu.bevel_depth = 1.0          # tube radius = point radius
    cu.bevel_resolution = TWIG_BEVEL_RES
    cu.resolution_u = TWIG_CURVE_RES
    cu.use_fill_caps = True
    for pts, radii, _ in profiles:
        sp = cu.splines.new("NURBS")
        sp.points.add(len(pts) - 1)
        for pt, x, r in zip(sp.points, pts, radii):
            pt.co = (*x, 1.0)
            pt.radius = float(r)
        sp.order_u = min(3, len(pts))
        sp.use_endpoint_u = True
    obj = bpy.data.objects.new("twigs", cu)
    bpy.context.scene.collection.objects.link(obj)
    obj = bake_object(obj)
    bm = bmesh.new()  # the bevel's end caps come out unwelded
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
    bm.to_mesh(obj.data)
    bm.free()
    return obj


def build_fused_object(nodes, branches, args, trunk_profile=None):
    chains = twig_chains(nodes, branches, args.fuse_min_radius)
    profiles = [twig_profile(nodes, c, args.fuse_min_radius, args.voxel) for c in chains]
    twigs_attached = attach_twigs_to_parent_tubes(chains, profiles, nodes, args.fuse_min_radius)
    profiles = [pr for pr in profiles if pr]
    collars = [pr[2] for pr in profiles if pr[2] is not None]
    trunk = trunk_profile if args.trunk_envelope else None
    wood, n_thick = build_fused_wood(nodes, args.fuse_min_radius, args.voxel, args.fuse_smooth, collars, trunk)
    wood_specks = drop_specks(wood.data)
    wood_raw_tris = sum(len(p.vertices) - 2 for p in wood.data.polygons)
    wood_parts = count_parts(wood.data)
    twigs = build_twig_tubes(profiles)
    twig_tris = sum(len(p.vertices) - 2 for p in twigs.data.polygons)
    wood_budget = max(args.target_tris - twig_tris, args.target_tris // 4)
    trunk_top = trunk["z"][-1] + LOFT_SHOULDER_M if trunk else None  # loft incl. shoulder
    if args.trunk_tris > 0 and trunk_top is not None:
        # two passes: the trunk zone gets its own budget, the rest of the wood the remainder
        zone = trunk_top + 0.05
        vg = wood.vertex_groups.new(name="trunk")
        vg.add([v.index for v in wood.data.vertices if v.co.z <= zone], 1.0, "REPLACE")
        trunk_now = tri_count(wood.data, zone)
        rest_budget = max(wood_budget - args.trunk_tris, args.target_tris // 4)
        decimate_to(wood, trunk_now + rest_budget, "trunk", invert=True)   # outside the trunk
        decimate_to(wood, args.trunk_tris + rest_budget, "trunk")          # inside the trunk
        ratio = tri_count(wood.data) / wood_raw_tris
    else:
        ratio = decimate_to(wood, wood_budget)
    trunk_tris = tri_count(wood.data, trunk_top) if trunk_top is not None else 0
    if args.post_smooth > 0:  # soften the flat facets heavy decimation leaves on thick wood
        sm = wood.modifiers.new("PostSmooth", "SMOOTH")
        sm.factor = 0.5
        sm.iterations = args.post_smooth
        bake_object(wood)

    bm = bmesh.new()
    bm.from_mesh(wood.data)
    bm.from_mesh(twigs.data)
    me = bpy.data.meshes.new("tree_mesh")
    bm.to_mesh(me)
    bm.free()
    for o in (wood, twigs):
        bpy.data.objects.remove(o)
    obj = bpy.data.objects.new("tree", me)
    bpy.context.scene.collection.objects.link(obj)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return obj, {"fuse": {"thick_nodes": n_thick, "wood_tris_after_remesh": wood_raw_tris,
                          "wood_parts": wood_parts, "wood_specks_dropped": wood_specks, "wood_decimate_ratio": round(ratio, 3),
                          "twig_chains": len(profiles), "twigs_attached_to_parent_curve": twigs_attached,
                          "collars": len(collars), "twig_tris": twig_tris,
                          "trunk_levels": len(trunk["z"]) if trunk else 0, "trunk_tris": trunk_tris,
                          "min_radius_m": args.fuse_min_radius, "voxel_m": args.voxel,
                          "smooth_iters": args.fuse_smooth,
                          "post_smooth": args.post_smooth}}


def apply_modifiers(obj, subdiv):
    if subdiv > 0:
        sub = obj.modifiers.new("Subdivision", "SUBSURF")
        sub.levels = sub.render_levels = subdiv
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
    old = obj.data
    obj.modifiers.clear()
    obj.data = mesh
    mesh.name = "tree_mesh"
    bpy.data.meshes.remove(old)
    return mesh


def repair_and_reduce(obj, target_tris):
    """Fill small fork holes, drop tiny scraps, smooth-shade, decimate to the triangle target."""
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    filled = bmesh.ops.holes_fill(bm, edges=bm.edges[:], sides=MAX_HOLE_SIDES)["faces"]
    bmesh.ops.triangulate(bm, faces=filled)
    bm.verts.ensure_lookup_table()
    seen, scraps = set(), []
    for v in bm.verts:
        if v in seen:
            continue
        part, stack = [v], [v]
        seen.add(v)
        while stack:
            for e in stack.pop().link_edges:
                for w in e.verts:
                    if w not in seen:
                        seen.add(w)
                        stack.append(w)
                        part.append(w)
        if len(part) < MIN_PART_VERTS:
            scraps.extend(part)
    bmesh.ops.delete(bm, geom=scraps, context="VERTS")
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    tris = sum(len(p.vertices) - 2 for p in mesh.polygons)
    ratio = 1.0
    if target_tris and tris > target_tris:
        ratio = target_tris / tris
        dec = obj.modifiers.new("Decimate", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = ratio
        depsgraph = bpy.context.evaluated_depsgraph_get()
        new = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph))
        obj.modifiers.clear()
        obj.data = new
        bpy.data.meshes.remove(mesh)
        new.name = "tree_mesh"
        new.polygons.foreach_set("use_smooth", [True] * len(new.polygons))
    return {"holes_filled_faces": len(filled), "scrap_verts_removed": len(scraps),
            "tris_before_decimate": tris, "decimate_ratio": round(ratio, 3)}


def mesh_stats(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    seen = set()
    parts = 0
    for v in bm.verts:
        if v.index in seen:
            continue
        parts += 1
        stack = [v]
        seen.add(v.index)
        while stack:
            for e in stack.pop().link_edges:
                for w in e.verts:
                    if w.index not in seen:
                        seen.add(w.index)
                        stack.append(w)
    tris = sum(len(f.verts) - 2 for f in bm.faces)
    stats = {
        "vertices": len(bm.verts), "faces": len(bm.faces), "triangles": tris,
        "loose_parts": parts,
        "boundary_edges": sum(e.is_boundary for e in bm.edges),
        "non_manifold_edges": sum(not e.is_manifold for e in bm.edges),
    }
    bm.free()
    return stats


def nearest_segments(mesh, nodes):
    """Per mesh vertex: nearest skeleton segment as (parent node, child node, t along it)."""
    kd = KDTree(sum(1 for n in nodes if n["parent"] >= 0) * SEGMENT_SAMPLES)
    owner = []
    for n in nodes:
        p = n["parent"]
        if p < 0:
            continue
        a, b = Vector(nodes[p]["xyz"]), Vector(n["xyz"])
        for t in np.linspace(0.0, 1.0, SEGMENT_SAMPLES):
            kd.insert(a.lerp(b, float(t)), len(owner))
            owner.append((p, n["id"], float(t)))
    kd.balance()
    seg = np.array([owner[kd.find(v.co)[1]] for v in mesh.vertices])
    return seg[:, 0].astype(int), seg[:, 1].astype(int), seg[:, 2]


def assign_branch_ids(mesh, nodes, branches, seg_child):
    vert_branch = np.array([nodes[c]["branch_id"] for c in seg_child])
    depth = np.array([b["depth"] for b in branches])
    if "UVMap" not in mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")  # UV0 placeholder; the bark shader is triplanar
    uv = mesh.uv_layers.new(name="branch_id")
    loop_vert = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_vert)
    vals = np.stack([vert_branch[loop_vert], depth[vert_branch[loop_vert]]], axis=1).astype(np.float32)
    uv.data.foreach_set("uv", vals.ravel())
    return vert_branch


def assign_branch_positions(mesh, nodes, branches, seg):
    """UV channel 3 ("branch_pos", glTF TEXCOORD_2 -> Unity uv3): U = distance along the
    vertex's own branch from where it leaves its parent (m), V = local radius (m).
    With branch_id (uv2.x) this lets the app cut exactly: remove every triangle of the
    cut branch beyond the cut distance, plus all its descendant branches."""
    seg_parent, seg_child, seg_t = seg
    xyz = np.array([n["xyz"] for n in nodes])
    radius = np.array([n["radius"] for n in nodes])
    arc = np.zeros(len(nodes))
    for b in branches:
        ids = b["nodes"]
        steps = np.linalg.norm(np.diff(xyz[ids], axis=0), axis=1)
        arc[ids[1:]] = np.cumsum(steps)
        if b["parent"] < 0:
            arc[ids[0]] = 0.0
    branch_of = np.array([n["branch_id"] for n in nodes])
    # the fork node belongs to the parent branch: in the child's frame it sits at 0
    start = np.where(branch_of[seg_parent] == branch_of[seg_child], arc[seg_parent], 0.0)
    seg_len = np.linalg.norm(xyz[seg_child] - xyz[seg_parent], axis=1)
    pos = start + seg_t * seg_len
    rad = (1 - seg_t) * radius[seg_parent] + seg_t * radius[seg_child]
    uv = mesh.uv_layers.new(name="branch_pos")
    loop_vert = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_vert)
    uv.data.foreach_set("uv", np.stack([pos[loop_vert], rad[loop_vert]], axis=1).astype(np.float32).ravel())


def dark_mean(rgb, keep):
    """Mean of the darkest `keep` share: sky/background bleed only ever brightens bark."""
    lum = rgb.mean(axis=1)
    n = max(1, int(round(len(rgb) * keep)))
    return rgb[np.argsort(lum)[:n]].mean(axis=0)


def sky_tinted(rgb):
    """Points whose colour is the sky bleeding through: blue above both red and green."""
    return rgb[:, 2] - np.maximum(rgb[:, 0], rgb[:, 1]) > SKY_BLUE_MARGIN


def untinted_lum_by_height(ref_xyz, ref_rgb):
    """Median brightness of untinted points per height band; returns lum(z), band edges, band values."""
    ok = ~sky_tinted(ref_rgb)
    z = ref_xyz[:, 2]
    edges = np.linspace(z.min(), z.max() + 1e-6, SKY_LUM_BINS + 1)
    band = np.clip(np.digitize(z, edges) - 1, 0, SKY_LUM_BINS - 1)
    lum = np.full(SKY_LUM_BINS, np.nan)
    for b in range(SKY_LUM_BINS):
        m = ok & (band == b)
        if m.sum() >= SKY_LUM_MIN_POINTS:
            lum[b] = np.median(ref_rgb[m].mean(axis=1))
    for b in range(SKY_LUM_BINS):  # empty bands: the band below (or the first measured one)
        if np.isnan(lum[b]):
            lum[b] = lum[b - 1] if b > 0 and not np.isnan(lum[b - 1]) else np.nanmin(lum)
    return lambda zq: lum[np.clip(np.digitize(zq, edges) - 1, 0, SKY_LUM_BINS - 1)], edges, lum


def node_colours(nodes, ref_xyz, ref_rgb):
    """Robust colour per skeleton node; thin twigs partly inherit their parent's colour,
    mostly sky-tinted nodes all of it (re-lit to untinted bark at their height)."""
    kd = KDTree(len(nodes))
    for n in nodes:
        kd.insert(n["xyz"], n["id"])
    kd.balance()
    owner = np.array([kd.find(p)[1] for p in ref_xyz])
    order = np.argsort(owner)
    bounds = np.searchsorted(owner[order], np.arange(len(nodes) + 1))
    col = np.full((len(nodes), 3), np.nan)
    sky = np.zeros(len(nodes), bool)
    for i in range(len(nodes)):
        rgb = ref_rgb[order[bounds[i]:bounds[i + 1]]]
        tinted = sky_tinted(rgb)
        sky[i] = len(rgb) >= 3 and tinted.mean() >= SKY_NODE_SHARE
        if len(rgb) >= 3 and not sky[i] and (~tinted).sum() >= 3:
            col[i] = dark_mean(rgb[~tinted], DARK_KEEP)
    lum_at, lum_edges, lum = untinted_lum_by_height(ref_xyz, ref_rgb)

    children = [[] for _ in nodes]
    for n in nodes:
        if n["parent"] >= 0:
            children[n["parent"]].append(n["id"])
    queue = [n["id"] for n in nodes if n["parent"] < 0]
    for i in queue:  # parents before children
        queue.extend(children[i])
        p = nodes[i]["parent"]
        if p < 0:
            if np.isnan(col[i]).any():
                col[i] = np.nanmedian(col, axis=0)
            continue
        if np.isnan(col[i]).any():
            col[i] = col[p]
            if sky[i]:  # parent's hue, brightness of untinted bark at this height
                target = float(lum_at(np.array([nodes[i]["xyz"][2]]))[0])
                col[i] = np.clip(col[i] * np.clip(target / max(col[i].mean(), 1e-6), 0.5, 2.0), 0.0, 1.0)
        elif nodes[i]["radius"] < TWIG_RADIUS_M:
            col[i] = (1 - TWIG_INHERIT) * col[i] + TWIG_INHERIT * col[p]
    return col, sky, (lum_edges, lum)


def assign_colours(mesh, nodes, ref_xyz, ref_rgb, k, seg, work):
    seg_parent, seg_child, seg_t = seg
    ncol, sky, (lum_edges, lum) = node_colours(nodes, ref_xyz, ref_rgb)
    # for 05_export_clouds.py: the same colours written back onto the cloud's tinted points
    np.savez(work / "03_node_colours.npz", xyz=np.array([n["xyz"] for n in nodes]), rgb=ncol, sky=sky,
             lum_edges=lum_edges, lum=lum)
    radius = np.array([n["radius"] for n in nodes])
    t = seg_t[:, None]
    seg_col = (1 - t) * ncol[seg_parent] + t * ncol[seg_child]
    seg_r = (1 - seg_t) * radius[seg_parent] + seg_t * radius[seg_child]

    kd = KDTree(len(ref_xyz))
    for i, p in enumerate(ref_xyz):
        kd.insert(p, i)
    kd.balance()
    tinted = sky_tinted(ref_rgb)
    detail = np.zeros((len(mesh.vertices), 3))
    clean = np.ones(len(mesh.vertices), bool)
    for j, v in enumerate(mesh.vertices):
        ids = [i for _, i, _ in kd.find_n(v.co, k)]
        ok = [i for i in ids if not tinted[i]]
        clean[j] = len(ok) >= 3
        detail[j] = dark_mean(ref_rgb[ok], DARK_KEEP) if clean[j] else 0.0
    # thick wood keeps per-vertex detail, thin twigs take the robust node colour (so does
    # thick wood where the nearby points are all sky-tinted)
    w = (np.clip(seg_r / DETAIL_RADIUS_M, 0.0, 1.0) * clean)[:, None]
    cols = np.ones((len(mesh.vertices), 4), dtype=np.float32)
    cols[:, :3] = w * detail + (1 - w) * seg_col
    attr = mesh.color_attributes.new(name="Color", type="BYTE_COLOR", domain="POINT")
    attr.data.foreach_set("color_srgb", cols.ravel())
    mesh.color_attributes.active_color = attr
    mesh.color_attributes.render_color_index = mesh.color_attributes.find("Color")
    lum = cols[:, :3].mean(axis=1)
    return {"colour_lum_twig_lt8mm": round(float(lum[seg_r < 0.008].mean()), 3),
            "colour_lum_thick_gt20mm": round(float(lum[seg_r > 0.02].mean()), 3),
            "colour_bright_share_pct": round(float((lum > 0.55).mean() * 100), 2),
            "colour_sky_tinted_ref_pct": round(float(tinted.mean() * 100), 2),
            "colour_sky_tinted_mesh_pct": round(float(sky_tinted(cols[:, :3]).mean() * 100), 2)}


def add_vertex_colour_material(obj):
    mat = bpy.data.materials.new("bark_vertex_colour")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Color"
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    obj.data.materials.append(mat)


def render_previews(obj, work_dir, vert_branch, tag=""):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "VERTEX"
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    scene.render.film_transparent = False
    scene.world = scene.world or bpy.data.worlds.new("World")

    bb = np.array([obj.matrix_world @ Vector(c) for c in obj.bound_box])
    centre = bb.mean(axis=0)
    size = bb.max(axis=0) - bb.min(axis=0)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.type = "ORTHO"
    total_width = size[0] * 0.55 + size[1] * 0.55 + max(size[0], size[1])
    cam_data.ortho_scale = float(max(total_width * 1.05, size[2] * 1.1 * 16 / 9))
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # two side views in one image: render the mesh twice, offset in X and rotated 90 degrees
    twin = obj.copy()
    scene.collection.objects.link(twin)
    twin.rotation_euler[2] = np.pi / 2
    twin.location.x = float(size[0] * 0.55 + size[1] * 0.55)
    obj.location.x = float(-size[0] * 0.05)
    cam.location = (float(centre[0] + twin.location.x / 2), float(centre[1] - 20), float(centre[2]))
    cam.rotation_euler = (np.pi / 2, 0, 0)

    scene.render.filepath = str(work_dir / f"03_preview_colour{tag}.png")
    bpy.ops.render.render(write_still=True)

    # branch-ID view: a temporary colour attribute with one random colour per branch
    rnd = random.Random(1)
    palette = np.array([[rnd.random(), rnd.random(), rnd.random(), 1.0] for _ in range(vert_branch.max() + 1)],
                       dtype=np.float32)
    mesh = obj.data
    vis = mesh.color_attributes.new(name="branch_vis", type="BYTE_COLOR", domain="POINT")
    vis.data.foreach_set("color_srgb", palette[vert_branch].ravel())
    mesh.color_attributes.active_color = vis
    scene.render.filepath = str(work_dir / f"03_preview_branches{tag}.png")
    bpy.ops.render.render(write_still=True)

    mesh.color_attributes.remove(vis)
    mesh.color_attributes.active_color = mesh.color_attributes["Color"]
    bpy.data.objects.remove(twin)
    bpy.data.objects.remove(cam)
    obj.location.x = 0.0


def wood_size(nodes):
    """Total branch length (m) and bark area (m2, tapered tubes) of the skeleton."""
    by_id = {n["id"]: n for n in nodes}
    length = area = 0.0
    for n in nodes:
        if n["parent"] < 0:
            continue
        p = by_id[n["parent"]]
        e = float(np.linalg.norm(np.subtract(n["xyz"], p["xyz"])))
        length += e
        area += np.pi * (n["radius"] + p["radius"]) * e
    return {"branch_length_m": round(length, 2), "bark_area_m2": round(float(area), 3)}


def main():
    args = parse_args()
    work = args.work_dir.resolve()
    skel = json.loads((work / args.skeleton).read_text())
    nodes, branches = skel["nodes"], skel["branches"]
    wood = wood_size(nodes)
    if args.adaptive_budget and args.target_tris > 0:
        share = 0.5 * (wood["branch_length_m"] / REF_LENGTH_M + wood["bark_area_m2"] / REF_AREA_M2)
        args.target_tris = int(np.clip(args.target_tris * share, MIN_ADAPTIVE_TRIS, args.target_tris))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    if args.mesher == "skin":
        mesh_nodes = split_forks(nodes) if args.skin_fork_split else nodes
        obj = build_skeleton_object(mesh_nodes)
        apply_modifiers(obj, args.subdiv)
        raw_stats = mesh_stats(obj.data)
        repair = repair_and_reduce(obj, args.target_tris)
        stats = mesh_stats(obj.data)
        stats.update({"skin_raw": {k: raw_stats[k] for k in ("triangles", "loose_parts", "boundary_edges")},
                      **repair, "skin_fork_split": args.skin_fork_split, "subdiv": args.subdiv})
    else:
        obj, fuse_stats = build_fused_object(nodes, branches, args, skel.get("trunk_profile"))
        stats = mesh_stats(obj.data)
        stats.update(fuse_stats)
    stats.update({"mesher": args.mesher, "target_tris": args.target_tris,
                  "adaptive_budget": args.adaptive_budget, **wood})
    mesh = obj.data

    seg = nearest_segments(mesh, nodes)
    vert_branch = assign_branch_ids(mesh, nodes, branches, seg[1])
    assign_branch_positions(mesh, nodes, branches, seg)
    ref_xyz, ref_rgb = read_ply_points(work / args.ref)
    stats.update(assign_colours(mesh, nodes, ref_xyz, ref_rgb, args.colour_k, seg, work))
    add_vertex_colour_material(obj)

    stats.update({"skeleton_nodes": len(nodes), "branches": len(branches),
                  "branches_on_mesh": int(len(np.unique(vert_branch)))})
    print("MESH_STATS " + json.dumps(stats))

    if args.debug:
        render_previews(obj, work, vert_branch, args.tag)
        bpy.ops.wm.save_as_mainfile(filepath=str(work / f"03_tree{args.tag}.blend"))
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(work / f"04_tree{args.tag}.glb"), export_format="GLB", use_selection=True,
        export_texcoords=True, export_normals=True, export_vertex_color="ACTIVE",
        export_all_vertex_colors=False, export_yup=True, export_apply=True)
    (work / f"03_mesh_stats{args.tag}.json").write_text(json.dumps(stats, indent=2))


main()
