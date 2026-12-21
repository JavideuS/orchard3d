"""The 3D model itself (04_tree.glb, as the simulator shows it) against the drone photos: photo | render | render
over the photo, each render made with the photo's own camera. The visual companion of photo_compare.py, which scores
silhouettes of the QSM wood; here nothing is scored.

    python evaluation/photo_model.py <photo_dir> [--trees MIR3_T51 ...] [--plot MIR3] [--views 4]
        [--poses metashape|refined] [--gif] [--scale 0.5]

Default trees: pipeline_paths.SHOWCASE_TREES. Views: the ones photo_compare.py picked for its figures (its views.csv,
pick_views), so the two figures show the same photos; without views.csv, the unflagged photo nearest to each of
--views evenly spaced bearings.

Camera: evaluation/photo_cameras.py (Metashape by default), as photo_compare. Blender renders the mesh with a pinhole
camera of the same focal length and principal point (this file, run inside Blender); the photo is undistorted into
that pinhole camera, so no lens model is needed in Blender. Checked Dec 21 on MIR3_T56: the render agrees with the
numpy projection of the mesh vertices to < 1 px, and the best 2-D shift of the render against the SAM photo mask
is <= 1 px at --scale 0.5 (~3 mm) in all four views. The cameras are not adjusted to the model: what differs is
the model.

Render: Workbench, studio light, the scan's vertex colours (as figures/render_glb.py), transparent background; only
the tree itself (neighbours, ground and grass are not modelled), so a neighbour in front of the tree in the photo is
not in front of the render.

Writes work/photos/<plot>/model/ (model_refined/ with --poses refined):
    <tree>_model.jpg       rows = views (bearing of the drone from the tree), columns = photo | model | model over photo
    <tree>_flick.gif       --gif: the views in a 2 x 2 grid, flicking between photo and model over the photo
                           (for READMEs and slides, not the report)
    views/<tree>_<bearing>.jpg   one view per file (three panels), for slides
"""
import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = 0.5            # working scale (1/2 of 5280 x 3956)
TILE = 560         # figure tile (px, square)
MARGIN = 0.56      # crop half-size = MARGIN x the render's larger extent
ALPHA = 0.8        # model opacity over the photo
FLICK_MS = 900     # --gif: time per frame
GIF_TILE = 480     # --gif: tile size (px; --gif-size)


# ---------------------------------------------------------------- Blender side (run by render())

def blender_main(argv):
    import bpy
    from mathutils import Matrix, Vector
    J = json.load(open(argv[0])); out = Path(argv[1])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=J["glb"])           # glTF Y-up -> Blender Z-up = the pipeline's tree frame
    for o in bpy.data.objects:
        if o.type == "MESH" and o.data.color_attributes:
            o.data.color_attributes.active_color = o.data.color_attributes[0]
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "VERTEX"
    sc.display.shading.show_cavity = True
    sc.view_settings.view_transform = "Standard"
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam); sc.camera = cam
    for c in J["cams"]:
        w, h = c["w"], c["h"]                              # already at the working scale
        sc.render.resolution_x, sc.render.resolution_y = w, h
        cam.data.sensor_fit = "HORIZONTAL"; cam.data.sensor_width = 36.0
        cam.data.lens = c["fx"] * 36.0 / w
        cam.data.shift_x = (w / 2 - c["cx"]) / w           # Blender shifts are in units of the larger side
        cam.data.shift_y = (c["cy"] - h / 2) / w
        cam.data.clip_start, cam.data.clip_end = 0.1, 200
        R = np.array(c["R"])                               # rows: camera right, down, forward (world)
        M = np.column_stack([R[0], -R[1], -R[2]])          # Blender camera: x right, y up, looks along -z
        cam.matrix_world = Matrix.Translation(Vector(c["c"])) @ Matrix(M.tolist()).to_4x4()
        sc.render.filepath = str(out / f"{c['photo']}.png")
        bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------- Python side

def render(tree_dir, cams, off, tmp):
    """Render 04_tree.glb with each camera (photo_trees.Camera interface), at S. Returns {photo: RGBA float array}."""
    from PIL import Image
    J = {"glb": str(tree_dir / "04_tree.glb"), "cams": [
        dict(photo=n, c=(c.c - off).tolist(), R=np.asarray(c.R).tolist(), fx=c.fx * S, cx=c.cx * S,
             cy=c.cy * S, w=round(c.w * S), h=round(c.h * S)) for n, c in cams.items()]}
    if any(abs(c.fx - c.fy) > 1e-3 * c.fx for c in cams.values()):
        raise ValueError("fx != fy: Blender's camera has square pixels")
    (tmp / "cams.json").write_text(json.dumps(J))
    subprocess.run(["blender", "-b", "--factory-startup", "--python", __file__, "--", str(tmp / "cams.json"), str(tmp)],
                   check=True, capture_output=True)
    return {n: np.asarray(Image.open(tmp / f"{n}.png").convert("RGBA"), dtype=float) / 255 for n in cams}


def undistort(cam, photo, box):
    """The photo seen by the render's pinhole camera (at S), only inside box = (x0, y0, x1, y1). Float RGB 0-1."""
    from scipy.ndimage import map_coordinates
    x0, y0, x1, y1 = box
    v, u = np.mgrid[y0:y1, x0:x1].astype(float)
    x = (u - cam.cx * S) / (cam.fx * S); y = (v - cam.cy * S) / (cam.fy * S)
    r2 = x * x + y * y; rad = 1 + cam.k1 * r2 + cam.k2 * r2 ** 2 + cam.k3 * r2 ** 3
    xd = x * rad + 2 * cam.p1 * x * y + cam.p2 * (r2 + 2 * x * x)          # as photo_trees.Camera.project
    yd = y * rad + cam.p1 * (r2 + 2 * y * y) + 2 * cam.p2 * x * y
    U, V = cam.fx * xd + cam.cx, cam.fy * yd + cam.cy                       # full-resolution photo pixels
    P = np.asarray(photo, dtype=float) / 255
    return np.stack([map_coordinates(P[..., k], [V, U], order=1, mode="nearest") for k in range(3)], -1)


def crop_box(alpha):
    """Square box around the rendered tree (MARGIN), moved (not clipped) to stay inside the image."""
    ys, xs = np.where(alpha > 0.05)
    h, w = alpha.shape
    side = min(int(2 * MARGIN * max(np.ptp(xs), np.ptp(ys))), w, h)
    x0 = int(np.clip((xs.min() + xs.max() - side) / 2, 0, w - side))
    y0 = int(np.clip((ys.min() + ys.max() - side) / 2, 0, h - side))
    return (x0, y0, x0 + side, y0 + side)


def panels(ph, rgba):
    """photo, model on light grey, model over the photo (float RGB 0-1). The photo stays in colour (Dec 21: a greyed
    photo under the model was tried and dropped)."""
    rgb, a = rgba[..., :3], rgba[..., 3:]
    return {"photo": ph, "model": rgb * a + 0.96 * (1 - a), "over": ph * (1 - ALPHA * a) + rgb * ALPHA * a}


def to_img(x, size=TILE):
    from PIL import Image
    return Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)


def pick(t, poses, cams_of, base, n_views, compare_dir):
    """The photos photo_compare.py shows for tree t, else one per bearing."""
    from photo_compare import pick_views
    f = compare_dir / "views.csv"
    rows = []
    if f.exists():
        for r in csv.DictReader(open(f)):
            if r["tree"] == t and r["model"] == "scan" and r["photo"] in poses:
                r.update(bearing=float(r["bearing"]), excluded_share=float(r["excluded_share"])); rows.append(r)
    if not rows:
        for n, p in poses.items():
            if p["tree"] == t:
                c = cams_of(n)
                rows.append({"photo": n, "flag": p["flag"], "excluded_share": 0.0,
                             "bearing": math.degrees(math.atan2(c.c[0] - base[0], c.c[1] - base[1])) % 360})
    by_b = {r["photo"]: r["bearing"] for r in rows}
    return [(v, by_b[v]) for v in pick_views(rows, n_views)]


def run_tree(t, plot, photo_dir, meta, poses, n_views, out, gif):
    from PIL import Image
    from photo_cameras import folder, photo_camera
    from photo_compare import tile_grid
    d = ROOT / "work" / plot / "trees" / t
    off = np.array(json.loads((d / "metadata.json").read_text())["offset_xyz"])
    cams_of = lambda n: photo_camera(meta[n], poses[n])
    compare_dir = ROOT / "work" / "photos" / plot / folder("compare", poses[next(iter(poses))]["_source"])
    views = pick(t, poses, cams_of, off, n_views, compare_dir)
    if not views:
        print(f"{t}: no photos"); return
    cams = {n: cams_of(n) for n, _ in views}
    with tempfile.TemporaryDirectory() as tmp:
        renders = render(d, cams, off, Path(tmp))
    tiles, flick = [], []
    (out / "views").mkdir(parents=True, exist_ok=True)
    for old in (out / "views").glob(f"{t}_*.jpg"):
        old.unlink()
    for n, b in views:
        R = renders[n]; box = crop_box(R[..., 3])
        ph = undistort(cams[n], Image.open(photo_dir / n).convert("RGB"), box)
        p = panels(ph, R[box[1]:box[3], box[0]:box[2]])
        tiles.append(p)
        row = [to_img(p[k]) for k in ("photo", "model", "over")]
        one = Image.new("RGB", (3 * TILE + 16, TILE), "white")
        for j, im in enumerate(row):
            one.paste(im, (j * (TILE + 8), 0))
        one.save(out / "views" / f"{t}_{b:03.0f}.jpg", quality=90)
        flick.append((to_img(p["photo"], GIF_TILE), to_img(p["over"], GIF_TILE)))
    rt = [f"{b:.0f}°" for _, b in views]
    name = t.replace("_", " ")
    notes = ["Each render uses the photo's own camera (position, angles and lens from the Metashape project",
             "the scan was made from); the photo is corrected for lens distortion.",
             "Only this tree is modelled (no ground, no neighbours). Rows: bearing of the drone from the tree."]
    cols = ["Drone photo", "3D model (as in the simulator)", "Model over the photo"]
    u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)
    tile_grid([[u8(p["photo"]), u8(p["model"]), u8(p["over"])] for p in tiles],
              cols, rt, title=f"{name}: the 3D model against the drone photos", notes=notes
              ).save(out / f"{t}_model.jpg", quality=88)
    if gif:
        k = math.ceil(math.sqrt(len(flick))); g = GIF_TILE
        frames = []
        for f in (0, 1):
            im = Image.new("RGB", (k * g + (k - 1) * 6, math.ceil(len(flick) / k) * (g + 6) - 6), "white")
            for i, pair in enumerate(flick):
                im.paste(pair[f], ((i % k) * (g + 6), (i // k) * (g + 6)))
            frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=255))
        frames[0].save(out / f"{t}_flick.gif", save_all=True, append_images=frames[1:], duration=FLICK_MS, loop=0)
    print(f"{t}: {len(views)} views -> {out}")


def main():
    sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(ROOT / "pipeline"))
    from photo_cameras import SOURCES, folder, load_poses
    from photo_trees import read_meta
    from pipeline_paths import SHOWCASE_TREES
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("photo_dir", type=Path)
    ap.add_argument("--trees", nargs="+", default=SHOWCASE_TREES)
    ap.add_argument("--plot", default="MIR3")
    ap.add_argument("--views", type=int, default=4)
    ap.add_argument("--poses", choices=SOURCES, help="camera source (default: Metashape when the plot has its project)")
    ap.add_argument("--gif", action="store_true", help="also a flicking GIF photo / model over photo")
    ap.add_argument("--gif-size", type=int, default=GIF_TILE, help="GIF tile size in px (README copy: 300)")
    ap.add_argument("--scale", type=float, default=S)
    args = ap.parse_args()
    globals()["S"] = args.scale; globals()["GIF_TILE"] = args.gif_size
    poses = load_poses(args.plot, args.poses)
    meta = {r["FileName"]: r for r in read_meta(args.photo_dir)}
    out = ROOT / "work" / "photos" / args.plot / folder("model", poses[next(iter(poses))]["_source"])
    out.mkdir(parents=True, exist_ok=True)
    for t in args.trees:
        run_tree(t, args.plot, args.photo_dir, meta, poses, args.views, out, args.gif)


if __name__ == "__main__":
    try:
        import bpy  # noqa: F401  (inside Blender: the render side)
    except ImportError:
        bpy = None
    if bpy is None:
        main()
    else:
        blender_main(sys.argv[sys.argv.index("--") + 1:])
