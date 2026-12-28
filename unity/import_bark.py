"""Bring a downloaded bark texture set into Unity as a TreeBark material, in one step.

Usage:
    python unity/import_bark.py <source> --name Pine [--material TreeBark_Pine]
        [--unity-project ../My_VR_tree/My_VR_tree] [--size 2048] [--license "CC0 ..."]

<source> can be:
  - a folder with the texture files (ambientCG / Poly Haven downloads, also a `textures/`
    subfolder), or
  - a .blend file (e.g. Poly Haven's "Blend" download); packed or linked images are pulled
    out with Blender.

What it does:
  1. Finds the colour map (diff / color / albedo / basecolor) and the normal map
     (prefers OpenGL: nor_gl / normalgl; a DirectX normal is converted by flipping green).
  2. Converts for Quest: resized down to --size (2K; never upscaled), colour -> JPG, normal -> 8-bit PNG
     (EXR/16-bit normals are converted with Blender, as non-colour data).
  3. Measures the colour map's linear mean luminance (the shader turns the texture into
     detail around this value, so dark and light textures balance the same).
  4. Copies both into <unity-project>/Assets/TreeBark/Textures/ and adds/updates the entry in
     Assets/TreeBark/barks.json. Unity's TreeBarkSetup then creates/updates the material
     Assets/TreeBark/<material>.mat automatically.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # shared pipeline_paths module
from pipeline_paths import UNITY_PROJECT  # noqa: E402

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
COLOUR_PAT = re.compile(r"(diff|color|colour|albedo|basecolor|base_color)", re.I)
NORMAL_GL_PAT = re.compile(r"(nor_gl|normalgl|normal_gl|nrm_gl)", re.I)
NORMAL_DX_PAT = re.compile(r"(nor_dx|normaldx|normal_dx|nrm_dx)", re.I)
NORMAL_ANY_PAT = re.compile(r"(normal|nor_|_nrm)", re.I)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".exr", ".tif", ".tiff"}

BLENDER_EXTRACT = r'''
import bpy, sys, os
out = sys.argv[sys.argv.index("--") + 1]
for img in bpy.data.images:
    if img.source != "FILE":
        continue
    name = os.path.basename(bpy.path.abspath(img.filepath)) or (img.name + ".png")
    dst = os.path.join(out, name)
    if img.packed_file:
        with open(dst, "wb") as f:
            f.write(img.packed_file.data)
    else:
        src = bpy.path.abspath(img.filepath)
        if os.path.isfile(src):
            import shutil; shutil.copy(src, dst)
    print("EXTRACTED", dst)
'''

BLENDER_NORMAL = r'''
import bpy, sys
src, dst, size = sys.argv[sys.argv.index("--") + 1:]
img = bpy.data.images.load(src)
img.colorspace_settings.name = "Non-Color"
img.scale(int(size), int(size))
s = bpy.context.scene.render.image_settings
s.file_format, s.color_depth, s.color_mode = "PNG", "8", "RGB"
img.save_render(dst, scene=bpy.context.scene)
print("SAVED", dst)
'''


def run_blender(script, *args):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(script)
    res = subprocess.run(["blender", "-b", "--factory-startup", "--python", f.name, "--", *map(str, args)],
                         capture_output=True, text=True)
    Path(f.name).unlink()
    if res.returncode != 0:
        sys.exit("blender failed:\n" + res.stdout[-2000:] + res.stderr[-2000:])
    return res.stdout


def collect_images(source, tmp):
    if source.is_file() and source.suffix == ".blend":
        if (source.parent / "textures").is_dir():
            return sorted(p for p in (source.parent / "textures").iterdir() if p.suffix.lower() in IMAGE_EXT)
        run_blender(BLENDER_EXTRACT, tmp)
        return sorted(p for p in Path(tmp).iterdir() if p.suffix.lower() in IMAGE_EXT)
    if source.is_dir():
        return sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_EXT)
    sys.exit(f"not a folder or .blend: {source}")


def pick(images, pattern, exclude=None):
    hits = [p for p in images if pattern.search(p.stem) and not (exclude and exclude.search(p.stem))]
    # prefer 8-bit formats when several variants exist (jpg/png before exr)
    return sorted(hits, key=lambda p: (p.suffix.lower() == ".exr", len(p.name)))[0] if hits else None


def to_rgb8(path, size):
    img = Image.open(path)
    if img.mode in ("I;16", "I;16B", "I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        img = Image.fromarray((arr / arr.max() * 255).astype(np.uint8))
    size = min(size, img.width)  # never upscale
    return img.convert("RGB").resize((size, size), Image.LANCZOS)


def mean_linear_luminance(img):
    c = np.asarray(img, dtype=np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float((lin @ [0.2126, 0.7152, 0.0722]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--name", required=True, help="short name, used for file names, e.g. Pine")
    ap.add_argument("--material", help="material name (default TreeBark_<name>)")
    ap.add_argument("--unity-project", type=Path, default=UNITY_PROJECT, help="default: UNITY_PROJECT (pipeline_paths)")
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--license", default="CC0 1.0 Universal (check the source)")
    args = ap.parse_args()

    bark_dir = args.unity_project / "Assets" / "TreeBark"
    tex_dir = bark_dir / "Textures"
    if not tex_dir.is_dir():
        sys.exit(f"no {tex_dir}: is --unity-project right?")
    material = args.material or f"TreeBark_{args.name}"

    with tempfile.TemporaryDirectory() as tmp:
        images = collect_images(args.source.resolve(), tmp)
        colour = pick(images, COLOUR_PAT)
        normal_gl = pick(images, NORMAL_GL_PAT)
        normal_dx = None if normal_gl else pick(images, NORMAL_DX_PAT)
        normal_any = None if (normal_gl or normal_dx) else pick(images, NORMAL_ANY_PAT, exclude=NORMAL_DX_PAT)
        normal = normal_gl or normal_dx or normal_any
        print("found:", "\n  colour:", colour, "\n  normal:", normal,
              "(DirectX, will flip green)" if normal_dx else "")
        if not colour or not normal:
            sys.exit("could not find both a colour and a normal map; files seen:\n  " +
                     "\n  ".join(p.name for p in images))

        colour_img = to_rgb8(colour, args.size)
        size = colour_img.width
        colour_out = tex_dir / f"{args.name}_Color.jpg"
        colour_img.save(colour_out, quality=92)

        normal_out = tex_dir / f"{args.name}_NormalGL.png"
        if normal.suffix.lower() == ".exr" or Image.open(normal).mode in ("I;16", "I;16B", "I", "F"):
            run_blender(BLENDER_NORMAL, normal, normal_out, size)
            normal_img = Image.open(normal_out).convert("RGB")
        else:
            normal_img = Image.open(normal).convert("RGB").resize((size, size), Image.LANCZOS)
        if normal_dx:
            arr = np.asarray(normal_img).copy()
            arr[..., 1] = 255 - arr[..., 1]
            normal_img = Image.fromarray(arr)
        normal_img.save(normal_out)

    nmean = np.asarray(normal_img, dtype=np.float64).reshape(-1, 3).mean(0) / 255
    if not (0.4 < nmean[0] < 0.6 and 0.4 < nmean[1] < 0.6 and nmean[2] > 0.75):
        print(f"WARNING: normal map average {nmean.round(3)} doesn't look like a tangent-space normal map")
    lum = mean_linear_luminance(colour_img)

    registry_path = bark_dir / "barks.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {"barks": []}
    entry = {"name": args.name, "material": material, "albedo": colour_out.name, "normal": normal_out.name,
             "meanLuminance": round(lum, 4), "source": str(args.source), "license": args.license}
    registry["barks"] = [b for b in registry["barks"] if b["name"] != args.name] + [entry]
    registry_path.write_text(json.dumps(registry, indent=2))

    lic = tex_dir / "LICENSE.txt"
    lines = [l for l in (lic.read_text().splitlines() if lic.exists() else []) if not l.startswith(f"{args.name}_")]
    lic.write_text("\n".join(lines + [f"{args.name}_* from {args.source.name}: {args.license}"]) + "\n")

    print(json.dumps(entry, indent=2))
    print(f"-> Unity creates/updates Assets/TreeBark/{material}.mat when it refreshes "
          f"(or: Tools > Tree Pipeline > Create Bark Materials)")


if __name__ == "__main__":
    main()
