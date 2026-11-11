"""Figures for the technical report (report.tex): the stage-0 steps on MIR1 and the
voxel-size comparison on Tree_002.

    python tools/report_figures.py <figures_dir> [--only extraction|voxels]

Reads work/MIR1/ (stage-0 outputs), the raw MIR1 scan and work/given/trees/Tree_002/.
The voxel comparison runs 02_skeleton.py on copies in a temporary folder; the
work folders are not modified.
"""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import laspy
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # shared pipeline_paths module
from pipeline_paths import ROOT  # noqa: E402

RAW_STRIDE = 12          # keep every Nth point of the raw plot for the overview panels
VIEW_AZIM_DEG = -60      # camera azimuth for the plot views
VIEW_ELEV_DEG = 35       # camera elevation for the plot views
IMG_W = 1800             # rendered image width in pixels
BG = np.array([1.0, 1.0, 1.0])
GROUND_GREY = np.array([0.80, 0.78, 0.74])
OTHER_GREY = np.array([0.35, 0.35, 0.35])


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def project(xyz, azim, elev):
    """Orthographic camera: returns screen (u, v) and depth (larger = nearer)."""
    a, e = np.radians(azim), np.radians(elev)
    right = np.array([np.cos(a), np.sin(a), 0.0])
    fwd = np.array([-np.sin(a), np.cos(a), 0.0])           # horizontal, into the scene
    view = np.cos(e) * fwd - np.sin(e) * np.array([0, 0, 1.0])  # looking down
    up = np.cross(right, view)
    return xyz @ right, xyz @ up, -(xyz @ view)


class Camera:
    """Fixed framing so all panels of one figure line up."""

    def __init__(self, xyz, azim, elev, width=IMG_W, margin=0.03):
        self.azim, self.elev = azim, elev
        u, v, _ = project(xyz, azim, elev)
        self.u0, self.v0 = u.min(), v.min()
        span_u, span_v = np.ptp(u), np.ptp(v)
        self.scale = width * (1 - 2 * margin) / span_u
        self.w = width
        self.h = int(span_v * self.scale / (1 - 2 * margin)) + 1
        self.pad = margin * width

    def render(self, xyz, rgb, splat=2, img=None, depth=None):
        u, v, d = project(xyz, self.azim, self.elev)
        px = ((u - self.u0) * self.scale + self.pad).astype(int)
        py = (self.h - 1 - ((v - self.v0) * self.scale + self.pad)).astype(int)
        if img is None:
            img = np.tile(BG, (self.h, self.w, 1))
            depth = np.full((self.h, self.w), -np.inf)
        order = np.argsort(d)  # far first; nearer points overwrite
        px, py, d, rgb = px[order], py[order], d[order], rgb[order]
        for dx in range(splat):
            for dy in range(splat):
                x, y = px + dx, py + dy
                ok = (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h)
                x, y, dd, c = x[ok], y[ok], d[ok], rgb[ok]
                nearer = dd >= depth[y, x]
                # numpy assignment keeps the last write per pixel; points are sorted far to near
                img[y[nearer], x[nearer]] = c[nearer]
                depth[y[nearer], x[nearer]] = dd[nearer]
        return img, depth


def save(img, path, crop=True):
    if crop:  # trim empty margins
        mask = (img != BG).any(axis=2)
        ys, xs = np.nonzero(mask)
        pad = 10
        img = img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]
    plt.imsave(path, np.clip(img, 0, 1))
    print("wrote", path)


def read_laz(path, stride=1, dims=()):
    xyz, extra = [], {k: [] for k in dims}
    with laspy.open(path) as f:
        for chunk in f.chunk_iterator(2_000_000):
            sl = slice(None, None, stride)
            xyz.append(np.column_stack([chunk.x[sl], chunk.y[sl], chunk.z[sl]]))
            for k in dims:
                extra[k].append(np.asarray(chunk[k])[sl])
    return np.vstack(xyz), {k: np.concatenate(v) for k, v in extra.items()}


def hag_from_dtm(xyz, dtm):
    ix = np.clip(((xyz[:, 0] - dtm["x0"]) / dtm["cell"]).astype(int), 0, dtm["z"].shape[0] - 1)
    iy = np.clip(((xyz[:, 1] - dtm["y0"]) / dtm["cell"]).astype(int), 0, dtm["z"].shape[1] - 1)
    return xyz[:, 2] - dtm["z"][ix, iy]


def extraction_figures(out_dir, plot_id="MIR1"):
    work = ROOT / "work" / plot_id
    ex = load_module("extract", ROOT / "pipeline" / "00_extract_trees.py")
    dtm = dict(np.load(work / "00_dtm.npz"))

    raw, d = read_laz(ROOT.parent / "Dataset" / f"{plot_id}.laz", RAW_STRIDE, ("red", "green", "blue"))
    rgb = np.column_stack([d["red"], d["green"], d["blue"]]).astype(float)
    rgb /= 65535.0 if rgb.max() > 255 else 255.0
    origin = raw.mean(0) * np.array([1, 1, 0]) + np.array([0, 0, raw[:, 2].min()])
    raw -= origin
    hag = hag_from_dtm(raw + origin, dtm)
    cam = Camera(raw, VIEW_AZIM_DEG, VIEW_ELEV_DEG)
    print(f"raw sample: {len(raw):,} points")

    # (a) raw scan in RGB
    save(cam.render(raw, rgb)[0], out_dir / f"{plot_id.lower()}_a_raw.png")

    # (b) ground (CSF + DTM) vs everything above it
    ground = hag <= ex.MIN_HAG_M
    col = np.where(ground[:, None], np.array([0.62, 0.48, 0.30]), np.array([0.20, 0.55, 0.30]))
    save(cam.render(raw, col)[0], out_dir / f"{plot_id.lower()}_b_ground.png")

    # (c) points kept above 0.2 m, coloured by height above ground
    above, da = read_laz(work / "00_above_ground.laz", 1, ("HeightAboveGround",))
    above -= origin
    h = da["HeightAboveGround"]
    cmap = plt.get_cmap("viridis")
    img, dep = cam.render(raw[ground], np.tile(GROUND_GREY, (ground.sum(), 1)), splat=2)
    img, _ = cam.render(above, cmap(np.clip(h / 4.0, 0, 1))[:, :3], splat=2, img=img, depth=dep)
    save(img, out_dir / f"{plot_id.lower()}_c_hag.png")

    # (d) shape test on 5 cm voxels: line-like vs surface-like
    _, vp, _, _ = ex.voxelize(above + origin, h)
    linear, planar = ex.shape_features(vp)
    col = np.tile(np.array([0.75, 0.75, 0.75]), (len(vp), 1))
    col[linear] = [0.10, 0.55, 0.20]
    col[planar] = [0.90, 0.45, 0.05]
    img, dep = cam.render(raw[ground], np.tile(GROUND_GREY, (ground.sum(), 1)), splat=2)
    img, _ = cam.render(vp - origin, col, splat=3, img=img, depth=dep)
    save(img, out_dir / f"{plot_id.lower()}_d_shape.png")
    print(f"voxels {len(vp):,}: line-like {linear.mean():.2f}, surface-like {planar.mean():.2f}")

    # (e) extracted trees by id; other objects dark grey
    trees, dt = read_laz(work / "00_trees_only.laz", 1, ("TreeId",))
    trees -= origin
    tid = dt["TreeId"].astype(int)
    pal = plt.get_cmap("tab20")(np.r_[0:14, 16:20])[:, :3]  # without tab20's two greys
    tcol = pal[(tid * 7) % len(pal)]
    from scipy.spatial import cKDTree
    near = cKDTree(trees[::4]).query(above, distance_upper_bound=0.03)[0]
    kd_mask = ~np.isfinite(near)
    img, dep = cam.render(raw[ground], np.tile(GROUND_GREY, (ground.sum(), 1)), splat=2)
    img, dep = cam.render(above[kd_mask], np.tile(OTHER_GREY, (kd_mask.sum(), 1)), splat=2, img=img, depth=dep)
    img, _ = cam.render(trees, tcol, splat=2, img=img, depth=dep)
    save(img, out_dir / f"{plot_id.lower()}_e_trees.png")


def voxel_figure(out_dir, tree="Tree_002", sizes_mm=(10, 20, 40, 80)):
    import open3d as o3d
    src = ROOT / "work" / "given" / "trees" / tree
    pcd = o3d.io.read_point_cloud(str(src / "01_clean.ply"))
    tmp = Path(tempfile.mkdtemp(prefix="voxfig_"))
    shutil.copy(src / "01_clean.ply", tmp / "01_clean.ply")
    clouds, skels, stats = [], [], []
    for mm in sizes_mm:
        down = pcd.voxel_down_sample(mm / 1000.0)
        o3d.io.write_point_cloud(str(tmp / f"01_voxel{mm}mm.ply"), down)
        t = time.time()
        subprocess.run([sys.executable, str(ROOT / "pipeline" / "02_skeleton.py"), str(tmp),
                        "--cloud", f"01_voxel{mm}mm.ply", "--voxel-m", str(mm / 1000.0),
                        "--out", f"skel_{mm}"], check=True, capture_output=True)
        dt = time.time() - t
        sk = json.loads((tmp / f"skel_{mm}.json").read_text())
        clouds.append((np.asarray(down.points), np.asarray(down.colors)))
        skels.append(sk)
        stats.append({"mm": mm, "points": len(down.points), "nodes": len(sk["nodes"]),
                      "bridged": sk["stats"].get("bridged_components"), "seconds": round(dt, 1)})
        print(stats[-1])
    shutil.rmtree(tmp)

    cam = Camera(np.asarray(pcd.points), 0, 0, width=700)
    fig, axes = plt.subplots(2, len(sizes_mm), figsize=(3.2 * len(sizes_mm), 7.6))
    for k, ((pts, col), sk, st) in enumerate(zip(clouds, skels, stats)):
        img, _ = cam.render(pts, col, splat=2 if st["mm"] < 40 else 3)
        axes[0, k].imshow(img)
        axes[0, k].set_title(f"{st['mm'] / 10:g} cm voxels\n{st['points']:,} points", fontsize=10)
        xyz = np.array([n["xyz"] for n in sk["nodes"]])
        par = np.array([n["parent"] for n in sk["nodes"]])
        u, v, _ = project(xyz, 0, 0)
        ax = axes[1, k]
        for c, p in enumerate(par):
            if p >= 0:
                ax.plot([u[p], u[c]], [v[p], v[c]], color="#5a3a1a", lw=0.6)
        ax.set_aspect("equal")
        ax.set_title(f"skeleton: {st['nodes']:,} nodes, {st['seconds']:g} s", fontsize=10)
        for a in (axes[0, k], ax):
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
    fig.tight_layout()
    path = out_dir / "tree002_voxel_sizes.png"
    fig.savefig(path, dpi=200)
    print("wrote", path)
    (out_dir / "tree002_voxel_sizes.json").write_text(json.dumps(stats, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--only", choices=["extraction", "voxels"])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "extraction"):
        extraction_figures(args.out_dir)
    if args.only in (None, "voxels"):
        voxel_figure(args.out_dir)


if __name__ == "__main__":
    main()
