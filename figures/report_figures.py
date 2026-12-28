"""Figures for the technical report (report.tex): the stage-0 steps on MIR1, the
voxel-size comparison on Tree_002 and the process overview (one picture per stage, following
one MIR1 tree; panels kept in <figures_dir>/overview/).

    python figures/report_figures.py <figures_dir> [--only extraction|voxels|overview|metrics|order|trunk|validation]
                                     [--tree MIR1_T08]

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
        uc, vc, _ = project(pts, 0, 0)
        ax.scatter(uc, vc, s=0.4, c="0.82", lw=0, rasterized=True, zorder=0)
        for c, p in enumerate(par):
            if p >= 0:
                ax.plot([u[p], u[c]], [v[p], v[c]], color="#5a3a1a", lw=0.6)
        ax.set_aspect("equal")
        ax.set_title(f"raw skeleton: {st['nodes']:,} nodes", fontsize=10)
        for a in (axes[0, k], ax):
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
    fig.tight_layout()
    path = out_dir / "tree002_voxel_sizes.png"
    fig.savefig(path, dpi=200)
    print("wrote", path)
    (out_dir / "tree002_voxel_sizes.json").write_text(json.dumps(stats, indent=1))


VERDICT_COLOURS = {"usable": "#1baf7a", "borderline": "#eda100", "young": "#2a78d6", "reject": "#eb6834"}
ORDER_COLOURS = ["#5b3a1e", "#d1495b", "#2e86ab", "#3aa66b", "#edae49", "#7b5ea7", "#888888"]
OVERVIEW_PLOT_ELEV_DEG = 22            # plot panels of the overview: flatter than VIEW_ELEV_DEG
LOD_VIEW = [("full", "04_tree.glb", "simulator\n(the tree you cut)", 3),   # (name, file, use, shown at m)
            ("LOD0", "04_tree_lod0.glb", "scenery\n< 10 m", 8),
            ("LOD1", "04_tree_lod1.glb", "scenery\n10\u201330 m", 20),
            ("LOD2", "04_tree_lod2.glb", "scenery\n> 30 m", 40)]
TREE_AZIM_DEG, TREE_ELEV_DEG = -60, 15   # single-tree panels (render_glb.py uses the same)
VERDICT_EXAMPLES = {"usable": "MIR1_T08", "borderline": "MIR2_T070", "young": "MIR1_T05", "reject": "MIR1_T02"}


def tree_dir(tree):
    from pipeline_paths import tree_dir as _td   # given trees live in work/given/
    return _td(tree)


def stage7_labels(q, sk, td):
    """Order labels as 06_qsm.py wrote them: the crotch comes from its crotch rule, not from the skeleton fork."""
    g = json.loads((td / "06_qsm_graph.json").read_text())
    sk["crotch_source"] = g["crotch_source"]
    order, qbranch, starts, info = q.label(sk, crotch_m=g["crotch_height_m"])
    if len(info["scaffolds"]) != g["n_scaffolds"]:
        raise SystemExit(f"{td.name}: the labels differ from 06_qsm_graph.json; rerun pipeline/06_qsm.py")
    info["crotch_rule"] = g.get("crotch_rule", {})
    return order, qbranch, starts, info


def draw_box(img, cam, xyz, colour=(0.85, 0.1, 0.1), pad_px=12, width=5):
    """Rectangle around the screen footprint of xyz (same projection as cam.render)."""
    u, v, _ = project(xyz, cam.azim, cam.elev)
    px = (u - cam.u0) * cam.scale + cam.pad
    py = cam.h - 1 - ((v - cam.v0) * cam.scale + cam.pad)
    x0, x1 = int(px.min()) - pad_px, int(px.max()) + pad_px
    y0, y1 = int(py.min()) - pad_px, int(py.max()) + pad_px
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, img.shape[1] - 1), min(y1, img.shape[0] - 1)
    img[y0:y0 + width, x0:x1] = colour
    img[y1 - width:y1, x0:x1] = colour
    img[y0:y1, x0:x0 + width] = colour
    img[y0:y1, x1 - width:x1] = colour
    return img


def skeleton_image(nodes, cam, colours, path, lw_scale=900.0):
    """Skeleton edges as lines, width from the node radius, framed like cam (same pixel size)."""
    xyz = np.array([n["xyz"] for n in nodes])
    par = np.array([n["parent"] for n in nodes])
    rad = np.array([n.get("radius", 0.01) for n in nodes])
    u, v, d = project(xyz, cam.azim, cam.elev)
    px = (u - cam.u0) * cam.scale + cam.pad
    py = (v - cam.v0) * cam.scale + cam.pad
    fig = plt.figure(figsize=(cam.w / 100, cam.h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, cam.w); ax.set_ylim(0, cam.h); ax.axis("off")
    idx = [c for c in np.argsort(d) if par[c] >= 0]   # far first
    for c in idx:
        p = par[c]
        ax.plot([px[p], px[c]], [py[p], py[c]], color=colours[c], solid_capstyle="round",
                lw=max(0.6, rad[c] * cam.scale / 100 * 72 * 2 * 0.9))
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def overview_figure(out_dir, tree="MIR1_T08"):
    """Process overview: one representative picture per stage, following one tree."""
    import open3d as o3d
    plot_id = tree.split("_")[0]
    work, td = ROOT / "work" / plot_id, tree_dir(tree)
    pan = out_dir / "overview"
    pan.mkdir(exist_ok=True)
    dtm = dict(np.load(work / "00_dtm.npz"))
    ex = load_module("extract", ROOT / "pipeline" / "00_extract_trees.py")

    # --- Phase A on the plot: raw, ground removed, trees only; the tree boxed in each
    raw, d = read_laz(ROOT.parent / "Dataset" / f"{plot_id}.laz", RAW_STRIDE, ("red", "green", "blue"))
    rgb = np.column_stack([d["red"], d["green"], d["blue"]]).astype(float)
    rgb /= 65535.0 if rgb.max() > 255 else 255.0
    origin = raw.mean(0) * np.array([1, 1, 0]) + np.array([0, 0, raw[:, 2].min()])
    raw -= origin
    ground = hag_from_dtm(raw + origin, dtm) <= ex.MIN_HAG_M
    cam = Camera(raw, VIEW_AZIM_DEG, OVERVIEW_PLOT_ELEV_DEG)
    tree_xyz, _ = read_laz(td / "00_tree.laz", 20)
    tree_xyz -= origin

    img, _ = cam.render(raw, rgb)
    save(draw_box(img, cam, tree_xyz), pan / "a_raw.png")
    above, da = read_laz(work / "00_above_ground.laz", 1, ("HeightAboveGround",))
    above -= origin
    cmap = plt.get_cmap("viridis")
    img, dep = cam.render(raw[ground], np.tile(GROUND_GREY, (ground.sum(), 1)))
    img, _ = cam.render(above, cmap(np.clip(da["HeightAboveGround"] / 4.0, 0, 1))[:, :3], img=img, depth=dep)
    save(draw_box(img, cam, tree_xyz), pan / "b_ground.png")
    trees, dt = read_laz(work / "00_trees_only.laz", 1, ("TreeId",))
    trees -= origin
    pal = plt.get_cmap("tab20")(np.r_[0:14, 16:20])[:, :3]
    img, dep = cam.render(raw[ground], np.tile(GROUND_GREY, (ground.sum(), 1)))
    img, _ = cam.render(trees, pal[(dt["TreeId"].astype(int) * 7) % len(pal)], img=img, depth=dep)
    save(draw_box(img, cam, tree_xyz), pan / "c_trees.png")

    # --- Phase B on the tree, all from the same side view
    pcd = o3d.io.read_point_cloud(str(td / "01_clean.ply"))
    pts, col = np.asarray(pcd.points), np.asarray(pcd.colors)
    tcam = Camera(pts, TREE_AZIM_DEG, TREE_ELEV_DEG, width=1000)
    save(tcam.render(pts, col, splat=2)[0], pan / "d_clean.png")
    sk = json.loads((td / "02_skeleton.json").read_text())
    skeleton_image(sk["nodes"], tcam, ["#5a3a1a"] * len(sk["nodes"]), pan / "e_skeleton.png")
    blender = ["blender", "-b", "--factory-startup", "--python"]
    subprocess.run(blender + [str(ROOT / "figures" / "render_glb.py"), "--", str(pan / "f_mesh.png"),
                   str(td / "04_tree.glb"), "--azim", str(TREE_AZIM_DEG), "--elev", str(TREE_ELEV_DEG),
                   "--size", "1000"], check=True, capture_output=True)
    lod_panel(td, pan, blender)

    # validation: one example tree per verdict, same scale
    thumbs = []
    for verdict, t in VERDICT_EXAMPLES.items():
        p = o3d.io.read_point_cloud(str(tree_dir(t) / "01_clean.ply"))
        val = json.loads((tree_dir(t) / "validation.json").read_text())
        thumbs.append((verdict, t, np.asarray(p.points), np.asarray(p.colors), val["metrics"]))
    allpts = np.vstack([np.c_[th[2][:, :2] - th[2][:, :2].mean(0), th[2][:, 2]] for th in thumbs])
    vcam = Camera(allpts, TREE_AZIM_DEG, TREE_ELEV_DEG, width=420)
    fig, axs = plt.subplots(1, 4, figsize=(8.4, 3.8))
    for ax, (verdict, t, p, c, m) in zip(axs, thumbs):
        p = np.c_[p[:, :2] - p[:, :2].mean(0), p[:, 2]]
        ax.imshow(np.clip(vcam.render(p, c, splat=2)[0], 0, 1))
        ax.set_title(verdict, color=VERDICT_COLOURS[verdict], fontsize=17, fontweight="bold")
        ax.set_xlabel(f"far {m['far_share']:.0%}\nwood {m['wood_m']:.0f} m", fontsize=15)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(VERDICT_COLOURS[verdict]); sp.set_linewidth(2)
    fig.tight_layout()
    fig.savefig(pan / "g_validate.png", dpi=150, facecolor="white")
    plt.close(fig)

    g = json.loads((td / "06_qsm_graph.json").read_text())
    rad = {n["id"]: n["radius"] for n in sk["nodes"]}
    nodes = [dict(n, radius=n.get("radius", rad.get(n["id"], 0.01))) for n in g["nodes"]]
    skeleton_image(nodes, tcam, [ORDER_COLOURS[min(n["order"], 4)] for n in nodes], pan / "j_order.png")

    compose_overview(out_dir, pan, tree, g)


def lod_panel(td, pan, blender):
    """The four versions of the tree, each drawn at the size it has on screen at a typical distance
    for its use (size ~ 1/distance), with its triangle count: lighter versions only where the
    difference cannot be seen."""
    import matplotlib.image as mpimg
    imgs, tris = [], {}
    for name, f, _, _ in LOD_VIEW:
        out = pan / f"lod_{name}.png"
        st = pan / f"lod_{name}.json"
        subprocess.run(blender + [str(ROOT / "figures" / "render_glb.py"), "--", str(out), str(td / f),
                       "--azim", str(TREE_AZIM_DEG), "--elev", str(TREE_ELEV_DEG), "--size", "700",
                       "--stats", str(st)], check=True, capture_output=True)
        imgs.append(mpimg.imread(str(out)))
        tris[name] = sum(json.loads(st.read_text()).values())
    d0 = LOD_VIEW[0][3]
    fig = plt.figure(figsize=(9, 3.6))
    x = 0.01
    for (name, _, use, dist), img in zip(LOD_VIEW, imgs):
        s_ = d0 / dist
        h = 0.62 * s_ ** 0.5 if name != "full" else 0.62    # sqrt so the far ones stay visible
        w = h * img.shape[1] / img.shape[0] * 3.6 / 9
        ax = fig.add_axes([x, 0.36, w, h])
        ax.imshow(img); ax.axis("off")
        fig.text(x + w / 2, 0.33, f"{name}\n{tris[name] / 1000:.1f}k", ha="center", va="top",
                 fontsize=22, fontweight="bold")
        fig.text(x + w / 2, 0.10, use.replace("\n(the tree you cut)", "").replace("scenery\n", ""),
                 ha="center", va="top", fontsize=20, color="0.3")
        x += max(w, 0.17) + 0.02
    fig.savefig(pan / "h_lods.png", dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", pan / "h_lods.png", tris)


def compose_overview(out_dir, pan, tree, g):
    import matplotlib.image as mpimg
    A, B, C = "#d6e6fa", "#ececec", "#d9f2e6"
    orchard = next((p for p in [out_dir / "orchard_mir3_noon.jpg", out_dir / "orchard_mir3_noon.png"]
                    if p.exists()), None)
    rows = [   # three rows so the figure stays readable at portrait text width
        [("a_raw.png", "Input: plot scan (MIR1)", A), ("b_ground.png", "0a  Ground removed\n(height above ground)", A),
         ("c_trees.png", "0b  Trees only\n(colour = tree id, display only)", A)],
        [("d_clean.png", "1  Clean tree cloud", B), ("e_skeleton.png", "2  Skeleton\n(line width = radius)", B),
         ("f_mesh.png", "3  Closed mesh\n(scan colours)", B), ("g_validate.png", "4  Validate\n(verdict per tree)", B)],
        [("h_lods.png", "5  Package\n(levels of detail by distance)", B), (orchard, "6  Orchard scene\n(Unity, MIR3)", C),
         ("j_order.png", f"7  Structure from the skeleton\n({g['n_scaffolds']} scaffolds, orders)", B)],
    ]
    widths = [[1.5, 1.5, 1.5], [0.9, 0.9, 0.9, 1.9], [1.5, 1.6, 0.9]]
    fig = plt.figure(figsize=(12, 12))
    gs = fig.add_gridspec(len(rows), 1, hspace=0.38)
    axes, row_of = [], []
    for r, row in enumerate(rows):
        sub = gs[r].subgridspec(1, len(row), width_ratios=widths[r], wspace=0.22)
        for k, (f, title, bg) in enumerate(row):
            ax = fig.add_subplot(sub[k])
            img = mpimg.imread(str(f if isinstance(f, Path) else pan / f))
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(title, fontsize=13, bbox=dict(boxstyle="round,pad=0.35", fc=bg, ec="0.5"), pad=8)
            axes.append(ax); row_of.append(r)
    idx = {name: i for i, (name, *_ ) in enumerate(f for row in rows for f in row)}
    labels = {"g_validate.png": "far = share of points in pieces far from the tree\nwood = total branch length",
              "h_lods.png": "triangles; used at distance",
              orchard: "packaged trees (5) placed on the ground\nand at the positions found in stage 0"}
    for name, txt in labels.items():
        axes[idx[name]].set_xlabel(txt, fontsize=12)
    names = ["trunk", "order 1", "order 2", "order 3", "4+"]
    axes[idx["j_order.png"]].legend([plt.Line2D([], [], color=c, lw=4) for c in ORDER_COLOURS[:5]], names,
                                    loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=11,
                                    frameon=False, handlelength=1.4, columnspacing=0.8)
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    box = lambda ax: inv.transform(ax.get_window_extent())       # [[x0, y0], [x1, y1]]
    top = lambda ax: inv.transform(ax.title.get_window_extent())[1, 1]
    arrow = dict(arrowstyle="-|>", mutation_scale=18, lw=1.6, color="0.25")
    # arrows follow the data: stage 6 takes the packaged trees (5) and stage 7 only the skeleton (2),
    # so nothing flows from 6 to 7 (its input is named in its title instead)
    no_arrow_into = {idx["j_order.png"]}
    for k in range(len(axes) - 1):
        if k + 1 in no_arrow_into:
            continue
        a_, b_ = box(axes[k]), box(axes[k + 1])
        if row_of[k] == row_of[k + 1]:   # within a row: right edge -> left edge
            y = (max(a_[0, 1], b_[0, 1]) + min(a_[1, 1], b_[1, 1])) / 2
            fig.add_artist(plt.matplotlib.patches.FancyArrowPatch(
                (a_[1, 0] + 0.004, y), (b_[0, 0] - 0.004, y), transform=fig.transFigure, **arrow))
        else:                            # end of a row -> start of the next: down, left, down
            r = row_of[k]
            xa, xb = (a_[0, 0] + a_[1, 0]) / 2, (b_[0, 0] + b_[1, 0]) / 2
            low = min(inv.transform(ax.get_tightbbox())[0, 1] for ax, rr in zip(axes, row_of) if rr == r)
            high = max(top(ax) for ax, rr in zip(axes, row_of) if rr == r + 1)
            y_mid = (low + high) / 2
            start = inv.transform(axes[k].get_tightbbox())[0, 1] - 0.005   # below its labels
            fig.add_artist(plt.Line2D([xa, xa, xb], [start, y_mid, y_mid],
                                      transform=fig.transFigure, lw=1.6, color="0.25"))
            fig.add_artist(plt.matplotlib.patches.FancyArrowPatch(
                (xb, y_mid), (xb, top(axes[k + 1]) + 0.004), transform=fig.transFigure, **arrow))
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="0.5") for c in (A, B, C)]
    bottom = min(inv.transform(ax.get_tightbbox())[0, 1] for ax in axes)
    fig.legend(handles, ["Phase A: plot \u2192 trees", f"Phase B: tree \u2192 model ({tree})", "Orchard scenes"],
               loc="upper center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, bottom - 0.01))
    for ext in ("png", "jpg"):
        path = out_dir / f"pipeline_overview.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        print("wrote", path)
    plt.close(fig)


SRC_CLOUD, SRC_SKEL = "#d6e6fa", "#fde3cf"   # label boxes: measured on the point cloud / on the skeleton


def _dim(ax, p0, p1, text, src, at=0.5, off=(0, 0), fs=10, ha="center", va="center"):
    """Dimension line with arrows at both ends; label box (coloured by source) at fraction `at`."""
    ax.annotate("", p1, p0, arrowprops=dict(arrowstyle="<|-|>", lw=1.2, color="0.15", mutation_scale=10))
    pos = (p0[0] + (p1[0] - p0[0]) * at + off[0], p0[1] + (p1[1] - p0[1]) * at + off[1])
    ax.text(*pos, text, fontsize=fs, ha=ha, va=va, bbox=dict(boxstyle="round,pad=0.25", fc=src, ec="0.4", lw=0.8))


def _label(ax, xy, text, src, xytext, fs=10, ha="center"):
    ax.annotate(text, xy, xytext, fontsize=fs, ha=ha, va="center",
                bbox=dict(boxstyle="round,pad=0.25", fc=src, ec="0.4", lw=0.8),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color="0.15", mutation_scale=9, shrinkA=2, shrinkB=2))


def _clean(ax, keep=()):
    for name, sp in ax.spines.items():
        sp.set_visible(name in keep)


def metrics_figure(out_dir, tree="MIR1_T08"):
    """What is measured: the metrics of one tree drawn where they are measured. (a) side view of the
    whole tree, (b) top view of the crown, (c) zoom on the crotch and scaffolds, (d) length and volume
    per order. Label colour = source (point cloud or skeleton), as in the trust table."""
    import open3d as o3d
    from matplotlib.patches import Arc, Polygon
    from scipy.spatial import ConvexHull
    q = load_module("qsm", ROOT / "pipeline" / "06_qsm.py")
    td = tree_dir(tree)
    sk = json.loads((td / "02_skeleton.json").read_text())
    m = json.loads((td / "06_qsm_tree.json").read_text())["metrics"]
    order, _, _, info = stage7_labels(q, sk, td)
    nodes = sk["nodes"]
    xyz = np.array([n["xyz"] for n in nodes]); rad = np.array([n["radius"] for n in nodes])
    par = np.array([n["parent"] for n in nodes])
    kids = q._children(par)
    sub = q._subtree_len(xyz, par, kids, int(np.where(par < 0)[0][0]))
    cloud = np.asarray(o3d.io.read_point_cloud(str(td / "01_clean.ply")).points)
    crotch, zone_top = info["crotch_height_m"], info["crotch_zone_top_m"]
    crown = cloud[cloud[:, 2] > crotch]
    cxy = crown[:, :2].mean(axis=0)
    _, vec = np.linalg.eigh(np.cov((crown[:, :2] - cxy).T))
    e_max, e_perp = vec[:, 1], vec[:, 0]
    s_of = lambda p: (np.asarray(p)[..., :2] - cxy) @ e_max          # side-view horizontal coordinate
    scaf = []
    for scf in info["scaffolds"]:
        c = scf["node"]; p = par[c]
        scaf.append((p, c, q._direction(xyz, kids, sub, p, c)))
    angs = m["scaffold_angle_from_vertical_deg"].split(";")
    dias = m["scaffold_diameter_cm"].split(";")
    azis = m["scaffold_azimuth_deg"].split(";")

    def draw_tree(ax, lw_scale, pts_step, window=None):
        pts = cloud[::pts_step]
        if window is not None:
            (s0, s1), (z0, z1) = window
            sp = s_of(pts)
            pts = pts[(sp > s0) & (sp < s1) & (pts[:, 2] > z0) & (pts[:, 2] < z1)]
        ax.scatter(s_of(pts), pts[:, 2], s=0.4, c="0.8", lw=0, rasterized=True)
        for c in np.argsort(-(xyz[:, :2] - cxy) @ e_perp):       # far first
            p = par[c]
            if p >= 0:
                ax.plot(s_of(xyz[[p, c]]), xyz[[p, c], 2], color=ORDER_COLOURS[min(order[c], 4)],
                        lw=max(0.5, rad[c] * lw_scale), solid_capstyle="round")

    fig = plt.figure(figsize=(12, 10.5))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1], height_ratios=[1, 1, 0.42], wspace=0.08, hspace=0.28)

    # (a) side view of the whole tree; horizontal axis = crown's longest direction (true max diameter)
    ax = fig.add_subplot(gs[0:2, 0])
    draw_tree(ax, 90, 6)
    H = m["height_m"]
    s_all, s_cr = s_of(cloud), s_of(crown)
    x_left, x_right = s_all.min() - 0.3, s_all.max() + 0.25
    ax.axhspan(crotch, zone_top, color="#eda100", alpha=0.22, lw=0)
    ax.axhline(crotch, color="0.3", ls="--", lw=0.9)
    _dim(ax, (x_left, 0), (x_left, H), f"height\n{H:.2f} m", SRC_CLOUD, at=0.6)
    _dim(ax, (x_right, crown[:, 2].min()), (x_right, crown[:, 2].max()),
         f"crown depth\n{m['crown_depth_m']:.2f} m", SRC_CLOUD, at=0.6)
    _dim(ax, (s_cr.min(), H + 0.15), (s_cr.max(), H + 0.15),
         f"crown diameter, max: {m['crown_diameter_max_m']:.2f} m", SRC_CLOUD, off=(0, 0.17))
    _label(ax, (x_right - 0.6, crotch), f"crotch height {crotch:.2f} m\n" + ("(the trunk starts widening)" if info["crotch_source"] == "rule_widening"
                                                      else "(skeleton fork minus its bias)"),
           SRC_CLOUD if info["crotch_source"] == "rule_widening" else SRC_SKEL,
           (x_right - 0.55, 0.3))
    tr = np.where(order == 0)[0]
    s_t = float(np.interp(q.TCSA_HEIGHT_M, xyz[tr, 2], s_of(xyz[tr])))
    ax.plot([s_t - 0.12, s_t + 0.12], [q.TCSA_HEIGHT_M] * 2, color="0.1", lw=2)
    _label(ax, (s_t - 0.13, q.TCSA_HEIGHT_M),
           f"TCSA at 0.3 m: {m['tcsa_cm2']:.0f} cm²\n(equal to Ø {m['trunk_diameter_equiv_cm']:.1f} cm)",
           SRC_CLOUD, (x_left + 0.95, 0.12))
    zs = [xyz[p] for p, _, _ in scaf]
    zoom = ((min(s_of(z) for z in zs) - 0.6, max(s_of(z) for z in zs) + 0.6), (crotch - 0.3, zone_top + 0.5))
    ax.add_patch(plt.Rectangle((zoom[0][0], zoom[1][0]), zoom[0][1] - zoom[0][0], zoom[1][1] - zoom[1][0],
                               fill=False, ec="0.2", lw=1, ls="-"))
    ax.text(zoom[0][1] + 0.05, zoom[1][0] + 0.28, "enlarged\nin (c)", fontsize=9, va="top", color="0.2")
    ax.set_aspect("equal"); ax.set_xlim(x_left - 0.15, x_right + 0.15); ax.set_ylim(-0.1, H + 0.5)
    ax.set_xticks([]); ax.set_ylabel("height above ground (m)")
    _clean(ax, keep=("left",))
    ax.set_title("(a) Side view", loc="left", fontsize=12)

    # (b) top view: crown projection, the two diameters, scaffold azimuths
    bx = fig.add_subplot(gs[0, 1])
    xy = crown[:, :2] - xyz[0, :2]
    hull = ConvexHull(xy)
    bx.add_patch(Polygon(xy[hull.vertices], closed=True, fc="#e8f0fb", ec="#2a78d6", lw=1.2))
    bx.scatter(xy[::8, 0], xy[::8, 1], s=0.3, c="0.65", lw=0, rasterized=True)
    cc = cxy - xyz[0, :2]
    for e, key, name, at in ((e_max, "crown_diameter_max_m", "longest width", 0.1),
                             (e_perp, "crown_diameter_perp_m", "width at 90°", 0.84)):
        proj = (xy - cc) @ e
        _dim(bx, cc + e * proj.min(), cc + e * proj.max(), f"{name} {m[key]:.2f} m", SRC_CLOUD, at=at, fs=9)
    vtx = xy[hull.vertices]
    bx.text(vtx[:, 0].min() - 0.1, vtx[:, 1].min() - 0.08,
            f"crown outline seen from above\n(points above the crotch): {m['crown_projected_area_m2']:.2f} m²",
            fontsize=9, va="top", bbox=dict(boxstyle="round,pad=0.25", fc=SRC_CLOUD, ec="0.4", lw=0.8))
    for k, (p, c, v) in enumerate(scaf):
        h = v[:2] / np.linalg.norm(v[:2])
        b0 = xyz[p, :2] - xyz[0, :2]
        bx.annotate("", b0 + h * 0.9, b0, arrowprops=dict(arrowstyle="-|>", lw=2.2, color=ORDER_COLOURS[1],
                                                         mutation_scale=12))
        if k == 0:   # explain azimuth once: north reference and the clockwise angle to scaffold 1
            bx.plot([b0[0], b0[0]], [b0[1], b0[1] + 0.75], color="0.25", ls=":", lw=1.2)
            a_xy = np.degrees(np.arctan2(h[1], h[0]))
            bx.add_patch(Arc(b0, 0.7, 0.7, theta1=min(a_xy, 90), theta2=max(a_xy, 90), color="0.1", lw=1.2))
            bx.text(b0[0] - 0.06, b0[1] + 0.72, "azimuth: clockwise\nfrom north", fontsize=8, color="0.2", ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.1", fc="#e8f0fb", ec="none", alpha=0.85))
        bx.text(*(b0 + h * 1.12), f"scaffold {k + 1}: {azis[k]}°", fontsize=9, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc=SRC_SKEL, ec="0.4", lw=0.8))
    lo, hi = vtx.min(axis=0), vtx.max(axis=0)
    bx.annotate("N", (hi[0] + 0.3, hi[1]), (hi[0] + 0.3, hi[1] - 0.55), ha="center", va="top", fontsize=10,
                fontweight="bold", arrowprops=dict(arrowstyle="-|>", lw=1.5, color="0.1"))
    bx.set_aspect("equal"); bx.set_xlim(lo[0] - 0.15, hi[0] + 0.5); bx.set_ylim(lo[1] - 0.4, hi[1] + 0.15)
    bx.set_xticks([]); bx.set_yticks([]); _clean(bx)
    bx.set_title("(b) Top view: crown size and scaffold directions", loc="left", fontsize=12)

    # (c) zoom on the crotch: zone, scaffolds, their direction and angle from vertical
    zx = fig.add_subplot(gs[1, 1])
    draw_tree(zx, 170, 2, window=zoom)
    zx.axhspan(crotch, zone_top, color="#eda100", alpha=0.22, lw=0)
    zx.axhline(crotch, color="0.3", ls="--", lw=0.9)
    zx.text(zoom[0][0] + 0.03, (crotch + zone_top) / 2, "crotch zone", fontsize=9, va="center",
            color="#8a5d00")
    L = q.ANGLE_PATH_M
    tips = sorted(range(len(scaf)), key=lambda k: s_of(xyz[scaf[k][0]] + scaf[k][2] * L))
    slots = {k: i for i, k in enumerate(tips)}
    for k, (p, c, v) in enumerate(scaf):
        base = xyz[p]
        tip = base + v * L
        b2, t2 = (s_of(base), base[2]), (s_of(tip), tip[2])
        zx.annotate("", t2, b2, arrowprops=dict(arrowstyle="-|>", lw=2.6, color="0.1", mutation_scale=14))
        zx.plot([b2[0]] * 2, [b2[1], b2[1] + L], color="0.25", ls=":", lw=1.2)
        a_proj = np.degrees(np.arctan2(t2[1] - b2[1], t2[0] - b2[0]))
        lo_a, hi_a = sorted([a_proj, 90.0])
        zx.add_patch(Arc(b2, 0.32, 0.32, theta1=lo_a, theta2=hi_a, color="0.1", lw=1.2))
        i = slots[k]
        n = len(scaf)
        x_lab = zoom[0][0] + (zoom[0][1] - zoom[0][0]) * (0.17 + 0.66 * i / max(n - 1, 1))
        _label(zx, t2, f"scaffold {k + 1}\n{angs[k]}° from vertical\nbase Ø {float(dias[k]):.1f} cm",
               SRC_SKEL, (x_lab, zoom[1][1] - 0.13), fs=9)
    zx.set_aspect("equal"); zx.set_xlim(*zoom[0]); zx.set_ylim(*zoom[1])
    zx.set_xticks([]); zx.set_yticks([])
    for sp in zx.spines.values():
        sp.set_color("0.2")
    zx.set_title("(c) Crotch and scaffolds: direction over the first 30 cm", loc="left", fontsize=12)
    from matplotlib.patches import ConnectionPatch
    for (xa, ya), (xb, yb) in (((zoom[0][1], zoom[1][1]), (0, 1)), ((zoom[0][1], zoom[1][0]), (0, 0))):
        fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), "data", "axes fraction", axesA=ax, axesB=zx,
                                       color="0.45", lw=0.9, ls="--"))

    # (d) length and volume per order
    cx = fig.add_subplot(gs[2, :])
    keys = ["order0", "order1", "order2", "order3", "order4plus"]
    vol = [m["volume_trunk_l"]] + [m[f"volume_{k}_l"] for k in keys[1:]]
    ln = [m[f"length_{k}_m"] for k in keys]
    for row, vals, tot, unit in ((1, ln, m["total_branch_length_m"], "m"), (0, vol, m["volume_total_l"], "L")):
        sh = np.array(vals) / sum(vals)
        left = 0.0
        for k, v in enumerate(sh):
            cx.barh(row, v, left=left, color=ORDER_COLOURS[k], height=0.6, edgecolor="white")
            if v > 0.05:
                cx.text(left + v / 2, row, f"{vals[k]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if k in (0, 2) else "black")
            left += v
        cx.text(1.01, row, f"total {tot:.0f} {unit}", va="center", fontsize=10)
    cx.set_yticks([1, 0], ["branch length (m)", "wood volume (L)"], fontsize=10)
    cx.set_xlim(0, 1.12); cx.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    _clean(cx, keep=("bottom",))
    thin = m["length_thin_wood_m"] / m["total_branch_length_m"]
    cx.set_title(f"(d) Per order, from the skeleton. Thin wood (< 12 mm): {thin:.0%} of the length, "
                 f"{m['volume_thin_wood_l'] / m['volume_total_l']:.0%} of the volume", loc="left", fontsize=12,
                 bbox=dict(boxstyle="round,pad=0.25", fc=SRC_SKEL, ec="0.4", lw=0.8))

    handles = [plt.Line2D([], [], color=c, lw=5) for c in ORDER_COLOURS[:5]] + \
              [plt.Rectangle((0, 0), 1, 1, fc=c, ec="0.4") for c in (SRC_CLOUD, SRC_SKEL)]
    fig.legend(handles, ["trunk", "order 1", "order 2", "order 3", "order 4+",
                         "measured on the point cloud", "measured on the skeleton"],
               loc="upper center", ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.075))
    for ext in ("png", "jpg"):
        path = out_dir / f"metrics_what_{tree.lower()}.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        print("wrote", path)
    plt.close(fig)


def order_rule_figure(out_dir, tree="MIR1_T08"):
    """The rules of stage 7 in four steps on one tree, over its scan: (1) the crotch from the width of the cloud's
    slices, (2) the crotch zone and the trunk, (3) the scaffolds = primary limbs, (4) the order above the zone."""
    import textwrap
    import open3d as o3d
    q = load_module("qsm", ROOT / "pipeline" / "06_qsm.py")
    import crotch_rule as cr
    td = tree_dir(tree)
    sk = json.loads((td / "02_skeleton.json").read_text())
    order, qbranch, starts, info = stage7_labels(q, sk, td)
    cloud = np.asarray(o3d.io.read_point_cloud(str(td / "01_clean.ply")).points)
    nodes = sk["nodes"]
    xyz = np.array([n["xyz"] for n in nodes]); rad = np.array([n["radius"] for n in nodes])
    par = np.array([n["parent"] for n in nodes])
    kids = q._children(par)
    root = int(np.where(par < 0)[0][0])
    sub = q._subtree_len(xyz, par, kids, root)
    total = sub[root]
    wood = lambda c: sub[c] + np.linalg.norm(xyz[c] - xyz[par[c]])     # wood from the fork through child c
    fork = q.major_fork(xyz, par, kids, sub, root)
    crotch, zone = info["crotch_height_m"], info["crotch_zone_top_m"]
    d_fork = 2 * rad[fork]
    primary_top = xyz[fork, 2] + q.SCAFFOLD_PRIMARY_DIAMETERS * d_fork
    above = xyz[:, 2] > crotch
    cxy = xyz[above, :2].mean(axis=0)
    _, vec = np.linalg.eigh(np.cov((xyz[above, :2] - cxy).T))
    e_max, e_perp = vec[:, 1], vec[:, 0]
    S = lambda p: (np.asarray(p)[..., :2] - cxy) @ e_max
    depth_order = np.argsort(-(xyz[:, :2] - cxy) @ e_perp)
    scaf = info["scaffolds"]
    limb_cols = ["#9467bd", "#17becf", "#bcbd22", "#e377c2", "#8c8c3c"]

    def subtree(c):
        st, stack = set(), [c]
        while stack:
            n = stack.pop(); st.add(n); stack.extend(kids[n])
        return st

    def edges(ax, colour_of, lw_of, zorder=2):
        for c in depth_order:
            p = par[c]
            if p >= 0:
                col = colour_of(c)
                if col is not None:
                    ax.plot(S(xyz[[p, c]]), xyz[[p, c], 2], color=col, lw=lw_of(c), solid_capstyle="round", zorder=zorder)

    def scan(ax, w, step=1):
        sp = S(cloud); m = (sp > w[0][0]) & (sp < w[0][1]) & (cloud[:, 2] > w[1][0]) & (cloud[:, 2] < w[1][1])
        ax.scatter(sp[m][::step], cloud[m, 2][::step], s=0.5, c="0.78", lw=0, rasterized=True, zorder=0)

    pale = lambda c: "#b9a794"                                          # the rest of the skeleton, over the grey scan
    lw = lambda k: (lambda c: max(0.6, rad[c] * k))
    box = lambda fc: dict(boxstyle="round,pad=0.25", fc=fc, ec="0.4", lw=0.8)
    path, cur = [root], root                                            # main path from the base to the major fork
    while cur != fork:
        cur = max(kids[cur], key=lambda c: sub[c]); path.append(cur)
    on_path = set(path)
    win = ((S(xyz[fork]) - 0.75, S(xyz[fork]) + 0.75), (max(0, crotch - 0.55), zone + 0.6))

    fig, axs = plt.subplots(2, 2, figsize=(11, 12.5))
    fig.subplots_adjust(hspace=0.36, wspace=0.08, left=0.02, right=0.98, top=0.96, bottom=0.12)
    axs = axs.ravel()

    # 1: the crotch, from the width of the cloud's slices
    ax = axs[0]
    res, _, log = cr.cloud_crotch(cloud, xyz[root][:2])
    prof = next((l for l in log if "widths" in l), None)
    scan(ax, win)
    edges(ax, pale, lw(60))
    edges(ax, lambda c: "0.15" if c in on_path else None, lw(60), zorder=3)
    ax.axhline(crotch, color="0.15", ls="--", lw=1.1)
    ax.text(win[0][0] + 0.03, crotch + 0.015, f"crotch {crotch:.2f} m", fontsize=10, fontweight="bold", va="bottom")
    ax.plot(S(xyz[fork]), xyz[fork, 2], "o", ms=11, mfc="none", mec="#d1495b", mew=2.5, zorder=4)
    ax.annotate(f"skeleton's first major fork\n{xyz[fork, 2]:.2f} m", (S(xyz[fork]), xyz[fork, 2]),
                (win[0][0] + 0.32, xyz[fork, 2] + 0.2), fontsize=9, ha="center", va="center", bbox=box("white"),
                arrowprops=dict(arrowstyle="-", lw=0.8, color="#d1495b", shrinkB=7))
    if prof:
        zw = np.array([(z + cr.CROTCH_SLICE_M, w) for z, w in prof["widths"]])     # a window is two slices high
        ix = ax.inset_axes([0.63, 0.0, 0.37, 1.0])
        ix.set_facecolor("white"); ix.set_zorder(5)
        k = (zw[:, 0] >= win[1][0]) & (zw[:, 0] <= win[1][1])
        wide = zw[:, 1] >= prof["widen_limit_m"]
        ix.barh(zw[k, 0], 100 * zw[k, 1], height=0.04, color=np.where(wide[k], "#eda100", "#9db7d5"))
        ix.axvline(100 * prof["widen_limit_m"], color="0.2", ls=":", lw=1.4)
        ix.axhline(crotch, color="0.15", ls="--", lw=1.1)
        ix.set_ylim(*win[1]); ix.set_xlim(0, 100 * max(zw[k, 1].max(), prof["widen_limit_m"]) * 1.1)
        ix.set_yticks([]); ix.tick_params(labelsize=8, direction="in", pad=-13); ix.set_title("")
        ix.text(100 * prof["widen_limit_m"], win[1][1] - 0.02, f" {cr.WIDEN_FACTOR:g} × trunk\n width", fontsize=8.5, va="top")
        ix.text(0.97, 0.06, "width of the\ncloud slice (cm)", transform=ix.transAxes, fontsize=8.5, ha="right", va="bottom")
        for sp in ix.spines.values():
            sp.set_color("0.6")
    t1 = (f"The cloud is cut into {100 * cr.CROTCH_SLICE_M:.0f} cm slices and the trunk is followed up from the base. The crotch is "
          f"where the slices become {cr.WIDEN_FACTOR:g} times as wide as the trunk and stay so (orange bars). The skeleton "
          f"fork (circle) is the check: if the widening lies more than {cr.CROTCH_RULE_PARAMS['FALSE_SPLIT_M']:.2f} m below it, "
          f"the crotch is the fork minus {cr.CROTCH_RULE_PARAMS['FORK_BIAS_M']:.1f} m.")

    # 2: the crotch zone, and the trunk inside it
    ax = axs[1]
    scan(ax, win)
    edges(ax, pale, lw(60))
    edges(ax, lambda c: ORDER_COLOURS[0] if order[c] == 0 else None, lw(160), zorder=3)
    ax.axhspan(crotch, zone, color="#eda100", alpha=0.25, lw=0, zorder=1)
    ax.axhline(crotch, color="0.15", ls="--", lw=1.1)
    xr = win[0][1] - 0.08
    from_fork = zone > crotch + 2 * info["trunk_radius_at_top_m"] * q.CROTCH_ZONE_DIAMETERS + 1e-3
    z_from = xyz[fork, 2] if from_fork else crotch
    ax.plot(S(xyz[fork]), xyz[fork, 2], "o", ms=11, mfc="none", mec="#d1495b", mew=2.5, zorder=4)
    if from_fork:
        ax.plot([S(xyz[fork]) + 0.04, xr], [z_from, z_from], color="#d1495b", lw=0.8, ls=":")
    ax.annotate("", (xr, zone), (xr, z_from), arrowprops=dict(arrowstyle="<|-|>", lw=1.2, color="0.15"))
    ax.text(xr - 0.05, zone + 0.07, f"1 trunk diameter ({100 * (zone - z_from):.0f} cm)\nabove the "
            + ("skeleton fork" if from_fork else "crotch"), fontsize=9, ha="right", va="center", bbox=box("white"))
    ax.text(win[0][0] + 0.03, crotch - 0.02, "trunk ends at the crotch", fontsize=9, va="top")
    t2 = ("The trunk (brown) follows the most vertical of the thick children and ends at the node nearest to the crotch. The "
          "crotch zone (band) reaches one trunk diameter above the crotch, or above the skeleton fork if that is higher. The "
          "wood inside the zone above the trunk already belongs to the limbs (order 1).")

    # 3: scaffolds = primary limbs off the main path
    ax = axs[2]
    scan(ax, win)
    edges(ax, pale, lw(60))
    edges(ax, lambda c: "0.15" if c in on_path else None, lw(160), zorder=3)
    n_s = len(scaf)
    order_x = sorted(range(n_s), key=lambda k: S(xyz[list(subtree(scaf[k]["node"]))]).mean())
    for rank, k in enumerate(order_x):
        c = scaf[k]["node"]; st = subtree(c)
        edges(ax, lambda e, st=st, k=k: limb_cols[k % 5] if e in st else None, lw(110), zorder=2)
        x_lab = win[0][0] + (win[0][1] - win[0][0]) * (0.2 + 0.6 * rank / max(n_s - 1, 1))
        ax.text(x_lab, win[1][1] - 0.06, f"scaffold {k + 1}\n{scaf[k]['share']:.0%} of the wood", fontsize=10, fontweight="bold",
                ha="center", va="top", color=limb_cols[k % 5], bbox=box("white"), zorder=6)
    side = [(n, c) for n in path[:-1] for c in kids[n] if c not in on_path]
    ax.plot(S(xyz[fork]), xyz[fork, 2], "o", ms=11, mfc="none", mec="#d1495b", mew=2.5, zorder=5)
    ax.axhline(primary_top, color="#d1495b", ls="--", lw=1.1)
    ax.text(win[0][1] - 0.03, primary_top - 0.015, f"limbs counted up to here:\nfork + {q.SCAFFOLD_PRIMARY_DIAMETERS:g} trunk diameters",
            fontsize=9, ha="right", va="top", bbox=box("white"), zorder=6)
    small = [c for _, c in side if wood(c) / total < q.MIN_SCAFFOLD_SHARE]
    pct = lambda f: "less than 0.1%" if f < 0.001 else f"{f:.1%}"
    t3 = (f"Follow the main path (black) from the base, at each fork into the child with the most wood. Every side limb met up to "
          f"the red line that carries at least {q.MIN_SCAFFOLD_SHARE:.0%} of the tree's branch length is a scaffold, and so is the "
          f"continuation of the path. A limb that forks again above the line counts once."
          + (f" The {len(small)} small shoots below the line ({pct(max(wood(c) / total for c in small))} each) are not counted." if len(small) > 1 else
             f" The small shoot below the line ({pct(wood(small[0]) / total)}) is not counted." if small else ""))

    # 4: above the zone, at each fork the child with more wood keeps the order
    ax = axs[3]
    s1 = scaf[0]["node"]
    st1 = subtree(s1)
    ex, n = None, s1                       # first fork on scaffold 1, above the zone, with a real second child
    while kids[n]:
        ks = sorted(kids[n], key=lambda c: -sub[c])
        if len(ks) > 1 and wood(ks[1]) >= 1.0 and xyz[n, 2] > zone:
            ex = (n, ks[0], ks[1]); break
        n = ks[0]
    pts = xyz[list(st1)]
    w4 = ((min(S(pts).min(), S(xyz[fork])) - 0.4, max(S(pts).max(), S(xyz[fork])) + 0.4),
          (max(0, crotch - 0.4), pts[:, 2].max() + 0.15))
    scan(ax, w4, 3)
    edges(ax, lambda c: ORDER_COLOURS[min(order[c], 4)] if c in st1 else None, lambda c: max(0.6, rad[c] * 80))
    edges(ax, lambda c: ORDER_COLOURS[0] if order[c] == 0 else None, lambda c: max(0.6, rad[c] * 80))
    ax.axhspan(crotch, zone, color="#eda100", alpha=0.25, lw=0, zorder=1)
    if ex:
        f_, keep, other = ex
        ax.plot(S(xyz[f_]), xyz[f_, 2], "o", ms=11, mfc="none", mec="0.1", mew=2.2, zorder=5)
        xs = (w4[0][0] + 0.22 * (w4[0][1] - w4[0][0]), w4[0][1] - 0.2 * (w4[0][1] - w4[0][0]))
        for k, (c, txt) in enumerate(((keep, f"this side: {wood(keep):.1f} m of wood\n→ keeps order {order[f_]}"),
                                      (other, f"this side: {wood(other):.1f} m\n→ order {order[other]}"))):
            fc = ORDER_COLOURS[min(order[c], 4)]
            left = (S(xyz[keep]) <= S(xyz[other])) == (k == 0)
            ax.annotate(txt, (S(xyz[f_]), xyz[f_, 2]), (xs[0 if left else 1], w4[1][0] + (0.62 if left else 0.2)),
                        fontsize=9, ha="center", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=fc, lw=1.8), zorder=6,
                        arrowprops=dict(arrowstyle="-|>", lw=1.0, color="0.2", mutation_scale=9, shrinkB=7))
    t4 = ("Above the zone, at every fork the child with more wood beyond the fork keeps the order and the "
          "others get the next order. Direction plays no part. Shown on scaffold 1; the same applies to every branch.")

    steps = [("1  Crotch height, on the cloud", t1, win), ("2  Crotch zone and trunk", t2, win),
             ("3  Scaffolds (primary limbs)", t3, win), ("4  Order above the zone", t4, w4)]
    for ax, (title, text, w) in zip(axs, steps):
        ax.set_xlim(*w[0]); ax.set_ylim(*w[1]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("0.6")
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("\n".join(textwrap.wrap(text, 74)), fontsize=10, loc="left", labelpad=8)
    handles = [plt.Line2D([], [], color=c, lw=4) for c in ORDER_COLOURS[:5]] + \
              [plt.Line2D([], [], ls="", marker="o", ms=5, color="0.7")]
    fig.legend(handles, ["trunk", "order 1", "order 2", "order 3", "order 4+", "scan points"], loc="lower center", ncol=6,
               frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.0))
    for ext in ("png", "jpg"):
        path = out_dir / f"order_rule_{tree.lower()}.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        print("wrote", path)
    plt.close(fig)


def circle_vs_outline():
    """Skeleton circle against trunk outline, over the trees that have both (work/metrics/qsm_all.csv)."""
    import csv
    with open(ROOT / "work" / "metrics" / "qsm_all.csv", newline="") as f:
        r = [float(x["trunk_diameter_skeleton_cm"]) / float(x["trunk_diameter_equiv_cm"])
             for x in csv.DictReader(f) if x["tcsa_source"] == "outline"]
    return f"on the {len(r)} trees with both, its diameter is a median {np.median(r):.2f} times the outline's"


def trunk_angle_figure(out_dir, tree="MIR1_T08"):
    """How TCSA and the scaffold angles are measured: (a) the trunk slice at 0.3 m with the outline
    from 24 directions and the skeleton circle; (b) the 3D direction of a scaffold and its two angles;
    (c) each scaffold in its own vertical plane, where the drawn angle is the true one."""
    import open3d as o3d
    import textwrap
    from matplotlib.patches import Arc, Circle, Polygon
    from scipy.spatial import cKDTree
    q = load_module("qsm", ROOT / "pipeline" / "06_qsm.py")
    td = tree_dir(tree)
    sk = json.loads((td / "02_skeleton.json").read_text())
    m = json.loads((td / "06_qsm_tree.json").read_text())["metrics"]
    order, _, _, info = stage7_labels(q, sk, td)
    nodes = sk["nodes"]
    xyz = np.array([n["xyz"] for n in nodes]); rad = np.array([n["radius"] for n in nodes])
    par = np.array([n["parent"] for n in nodes])
    kids = q._children(par)
    sub = q._subtree_len(xyz, par, kids, int(np.where(par < 0)[0][0]))
    cloud = np.asarray(o3d.io.read_point_cloud(str(td / "01_clean.ply")).points)
    h0 = q.TCSA_HEIGHT_M

    fig = plt.figure(figsize=(12, 10.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 0.8], hspace=0.75, wspace=0.25)

    # (a) trunk slice at 0.3 m
    ax = fig.add_subplot(gs[0, 0])
    tp = sk["trunk_profile"]
    z = np.array(tp["z"]); k = int(np.clip(np.searchsorted(z, h0), 1, len(z) - 1))
    t = (h0 - z[k - 1]) / (z[k] - z[k - 1])
    r = (1 - t) * np.array(tp["radius"][k - 1]) + t * np.array(tp["radius"][k])
    c0 = (1 - t) * np.array(tp["centre"][k - 1]) + t * np.array(tp["centre"][k])
    ang = np.linspace(0, 2 * np.pi, len(r), endpoint=False)
    ring = c0 + np.c_[r * np.cos(ang), r * np.sin(ang)]
    sl = cloud[np.abs(cloud[:, 2] - h0) < 0.02]
    to_cm = lambda a: (np.asarray(a) - c0) * 100
    ax.scatter(*to_cm(sl[:, :2]).T, s=4, c="0.55", lw=0, label="scan points 0.28–0.32 m")
    for p_ in ring[::2]:
        ax.plot(*to_cm(np.vstack([c0, p_])).T, color="0.75", lw=0.6)
    ax.add_patch(Polygon(to_cm(ring), closed=True, fc=SRC_CLOUD, ec="#2a78d6", lw=1.8, alpha=0.9,
                         label=f"outline (24 directions): {m['tcsa_cm2']:.0f} cm²"))
    ax.plot(*to_cm(ring).T, "o", ms=3, color="#2a78d6")
    tr = np.where(order == 0)[0]
    s_xy = np.array([np.interp(h0, xyz[tr, 2], xyz[tr, i]) for i in (0, 1)])
    r_sk = m["trunk_diameter_skeleton_cm"] / 200
    ax.add_patch(Circle(to_cm(s_xy), r_sk * 100, fill=False, ec="#eb6834", lw=1.8, ls="--",
                        label=f"skeleton circle: {m['tcsa_skeleton_cm2']:.0f} cm²"))
    ax.set_aspect("equal"); lim = max(np.abs(to_cm(ring)).max(), r_sk * 100) + 3
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim + 6)
    ax.set_ylabel("cm")
    ax.legend(loc="upper center", fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 1.02))
    ax.set_title("(a) TCSA: trunk cut at 0.3 m, seen from above", loc="left", fontsize=11.5)
    ax.set_xlabel("cm\n\n" + "\n".join(textwrap.wrap(
        "Stage 2 measures the trunk's edge in 24 directions from its centre. The area inside that outline "
        "(shoelace formula) is the TCSA. Directions without scan points (here the lower half) are interpolated "
        "between the measured ones, one reason TCSA varies between scans. Where a scan has no outline, the "
        "skeleton's fitted circle is used "
        f"instead ({circle_vs_outline()}).", 55)), fontsize=9)

    # (b) 3D: the scaffold direction and its two angles
    bx = fig.add_subplot(gs[0, 1:], projection="3d")
    s1 = info["scaffolds"][0]
    c = s1["node"]; p = par[c]
    v = q._direction(xyz, kids, sub, p, c)
    base = xyz[p]
    near = np.linalg.norm(xyz - base, axis=1) < 0.9
    box3 = cloud[(np.abs(cloud[:, :2] - base[:2]) < 0.68).all(axis=1) & (cloud[:, 2] > base[2] - 0.15)
                 & (cloud[:, 2] < base[2] + 0.8)]
    bx.scatter(*box3[:: max(1, len(box3) // 9000)].T, s=0.5, c="0.72", lw=0, alpha=0.6, depthshade=False,
               rasterized=True)
    for n in np.where(near & (par >= 0))[0]:
        pp = par[n]
        bx.plot(*xyz[[pp, n]].T, color=ORDER_COLOURS[min(order[n], 4)], lw=max(0.6, rad[n] * 60), alpha=0.55)
    L = 0.6
    tip = base + v * L
    bx.quiver(*base, *(v * L), color="0.05", lw=2.6, arrow_length_ratio=0.12)
    bx.plot(*np.c_[base, base + [0, 0, L]], color="0.3", ls=":", lw=1.4)
    g = base[2] - 0.15                                      # a ground-level plane under the crotch
    hv = np.array([v[0], v[1], 0]); hv /= np.linalg.norm(hv)
    bx.plot([base[0], base[0] + hv[0] * L], [base[1], base[1] + hv[1] * L], [g, g], color="0.3", lw=1.6)
    bx.plot([tip[0], base[0] + hv[0] * L * np.linalg.norm(v[:2])], [tip[1], base[1] + hv[1] * L * np.linalg.norm(v[:2])],
            [tip[2], g], color="0.6", ls=":", lw=1)
    bx.quiver(base[0], base[1], g, 0, L * 0.9, 0, color="0.1", lw=1.4, arrow_length_ratio=0.15)
    bx.text(base[0], base[1] + L * 0.98, g, "N", fontsize=11, fontweight="bold")
    th = np.radians(float(m["scaffold_angle_from_vertical_deg"].split(";")[0]))
    tt = np.linspace(0, th, 30)
    arc = base + 0.25 * (np.outer(np.cos(tt), [0, 0, 1]) + np.outer(np.sin(tt), hv))
    bx.plot(*arc.T, color="#d1495b", lw=2)
    bx.text(*(base + 0.3 * (np.cos(th / 2) * np.array([0, 0, 1]) + np.sin(th / 2) * hv)),
            f"{np.degrees(th):.0f}° from vertical", color="#d1495b", fontsize=10)
    az = np.radians(float(m["scaffold_azimuth_deg"].split(";")[0]))
    aa = np.linspace(0, az, 40)
    arc2 = np.c_[base[0] + 0.3 * np.sin(aa), base[1] + 0.3 * np.cos(aa), np.full_like(aa, g)]
    bx.plot(*arc2.T, color="#2a78d6", lw=2)
    mid = az / 2
    bx.text(base[0] + 0.45 * np.sin(mid), base[1] + 0.45 * np.cos(mid) - 0.25, g - 0.05,
            f"azimuth {np.degrees(az):.0f}°\n(clockwise from north)", color="#2a78d6", fontsize=10)
    for setlim, i in ((bx.set_xlim, 0), (bx.set_ylim, 1)):
        setlim(base[i] - 0.7, base[i] + 0.7)
    bx.set_zlim(g, base[2] + 0.8)
    bx.set_box_aspect((1, 1, 0.8))
    bx.view_init(elev=18, azim=-55)
    bx.set_xticks([]); bx.set_yticks([]); bx.set_zticks([])
    bx.xaxis.pane.fill = bx.yaxis.pane.fill = bx.zaxis.pane.fill = False
    bx.set_title("(b) Scaffold 1 in 3D: its direction and the two angles", loc="left", fontsize=11.5)
    bp = bx.get_position()
    fig.text(bp.x0 + 0.03, bp.y0 - 0.01, "\n".join(textwrap.wrap(
        "The direction (black arrow) goes from where the limb leaves the crotch to the point 30 cm along "
        "it. Its angle from the vertical (red) and the angle of its shadow on the ground from north "
        "(blue, clockwise) are the two scaffold angles.", 95)), fontsize=9, va="top")

    # (c) each scaffold in its own vertical plane (true angle)
    angs = m["scaffold_angle_from_vertical_deg"].split(";")
    azis = m["scaffold_azimuth_deg"].split(";")
    for k, scf in enumerate(info["scaffolds"][:3]):
        cx = fig.add_subplot(gs[1, k])
        c = scf["node"]; p = par[c]
        v = q._direction(xyz, kids, sub, p, c)
        hv = np.array([v[0], v[1], 0]); hv /= np.linalg.norm(hv)
        b = xyz[p]
        X = lambda P: (np.asarray(P) - b) @ hv
        Z = lambda P: np.asarray(P)[..., 2] - b[2]
        n, run, chain = c, 0.0, [p, c]
        while run < 0.8 and kids[n]:
            n = max(kids[n], key=lambda kk: sub[kk]); chain.append(n); run += np.linalg.norm(xyz[n] - xyz[par[n]])
        pts = xyz[chain]
        limb_pts = cloud[cKDTree(pts).query(cloud, distance_upper_bound=0.12)[0] < 0.12]   # the limb's own points
        cx.scatter(X(limb_pts), Z(limb_pts), s=0.6, c="0.72", lw=0, rasterized=True, zorder=0)
        cx.plot(X(pts), Z(pts), color=ORDER_COLOURS[1], lw=6, solid_capstyle="round", alpha=0.85)
        tip = b + v * q.ANGLE_PATH_M
        cx.annotate("", (X(tip), Z(tip)), (0, 0), arrowprops=dict(arrowstyle="-|>", lw=2.4, color="0.05"))
        cx.plot([0, 0], [0, 0.45], color="0.3", ls=":", lw=1.4)
        a_d = np.degrees(np.arctan2(Z(tip), X(tip)))
        cx.add_patch(Arc((0, 0), 0.3, 0.3, theta1=min(a_d, 90), theta2=max(a_d, 90), color="#d1495b", lw=2))
        cx.text(0.06, 0.2, f"{angs[k]}°", color="#d1495b", fontsize=12, fontweight="bold")
        cx.annotate("30 cm", (X(tip), Z(tip)), (X(tip) + 0.05, Z(tip) - 0.12), fontsize=9)
        cx.set_aspect("equal"); cx.set_xlim(-0.25, 0.8); cx.set_ylim(-0.1, 0.65)
        cx.set_xticks([0, 0.25, 0.5, 0.75]); cx.set_yticks([0, 0.25, 0.5])
        cx.tick_params(labelsize=8)
        cx.grid(color="0.92", lw=0.6)
        cx.set_xlabel(f"horizontal, towards {azis[k]}° from north (m)", fontsize=9)
        if k == 0:
            cx.set_ylabel("height above the fork (m)", fontsize=9)
        for sp in cx.spines.values():
            sp.set_color("0.7")
        cx.set_title(f"scaffold {k + 1}: azimuth {azis[k]}°", loc="left", fontsize=11)
        if k == 0:
            cp = cx.get_position()
            fig.text(cp.x0, cp.y1 + 0.045, "(c) Each scaffold in its own vertical plane: the drawn angle is the "
                     "true one", fontsize=11.5)
    fig.text(0.125, 0.035, "Grey: scan points. In (c) the view is turned for each scaffold: the horizontal axis points in the "
             "scaffold's own azimuth and the vertical axis is height, so the drawn angle from the vertical is the "
             "true one. A single side view (as in the summary figure) shows limbs leaning towards or away from "
             "the viewer as more upright than they are.", fontsize=9, va="top", wrap=True)
    for ext in ("png", "jpg"):
        path = out_dir / f"tcsa_angles_{tree.lower()}.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        print("wrote", path)
    plt.close(fig)


def validation_figure(out_dir, trees=("MIR1_T08", "MIR1_T02", "MIR1_T05")):
    """How the validator decides: (a) far_share on a good and a gappy tree, (b) wood_m on a full-size and
    a young tree, (c) every tree on the two indicators with the thresholds and its verdict."""
    import glob
    import open3d as o3d
    import textwrap
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    v = load_module("validate", ROOT / "pipeline" / "validate_trees.py")
    good, gappy, young = trees

    def pieces(t):
        pts = np.asarray(o3d.io.read_point_cloud(str(tree_dir(t) / "01_voxel40mm.ply")).points)
        far_gap = max(v.FAR_GAP_MIN_M, v.FAR_GAP_FRAC * float(np.ptp(pts[:, 2])))
        d, idx = cKDTree(pts).query(pts, k=v.K_NEIGHBOURS + 1)
        rows = np.repeat(np.arange(len(pts)), v.K_NEIGHBOURS)
        keep = d[:, 1:].ravel() <= v.LINK_M
        _, lab = connected_components(coo_matrix((np.ones(keep.sum()), (rows[keep], idx[:, 1:].ravel()[keep])),
                                                 shape=(len(pts),) * 2), directed=False)
        main = lab == np.bincount(lab).argmax()
        cls = np.zeros(len(pts), int)                      # 0 main, 1 near fragment, 2 far fragment
        if (~main).any():
            gap, _ = cKDTree(pts[main]).query(pts[~main])
            per = np.full(lab.max() + 1, np.inf)
            np.minimum.at(per, lab[~main], gap)
            cls[~main] = np.where(per[lab[~main]] > far_gap, 2, 1)
        return pts, cls, far_gap

    VC = VERDICT_COLOURS
    PC = ["0.45", "#7fb2e5", "#eb6834"]
    fig = plt.figure(figsize=(12, 10.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.3, wspace=0.08)

    # (a) far share
    for k, t in enumerate((good, gappy)):
        ax = fig.add_subplot(gs[0, k])
        pts, cls, far_gap = pieces(t)
        val = json.loads((tree_dir(t) / "validation.json").read_text())
        for c in (0, 1, 2):
            sel = cls == c
            ax.scatter(pts[sel, 0] - pts[:, 0].mean(), pts[sel, 2], s=3 if c else 1.5, c=PC[c], lw=0,
                       rasterized=True)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(VC[val["verdict"]]); sp.set_linewidth(2)
        ax.set_title(f"{t}: far {val['metrics']['far_share']:.0%}", fontsize=11, color=VC[val["verdict"]],
                     fontweight="bold")
        ax.set_xlabel(f"far = more than {far_gap:.2f} m\nfrom the main piece", fontsize=9)
    fig.text(0.125, 0.895, "(a) Indicator 1: share of points in pieces far from the tree", fontsize=12)
    hand = [plt.Line2D([], [], ls="", marker="o", ms=6, color=c) for c in PC]
    fig.legend(hand, ["main piece", "fragment near it", "fragment far from it"], loc="upper left",
               bbox_to_anchor=(0.12, 0.535), ncol=3, frameon=False, fontsize=9.5)

    # (b) wood length, same scale
    for k, t in enumerate((good, young)):
        ax = fig.add_subplot(gs[0, 2 + k])
        sk = json.loads((tree_dir(t) / "02_skeleton.json").read_text())
        xyz = np.array([n["xyz"] for n in sk["nodes"]]); par = np.array([n["parent"] for n in sk["nodes"]])
        rad = np.array([n["radius"] for n in sk["nodes"]])
        pts = np.asarray(o3d.io.read_point_cloud(str(tree_dir(t) / "01_voxel40mm.ply")).points)
        ax.scatter(pts[:, 0], pts[:, 2], s=2.5, c="0.78", lw=0, rasterized=True)
        for c in np.where(par >= 0)[0]:
            ax.plot(xyz[[par[c], c], 0], xyz[[par[c], c], 2], color="#5a3a1a", lw=max(0.4, rad[c] * 45))
        val = json.loads((tree_dir(t) / "validation.json").read_text())
        ax.set_xlim(-2.0, 2.0); ax.set_ylim(-0.1, 4.2); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(VC[val["verdict"]]); sp.set_linewidth(2)
        ax.set_title(f"{t}: wood {val['metrics']['wood_m']:.0f} m", fontsize=11, color=VC[val["verdict"]],
                     fontweight="bold")
        ax.set_xlabel("total length of the skeleton's\nbranches (grey: scan)", fontsize=9)
    fig.text(0.53, 0.895, "(b) Indicator 2: total branch length (same scale)", fontsize=12)

    # (c) every tree on the two indicators
    rows = []
    for f in glob.glob(str(ROOT / "work" / "*" / "trees" / "*" / "validation.json")):
        d = json.loads(Path(f).read_text())
        if d["metrics"].get("wood_m") is None:
            continue
        rows.append((d["metrics"]["wood_m"], d["metrics"]["far_share"], d["verdict"], d["auto_verdict"], "review" in d))
    W = np.array([r[0] for r in rows]); F = np.array([r[1] for r in rows])
    ax = fig.add_subplot(gs[1, :])
    xmin, xmax, ymax = 1.5, W.max() * 1.3, max(0.62, F.max() + 0.03)
    ax.fill_between([v.WOOD_BORDERLINE_M, xmax], 0, v.FAR_BORDERLINE, color=VC["usable"], alpha=0.12, lw=0)
    ax.fill_between([xmin, v.WOOD_REJECT_M], 0, v.FAR_REJECT, color=VC["young"], alpha=0.10, lw=0)
    ax.fill_between([xmin, xmax], v.FAR_REJECT, ymax, color=VC["reject"], alpha=0.10, lw=0)
    ax.fill_between([v.WOOD_REJECT_M, xmax], v.FAR_BORDERLINE, v.FAR_REJECT, color=VC["borderline"], alpha=0.12, lw=0)
    ax.fill_between([v.WOOD_REJECT_M, v.WOOD_BORDERLINE_M], 0, v.FAR_BORDERLINE, color=VC["borderline"], alpha=0.12, lw=0)
    for y, lab in ((v.FAR_REJECT, f"{v.FAR_REJECT:.0%}"), (v.FAR_BORDERLINE, f"{v.FAR_BORDERLINE:.0%}")):
        ax.axhline(y, color="0.35", ls="--", lw=0.9)
        ax.text(xmin * 1.03, y + 0.004, lab, ha="left", va="bottom", fontsize=9, color="0.3")
    for x, lab, ha, dx in ((v.WOOD_REJECT_M, f"{v.WOOD_REJECT_M:g} m", "right", 0.98),
                           (v.WOOD_BORDERLINE_M, f"{v.WOOD_BORDERLINE_M:g} m", "left", 1.02)):
        ax.axvline(x, color="0.35", ls="--", lw=0.9)
        ax.text(x * dx, ymax - 0.005, lab, fontsize=9, color="0.3", va="top", ha=ha)
    for name, (x, y), sub in (("usable", (200, 0.075), ""), ("borderline", (110, 0.185), " (a person decides)"),
                              ("young", (3.0, 0.12), ""), ("reject", (170, 0.6), "")):
        ax.text(x, y, name + sub, fontsize=12, fontweight="bold", ha="center", va="center", color=VC[name],
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    markers = {"usable": "o", "borderline": "s", "young": "^", "reject": "X"}
    counts = {}
    for vv in ("usable", "borderline", "young", "reject"):
        sel = [i for i, r in enumerate(rows) if r[2] == vv]
        counts[vv] = len(sel)
        ax.scatter(W[sel], F[sel], s=26, marker=markers[vv], c=VC[vv], edgecolors="white", linewidths=0.4,
                   label=f"{vv} ({len(sel)})", zorder=3)
    rv = [i for i, r in enumerate(rows) if r[4]]
    ax.scatter(W[rv], F[rv], s=70, facecolors="none", edgecolors="0.1", linewidths=1.0, zorder=4,
               label=f"verdict set by a visual review ({len(rv)})")
    for t in trees:
        d = json.loads((tree_dir(t) / "validation.json").read_text())
        ax.annotate(t, (d["metrics"]["wood_m"], d["metrics"]["far_share"]), (8, 8), textcoords="offset points",
                    fontsize=9, fontweight="bold")
    ax.set_xscale("log"); ax.set_xlim(xmin, xmax); ax.set_ylim(0, ymax)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
    ax.set_xlabel("total branch length (m, log scale)"); ax.set_ylabel("share of points far from the tree")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper center", fontsize=9.5, frameon=False, ncol=5, bbox_to_anchor=(0.5, -0.11), columnspacing=1.2,
              handletextpad=0.3)
    ax.set_title(f"(c) All {len(rows)} trees on the two indicators: thresholds set from visual checks, "
                 "verdict from the region", loc="left", fontsize=12)
    for ext in ("png", "jpg"):
        path = out_dir / f"validation_rule.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        print("wrote", path, counts)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--only", choices=["extraction", "voxels", "overview", "metrics", "order", "trunk", "validation"])
    ap.add_argument("--tree", default="MIR1_T08", help="tree followed in the overview figure")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "extraction"):
        extraction_figures(args.out_dir)
    if args.only in (None, "voxels"):
        voxel_figure(args.out_dir)
    if args.only in (None, "overview"):
        overview_figure(args.out_dir, args.tree)
    if args.only in (None, "metrics"):
        metrics_figure(args.out_dir, args.tree)
    if args.only in (None, "order"):
        order_rule_figure(args.out_dir, args.tree)
    if args.only in (None, "trunk"):
        trunk_angle_figure(args.out_dir, args.tree)
    if args.only in (None, "validation"):
        validation_figure(args.out_dir)


if __name__ == "__main__":
    main()
