"""Tree mask of each drone photo, step 2: SAM 2 fills in and cleans the ground-parallax mask
(docs/notes/photo_analysis.md, "SAM 2 test"). Default reference of evaluation/photo_compare.py.

    python evaluation/photo_sam.py <photo_dir> [--plot MIR3] [--trees ...] [--photos a.JPG ...] [--redo]
        [--poses metashape|refined]

Needs work/photos/<plot>/masks/ (evaluation/photo_segment.py; with --poses refined masks_refined/ -> masks_sam_refined/), the SAM 2.1 base-plus weights in work/models/ and a
Python with torch + transformers (--sam-python, default $SAM_PY or the running Python; it needs nothing else: this script
prepares each photo here and runs itself there as `--worker`).

Per photo, in the box around the tree:
  - prompt mask = parallax mask + non-green pixels within NEAR_COL px of it (parallax shaves the edges).
  - tiles of 512 and 1024 photo px, 1/4 overlap, each enlarged to SAM's 1024 px. Prompts per tile: up to N_PTS
    points on the parallax mask's ridges (tree), N_PTS on clear grass (not tree), and the prompt mask. Tiles
    without at least MIN_RIDGE ridge pixels: no tree. Neither the scan nor the models are used.
  - tile probabilities blended (Hann window), mean of both tile sizes; tree = p > THR.
Against 2010 hand-labelled pixels on 8 photos (evaluation/photo_label.py): recall 0.78, precision 0.76, F1 0.77
(parallax alone 0.56 / 0.80 / 0.66). Weakest on T56: dry soil and dense thin shoots are filled in.
Writes work/photos/<plot>/masks_sam/<photo>.png (1-bit, scale S, whole image; False outside the box) and
params.json. Photos already done are skipped (--redo: all again). ~10 s per photo, < 1 GB of GPU memory.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
S = 0.5                    # mask scale (photo_compare / photo_segment)
NEAR_COL = 6               # px at S: non-green pixels this close to the parallax mask join the prompt
TILES = (512, 1024)        # photo px
N_PTS = 12
MIN_RIDGE = 5
MASK_LOGIT = 6.0           # prompt mask as logits +-this
THR = 0.4
PAD = 60                   # px at S around the tree's box
MODEL = ROOT / "work" / "models" / "sam2.1-hiera-base-plus"
PARAMS = {"S": S, "NEAR_COL": NEAR_COL, "TILES": list(TILES), "N_PTS": N_PTS, "MIN_RIDGE": MIN_RIDGE,
          "MASK_LOGIT": MASK_LOGIT, "THR": THR, "PAD": PAD, "model": MODEL.name}


# ---------------------------------------------------------------- worker: torch + transformers + numpy only

def spread(yx, k, rng):
    """k points far from each other (farthest-point sampling)."""
    if len(yx) <= k:
        return yx
    yx = yx[rng.choice(len(yx), min(len(yx), 3000), replace=False)].astype(float)
    out = [0]; d = ((yx - yx[0]) ** 2).sum(1)
    for _ in range(k - 1):
        i = int(d.argmax()); out.append(i); d = np.minimum(d, ((yx - yx[i]) ** 2).sum(1))
    return yx[out]


def probability(net, torch, z, T, rng):
    F = torch.nn.functional; dev = "cuda"
    mu = torch.tensor([.485, .456, .406], device=dev)[:, None, None]; sd = torch.tensor([.229, .224, .225], device=dev)[:, None, None]
    img, prompt, ridge, neg = z["img"], z["prompt"], z["ridge"], z["neg"]
    H, W = prompt.shape; t = T // 2; st = t * 3 // 4; k = 1024 / t
    acc, wt = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    win = np.hanning(t + 2)[1:-1]; win = np.outer(win, win).astype(np.float32) + 0.02
    ys, xs = (sorted({*range(0, max(n - t, 0) + 1, st), max(n - t, 0)}) for n in (H, W))
    for y in ys:
        for x in xs:
            s = np.s_[y:y + t, x:x + t]; h, w = prompt[s].shape; wt[s] += win[:h, :w]
            P, N = np.argwhere(ridge[s]), np.argwhere(neg[s])
            if len(P) < MIN_RIDGE:
                continue
            tile = torch.zeros(1, 3, T, T, device=dev)
            q = torch.from_numpy(img[2 * y:2 * y + T, 2 * x:2 * x + T].copy()).to(dev).permute(2, 0, 1) / 255.
            tile[0, :, :q.shape[1], :q.shape[2]] = q
            px = (F.interpolate(tile, (1024, 1024), mode="bicubic", antialias=True).clamp(0, 1) - mu) / sd
            p, n = spread(P, N_PTS, rng), spread(N, N_PTS, rng)
            pts = np.concatenate([p, n])[:, ::-1] * k + k / 2
            m = np.zeros((t, t), np.float32); m[:h, :w] = prompt[s]
            m = F.interpolate(torch.from_numpy(m)[None, None].to(dev), (256, 256), mode="area")
            with torch.inference_mode(), torch.autocast(dev, torch.bfloat16):
                o = net(image_embeddings=net.get_image_embeddings(px), multimask_output=False, input_masks=(m * 2 - 1) * MASK_LOGIT,
                        input_points=torch.tensor(pts.copy(), dtype=torch.float32, device=dev)[None, None],
                        input_labels=torch.tensor([1] * len(p) + [0] * len(n), dtype=torch.int, device=dev)[None, None])
            pr = F.interpolate(o.pred_masks[0].float(), (t, t), mode="bilinear").sigmoid()[0, 0].cpu().numpy()
            acc[s] += win[:h, :w] * pr[:h, :w]
    return acc / np.maximum(wt, 1e-6)


def worker():
    """Reads npz paths on stdin, writes <npz>.npy (tree probability), answers one line per photo."""
    import torch
    from transformers import Sam2Model
    net = Sam2Model.from_pretrained(str(MODEL), dtype=torch.float32).to("cuda").eval()
    for line in sys.stdin:
        f = line.strip()
        if f == "quit":
            break
        with np.load(f) as z:
            z = dict(z)
        p = np.mean([probability(net, torch, z, T, np.random.default_rng(0)) for T in TILES], 0)
        np.save(f + ".npy", p.astype(np.float16)); print("ok", f, flush=True)


# ---------------------------------------------------------------- main process: images and prompts

def prepare(name, rec, pose, pts, base, photo_dir, plot, tmp):
    from PIL import Image
    from scipy import ndimage as ndi
    from photo_cameras import folder, photo_camera
    from photo_pose import tree_mask
    from photo_segment import tree_box
    im = Image.open(photo_dir / name).convert("RGB")
    par = np.asarray(Image.open(ROOT / "work" / "photos" / plot / folder("masks", pose["_source"]) / (name[:-4] + ".png")), bool)
    box = tree_box(photo_camera(rec, pose), pts, base, par.shape)
    if box is None:
        return name, None, None, par.shape
    y0, y1, x0, x1 = box; H, W = par.shape
    y0, y1, x0, x1 = max(0, y0 - PAD), min(H, y1 + PAD), max(0, x0 - PAD), min(W, x1 + PAD)
    s = np.s_[y0:y1, x0:x1]
    col = tree_mask(None, S, image=im)[0][s]; par = par[s]
    a = np.asarray(im.resize((W, H), Image.BILINEAR))[s].astype(np.float32)
    exg = (2 * a[..., 1] - a[..., 0] - a[..., 2]) / (a.sum(-1) + 1e-6)
    di = ndi.distance_transform_edt(par)
    f = Path(tmp) / (name[:-4] + ".npz")
    np.savez(f, img=np.asarray(im)[2 * y0:2 * y1, 2 * x0:2 * x1],
             prompt=par | (col & (ndi.distance_transform_edt(~par) <= NEAR_COL)),
             ridge=(di >= ndi.maximum_filter(di, 3) - 1e-6) & (di >= 1.5),
             neg=(ndi.distance_transform_edt(~(par | col)) > 4) & (ndi.gaussian_filter(exg, 1) > 0.15))
    return name, str(f), (y0, y1, x0, x1), (H, W)


def main():
    sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(ROOT / "pipeline"))
    import open3d as o3d
    from PIL import Image
    from photo_cameras import SOURCES, default_source, folder, load_poses
    from photo_segment import bases
    from photo_trees import read_meta
    from pipeline_paths import SHOWCASE_TREES, tree_dir
    ap = argparse.ArgumentParser(description="SAM 2 tree masks from the parallax masks")
    ap.add_argument("photo_dir", type=Path); ap.add_argument("--plot", default="MIR3")
    ap.add_argument("--trees", nargs="+", default=SHOWCASE_TREES)
    ap.add_argument("--photos", nargs="+", help="only these photos")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--poses", choices=SOURCES, default=None, help="cameras (default: metashape if the plot has its project)")
    ap.add_argument("--sam-python", type=Path, default=Path(os.environ.get("SAM_PY", sys.executable)))
    a = ap.parse_args()
    source = a.poses or default_source(a.plot); params = {**PARAMS, "poses": source}
    pdir = ROOT / "work" / "photos" / a.plot; out = pdir / folder("masks_sam", source); out.mkdir(exist_ok=True)
    pf = out / "params.json"
    if pf.exists() and json.loads(pf.read_text()) != params and not a.redo:
        sys.exit(f"{out} holds masks made with other parameters: use --redo")
    pf.write_text(json.dumps(params, indent=1))
    poses = load_poses(a.plot, source)
    meta = {r["FileName"]: r for r in read_meta(a.photo_dir)}; B = bases(a.plot)
    pts = {t: np.asarray(o3d.io.read_point_cloud(str(tree_dir(t) / "01_clean.ply")).points)[::10] + B[t] for t in a.trees}
    names = [n for t in a.trees for n in sorted(poses) if poses[n]["tree"] == t and (not a.photos or n in a.photos)]
    todo = [n for n in names if a.redo or not (out / (n[:-4] + ".png")).exists()]
    print(f"{len(names)} photos, {len(names) - len(todo)} already done", flush=True)
    if not todo:
        return
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=out) as tmp, ProcessPoolExecutor(2) as ex, open(out / "worker.log", "w") as log:
        w = subprocess.Popen([str(a.sam_python), str(Path(__file__).resolve()), "--worker"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=log, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        q = deque(); it = iter(todo)
        job = lambda n: ex.submit(prepare, n, meta[n], poses[n], pts[poses[n]["tree"]], B[poses[n]["tree"]], a.photo_dir, a.plot, tmp)
        q.extend(job(n) for _, n in zip(range(3), it))          # at most 3 photos waiting: ~50 MB each on disk
        done = 0
        while q:
            name, f, box, shape = q.popleft().result()
            m = np.zeros(shape, bool)
            if f:
                w.stdin.write(f + "\n"); w.stdin.flush(); ans = w.stdout.readline()
                if not ans.startswith("ok"):
                    sys.exit(f"SAM worker stopped at {name}: see {out / 'worker.log'}")
                y0, y1, x0, x1 = box; m[y0:y1, x0:x1] = np.load(f + ".npy") > THR
                os.remove(f); os.remove(f + ".npy")
            png = out / (name[:-4] + ".png"); part = png.with_suffix(".part"); Image.fromarray(m).save(part, "PNG"); part.replace(png)
            done += 1
            if done % 20 == 0 or done == len(todo):
                print(f"{done}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)
            n = next(it, None)
            if n:
                q.append(job(n))
        # not just close(): the pool's forked processes hold a copy of the pipe, so EOF never comes
        w.stdin.write("quit\n"); w.stdin.flush(); w.wait()
    print("wrote", out)


if __name__ == "__main__":
    worker() if sys.argv[1:] == ["--worker"] else main()
