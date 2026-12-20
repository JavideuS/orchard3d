"""Camera of each drone photo for the photo checks: the Metashape bundle adjustment when the plot has its project,
else the angles refined against the scan (evaluation/photo_pose.py). docs/notes/photo_analysis.md, "Metashape poses".

    poses = load_poses(plot, source)            # photo_poses.csv rows (tree, flag, ...) + the pose source
    cam = photo_camera(meta[name], poses[name])  # photo_trees.Camera interface: c, R, fx, fy, cx, cy, k1..p2, project()

MIR3.laz is the dense cloud of the Metashape project the orbit photos were aligned in
(pipeline_paths.METASHAPE_PROJECTS; 103,951,178 of its 103,951,474 points), so its cameras sit in the cloud's frame by
construction: no fit, no mask, no scan involved. Checked Dec 20 on the 287 photos: same chamfer cost against the
non-green mask as the refined angles (which were fitted to that cost), 0.3 deg / median 5 px (full resolution) from
them, mostly the principal point (DJI DewarpData cx +7 px, Metashape adjusted cx +26.7 px).

Frames: Metashape camera transform = camera (x right, y down, z forward) -> chunk; chunk transform (rotation, translation,
scale) -> ECEF (WGS 84, the chunk's reference); ECEF -> lat, lon, ellipsoidal height -> UTM 30N with
photo_trees.latlon_to_utm, as the clouds (EPSG:25830, heights as AbsoluteAltitude). The camera axes are carried through
the projection numerically (1 m steps), which takes the grid convergence (~0.6 deg here) into account.
Lens: the sensor's adjusted calibration (f, cx, cy from the image centre, k1-k3, p1, p2). Metashape's tangential terms
are swapped against OpenCV's (Metashape: x += P1 (r2 + 2x2) + 2 P2 xy), so p1 / p2 are stored in OpenCV order and
photo_trees.Camera.project and photo_segment.rays work unchanged.
"""
import csv
import math
import sys
import warnings
import xml.etree.ElementTree as ET
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation")); sys.path.insert(0, str(ROOT / "pipeline"))
from photo_trees import Camera, latlon_to_utm  # noqa: E402
from pipeline_paths import METASHAPE_PROJECTS  # noqa: E402

SOURCES = ("metashape", "refined")
_A, _F = 6378137.0, 1 / 298.257223563
_E2 = _F * (2 - _F)


def default_source(plot):
    p = METASHAPE_PROJECTS.get(plot)
    return "metashape" if p is not None and Path(p).exists() else "refined"


def folder(name, source):
    """Output folder of a pose-dependent result: masks, masks_sam, compare... for Metashape poses, <name>_refined for
    the refined angles (kept for the side-by-side of Dec 20)."""
    return name if source == "metashape" else f"{name}_refined"


def load_poses(plot, source=None):
    """photo_poses.csv rows by photo (main tree, flag, refined angles) with the pose source added as '_source'."""
    source = source or default_source(plot)
    if source not in SOURCES:
        raise ValueError(f"pose source {source!r}: one of {SOURCES}")
    rows = {r["photo"]: r for r in csv.DictReader(open(ROOT / "work" / "photos" / plot / "photo_poses.csv"))}
    if source == "metashape":
        cams = metashape_cameras(str(METASHAPE_PROJECTS[plot]))
        missing = sorted(n for n in rows if n not in cams)
        if missing:      # not aligned in Metashape: leave them out rather than mix two pose sources in one table
            warnings.warn(f"{len(missing)} photos have no Metashape camera and are left out: {', '.join(missing[:5])}")
            rows = {n: r for n, r in rows.items() if n in cams}
        for n, r in rows.items():
            r["_project"] = str(METASHAPE_PROJECTS[plot])
    for r in rows.values():
        r["_source"] = source
    return rows


def photo_camera(record, pose_row):
    """Camera of one photo: record = its exiftool row (photo_trees.read_meta), pose_row = a load_poses() row."""
    if pose_row.get("_source", "refined") == "metashape":
        return metashape_cameras(pose_row["_project"])[record["FileName"]]
    from photo_pose import refined_camera
    return refined_camera(record, pose_row)


# ---------------------------------------------------------------- Metashape project

class MetashapeCamera(Camera):
    """photo_trees.Camera built from a Metashape camera instead of the EXIF (same attributes, same project())."""
    def __init__(self, c, R, cal):
        self.c, self.R = c, R
        self.w, self.h = int(cal["width"]), int(cal["height"])
        self.fx, self.fy = cal["f"] + cal.get("b1", 0.0), cal["f"]
        self.cx, self.cy = self.w / 2 + cal.get("cx", 0.0), self.h / 2 + cal.get("cy", 0.0)
        self.k1, self.k2, self.k3 = (cal.get(k, 0.0) for k in ("k1", "k2", "k3"))
        self.p1, self.p2 = cal.get("p2", 0.0), cal.get("p1", 0.0)       # OpenCV order (see the module docstring)
        if abs(cal.get("b2", 0.0)) > 1e-3 or any(abs(cal.get(k, 0.0)) > 1e-9 for k in ("k4", "p3", "p4")):
            raise ValueError("lens terms b2 / k4 / p3 / p4 are not modelled by photo_trees.Camera")


def _ecef_to_utm(X):
    x, y, z = X
    lon = math.atan2(y, x); p = math.hypot(x, y); lat = math.atan2(z, p * (1 - _E2))
    for _ in range(8):
        n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2); h = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1 - _E2 * n / (n + h)))
    e, nn = latlon_to_utm(math.degrees(lat), math.degrees(lon))
    return np.array([e, nn, h])


def _xml(zpath):
    with zipfile.ZipFile(zpath) as z:
        return ET.fromstring(z.read("doc.xml"))


@lru_cache(maxsize=4)
def metashape_cameras(psx):
    """{photo file name: MetashapeCamera} of the active chunk of a .psx project (aligned cameras only)."""
    psx = Path(psx); files = psx.parent / psx.name.replace(".psx", ".files")
    proj = _xml(files / "project.zip")
    chunks = proj.find("chunks"); active = chunks.get("active_id")
    cpath = next(c.get("path") for c in chunks if c.get("id") == active)
    chunk = _xml(files / cpath)
    t = chunk.find("transform")
    if t is None or t.find("rotation") is None:
        raise ValueError(f"{psx}: the chunk is not georeferenced")
    CR = np.array(t.find("rotation").text.split(), float).reshape(3, 3)
    CT = np.array(t.find("translation").text.split(), float)
    CS = float(t.find("scale").text) if t.find("scale") is not None else 1.0
    cals = {}
    for s in chunk.find("sensors"):
        cal = s.find("calibration[@class='adjusted']")
        cal = cal if cal is not None else s.find("calibration[@class='initial']")
        res = cal.find("resolution")
        cals[s.get("id")] = {"width": res.get("width"), "height": res.get("height"),
                             **{e.tag: float(e.text) for e in cal if e.tag != "resolution"}}
    frame = chunk.find("frames")[0]                       # photo file of each camera (labels can be renamed)
    fdoc = _xml(files / Path(cpath).parent / frame.get("path"))
    photo = {c.get("camera_id"): Path(c.find("photo").get("path").replace("\\", "/")).name for c in fdoc.find("cameras")}
    out = {}
    for cam in chunk.find("cameras"):
        tr = cam.find("transform")
        if tr is None or cam.get("enabled", "true") == "false":
            continue
        T = np.array(tr.text.split(), float).reshape(4, 4)
        C = CS * CR @ T[:3, 3] + CT
        c = _ecef_to_utm(C); axes = []
        for k in range(3):                                # camera x (right), y (down), z (forward)
            d = CR @ T[:3, k]; d /= np.linalg.norm(d)
            a = _ecef_to_utm(C + d) - c; axes.append(a / np.linalg.norm(a))
        U, _, Vt = np.linalg.svd(np.stack(axes))
        out[photo.get(cam.get("id"), cam.get("label") + ".JPG")] = MetashapeCamera(c, U @ Vt, cals[cam.get("sensor_id")])
    return out
