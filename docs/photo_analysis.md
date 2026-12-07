# Qualitative analysis with Joao's drone photos

Status: **photos mapped to trees (Nov 26, 2026); poses refined to a few pixels against the scan (Dec 7,
`tools/photo_pose.py`, all 287 photos); scan / ours / PyTLidar / hybrid compared with the photos on the
four orbit trees (Dec 7, `tools/photo_compare.py`): tables and report figures in
`work/photos/MIR3/compare/`.** **These four trees are the showcase trees of the report and
presentations** (`pipeline_paths.SHOWCASE_TREES`: MIR3_T51, T16, T56, T11; decided Dec 7). Updated Dec 7 with the
quality-metric decisions (baseline = PyTLidar; see "Why the photos matter now"). Priority 2 from the
Nov 25 meeting: Joao sent photos so the pipeline can be shown and
checked qualitatively, at least, against the real trees. Related: `docs/quality_metric.md` (the photos
give an independent reference for that metric, which otherwise only compares against the scan).

## Why the photos matter now (Dec 7)

The first run of the quality metric (`docs/quality_metric.md`, "First run") found that our crown axes
sit off the centre of the scan points (the drone sees each branch from one side), so our model drops
more of the scan than PyTLidar; the hybrid (our trunk + PyTLidar crown) is best on most trees. Its
caveat: *covering the points is not the same as being right*: photogrammetric branches are blurred,
so a cylinder fitted to them may be too thick. **The photos can settle this where the scan cannot:** at
6 m one pixel is ~1.6 mm, so branch position and width are visible. The comparison to make: ours vs
PyTLidar vs hybrid, projected on the photos. Baseline = **PyTLidar (raw cylinders)**, decided Dec 7
(MATLAB TreeQSM dropped from the comparison).

## The data

- `../DJI_202602251123_005/` (next to the repo, not included): 287 JPGs, 5280 x 3956, 3.1 GB.
- DJI Mavic 3M (M3M) RGB camera, **RTK fixed** (`RtkFlag` 50, std ~1-3 cm), 25 Feb 2026, 11:30-11:50.
- Low oblique orbits: ~6 m above take-off (5.2-7.6 m), gimbal pitch -30 deg, all headings.
- **Four orbits around four MIR3 trees**, all with verdict `usable`:

| Tree | Photos (main subject) |
|---|---|
| MIR3_T16 | 91 |
| MIR3_T51 | 79 |
| MIR3_T56 | 72 |
| MIR3_T11 | 45 |

- Probably the flight MIR3 was reconstructed from (a few photos of the same flight are in
  `../Dataset/`). **Confirm with Joao**; if so, the trees in the photos are the scanned state (no pruning
  in between) and the Metashape project already has exact camera poses.
- Metadata per photo (exiftool, XMP-drone-dji): `GPSLatitude/Longitude`, `AbsoluteAltitude`
  (`AltitudeType` RtkAlt; same vertical reference as the clouds: ground offset ~675.7 m, drone ~682 m),
  `GimbalYaw/Pitch/RollDegree`, `DewarpData` = `date;fx,fy,cx_off,cy_off,k1,k2,p1,p2,k3`
  (OpenCV model, centre offsets from the image centre), `CalibratedFocalLength` 3725.15.

## Done: which trees each photo shows

`tools/photo_trees.py <photo_dir> --plot MIR3 [--overlay N]`

- Pose from EXIF only: lat/lon -> UTM 30N (own Snyder forward formula, round trip ~1e-9 deg; inverse in
  `tools/ground_truth_sheet.py`), camera axes from gimbal yaw (compass, clockwise from north), pitch
  (negative = down), roll; lens from `DewarpData`. Points outside ~1.3x the field of view are dropped
  before distortion (the polynomial folds them back into the image otherwise).
- Trees: `work/MIR3/trees/<tree>/01_clean.ply` + `offset_xyz` (metadata.json) = absolute UTM + height,
  4000 points per tree.
- Visibility: z-buffer on a 16 px grid, nearest tree per cell.
- Output: `work/photos/MIR3/photo_trees.csv` (photo, tree, visible_cells, visible_share, in_frame,
  dist_m, bbox, verdict, main) and `overlays/` (projected points coloured by tree).

**Accuracy found (checked by eye on 4 photos, one per orbit, main tree drawn in magenta):** right tree
every time; T16 lines up on trunk and limbs; T11, T51, T56 are shifted sideways by a few tens of cm,
consistently in one direction. Most likely a gimbal yaw bias of ~1-3 deg (RTK position is cm-level),
possibly also a small pitch bias or a timing offset between photo and pose. Not good enough yet for
pixel overlays. **Superseded Dec 7: the error is a drifting gimbal yaw, see "Done: refined poses".**

Caveat for the eye check: the orange on trunks and limbs in the photos is **lichen**, not overlay.

## Done: refined poses (Dec 7)

`tools/photo_pose.py <photo_dir> --plot MIR3 [--trees ...] [--overlay N]` -> `work/photos/MIR3/photo_poses.csv`
(EXIF angles, corrections, refined angles, cost and hit share before/after, flag) and
`pose_overlays/` (EXIF | refined, scan points in magenta). ~4.5 min for the 287 photos.

- **Mask:** chromatic excess green `(2G-R-B)/(R+G+B) < 0.10`, opened, components < 150 px dropped, at
  1/4 scale. Catches trunk, limbs and most lit branches; misses back-lit / shaded dark bark; the road,
  dry patches and background trees are clutter. Good enough for the pose fit (no SAM needed for this).
- **Fit:** truncated chamfer (mean distance from the main tree's projected scan points to the mask, cap
  20 px at 1/4 scale). Global (dyaw, dpitch, droll) per orbit by grid + Powell, then per photo from it.
  RTK position kept. Translation rejected: free, it jumps metres onto other mask regions (T51: camera
  moved 6 m); on top of the rotation it is ~5-10 cm and gains nothing.
- **What the error is: gimbal yaw drift over the flight, not a constant bias.** dyaw is ~0 at the first
  photo of the first orbit and wanders smoothly with time: T16 (t = 0-170 s) -1.5..+0.5 deg, T11
  (200-290 s) 0 -> -2.3, T51 (810-960 s) -1.3 -> -4.2, T56 (990-1130 s) -3.7 -> -6.1. It is a rotation,
  not a cloud offset: on T51 the correction stays at -3.9 deg over 230 deg of bearing (an offset would vary
  with bearing), and it differs between the start and end of an orbit at the same bearing (-1.5 vs -3.5).
  Pitch +0.35..+0.7 deg on every orbit, roll within +-0.5.
- **Result** (mean cost in px at 1/4 scale; hit = share of points within 2 px of the mask):

| Orbit | Photos | Global dyaw / dpitch (deg) | Per-photo dyaw range | Cost EXIF -> refined | Hit EXIF -> refined |
|---|---|---|---|---|---|
| T16 | 91 | -0.85 / +0.48 | -1.50..+0.54 | 2.46 -> 1.50 | 0.69 -> 0.84 |
| T51 | 79 | -3.74 / +0.37 | -4.17..-1.34 | 6.81 -> 1.80 | 0.39 -> 0.80 |
| T56 | 72 | -4.73 / +0.35 | -6.07..-3.65 | 3.10 -> 0.79 | 0.66 -> 0.90 |
| T11 | 45 | -1.70 / +0.66 | -2.43..+0.01 | 5.35 -> 2.57 | 0.47 -> 0.75 |

- **Validation:** fitting the global correction on even photos gives the same cost on odd ones (T51
  train 2.64 / test 2.50). Per-photo fits are smooth in time: a held-out photo's correction predicted by
  interpolating its neighbours is within 0.03-0.06 deg (median) of its own fit, ~0.5 cm at 6 m; jitter
  around a 7-photo running median 0.04-0.05 deg in yaw on all orbits. By eye (overlays on T51 0139,
  0158, 0187; T11 0113; T16 0058): trunk and limbs on the scan points after the fit, sideways off before.
- **Flags:** 7 photos with refined hit < 0.6 (T16 0058, T11 0111-0116). Checked 0058 and 0113: the pose
  is right, the mask is the problem (back-lit trunk, dry grass). The flag means "mask weak", not
  "pose wrong".
- **Limit:** the photos are aligned to the scan, so any georeferencing error of the cloud itself is
  inherited (fine for comparing models, which live in the cloud frame). The models are not used in the
  fit, so it does not favour ours, PyTLidar or the hybrid. The Metashape poses (Option A) would still be
  the reference to quote; ask Joao, but the renders no longer wait for them.
- Seen on the way (for figure 3): on T11 0113 the scan has points on the trunk and main limbs only; the
  photo shows the whole fine crown.

## Done: comparison with the photos (Dec 7)

`tools/photo_compare.py <photo_dir> [--trees ...] [--every N] [--views 4]` (~8.5 min for the 4 trees,
280 photos, 4 jobs). Needed first: PyTLidar on T16 / T51 / T56 (`tools/treeqsm/run_pytlidar.py`, 2.5-5
min per tree) and their hybrids (`tools/treeqsm/hybrid.py --trees ... --no-render`); T11 already had both.

**How.** Each representation is drawn with the photo's refined camera and the DJI lens distortion (no
undistortion, no Blender: pixel-exact with the photo), at 1/2 scale: scan = every clean point as a 1 cm
disc; models = each wood edge as a tapered capsule of its radius. Reference = the photo's non-green mask
(as in the pose fit), minus thick blobs (> 24 cm wide at the tree's depth: road, dry soil, the car)
unless something is drawn there (the trunk). Evaluation region = hull of everything drawn + 0.25 m,
minus the zones of neighbouring trees (their points + 0.15 m). Tolerance 3 px (1 cm at 6 m).
recall = photo wood covered by the model; precision = model on photo wood; median over the photos of
the orbit (flagged photos left out).

**Result** (`compare/summary.csv`; F1 = harmonic mean of recall and precision):

| Tree | Views | Recall scan / ours / PyTLidar / hybrid | Precision scan / ours / PyTLidar / hybrid | F1 ours / PyTLidar / hybrid |
|---|---|---|---|---|
| T51 | 79 | 0.64 / 0.50 / **0.56** / 0.54 | 0.81 / 0.80 / 0.82 / **0.83** | 0.61 / **0.66** / 0.65 |
| T16 | 90 | 0.70 / 0.58 / **0.66** / 0.59 | 0.86 / 0.81 / 0.86 / **0.86** | 0.67 / **0.74** / 0.69 |
| T56 | 72 | 0.50 / 0.39 / **0.41** / 0.40 | 0.90 / 0.88 / **0.91** / 0.91 | 0.55 / **0.58** / 0.56 |
| T11 | 39 | 0.64 / 0.51 / **0.59** / 0.56 | 0.91 / 0.85 / 0.91 / **0.91** | 0.63 / **0.71** / 0.69 |

- **Same ranking on all four trees: PyTLidar > hybrid > ours** (F1). Ours misses the most photo wood
  (recall) *and* puts the most wood off the photo's branches (precision lowest on all four).
- **The scan is the ceiling.** It covers only 50-70% of the photo wood (the photo shows twigs the
  scan never had; recall is also a lower bound, see limits). Share of the scan's recall each model
  keeps: PyTLidar 83-94%, hybrid 80-87%, ours 78-83%.
- **Answers the question from the metric's first run** ("covering the points is not the same as being
  right"): the photos agree with the scan metric. PyTLidar and the hybrid cover more of the real tree
  than ours and do not pay for it in invented wood; the worry that their cylinders are too thick on
  blurred branches is not borne out by the silhouettes (their precision is at least ours).
- Scan-based metric on the same trees for comparison: `docs/quality_metric.md`, "Showcase trees".

**Figures** (`compare/figs/`): `<tree>_overlays.jpg` (rows = 4 bearings ~90 deg apart, picked within
+-25 deg for the least overlap with neighbouring trees; columns = photo | scan | ours | PyTLidar |
hybrid), `<tree>_errors.jpg` (same views; white = photo wood covered, yellow = photo wood missed,
red = model off the photo wood), `views/<tree>_<bearing>_<photo>.jpg` (one view per file, larger, for
slides). Colours: PyTLidar blue, ours orange, hybrid aqua (dataviz reference palette slots 1-3,
colour-blind safe), scan white.

**Limits.**
- The mask misses back-lit / shaded bark (shows as red on the main limbs even for the scan: a
  precision ceiling, equal for all) and keeps dry patches and far road (yellow: a recall floor, equal for
  all). Compare models with each other and with the scan, not with 1.
- 2D only: a branch hidden behind another in one view is judged in the others (~80 views per tree).
- **Branch widths: experimental, not for the report.** Sites = every wood edge of ours and PyTLidar
  (a first version used only our edges with r >= 1.5 cm and showed ours 1.5-1.8x too thick: a
  selection artefact, sites chosen by our own radius). Width = bark run across the branch in the
  excess-green profile, bounded by grass, checked by two parallel profiles; median over >= 3 views.
  Visual check of 40 single measurements on T51: ~60% right (failures: forks, a twig next to the site's
  branch, two touching branches). What it shows so far: median model / photo diameter ours 0.95-1.15,
  PyTLidar 0.92-1.01, hybrid 0.90-0.97; all models too thick below 2 cm; on 2-5 cm branches ours ~1.0
  and PyTLidar / hybrid 10-20% thinner; trunks (~20 cm) on the diagonal for all. Next: measure along the
  photo mask's own skeleton (not at model sites) and reject forks there.

## Next steps

### 1. Exact camera poses

Option A (preferred): ask Joao for the Metashape camera export of this flight (cameras XML, or
omega/phi/kappa + positions, plus the calibrated lens). If MIR3 was built from these photos, these are
the poses the cloud is consistent with by construction. Check its coordinate system against
EPSG:25830 + our offsets.

Option B (if A is not available): refine from the photos. **Done Dec 7, see above; what follows was the plan.**
- Tree mask per photo: the background is mostly green grass, so a non-green mask (excess green
  ExG = 2G - R - B below a threshold, plus morphology) inside the tree's projected bbox is a cheap start;
  SAM/SAM2 if that is not clean enough (shadows and dry patches are the risk).
- Fit a small correction (d_yaw, d_pitch, d_roll, maybe dz) that maximises the share of projected
  points of the main tree falling on the mask (or minimises the distance from projected points to the
  nearest mask pixel). First one global correction per orbit (the bias looks systematic), then per
  photo if needed. Report the residual in pixels and cm.
- Validate on photos not used for the fit.

### 2. Renders from each photo's viewpoint

**Done Dec 7 without Blender** (projection in Python, see "Done: comparison"). Still open: a
shaded 3D look (Blender) for the webpage, if wanted.

- Extend `tools/render_scene.py` with a camera given by the photo: perspective, position, rotation
  matrix and fx/fy/cx/cy (Blender: `sensor_fit`, `lens` from fx and sensor width, `shift_x/shift_y` from
  the principal point). Lens distortion: **undistort the photo** (OpenCV `undistort` with the DewarpData
  coefficients) rather than distorting the render.
- Per view: photo | scan points | our model | PyTLidar | hybrid. Same size, same crop around the
  main tree. Optionally the model as a semi-transparent overlay on the photo.
- Pick ~8 views per tree around the orbit (every 45 deg of bearing from tree to camera), 4 trees.
- Background trees: render only the main tree (others are in the photo but not needed), or render all
  trees of the plot for a full-scene comparison.

### 3. Figures for the report

- One figure per tree: 2 rows x 4 views (photo row, our model on photo row) + TreeQSM in the
  supplement; captions say what the scan missed (branches visible in the photo with no points) and
  what each model did with that gap.
- A "what the scan misses" figure: photo crop of fine branches vs the same crop of the cloud.
- Real orbit videos (photos in sequence, model overlaid) for the project webpage later.

### 4. Photo-based check of the metric (links to `docs/quality_metric.md`)

**Silhouette recall / precision done Dec 7; branch width still experimental.**

With the tree mask and exact poses, per view and tree:
- **recall** = share of the tree's mask pixels covered by the projected model (what the model misses),
- **precision** = share of projected model pixels on the mask (wood the model invents),
- same for the raw cloud, PyTLidar and the hybrid; plus branch **width** in the photo vs model radius
  on a few clearly visible limbs (settles whether PyTLidar's or our radii are right).
Silhouettes from ~80 views per tree are an independent reference: it tests the model against the real
tree, not only against the scan. Limits: 2D only (at 6 m one pixel is ~1.6 mm, so even thin twigs are visible: the photos show more
fine wood than any scan-based model can), grass/shadows in the mask, occlusion by neighbouring trees (use the z-buffer from photo_trees.py).

## Parameters / decisions to settle

- Which views per tree (fixed bearings vs best-visible).
- Mask method (ExG vs SAM): ExG is enough for the pose fit (Dec 7); for the recall/precision check (step 4) it
  misses back-lit bark, so SAM may still be needed there.
- Correction model for Option B: settled Dec 7, per photo (yaw drifts within an orbit).
- Whether PyTLidar is shown in the main figures or only in the supplement.
