# Qualitative analysis with Joao's drone photos

Status: **photos mapped to trees (Nov 26, 2026); poses refined to a few pixels against the scan (Dec 7,
`evaluation/photo_pose.py`, all 287 photos); scan / ours / PyTLidar / hybrid compared with the photos on the
four orbit trees (Dec 7, `evaluation/photo_compare.py`): tables and report figures in
`work/photos/MIR3/compare/`. Since Dec 20 every photo check uses the cameras of the Metashape project MIR3 was
made from (`evaluation/photo_cameras.py`, see "Done: Metashape poses").** **These four trees are the showcase trees of the report and
presentations** (`pipeline_paths.SHOWCASE_TREES`: MIR3_T51, T16, T56, T11; decided Dec 7). Updated Dec 7 with the
quality-metric decisions (baseline = PyTLidar; see "Why the photos matter now"). Priority 2 from the
Nov 25 meeting: Joao sent photos so the pipeline can be shown and
checked qualitatively, at least, against the real trees. Related: `docs/notes/quality_metric.md` (the photos
give an independent reference for that metric, which otherwise only compares against the scan).

## Why the photos matter now (Dec 7)

The first run of the quality metric (`docs/notes/quality_metric.md`, "First run") found that our crown axes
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

- **The flight MIR3 was reconstructed from** (confirmed Dec 20 from the Metashape project, see "Done: Metashape
  poses"): the trees in the photos are the scanned state, and the photos are the scan's own source images.
- Metadata per photo (exiftool, XMP-drone-dji): `GPSLatitude/Longitude`, `AbsoluteAltitude`
  (`AltitudeType` RtkAlt; same vertical reference as the clouds: ground offset ~675.7 m, drone ~682 m),
  `GimbalYaw/Pitch/RollDegree`, `DewarpData` = `date;fx,fy,cx_off,cy_off,k1,k2,p1,p2,k3`
  (OpenCV model, centre offsets from the image centre), `CalibratedFocalLength` 3725.15.

## Done: which trees each photo shows

`evaluation/photo_trees.py <photo_dir> --plot MIR3 [--overlay N]`

- Pose from EXIF only: lat/lon -> UTM 30N (own Snyder forward formula, round trip ~1e-9 deg),
  camera axes from gimbal yaw (compass, clockwise from north), pitch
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

`evaluation/photo_pose.py <photo_dir> --plot MIR3 [--trees ...] [--overlay N]` -> `work/photos/MIR3/photo_poses.csv`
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
  fit, so it does not favour ours, PyTLidar or the hybrid. **Superseded Dec 20 by the Metashape poses**
  (no fit; within 0.3 deg of these, see below).
- Seen on the way (for figure 3): on T11 0113 the scan has points on the trunk and main limbs only; the
  photo shows the whole fine crown.

## Done: Metashape poses (Dec 20)

`../tree1feb.files/tree1feb.psx` (Metashape 2.1; `pipeline_paths.METASHAPE_PROJECTS["MIR3"]`) holds the 287 orbit
photos, aligned with a self-calibrated lens, and a 103,951,474-point dense cloud; `Dataset/MIR3.laz` has 103,951,178
points: **MIR3 is this cloud exported to EPSG:25830**. The cameras are therefore in the cloud's frame by construction.
`evaluation/photo_cameras.py` reads the project (camera -> chunk -> ECEF -> UTM 30N + ellipsoidal height; lens = the
adjusted calibration) and is now the default camera of `photo_segment.py`, `photo_sam.py`, `photo_compare.py` and
`photo_label.py`; `--poses refined` gives the Dec 7 angles, with results in `masks_refined/`, `masks_sam_refined/`,
`compare_refined/` (and `compare_parallax_refined/`, `compare_colour_refined/`, not rerun).

- **Pose quality:** tie-point reprojection error 0.75 px RMS at full resolution (median 0.25 px, 1.5 % over 2 px;
  1.35 M projections), i.e. ~0.4 px at the masks' 1/2 scale. Camera positions 1-4 cm from the RTK EXIF.
- **The refined angles were close:** 0.31-0.37 deg (median per orbit) and 4-7 px (full resolution, median over the main
  tree's points) from Metashape, and the same chamfer cost against the non-green mask (T16 1.56 vs 1.60, T51 1.86 vs
  1.90; the refined angles were fitted to that cost). Most of the 0.3 deg is the principal point: DJI DewarpData puts
  it at cx +7 px, Metashape's calibration at +26.7 px (~20 px = 0.3 deg), which the fit absorbed as a rotation.
  Metashape vs EXIF: 1.1 deg (T16) to 4.7 deg (T56): **confirms the gimbal yaw drift** of the Dec 7 fit. The 7 flagged
  photos stay low with Metashape's poses too (hit 0.44-0.55): their flag is the mask, as found then.
- Lens convention: Metashape's tangential terms are swapped against OpenCV / DewarpData (`photo_cameras.py` stores
  them in OpenCV order). Checked: the module reproduces Metashape's own projection formula to 1e-12 px.
- **Masks get cleaner** (hand labels, 2010 points; paired bootstrap of the F1 difference on the same points):

  | mask | recall | precision | F1 | F1 gain, paired 95 % |
  |---|---|---|---|---|
  | parallax, refined poses | 0.56 | 0.80 | 0.66 | |
  | parallax, Metashape | 0.58 | 0.85 | 0.69 | +0.027 [+0.004, +0.052] |
  | SAM, refined poses | 0.78 | 0.76 | 0.77 | |
  | SAM, Metashape | 0.78 | 0.81 | 0.80 [0.77-0.83] | +0.025 [+0.005, +0.044] |

  Better or equal on every tree; T56, the weakest, SAM 0.71 -> 0.75 (precision 0.63 -> 0.70). Likely cause: the parallax
  warps between neighbouring photos use the poses, so a 0.3 deg error left ground residue (SAM is prompted with it).
- **Comparison** (`compare/` vs `compare_refined/`, both rerun Dec 20 on the Dec 16 models; F1 median per photo):

  | tree | scan | ours | PyTLidar | hybrid |
  |---|---|---|---|---|
  | T51 | 0.873 -> 0.878 | 0.823 -> 0.833 | 0.832 -> 0.840 | 0.817 -> 0.824 |
  | T16 | 0.868 -> 0.876 | 0.819 -> 0.833 | 0.835 -> 0.848 | 0.776 -> 0.792 |
  | T56 | 0.830 -> 0.861 | 0.772 -> 0.799 | 0.784 -> 0.809 | 0.765 -> 0.793 |
  | T11 | 0.872 -> 0.876 | 0.808 -> 0.819 | 0.836 -> 0.841 | 0.815 -> 0.824 |

  Everything up by 0.005-0.03 (poses and masks together); same order on every tree (PyTLidar > ours > hybrid, on T11
  PyTLidar > hybrid > ours); PyTLidar beats ours in 92 % of the photos (median +0.012 F1; refined 94 %, +0.013).
  Branch-width errors unchanged (within 0.1 mm).
- **Baseline on clean clouds (Dec 20, final).** `work/hybrid/` dated from Dec 14 (trunk from before the Dec 16
  defaults), and PyTLidar for T11 was a run on the duplicated cloud. PyTLidar now runs on the clean clouds for all
  46 trees, and the hybrids are rebuilt on it (old runs deleted; their scores in `work/pytlidar_clean_2026-12-16/scores_46_trees.csv`). `compare/`, final:

  | tree | scan | ours | PyTLidar | hybrid |
  |---|---|---|---|---|
  | T51 | 0.878 | 0.833 | **0.840** | 0.823 |
  | T16 | 0.876 | 0.833 | **0.848** | 0.826 |
  | T56 | 0.861 | 0.799 | **0.809** | 0.791 |
  | T11 | 0.876 | 0.819 | **0.845** | 0.827 |

  Over the 280 scored photos the medians are: ours 0.826, PyTLidar 0.840, hybrid 0.822. Recall is 0.77 / 0.78 / 0.74 and
  precision is 0.90 / 0.92 / 0.92. PyTLidar beats ours in 92.5% of the photos, with a median lead of +0.012. Ours beats
  the hybrid in 77% of the photos. The hybrid has the highest precision and the lowest recall. By design, it drops
  PyTLidar's loose pieces and uses the smoothed crown rather than the raw cylinders. Ours has had centred axes since
  Dec 16, which was the reason the hybrid was made, so on the photos the hybrid only loses wood. The rebuild mainly
  helped T16 (0.792 -> 0.826). On a scratch rebuild with the old baseline, T51 / T56 / T11 moved by 0.001-0.003.

  Widths at the same sites (>= 3 views, ours and PyTLidar both present), model / photo diameter:

  | model | 0-2 cm | 2-5 cm | 5-10 cm |
  |---|---|---|---|
  | ours | 1.11 | 0.92 | 0.59 |
  | PyTLidar | 1.14 | 0.84 | 0.51 |
  | hybrid | 1.06 | 0.81 | 0.46 |

  There are 5685 / 4408 / 170 sites. This site set is not the same as the Dec 15 one, which used only PyTLidar's edges.
- **Tolerance** (`--tol`, px at 1/2 scale; deleted Dec 20, the numbers are below): with the poses at ~0.4 px, TOL now
  stands for the mask edge (and the 1 cm scan discs). 3 -> 2 -> 1 px (1 cm -> 6 mm -> 3 mm) lowers every F1 by
  ~0.03-0.05 per px, the scan as much as the models (T51 scan 0.878 / 0.847 / 0.806), and changes no ranking;
  PyTLidar's per-photo lead over ours grows slightly (+0.012 / +0.016 / +0.018). TOL stays 3 (comparable with the
  report); quote the tighter values as a sensitivity check.
- **Full resolution not done:** the masks (parallax, SAM, hand labels) are at 1/2 scale; full resolution means
  rerunning both at ~4x the cost (~2.5 h + ~2 h). Not worth it now: the tolerance test shows the scores are limited
  by the mask's edges, not by pixel size, and the mask (F1 0.80 against hand labels) is the weak part.
- **What this changes in the write-up:** the photos are the images the scan was reconstructed from, not an independent
  sensor. Silhouette agreement still tests what the reconstruction and the models lost (the photos show twigs the
  dense matching never produced), but say "against the source images", not "independent ground truth".

## Done: the 3D model over the photos (Dec 21)

Asked by Mir: the model itself, not the QSM silhouettes. `evaluation/photo_model.py <photo_dir> [--trees ...]
[--gif]` (~20 s per tree) renders `04_tree.glb` in Blender (Workbench, scan vertex colours) with a pinhole
camera of each photo's Metashape focal length and principal point, undistorts the photo into that camera and writes
photo | model | model over the photo for the views `photo_compare.py` picked (`work/photos/MIR3/model/`).
Check on T56: render = numpy projection of the mesh to < 1 px; best 2-D shift of the render against the SAM mask
<= 1 px at 1/2 scale (~3 mm) in all four views, the same as the scan. What looks offset is the model: the trunk base
a few cm wider than the real trunk (grass and shadow at the foot in the scan), some limbs beside the photo's.
The cameras are not tuned to the model, so the figure shows the model's errors as they are. Nothing is scored.

## Done: comparison with the photos (Dec 7)

`evaluation/photo_compare.py <photo_dir> [--trees ...] [--every N] [--views 4]` (~8.5 min for the 4 trees,
280 photos, 4 jobs). Needed first: PyTLidar on T16 / T51 / T56 (`baselines/treeqsm/run_pytlidar.py`, 2.5-5
min per tree) and their hybrids (`baselines/hybrid/hybrid.py --trees ... --no-render`); T11 already had both.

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
- Scan-based metric on the same trees for comparison: `docs/notes/quality_metric.md`, "Showcase trees".

**Figures** (`compare/figs/`, redrawn in ~1 min with `--figs-only`; each figure carries its own title
and a two-line explanation, so it can go on a slide as is):
- `<tree>_overlays.jpg`: rows = 4 photos ~90 deg apart (picked within +-25 deg for the least overlap with
  neighbouring trees), columns = photo | scan | ours | PyTLidar | hybrid. The photo is mostly grey and
  each representation is a see-through fill with an outline, so the real branch shows underneath.
- `<tree>_zoom.jpg`: the first of those photos, whole tree with a box, then the box at the photo's full
  resolution, picked automatically where the models disagree most (pixels drawn by some models and not
  others, trunk excluded). The figure for "which model is right here".
- `<tree>_errors.jpg`: first column = what the check takes as the tree in the photo (the
  segmentation, white; grey outside the scored region); then each representation scored against it:
  white = covered, yellow = missed, red = model where the photo shows no tree; recall / precision of
  that photo under each panel. The scan column shows how good the check can be (its errors are mostly
  segmentation errors).
- `views/<tree>_<bearing>_<photo>.jpg`: one photo per file, larger, for slides.

Colours: PyTLidar blue, ours orange, hybrid aqua (dataviz reference palette slots 1-3, colour-blind
safe), scan white.

**Limits.**
- **Segmentation is the weak part** (visible in the first column of `_errors.jpg`): the non-green rule takes dry grass and bare soil for tree (large yellow patches at the top of T51 11 and 80 deg) and loses sunlit lichen-yellow bark (main limbs red even for the scan at T51 11 deg). Next step: a better photo segmentation, see "Segmentation" below.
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

### Method notes (for the write-up)

**Dilations through the distance transform (Dec 7: 94 s -> ~5 s per photo).** The check dilates masks
many times per photo: the 3 px tolerance, the 0.25 m margin of the evaluation region (~80 px at 1/2
scale), the neighbour-tree zones, the 1 cm scan discs. `scipy.ndimage.binary_dilation` with a disc of
radius r visits every structuring-element pixel for every image pixel: cost ~ N x r^2 (N = 5 Mpx at
1/2 scale; a disc of r = 80 has ~20 000 pixels), 92 of the 94 s per photo. A dilation by a Euclidean
disc is the same set as "distance to the nearest mask pixel <= r", and the exact Euclidean distance
transform (`ndimage.distance_transform_edt`) costs ~ N whatever r is: one transform + one threshold
(`dilate()`). Neighbour-tree points need a different radius each (0.15 m in pixels depends on each
point's depth): instead of one dilation per point, the radii are grouped in bins of x1.4 and each bin is
one transform at its largest radius (`splat_zone()`; ~10 transforms; the zone is at most 40% wider,
harmless for an exclusion zone). Same masks (to the pixel edge of the disc), ~20x faster: ~8.5 min for
the 280 photos of the four orbits on 4 cores.

**Green dominance (tried Dec 7, reverted).** The width profiles and the mask use excess green,
ExG = (2G - R - B) / (R + G + B): grass is high, bark low. The worry was yellow lichen on the bark: it
has a high G, so ExG rises and the bark might be read as grass (widths too small). Green dominance,
(G - max(R, B)) / (R + G + B), only asks whether green beats *both* other channels; yellow (R ~ G) then
reads as not-green. Measured on the T51 width sites: green dominance separates grass from bark much
less (median grass 0.075 vs bark -0.015, contrast ~0.09) than ExG (~0.35), and the lichen bark at the
failing sites had ExG ~0.036, well under the 0.10 threshold: lichen was not what broke those widths
(forks, a twig next to the branch, two touching branches were). Reverted. Bright sunlit lichen does
fall out of the *mask* in some views (T51 11 deg), so it stays a candidate for the segmentation work.

### Segmentation (Dec 7-8: done: parallax + SAM 2, checked against hand labels)

All the numbers are against the photo's segmentation, so its errors set the floor: the scan itself gets
recall 0.50-0.70 and precision 0.81-0.91 with the non-green mask. The errors are the same for every model,
so the ranking holds, but the absolute values and the figures need a better mask. Order agreed: 1, then 3;
2 only if those fail (it needs hand labels).
1. **Ground-plane parallax** (`evaluation/photo_segment.py`, no model or scan used): the K = 8 nearest orbit
   photos are warped onto each photo through the ground plane (fitted to the tree bases within 25 m,
   residual ~8 cm; photos 1-4 m apart). Ground lands on itself, anything above it does not.
   What was learned (T51 / T56 / T11 / T16 test photos):
   - Works: road, dry field, bare soil and the far background drop out; sunlit lichen limbs (lost by the
     colour rule) come back; branches 2 m up move tens of px, twigs light up clearly.
   - Score = 3rd-smallest difference over the 8 neighbours (not the smallest: the inside of a thick limb
     matches itself in the nearest neighbours when seen along its length).
   - Grass blades are resolved (~3 mm / px) and look different from every viewpoint: grass-to-grass
     differences are as large as bark-to-grass ones in single neighbours on T11's long grass. Pixel-by-pixel
     ground tests (votes, a second plane 0.6 m up, colour proportions) were all too noisy: tried, dropped.
   - Dense crowns (T11 centre): grass in the gaps is hidden behind other branches in most neighbours and,
     in the tree's shadow, too bluish for the excess-green cut, so the mask grows into the gaps. Partly
     fixed by a final trim (keep only pixels where G does not exceed R by 3 %: bark and lichen pass, grass
     sunlit or shaded does not); dark, nearly grey shadow gaps remain.
   - Current version: parallax decides where the tree is, colour trims its edge; trunk foot (no parallax
     within 0.8 m of the base) from the colour mask. ~25 s per photo, ~35 min for the 4 orbits (4 jobs).
   Status Dec 8: all 287 masks written; `photo_compare.py` rerun with them (`compare/`). Scan F1 (median
   per photo) with each mask, and the model ranking:

   | mask | scan recall | scan precision | scan F1 | ranking (F1) |
   |---|---|---|---|---|
   | non-green (`compare_colour/`) | 0.50-0.70 | 0.81-0.91 | 0.64-0.77 | PyTLidar > hybrid > ours, all 4 trees |
   | parallax v1 (`archive/compare_parallax_v1/`) | 0.79-0.86 | 0.85-0.94 | 0.84-0.89 | same |
   | parallax final (`compare/`) | 0.83-0.88 | 0.79-0.90 | 0.81-0.87 | same |

   The ranking and the diameters (measured without the mask) do not depend on the mask. The final version
   is smaller than v1 (scan area / mask area 1.2-1.6 vs 1.0-1.2); visible faults: thick limbs lost in
   backlit views (T51 11 deg, 258 deg) and clutter around the trunk foot. Which version is right cannot be
   told against the scan (a fatter mask scores higher precision), so the masks are now scored against hand
   labels (below).
2. **Colour + texture classifier per orbit** (random forest on Lab, excess green, local contrast) trained
   on hand-marked patches: fallback only.
3. **SAM 2 / a learned segmenter** (needs torch; RTX 4060 8 GB is enough): next. Good on limbs, weak on
   1-3 px twigs; prompting it with the scan's projection would bias the reference towards the scan, so
   prompt with option 1's mask (points on its confident parts) and let SAM fix edges and dense crowns.

**Hand-labelled check (Dec 8, `evaluation/photo_label.py`).** 2016 pixels on 8 photos (each tree: the view
most against the sun, 23-30 deg, and the one with the sun behind the camera), drawn inside the compare's
evaluation region and stratified by the masks: in the parallax mask 35 %, colour mask only 20 %, band
around either 15 %, near the scan / a model but in no mask 15 %, the rest 15 %. Each label stands for
its stratum's area / labels in it, so recall and precision are unbiased for any mask, including masks
made later (SAM), with bootstrap 95 % intervals. Labelled blind in a local page (no mask shown;
~2 s per point, ~1 h in all). Then `photo_label.py score <photo_dir> --mask colour parallax <SAM dir>`.

Results (labelled by Dec 14: 2010 tree / not, 6 unsure). Exact pixel, no tolerance, so thin twigs and
edges weigh heavily (the comparison itself forgives 3 px):

| mask | recall | precision | F1 |
|---|---|---|---|
| colour | 0.69 [0.65-0.72] | 0.55 [0.51-0.58] | 0.61 [0.57-0.64] |
| parallax | 0.56 [0.53-0.60] | 0.80 [0.77-0.84] | 0.66 [0.63-0.69] |
| parallax + colour pixels within 6 px of it | 0.74 [0.70-0.78] | 0.69 [0.65-0.72] | 0.71 [0.68-0.74] |

- Parallax beats colour by 0.055 F1 [0.006-0.101]: clean but too thin. Of the true wood it misses (44 %),
  about a third lies within 1.5 px of the mask and over half within 3.5 px: shaved edges.
- Adding the colour mask's pixels near it gains 0.052 F1 [0.021-0.087]. Choosing the distance (3-12 px) on
  three trees and scoring the fourth, it gains on all four (+0.01 to +0.06). Not yet in photo_segment.py.
- Two guesses above are NOT supported: parallax is no worse against the sun (recall 0.57 vs 0.55; the
  colour mask is: 0.56 vs 0.81), and the G-R trim is not what cuts real wood (nearly all the missed wood
  would pass it). T56 is the weakest tree for both masks.
- Script: `work/photos/MIR3/labels/analysis_2026-12-14.py`.

**SAM 2 test (Dec 14, same 8 photos and labels).** SAM 2.1 base-plus (`work/models/`), env `tts` (torch +
transformers), ~7 s per photo on the GPU. The photo is cut into overlapping tiles (512 and 1024 photo px);
each gets up to 12 points on the parallax mask's ridges, 12 on clear grass, and a mask prompt. No scan, no labels.

| mask | recall | precision | F1 |
|---|---|---|---|
| parallax | 0.56 | 0.80 | 0.66 |
| parallax + colour within 6 px ("fix") | 0.74 | 0.69 | 0.71 |
| SAM, points only (512 px tiles, best threshold) | 0.92 | 0.49 | 0.64 |
| SAM, points + parallax mask (1024 px tiles) | 0.75 | 0.78 | 0.76 |
| **SAM, points + "fix" mask, mean of both tile sizes, p > 0.4** | **0.80** | **0.76** | **0.78 [0.75-0.81]** |

- F1 gain over parallax 0.12 [0.08-0.16], over "fix" 0.07 [0.05-0.09]. Setup and threshold chosen on three
  trees and scored on the fourth: T11 0.82, T16 0.81, T51 0.83, T56 0.69 (parallax 0.75, 0.67, 0.71, 0.58).
- The mask prompt is what matters: points alone flood the grass; one object per branch (B) is precise
  (0.92) but misses half the wood. Same quality backlit and front-lit (0.78 / 0.79).
- Limbs come out solid and twigs continuous. Weak: T56, where dry soil and dense thin shoots fill in.
- Scripts, masks, picture: `work/photos/MIR3/sam_test_2026-12-14/`. Now the tool
  `evaluation/photo_sam.py` (same setup, box from the tree's points: recall 0.78, precision 0.76, F1 0.77 [0.75-0.80]).

**Comparison with the SAM masks (Dec 14, all 287 masks, current models).** The Dec 8 comparison predated the
Dec 8 22:02 rebuild of our models (route links, pipe-model radii); the four hybrids were rebuilt on the
current trunks too. F1, median per photo:

| tree | scan | PyTLidar | hybrid | ours |
|---|---|---|---|---|
| T51 | 0.873 | 0.832 | 0.817 | 0.738 |
| T16 | 0.868 | 0.836 | 0.777 | 0.735 |
| T56 | 0.830 | 0.784 | 0.764 | 0.710 |
| T11 | 0.872 | 0.836 | 0.815 | 0.722 |

- Same ranking on all four trees and with all masks; PyTLidar beats ours in every single photo (median
  +0.08 to +0.11 F1). Mask effect: scan +0.00 to +0.04, models -0.01 to +0.03. Scan area / mask area is now
  0.93-1.09 (was 1.2-1.6).
- Model effect of the Dec 8 changes (same parallax masks): ours -0.004 to -0.013, hybrid 0 to -0.009. Photo widths
  (still experimental): ours / photo went from 0.95-1.15 to 0.76-0.95, wood < 2 cm from 0.94-1.24 to
  0.72-0.87; the absolute error barely moved except T11 (5.3 -> 6.0 mm).
- Where ours loses to PyTLidar (every 10th photo, only wood the scan has; `compare/gap_by_thickness.py`):
  on wood > 5 cm ours misses 16-22 %, PyTLidar 4-8 %. Of the wood only PyTLidar covers, 44-49 % lies within 2.5 cm
  of ours and only 15-18 % more than 5 cm away: mostly limbs drawn too thin or off-centre, not missing
  branches. Thickness is read off the mask, so touching twigs can count as a limb.
- Remaining mask faults: specks at the trunk foot, dry soil on T56, dark limbs at T51 11 deg.
- This measures where the wood is, not whether branches connect correctly (`docs/notes/scorecard.md`).

### Why ours loses: centre lines off by a limb radius (Dec 14)

**Swap test** (our tree, one ingredient replaced; every 10th photo; F1 T51 / T16 / T56 / T11):

| version | F1 | volume |
|---|---|---|
| ours | 0.739 / 0.731 / 0.696 / 0.716 | 155 / 340 / 348 / 145 l |
| ours with PyTLidar's radii | 0.750 / 0.738 / 0.689 / 0.732 | 197 / 329 / 285 / 144 l |
| ours moved onto PyTLidar's axis | 0.780 / 0.771 / 0.724 / 0.756 | 162 / 357 / 366 / 151 l |
| PyTLidar | 0.834 / 0.823 / 0.764 / 0.830 | 223 / 342 / 261 / 134 l |

- Radii are fine (agrees with the Dec 8 allometry result); the axes are not: median 3-4 cm from PyTLidar's on
  limbs > 4 cm, about one limb radius. The photos are not used to build either model, so this is not "fitting the noise" (they are the scan's source images,
  Dec 20, but the models see only the cloud).
- **Where it comes from** (limbs 4-8 cm, median distance to PyTLidar's axis): slice centroids 1.5-2.0 cm, after the
  3 Laplacian passes of `02_skeleton.smooth_positions` 2.2-3.1, final 2.6-3.7. The smoothing cuts corners at
  bends and forks; one-sided centroids (the Dec 7 explanation) are only part of it.
- **Prototype H** (`work/photos/MIR3/axis_fix_2026-12-14/`, pipeline unchanged): (1) non-shrinking Taubin
  smoothing, forks fixed; (2) after 02b, move each node across its branch until its bark points lie one
  (unchanged) radius away, moves averaged along the wood. Every 5th photo, now -> H (PyTLidar):

  | | T51 | T16 | T56 | T11 |
  |---|---|---|---|---|
  | photo F1 | 0.739 -> 0.784 (0.837) | 0.737 -> 0.769 (0.832) | 0.711 -> 0.739 (0.782) | 0.716 -> 0.740 (0.830) |
  | axis off, cm | 3.0 -> 1.9 | 3.7 -> 2.2 | 3.0 -> 1.9 | 3.0 -> 1.6 |
  | invented share | 0.21 -> 0.15 | 0.28 -> 0.22 | 0.18 -> 0.14 | 0.26 -> 0.20 |
  | PCC | 0.50 -> 0.63 | 0.36 -> 0.44 | 0.61 -> 0.72 | 0.66 -> 0.75 |
  | U-turns | 0 -> 0 | 5 -> 4 | 0 -> 0 | 0 -> 0 |

  Closes 21-46 % of the gap. Without averaging the moves (G) F1 is 0.758-0.800 but branches wiggle (bends
  > 60 deg 11-16 % -> 20-23 %) and T51's joined-well coverage falls to 0.82. The rest of the gap is mostly recall.
- Open: adopt H (needs 02, 02b, 06 and validation on all 286 trees, the scorecard and its cuts); the T51 trunk line
  is not better (slightly left of the photo's trunk). Tuned on four MIR3 trees only: check MIR1 and MIR2.

### What else is wrong: one suspect at a time, then combined (Dec 15)

Photo F1, mean of the four trees, every 10th photo (scripts and outputs in `work/photos/MIR3/axis_fix_2026-12-14/`:
`var.py` rebuilds stage 2 + 2b in memory with each suspect switched). Volume ~ TCSA on the 109 usable trees with
the trunk measured as stage 6 does (outline, the same for every version) + each version's wood above the crotch zone.

| version | photo F1 | median volume | volume ~ TCSA R² (sd) | branch wood R² (sd) |
|---|---|---|---|---|
| current pipeline | 0.721 | 86 l | 0.59 (0.37) | 0.31 (0.54) |
| H: centre lines fixed | 0.753 | 83 l | 0.57 (0.40) | 0.30 (0.58) |
| + keep tip stubs, no pipe model | 0.774 | 88 l | 0.56 (0.41) | 0.30 (0.55) |
| + no slice merging, 25 mm cloud, 4 cm slices ("A") | 0.782 | 65 l | 0.57 (0.40) | 0.28 (0.58) |
| **A + radius re-measured (35th percentile)** | **0.793** | 65 l | 0.56 (0.39) | 0.27 (0.53) |
| A + radius re-measured (median) | 0.803 | 81 l | 0.50 (0.40) | 0.26 (0.50) |
| PyTLidar | 0.813 | | | |

Single suspects on H (photo F1): radius re-measured +0.027, no removal rules +0.018 (+29 m on T51; half of it tip
stubs), no pipe model +0.013, 25 mm / 4 cm slices +0.010, no merging +0.008; resampling and re-centring before it
~0. Plausibility of every version on the 4 trees: no U-turns, at most 2 implausible bridges, invented wood
0.21 -> 0.06-0.08.

- The robust spread (sd) hardly moves with any version: R² changes mostly through the slope, not the scatter.
  Branch-wood R² is 0.26-0.31 for all: allometry cannot choose between them; the photos can.
- Re-measuring with the median overshoots (precision 0.896 vs PyTLidar 0.913 at the same recall); the 35th
  percentile keeps precision (0.906) and R².
- Proposed set: A + radius 35th percentile. Not yet checked: the scorecard cuts (no merging and finer slices
  change stage 2), MIR1 / MIR2, the pipe ratio (dropping the pipe model undoes the Dec 8 fix: recalibrate it
  rather than drop it), meshes. The volume drop (86 -> 65 l median) changes every reported volume.

### Into the pipeline as options; trunk kinks (Dec 15)

The set is in `02_skeleton.py` / `02b_clean_skeleton.py` as options; the defaults reproduce the current output
exactly (checked node for node on T51), and the options reproduce the prototype (raw skeleton identical; 2 of
2397 final nodes differ, from the 0.1 mm rounding of `02_skeleton_raw.json`).

First full-pipeline tree (T51) found a fault the photo score cannot see: the main path dropped 9 cm at the crotch
(0.93 -> 1.06 -> 0.97 m), so stage 6 put the major fork at a twig and counted 1 scaffold (main run: 3). Taubin
with forks held still keeps a low fork node low. Main-path step-downs > 3 cm below 2.5 m in the raw skeleton, 40
usable trees (4 photo trees + 36 random): current pipeline 10, set with Taubin forks fixed 14, with Laplacian 8,
**with Taubin moving forks too (`--smooth taubin-forks`) 8**, at the same photo F1 (0.793; Laplacian + re-centring
0.791: the re-centring carries the gain, not the smoother). T51 now has 2 scaffolds: a 14% limb leaves at 1.01 m
and the other 84% splits ~10 cm higher, beyond the rule's 0.25 trunk diameters; no hand label for T51, so the
crotch/scaffold labels on the full run decide.

Full run: `work/variants/axis_fix/` (`evaluation/variant.py`, `run_all_checks.sh`: every tree, then eval_labels,
scorecard score / cuts / report, photo comparison, all inside the variant folder).

### Full run: variant vs main (Dec 15)

All 286 trees, then every check (`work/variants/axis_fix/compare_main.py` -> `compare_main.txt`).

| | main | variant |
|---|---|---|
| photos, all 287, F1 ours (PyTLidar 0.822) | 0.726 | **0.801** |
| photos: recall / precision / width ratio | 0.629 / 0.864 / 0.86 | 0.727 / 0.898 / 0.96 |
| cuts right, 0.2 / 0.5 / 1.0 m gap (46 trees) | 76 / 49 / 21% | 75 / 56 / 20% |
| volume ~ TCSA R² (spread), 46 trees / all | 0.66 (0.38) / 0.63 (0.40) | 0.70 (0.43) / 0.64 (0.41) |
| branch volume ~ TCSA R², 46 trees / all | 0.40 / 0.33 | 0.51 / 0.39 |
| median volume, 46 trees / all | 110 / 44 l | 70 / 38 l |
| invented wood share (all) | 0.43 | 0.37 |
| U-turns / implausible bridges / hanging trees > 5% (all) | 0.4 / 1.6 / 34 | 0.5 / 1.6 / 30 |
| PCC (all) | 47.2% | 60.1% |
| pipe ratio median (pipe model off in the variant) | 0.86 | **0.62** |
| crotch vs labels, rule as is: MAE / within 10 cm | 7.9 cm / 78% | 10.7 cm / 70% |
| crotch, leave-one-plot-out tuning: MAE / within 10 cm | 16.6 cm / 60% | 16.5 cm / 63% |
| skeleton fork vs crotch label, MAE | 20.8 cm | 13.5 cm |
| scaffold count exact / over / under (59 labels) | 68 / 12 / 20% | 66 / 7 / 27% |

- Crotch: the cloud estimates are unchanged; the skeleton fork is lower and closer to the label, so the rule's
  fallback (fork - FORK_BIAS_M 0.2) now lands low. Tuned on all plots the variant wants FORK_BIAS_M 0.1
  (MAE 8.5 cm, 78% within 10 cm); cross-validated both runs are equal.
- Scaffolds: more counted short (T51 kind: limbs split in steps ~10 cm apart, beyond the 0.25 trunk diameters).
- Verdicts: 44 change, all MIR2 / MIR3 and all upwards in size (16 borderline -> usable, 5 young -> usable, 16
  young -> borderline): the size gate (wood_m >= 20.5 m) was calibrated on the old skeletons; tip stubs add
  30-40% length. Recalibrate, or gate on length without tip stubs.
- To do before switching the defaults: pipe model recalibrated, FORK_BIAS_M, size gate, scaffold look-ahead, a
  look in Blender at the trees whose verdict or scaffold count changed.

### Calibrations and a sturdier scaffold rule (Dec 15)

Set in the variant (`options.json` "constants", read by `pipeline_paths.apply_constants`; the main run unchanged):
- Pipe model kept, exponent 0.37 (the scan's own radius ~ growth length relation, Dec 8) instead of 0.5. Median
  pipe ratio on the 46 PyTLidar trees / photo F1 (4 trees, every 10th photo): none 0.59 / 0.793, 0.5 0.86 / 0.775,
  0.43 0.87 / 0.779, **0.37 0.84 / 0.783**; thresholds 1.5 cm instead of 2 cm: 0.76-0.77 / 0.783-0.785.
- FORK_BIAS_M 0.2 -> 0.1 (tuned on all plots; both runs equal cross-validated).
- Validator wood limits 12.5 / 16 m -> 16.7 / 21.4 m: x 1.336, the median new / old wood length on the 121 trees
  with 8-25 m (IQR 1.27-1.38, same on MIR2 and MIR3). Calibration trees: T09 passed, T33 borderline, T04,
  MIR1_T05, T11 too small as labelled (MIR1_T05 is missed today); MIR3_T01 slips through, as today.

Scaffold counts change on 56 non-rejected trees (pages: `work/variants/axis_fix/scaffold_changes/`); on the 15
labelled ones main is right 10, the variant 7. The count follows where the skeleton puts the fork (MIR2_T025: no
merging lets the arms part at the fork, 2 -> 3; T51: a split in two steps, 3 -> 2). Two rules that read the
definition on the tree instead were tried (`work/variants/axis_fix/scaffold_rule/`), right (incl. "or N") on the
59 labelled trees with the label's crotch:

| rule | main skeleton | variant skeleton |
|---|---|---|
| current: first major fork + 0.25 D (tuned on the labels) | 0.75 | 0.69 |
| cloud: separate pieces >= min width in a 5 cm shell at R around the trunk head | 0.44 (cloud only) | |
| skeleton edges crossing the sphere R, >= min width | 0.29 | 0.32 |

Both undercount: where the labels see two limbs, the cloud at R (15 cm) is usually still one piece 21-26 cm wide
(two touching limbs), on MIR2 only 14-76 points; the skeleton forks where the points part, beyond R. The labels
count limbs whose outlines diverge inside the limit, earlier than any gap in the data. Retuning the current rule's
look-ahead does not close the gap (exact, 0-2 D: main 0.59-0.69, variant 0.56-0.66; leave-one-plot-out 0.69 vs
0.64): the variant costs 2-4 of the 59 trees on scaffold counts.

### Calibrated variant, full run (Dec 15)

`work/variants/axis_fix/compare_main.txt` (before the calibrations: `compare_main_before_calibration.txt`).

| | main | variant, calibrated |
|---|---|---|
| photos, all 287, F1 (PyTLidar 0.822) | 0.726 | **0.791** |
| cuts right 0.2 / 0.5 / 1.0 m (46 trees) | 76 / 49 / 21% | 75 / 56 / 20% |
| volume ~ TCSA R² (spread), 46 trees / all | 0.66 (0.38) / 0.63 (0.40) | 0.72 (0.39) / 0.67 (0.33) |
| branch volume ~ TCSA R², 46 / all | 0.40 / 0.33 | 0.54 / 0.40 |
| median volume, 46 trees / all | 110 / 44 l | 69 / 36 l |
| pipe ratio, 46 / all | 0.87 / 0.86 | 0.84 / 0.81 |
| invented wood, implausible bridges, U-turns (all) | 0.43, 1.6, 0.4 | 0.38, 1.6, 0.5 |
| crotch vs labels: MAE / within 10 cm | 7.9 cm / 78% | 8.7 cm / 79% |
| scaffolds exact (59 labels) | 68% | 66% |
| verdicts changed | | 9 (MIR2_T038, MIR3_T64 borderline -> usable; 4 borderline -> young; 3 young -> borderline) |

Widths at the same sites in both runs (PyTLidar's edges, >= 3 views; model / photo diameter, median):

| photo diameter | sites | main | variant | PyTLidar | ours missing there: main / variant |
|---|---|---|---|---|---|
| 0-2 cm | 2104 | 0.84 | 0.95 | 1.13 | 15% / 6% |
| 2-5 cm | 1630 | 0.95 | 0.79 | 0.86 | 13% / 3% |
| 5-10 cm | 73 | 0.58 | 0.43 | 0.48 | 14% / 4% |

(The summary's width ratio, 0.86 -> 0.78, mixes in the variant's own extra sites: compare at common sites.)
The variant has the wood in the right place and thin wood at the right width, but limbs of 2-10 cm are now thinner
than the photos: the 35th percentile was chosen on my own volume ~ TCSA check (allo.py), which the scorecard does
not confirm (its R² rises with the variant). Next: the median (50th) on the full run.

### Median radius, full run (Dec 15)

`work/variants/axis_fix_p50/`: the calibrated variant with `--radius-from-bark 50` instead of 35, everything else
the same. Three-way table: `work/variants/compare3.md` (`work/variants/compare3.py`).

| | main | 35th pct | median |
|---|---|---|---|
| photos F1 (recall / precision) | 0.726 (0.63 / 0.86) | 0.791 (0.71 / 0.91) | **0.805** (0.74 / 0.89) |
| width model/photo at common sites, 0-2 / 2-5 / 5-10 cm | 0.84 / 0.95 / 0.58 | 0.95 / 0.79 / 0.43 | 1.19 / 0.98 / 0.53 |
| cuts right 0.2 / 0.5 / 1.0 m (46 trees) | 76 / 49 / 21% | 75 / 56 / 20% | 75 / 54 / 20% |
| volume ~ TCSA R², 46 / all | 0.66 / 0.63 | 0.72 / 0.67 | 0.73 / 0.68 |
| branch volume ~ TCSA R², 46 / all | 0.40 / 0.33 | 0.54 / 0.40 | 0.55 / 0.45 |
| median volume, 46 / all | 110 / 44 l | 69 / 36 l | 93 / 49 l |
| pipe ratio, 46 / all | 0.87 / 0.86 | 0.84 / 0.81 | 0.78 / 0.76 |
| invented wood / coverage / PCC (all) | 0.43 / 90.1% / 47% | 0.38 / 91.8% / 59% | 0.36 / 92.3% / 64% |
| crotch MAE / within 10 cm | 7.9 cm / 78% | 8.7 cm / 79% | 8.2 cm / 81% |
| scaffolds exact / over / under (59) | 68 / 12 / 20% | 66 / 7 / 27% | 66 / 7 / 27% |
| verdicts changed vs main | | 9 | the same 9 |

The median brings 2-5 cm limbs back to the photo width (0.98) and gains on every whole-tree number (photo F1, R²,
coverage, crotch); 5-10 cm limbs stay thin (0.53, close to main's 0.58 and PyTLidar's 0.48: the few big limbs
the photos resolve are partly hidden by foliage). The cost: twigs under 2 cm are now 19% too wide (PyTLidar 13%),
and the pipe ratio falls to 0.76-0.78 (children thinner than their parent: the median widens the thicker parts
more than the twigs). Photo widths are experimental (Dec 7 check: ~60% of single measurements right) and a 1 cm
twig is only ~6 pixels across (1.6 mm a pixel at 6 m), so 1.19 is the least certain number in the table; the
pipe model sets most of that wood anyway. Choice: the median.
Scaffold counts: the two variants differ on one tree only, MIR3_T56 (showcase; labelled 2, main 2, 35th 3,
median 4), so `work/variants/axis_fix/scaffold_changes/` still shows the right trees.

Why scaffold counts move (MIR2_T040, Dec 16): main's skeleton (6 cm slices, Laplacian, forks fixed) puts all three
limbs on one node at 1.19 m, 17 cm above the labelled crotch (1.02 m); the new skeleton (4 cm slices) puts the first
fork at 1.01 m and the second, on the big limb, at 1.09 m. The rule looks 0.25 trunk diameters (2.5 cm here) past
the first fork, so it counts 2. Same cloud, finer slices: two forks 8 cm apart instead of one. A longer look-ahead
(1 trunk diameter) fixes T040 and 5 other 3-labels but breaks 7 2-labels (exact 0.66 either way); a minimum limb
width (definition 2.1, D/3 or 5 cm) only lowers both skeletons (median: 0.66 -> 0.59 at 1x). The cloud at R
(`scaffold_rule/scores.csv`) gives T040 1-2 pieces: three limbs leaving together vs one limb dividing just above
is the definition's own borderline, and the skeleton alone does not separate them.

### The default since Dec 16

The median-radius set is the pipeline default (stage 2 and 2b argument defaults, FORK_BIAS_M 0.1, GL_EXPONENT 0.37,
wood limits 16.7 / 21.4 m); flags to switch each part off are in the scripts' docstrings. All trees rebuilt
(`work/rerun_2026-12-16.sh`, logs `work/logs_rerun_2026-12-16/`): skeletons, QSM graphs, tree metrics and verdicts
identical to `axis_fix_p50` on 286/286 trees, photo summary identical. The run before, with the flags to rebuild it:
`work/_archive/main_2026-12-15/`. Two fixes on the way: packages failed where `tree.glb` was a hard link to the tree's
`04_tree.glb` (04_package.py now replaces the file); the cuts test reused cut skeletons built by the old defaults
(scorecard.py now rebuilds a cut when stage 2 / 2b code or options change, `cut_key.txt`).

### Rejects against their cloud (Dec 16)

`work/variants/axis_fix_p50/rejects/page_01..12.png` (+ `rejects.csv`, script `rejects.py`): the validator's 4 cm
cloud with the far fragments in red, next to the median-radius model with its hanging parts in red. All 46 rejects
come from the cloud check (`far_share` > 22%; 11 more also too small) or a manual review (MIR2_T062 double trunk, MIR3_T04);
hanging wood never decides a verdict. 5 were checked in Unity on Oct 29 (MIR3 T44, T24, T62, T66, T14: rightly
rejected) and MIR1 T02, T12 were in the Oct 28 calibration ("bad, gaps"); 26 others, all MIR2 and rejected on gaps
alone, nobody has looked at. In most of them the red pieces are the tree's own outer crown cut off by scan gaps (the main piece
is often only trunk and lower limbs), and the model joins them with little hanging wood (<= 5% on 14 of the 26); in a
few the far pieces are a neighbour (MIR2_T159: half of it, 50% hanging). The threshold was set when stage 2 joined
fragments worse; a check on the model itself (hanging, implausible bridges, invented wood) may now be fairer.

### PyTLidar vs ours, same 46 trees (Dec 16)

(PyTLidar here is the stored run on clouds with duplicate points; on the clean clouds, Dec 20: scorecard in
`work/metrics/scorecard/scorecard.md`, photos in "Baseline on clean clouds" above.)

Photos (4 showcase trees, median over views): F1 ours 0.813, PyTLidar 0.827, hybrid 0.795, scan 0.864 (ceiling).
Same recall (0.75 vs 0.76); the gap is precision (0.89 vs 0.91): ours draws wood where the photo has none, the
likely place being the joins across scan gaps, which PyTLidar does not make (38 loose pieces per tree, 22% of the
scan modelled loose). Structure (scorecard, 46 trees): cuts right at 0.2 m 75% vs 15%, volume ~ TCSA R² 0.73 vs
0.61, U-turns 0.5 vs 12.8 per tree, coverage joined well 93% vs 73%, PCC 70% vs 60%. Widths per tree, 0-2 cm:
ours 1.00-1.18, PyTLidar 1.10-1.20; absolute error 6.5-7.4 vs 4.3-5.5 mm.

## Next steps

### 1. Exact camera poses

**Done Dec 20 (Option A): see "Done: Metashape poses".**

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

- Extend `figures/render_scene.py` with a camera given by the photo: perspective, position, rotation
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

### 4. Photo-based check of the metric (links to `docs/notes/quality_metric.md`)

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

