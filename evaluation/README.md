# evaluation/

How good the trees are: the scorecard, the quality metric, the hand labels and the photo check. None of it
is needed to run the pipeline. Background and results: `docs/evaluation.md`; lab notebooks in `docs/notes/`.
Outputs go to `work/metrics/`, `work/labels_eval/` and `work/photos/` (not in git).

## Scorecard and metric

| File | What it does |
|---|---|
| `scorecard.py cuts\|score [--all]\|report` | Scorecard (docs/notes/scorecard.md): our own evaluation of ours / PyTLidar / hybrid - controlled cuts through each whole method, allometry vs TCSA and pipe ratio, plausibility, coverage within 0.12 m (ours: uncovered scan by cleaning rule), PCC as secondary; `work/metrics/scorecard/` |
| `quality_metric.py [--trees ...\|--plot P\|--all] [--fig]` | Quality metric (docs/notes/quality_metric.md): coverage, support / invented wood, connected coverage, bridge plausibility, U-turns (v1, Dec 8) and the fate of every scan point (joined well / badly / loose / dropped) for raw cloud, TreeQSM, PyTLidar, ours, hybrid; `work/metrics/quality/` |
| `classical_limit.py gaps\|links\|hanging\|sweep\|trial\|trialfigs\|blind\|report` | Classical limit (docs/notes/quality_metric.md, "Classical limit"): controlled gaps cut into dense trees (how often the link rules put a limb back right, by gap length), evidence at our real hanging parts, stage 2 rerun with other link rules, whole-pipeline trial of route links, blind visual test on controlled cuts; `work/metrics/classical/` |
| `hanging_figs.py` | Hanging wood per tree (the validator's rule), as figures; also the hanging-node helper the metric uses |
| `variant.py make\|run\|env <name>` | Pipeline variant side by side with the main run: other options for stages 2 / 2b (`options.json`), clouds linked from `work/`, every tree rebuilt (run_all.sh); then `ORCHARD_WORK=work/variants/<name>` points scorecard.py, photo_compare.py and the pipeline scripts at it; `work/variants/<name>/` |

`scorecard.py cuts` reruns PyTLidar on every cut cloud: set `PYTLIDAR_PY` to a Python with PyTLidar
(`baselines/README.md`) if it is not the one you run the scorecard with.

## Hand labels: crotch and scaffolds

Definitions in `reviews/README.md`; labels in `reviews/crotch_labels.json`.

| File | What it does |
|---|---|
| `label_crotch.py` | Local web page to label the crotch line and the scaffold count (four side views + 3D, limit dome) |
| `eval_labels.py` | Scores the crotch and scaffold rules against the labels; leave-one-plot-out tuning |
| `scaffold_gallery.py` | Skeleton coloured by counted scaffold over the cloud, for the trees where count and label disagree |

## Field measurements

| File | What it does |
|---|---|
| `ground_truth_sheet.py <tree> [...] [--out dir]` | Field sheet per tree for the ground truth: 2-page PDF (the scan with each measurement drawn where it is taken, numbered by priority; location and an empty table) + `model_values.json`, the pipeline's values kept off the sheet so the measurement is blind; `work/ground_truth/<tree>/` |

## Photo check (drone photos of the four showcase trees)

The photos (`../DJI_202602251123_005/`, 287 JPGs) are not in the repo. Order: trees -> pose -> segment -> sam
-> compare; `photo_label.py` scores the masks against hand clicks (`reviews/photo_labels_MIR3/`).
Cameras: the Metashape project MIR3 was made from (`../tree1feb.files/tree1feb.psx`, `pipeline_paths.METASHAPE_PROJECTS`)
via `photo_cameras.py`; `--poses refined` on segment / sam / compare uses `photo_pose.py`'s angles instead and reads and
writes the `*_refined/` folders.

| File | What it does |
|---|---|
| `photo_trees.py <photo_dir> --plot <PLOT>` | Which trees each drone photo shows, from the photo's EXIF only (RTK pose, gimbal, DJI lens calibration); CSV + overlays in `work/photos/<PLOT>/` |
| `photo_cameras.py` (module) | Camera of each photo: Metashape's aligned camera and adjusted lens, converted to the cloud's frame (UTM 30N, ellipsoidal heights), or the refined EXIF angles; `load_poses()` / `photo_camera()`, same interface as `photo_trees.Camera` |
| `photo_pose.py <photo_dir> --plot <PLOT> [--trees ...] [--overlay N]` | Refines each photo's gimbal angles so the main tree's scan points fall on a non-green tree mask (fixes the drifting gimbal yaw, up to ~6 deg); `photo_poses.csv` + EXIF/refined overlays in `work/photos/<PLOT>/` |
| `photo_segment.py <photo_dir> [--trees ...] [--debug] [--poses ...]` | Tree mask of each orbit photo from ground-plane parallax (what stands above the ground, no model or scan used): neighbouring photos warped onto it through the ground; `work/photos/<PLOT>/masks/` |
| `photo_sam.py <photo_dir> [--trees ...] [--redo] [--poses ...]` | Final tree mask of each orbit photo: SAM 2 completes and cleans the `photo_segment.py` mask (F1 0.80 vs 0.69 against hand labels); needs the weights in `work/models/` and a Python with torch + transformers (`SAM_PY`); `work/photos/<PLOT>/masks_sam/` |
| `photo_label.py sample\|serve\|score` | Hand-labelled check of the photo tree masks: stratified pixel sample on 8 photos, blind tree / not-tree clicks in a local page (127.0.0.1), then unbiased recall / precision of any mask (colour, parallax, sam, a folder of PNGs) with bootstrap intervals; `work/photos/<PLOT>/labels/` |
| `photo_compare.py <photo_dir> [--trees ...] [--mask sam\|parallax\|colour] [--poses ...] [--tol N] [--figs-only]` | Photo as ground truth (default: the showcase trees, `pipeline_paths.SHOWCASE_TREES`): scan / ours / PyTLidar / hybrid drawn with each photo's camera; silhouette recall / precision against the photo's tree mask, branch diameters measured in the photos vs each model; tables + report figures in `work/photos/<PLOT>/compare/` |
