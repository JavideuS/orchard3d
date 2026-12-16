# tools/

Development checks, labelling and figures. None of them is needed to run the pipeline.

| File | What it checks |
|---|---|
| `regression_check.py snapshot\|compare` | Reruns must give byte-identical files: snapshot the tree folders, change code, rerun, compare (defaults to the 6 hand-cut trees) |
| `check_extraction.py [PLOT]` | Stage 0 against the hand-cut trees: recall and precision per tree, point by point |
| `check_diamonds.py <skeleton.json>` | Skeleton loops: node pairs close in 3D but far apart along the tree |
| `render_closeups.py` | **Runs inside Blender.** Grey close-ups of twig junctions, to compare mesher versions |
| `compare_scene.py <PLOT> --tag <tag>` | A Unity scene with two versions of each tree side by side (e.g. after a mesher change) |

Labels and the rules they score (see `reviews/README.md` for the definitions):

| File | What it does |
|---|---|
| `label_crotch.py` | Local web page to label the crotch line and the scaffold count (four side views + 3D, limit dome) |
| `eval_labels.py` | Scores the crotch and scaffold rules against the labels; leave-one-plot-out tuning |
| `scaffold_gallery.py` | Skeleton coloured by counted scaffold over the cloud, for the trees where count and label disagree |
| `hanging_figs.py` / `gravity_figs.py` | Hanging wood (validator rule) per tree / before-after images of a stage-2 change |
| `flying_figs.py` | Flying pieces of the final meshes (from `check_mesh.py`) |
| `render_glb.py`, `report_figures.py`, `export_work.py` | Mesh renders, report figures, a lean copy of `work/` for sharing |
| `render_scene.py` | **Runs inside Blender.** 3D render of one tree: scan points (scan colours or grey) and the stage-2 skeleton as tubes, hanging wood in red; fixed orthographic scale so trees can be set side by side (`work/figs/render3d/`) |
| `photo_trees.py <photo_dir> --plot <PLOT>` | Which trees each drone photo shows, from the photo's EXIF only (RTK pose, gimbal, DJI lens calibration); CSV + overlays in `work/photos/<PLOT>/` |
| `photo_pose.py <photo_dir> --plot <PLOT> [--trees ...] [--overlay N]` | Refines each photo's gimbal angles so the main tree's scan points fall on a non-green tree mask (fixes the drifting gimbal yaw, up to ~6 deg); `photo_poses.csv` + EXIF/refined overlays in `work/photos/<PLOT>/` |
| `photo_segment.py <photo_dir> [--trees ...] [--debug]` | Tree mask of each orbit photo from ground-plane parallax (what stands above the ground, no model or scan used): neighbouring photos warped onto it through the ground; `work/photos/<PLOT>/masks/` |
| `photo_sam.py <photo_dir> [--trees ...] [--redo]` | Final tree mask of each orbit photo: SAM 2 completes and cleans the `photo_segment.py` mask (F1 0.77 vs 0.66 against hand labels); needs the weights in `work/models/` and a Python with torch + transformers; `work/photos/<PLOT>/masks_sam/` |
| `photo_label.py sample\|serve\|score` | Hand-labelled check of the photo tree masks: stratified pixel sample on 8 photos, blind tree / not-tree clicks in a local page (127.0.0.1), then unbiased recall / precision of any mask (colour, parallax, a folder of PNGs) with bootstrap intervals; `work/photos/<PLOT>/labels/` |
| `photo_compare.py <photo_dir> [--trees ...] [--mask sam\|parallax\|colour] [--figs-only]` | Photo as ground truth (default: the showcase trees, `pipeline_paths.SHOWCASE_TREES`): scan / ours / PyTLidar / hybrid drawn with each photo's refined camera; silhouette recall / precision against the photo's tree mask, branch diameters measured in the photos vs each model; tables + report figures in `work/photos/<PLOT>/compare/` |
| `quality_metric.py [--trees ...\|--plot P\|--all] [--fig]` | Quality metric (docs/quality_metric.md): coverage, support / invented wood, connected coverage, bridge plausibility, U-turns (v1, Dec 8) and the fate of every scan point (joined well / badly / loose / dropped) for raw cloud, TreeQSM, PyTLidar, ours, hybrid; `work/metrics/quality/` |
| `scorecard.py cuts\|score [--all]\|report` | Scorecard (docs/scorecard.md): our own evaluation of ours / PyTLidar / hybrid - controlled cuts through each whole method, allometry vs TCSA and pipe ratio, plausibility, coverage within 0.12 m (ours: uncovered scan by cleaning rule), PCC as secondary; `work/metrics/scorecard/` |
| `variant.py make\|run\|env <name>` | Pipeline variant side by side with the main run: other options for stages 2 / 2b (`options.json`), clouds linked from `work/`, every tree rebuilt (run_all.sh); then `ORCHARD_WORK=work/variants/<name>` points scorecard.py, photo_compare.py and the pipeline scripts at it; `work/variants/<name>/` |
| `classical_limit.py gaps\|links\|hanging\|sweep\|trial\|trialfigs\|blind\|report` | Classical limit (docs/quality_metric.md, "Classical limit"): controlled gaps cut into dense trees (how often the link rules put a limb back right, by gap length), evidence at our real hanging parts, stage 2 rerun with other link rules, whole-pipeline trial of route links, blind visual test on controlled cuts; `work/metrics/classical/` |
| `treeqsm/` | TreeQSM / PyTLidar runners and the comparison with our QSM (TreeQSM itself not included: GPLv3) |

Typical use before committing a change to a stage:

```bash
python tools/regression_check.py snapshot --dir backups/regression/before
# ... change code, rerun pipeline/run_all.sh on the trees ...
python tools/regression_check.py compare --dir backups/regression/before
```

## Finished experiments (not in git)

One-off scripts that answered a question and are not maintained against current outputs. They
live in `experiments/` (ignored by git, kept locally: back it up), runnable from there. Results:

| Script | Question | Result |
|---|---|---|
| `dedup_check.py` (Nov 18) | What does removing exact duplicate points change? | Shape unchanged; wood volume MIR1 -1..-8 %, MIR3 ~-15 %, MIR2 ~-35 % (radius fits miss their point minimum). Removing them before the outlier filters drops most of MIR2 (usable 108 -> 64): dedup goes after them |
| `stem_count.py` (Nov 24) | Count scaffolds from separate cloud stems just above the crotch? | 35/60 vs 37/60 for the skeleton, different errors (one of the two right on 49/60). After relabelling the 31 disagreements with definition 2.1: skeleton 23/31, cloud 13/31. Not pursued |
| `stem_track.py` (Nov 24) | Follow the stems slice by slice (a limb forking after one trunk diameter counts once)? | At most 29/60: thin slices break at scan gaps. Not pursued |
| `treeqsm/pytlidar_vs_matlab.py`, `pytlidar_figs.py` (Nov) | Does PyTLidar reproduce MATLAB TreeQSM on our trees? | It follows TreeQSM; branches more realistic than ours above the crotch but sparse and segmented: led to the hybrid (stage 2c) |
| `treeqsm/hybrid_figs.py`, `compose_hybrid.py`, `compose_smooth.py`, `compose_mesh3d.py` (Nov) | Figures to judge smoothed TreeQSM and the hybrid against ours | Hybrid kept as an option; it hangs about as much as ours (mean hanging share 0.070 vs 0.075) |
| `treeqsm/support_cut.py` (Nov) | Cut branches the scan does not back (point support < 50 %)? | Applied to the smoothed PyTLidar model and the hybrid only; not used in the pipeline |
