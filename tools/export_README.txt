orchard3d results: what each zip holds
=====================================

A lean copy of the work/ folder of the orchard3d pipeline (code: the orchard3d GitHub repository;
start with its README.md and docs/). Each zip unpacks to one folder with the same name.
Left out to save space: logs, Blender scenes, plot point clouds, working clouds (01_*.ply),
raw skeletons and LOD meshes. The pipeline rebuilds all of them.

Trees come from the Dec 16 2026 run; evaluation outputs were rebuilt Dec 20-21 2026.
Tree ids: MIR1_T07 = plot MIR1, tree 7. Tree_001 ... Tree_007 = the 6 hand-cut trees ("given").


PLOTS: one zip per plot
-----------------------
MIR1.zip, MIR2.zip, MIR3.zip
    The trees of one drone-scanned plot (MIR1 12 trees, MIR2 202, MIR3 66).
    <PLOT>/qsm_<PLOT>.csv        one row per tree: height, trunk, scaffolds, volume, verdict ...
    <PLOT>/tree_ids.json         tree id -> position (UTM, EPSG:25830)
    <PLOT>/00_metadata.json      source scan and the extraction settings
    <PLOT>/00_*.png              overviews: ground model, ortho view, tree segmentation
    <PLOT>/trees/<id>/           one folder per tree:
        00_tree.laz                  the tree's points, cut from the plot scan
        02_skeleton.json / .obj      the skeleton (nodes, links, radius, part labels)
        03_mesh_stats.json           mesh size and checks
        04_tree.glb                  the 3D tree model (opens in Blender, Windows 3D Viewer, Unity)
        06_qsm_*.csv / .json         the model as cylinders and branches (QSM), with the metrics
        validation.json              automatic verdict: accept / borderline / reject, and why
        metadata.json                coordinates, point counts after each cleaning step

given.zip
    The same for the 6 hand-cut trees supplied with the dataset (Tree_001 ... Tree_007; no 005).
    They are the same trees as MIR3 T46, T47, T50, T51, T56, T58.


SUMMARY AND EVALUATION
----------------------
metrics.zip
    Everything measured over all trees. Start here for numbers.
    qsm_all.csv              all trees of all plots in one table
    summary.md, summary_by_plot.csv, fig_*.png   summary tables and plots (maps, allometry, orders)
    allometry.csv            trunk size against height and crown, with outliers
    twins.csv                hand-cut trees against the same trees cut from the MIR3 plot
    scorecard/               the main evaluation: cuts (parts removed from the cloud on purpose,
                             does the model notice?), scores per tree and method; scorecard.md
    quality/                 quality metric per tree and method (ours, PyTLidar, hybrid); summary.csv
    classical/               study of how far a rule-based method can go (gaps, links, sweeps)

photos.zip
    The check against the 287 drone photos of four MIR3 trees (T11, T16, T51, T56).
    photos/MIR3/photo_poses.csv, photo_trees.csv   camera of each photo, which tree it shows
    masks*/                  tree outlines in each photo (colour and SAM 2 segmentation)
    compare*/                photo outline against each model's outline: views.csv, summary.csv, figs/
    labels/                  points marked by hand on photos (where the limbs really are)
    axis_fix_2026-12-14/     a one-off trunk-axis test

pytlidar.zip
    The baseline: PyTLidar (Python version of TreeQSM) on our clean clouds, 46 trees.
    One folder per tree with its cylinders, branches and run settings.

pytlidar_clean_2026-12-16.zip
    The test behind "Effect of the duplicate points on the PyTLidar baseline" in the report:
    PyTLidar on clean vs duplicated clouds, scores_46_trees.csv, the scripts used. README.txt inside.

hybrid.zip
    Hybrid model: our trunk and scaffolds + PyTLidar's thin branches, 46 trees.
    hybrid_summary.csv, graft_stats.csv, and per tree the skeleton, mesh and QSM files.

treeqsm.zip
    Comparison figures of the 6 comparison trees (MIR1 T07, T08, MIR2 T086, T133, MIR3 T48, T59):
    compare.csv, compare_summary.csv, figs/. (MATLAB TreeQSM itself was dropped on Dec 7.)

labels_eval.zip
    Our model against the hand labels (scaffold counts, crotch height, hanging parts).

dedup_check.zip
    The duplicate-points test on the 6 comparison trees: each tree run on the current and on the
    deduplicated cloud (current/, dedup/); summary.csv compares the metrics. Since then stage 1
    removes the duplicate points.


FIELD WORK
----------
ground_truth.zip
    Field sheets for measuring 18 trees by hand. README.md inside.
    sheets_all.pdf           the one to print: 36 pages, 2 per tree (what to measure, where the tree is)
    selection.csv            why each tree was chosen
    <tree>/model_values.json the model's values. Do not show to the people measuring (blind).


FIGURES AND PAGES
-----------------
figs.zip
    Figures for the report and for checking, one folder per topic:
    flying/       loose mesh pieces          gravity/     limbs linked across scan gaps
    hanging/      hanging parts              hybrid/      hybrid model figures
    labels_eval/  scaffold gallery           pytlidar/    PyTLidar branch orders
    render3d/     cloud vs model renders     stems/       trunk-detection cases
    trunk_clean/  trunk cleaning             dedup_check/ duplicate-points test

review_2026-12-20.zip
    The review page (open index.html in a browser). Current version.
review_2026-11-25.zip
    The previous review page, kept for the record.


SMALL ITEMS
-----------
logs_rerun_2026-12-16.zip   check that the Dec 16 rerun reproduced the trees (rerun_check.txt)
variants.zip                compare3.md: the last comparison of pipeline variants


STORED SEPARATELY
-----------------
models.zip                       SAM 2.1 base-plus weights (only for the photo outlines)
orchard3d-unity_YYYYMMDD.zip     the Unity project with the orchard and check scenes
