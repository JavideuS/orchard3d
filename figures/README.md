# figures/

Figures and renders for the report and for checking trees by eye. Scripts marked Blender run as
`blender -b --factory-startup --python figures/<script>.py -- <args>`; outputs go to `work/figs/`.

| File | What it makes |
|---|---|
| `report_figures.py` | Report figures (pipeline stages, extraction, crotch and order rule, validation) |
| `qualitative_figures.py [--trees ...]` | Report rows in the style of FitTree: cleaned input, skeleton on it, stage-7 QSM on it, input coloured by distance to the QSM (`qual_<tree>.png` in the report's figures folder) |
| `render_glb.py` | **Blender.** Grey or coloured render of a mesh (`.glb`, or the `.ply` tube meshes of the baselines); used by the other figure scripts |
| `render_scene.py` | **Runs inside Blender.** 3D render of one tree: scan points (scan colours or grey) and the stage-2 skeleton as tubes, hanging wood in red; fixed orthographic scale so trees can be set side by side (`work/figs/render3d/`) |
| `render_order.py` | **Blender.** 3D view of one tree coloured by branch order (stage 7) |
