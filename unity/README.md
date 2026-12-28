# unity/

Unity-side helpers: they write data into a Unity project (`UNITY_PROJECT`, by default `../My_VR_tree/My_VR_tree`; `--unity-project` to change), where editor scripts in that project build the scenes. Not needed to produce the trees themselves: without a Unity project, `run_plot.sh` skips its Unity check scene and the other scripts stop with a message. The project is not public.

| File | What it does |
|---|---|
| `unity_environment.py <PLOT>` | Orchard scene data: terrain from the scan, the plot's trees at their real positions (with LODs), `environment.json` |
| `ground_ortho.py <PLOT>` | Top-down ground photo from the scan's ground points, for the terrain texture |
| `make_ambience.py` | Synthesised orchard sounds (wind, crickets, cicadas, birds) as WAV loops |
| `unity_check_scene.py <PLOT>` | Trees grouped by verdict, with bark, for checking borderline trees in Unity (`run_plot.sh` step 6) |
| `import_bark.py <source> --name <Name>` | Turns a downloaded bark texture set (ambientCG, Poly Haven) into a TreeBark material |
| `quest_trees.sh status\|push\|restore` | Copies packaged trees onto a Quest headset over `adb`, merged with the trees already there, with a backup |

The Unity-side scripts (`EnvironmentSceneBuilder`, `TreeCheckSceneBuilder`, `TreeBarkSetup`) live in the Unity project, not here.
