# reviews/

Visual verdicts, one `<PLOT>.json` per plot. `pipeline/validate_trees.py` applies them on top of its own rule, so a reviewed tree keeps its verdict on every rerun.

```json
{
  "MIR3_T33": {"verdict": "usable", "note": "3 main branches, good proportions; thin trunk but a small tree"},
  "MIR3_T04": {"verdict": "reject", "note": "doesn't look like a tree"}
}
```

Verdicts: `usable`, `borderline`, `young`, `reject`. `run_plot.sh` packages only `usable` trees for the simulator, so a borderline tree needs a review to pass. The trees to review are easiest to judge in the check scenes (`work/<PLOT>/check_by_verdict.blend`, or `unity/unity_check_scene.py`).
