# reviews/

Visual verdicts, one `<PLOT>.json` per plot. `pipeline/validate_trees.py` applies them on top of its own rule, so a reviewed tree keeps its verdict on every rerun.

```json
{
  "MIR3_T33": {"verdict": "usable", "note": "3 main branches, good proportions; thin trunk but a small tree"},
  "MIR3_T04": {"verdict": "reject", "note": "doesn't look like a tree"}
}
```

Verdicts: `usable`, `borderline`, `young`, `reject`. `run_plot.sh` packages only `usable` trees for the simulator, so a borderline tree needs a review to pass. The trees to review are easiest to judge in the check scenes (`work/<PLOT>/check_by_verdict.blend`, or `unity/unity_check_scene.py`).

## Crotch and scaffold labels (`crotch_labels.json`)

Hand labels from `tools/label_crotch.py` (a local web page: four side views plus a 3D view). They
calibrate and score the pipeline's crotch and scaffold rules (`tools/eval_labels.py`); they are
not verdicts and do not change validation.

**Definitions** (written down on 2026-11-19; labels with an earlier `date` were made in 2D without
them and may be relabelled):

- **Crotch** (`crotch_m`): where the trunk ends, i.e. where the first limb starts to leave it.
  Drawn as a line (two clicks, or one click + `f` for a flat line); the standard height is the
  line's **low end**. Everything below it is trunk.
- **Scaffold** (`n_scaffolds`): a **primary limb**, one that leaves the trunk head at the crotch
  and has its own **single-stem stretch of at least about one trunk diameter** before it divides.
  - Limbs that separate right at the trunk head (no single-stem stretch between them) are
    **separate scaffolds**, even if they share one blob of wood at the crotch and point in
    similar directions. Example: a sparse tree where four limbs leave the same blob and each
    becomes a strong branch = 4.
  - A limb that runs as one stem for about a trunk diameter or more and then divides counts
    **once**; its arms are secondary scaffolds. Example: two thick limbs that each divide into
    two or three branches well above the trunk head = 2.
  - Direction does not decide it; small shoots on the trunk (a minor share of the crown) are not
    scaffolds.
- **`near_split`** ("splits again close above"): the division of a limb is close to that
  one-trunk-diameter limit, so the count could go either way. Count by the rule above and set
  the flag; these trees are scored separately.
- **`unsure`**: the scan is too poor to tell (sparse or noisy points at the crotch).

Why one trunk diameter: it is the natural scale of the trunk head, and stage 6 (`06_qsm.py`)
already uses it for its crotch zone, so labels and rule measure the same thing.
