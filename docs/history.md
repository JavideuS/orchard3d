# History

How the pipeline got to its current state, Nov-Dec 2026. One line per step on what changed and why. The
details, numbers and dead ends are in the lab notebooks (`docs/notes/`).

## November: a working pipeline, then a structure model

- **Nov 4, v0.1** (tag `v0.1`). Stages 0-6 run end to end: one cloud per tree from the plot scan,
  a level-set skeleton with gap bridging, a closed mesh that knows its branches, a validator and Unity
  packages. The validator was calibrated on visual checks of 29 trees.
- **Nov 11, stage 7.** Branch order with an orchard rule (crotch = first major fork, scaffolds = limbs
  leaving the crotch zone), cylinder table and per-tree metrics (height, crown, TCSA, volume per order).
- **Nov 18-19, cleaning and the crotch.**
  - The raw clouds hold 20-50% exact duplicate points. Stage 1 now removes them, after the outlier
    filters: removing them before the filters drops most of the sparse MIR2 plot.
  - The crotch rule (`pipeline/crotch_rule.py`): the trunk ends where the cloud starts widening, or at
    the skeleton fork when the widening is a false split of a sparse scan. Tuned on 43 hand labels.
- **Nov 19, the hybrid.** PyTLidar (the Python port of TreeQSM) drew cleaner limbs than ours above the
  crotch, so its branches were grafted onto our trunk and crotch (`baselines/hybrid/`). It led on point
  fit, which kept the question open until the photo check in December.
- **Nov 20-24, hand labels.**
  - A labelling page for the crotch line and the scaffold count (`evaluation/label_crotch.py`).
  - Scaffold definition 2.1 (`reviews/README.md`): a limb counts if it separates within
    max(trunk diameter, 15 cm) of the trunk head. Frozen on Dec 7, so the rules are never fitted to the
    labels after the fact.
  - Gravity links in stage 2: a limb reached from above through a scan gap is linked to wood below
    instead.
- Tried and not adopted:
  - regrowing missing wood by space colonisation (invented branches);
  - counting scaffolds from cloud stems (35/60, the skeleton 37/60, different errors).

## December 7-8: how to judge a tree model

- **Baseline.** MATLAB TreeQSM was dropped for PyTLidar, run with TreeQSM's own parameter search
  (`baselines/treeqsm/`).
- **Quality metric** (`docs/notes/quality_metric.md`). Coverage, support, plausibility and the fate of
  every scan point. Its first run showed that point fit rewards fitting noise and cannot see a limb
  joined to the wrong parent.
- **Classical limit** (`docs/notes/classical_limit_summary.md`). Stretches of well-scanned limbs are cut
  out and the pipeline is rerun. Up to ~0.5 m gaps a good general rule puts the limb back right about
  three times in four; past ~0.75 m nothing in the scan decides.
- **Route links.** A limb piece now joins where its whole route from the base is shortest, not at its
  nearest point. On the controlled cuts it found the right limb 61% of the time, against 45% before.
- **Scorecard** (`docs/evaluation.md`). Five questions, the same code for every method, controlled cuts
  first. Two fixes came from it:
  - **pipe-model radii:** side branches now start at their own radius; wood under 2 cm follows the pipe
    model;
  - **cleaning:** short pieces behind plausible short gaps are kept.

## December 7-16: the photos, and the fix that made the hybrid unnecessary

- **Photo check** (`docs/notes/photo_analysis.md`). The 287 drone photos of four orbit trees were
  given refined camera poses, and the tree masks were checked against hand labels (parallax + SAM 2,
  F1 0.77). Every model was then drawn into each photo. PyTLidar's silhouettes matched the photos
  better than ours.
- **Dec 14, the cause.** Our limb axes sat 3-4 cm off the bark (about one limb radius); the radii
  themselves were fine. Most of the offset came from Laplacian smoothing, which cuts corners at bends
  and forks; one-sided points were only part of it.
- **Dec 15, the fix**, tried as variants side by side with the main run (`evaluation/variant.py`):
  - non-shrinking Taubin smoothing;
  - bark re-centring: each node moved until its bark points lie one radius away;
  - the radius measured again from the bark (median);
  - finer slices, no slice merging, tip stubs kept (the photos show most are real twigs);
  - then a recalibration: pipe-model exponent 0.37, crotch fork bias 0.1 m, validator wood limits x 1.336.
- **Dec 16, the new defaults.** All 286 trees were rerun.
  - Photo F1 over all 287 photos 0.73 -> 0.81 (PyTLidar 0.82).
  - Ours leads on structure: cuts put back on the right limb 75% (PyTLidar 15%), volume ~ TCSA R² 0.73
    (PyTLidar 0.61, hybrid 0.66), 0.5 U-turns per tree (12.8), no loose pieces (38 per tree).
  - The hybrid is kept as a superseded baseline in `baselines/hybrid/`. Tag `hybrid-stage-2c` marks the
    last commit where its code sat in `pipeline/`.
- **Dec 20, fair inputs.** PyTLidar rerun on the same clean clouds as ours on all 46 trees (43 had been run on
  clouds with the raw scan's duplicate points); the hybrid, the scorecard and its controlled cuts rebuilt on it.
  Photo cameras now from the Metashape project the MIR3 scan was computed from (exact poses and lens).
  - PyTLidar: cuts right 20 / 3 / 5% (was 15 / 2 / 2%), volume R² 0.65, PCC 54% (was 60%), 33.7 loose pieces.
  - Photo F1 (median over 280 photos): ours 0.83, PyTLidar 0.84, hybrid 0.82; PyTLidar ahead in 92% of photos.

## Finished experiments (results only; scripts not kept)

| Question | Result |
|---|---|
| What does removing exact duplicates change? | Shape unchanged; wood volume -1..-8% (MIR1), ~-15% (MIR3), ~-35% (MIR2): radius fits miss their point minimum |
| Count scaffolds from separate cloud stems above the crotch? | 35/60 vs 37/60 for the skeleton; after relabelling the 31 disagreements, skeleton 23/31, cloud 13/31 |
| Follow the stems slice by slice? | At most 29/60: thin slices break at scan gaps |
| Does PyTLidar reproduce MATLAB TreeQSM on our trees? | Yes; it became the baseline |
| Cut branches the scan does not back (support < 50%)? | Used on the smoothed PyTLidar model and the hybrid only |
