# Backlog: ideas and known issues for whoever continues

Moved out of the active todo list on 2026-12-26 so the list keeps only what gets done
before the handover. The report's Limitations and Future work sections cover the
direction; this file keeps the concrete details.

## Known issues in the December 16 meshes and verdicts

- Meshes: 18 trees over the 60k budget (twig tubes are not decimated), short spurs
  from the kept tip stubs, non-manifold edges on 272 trees, small flying parts on 25.
  Check in Unity with the new scenes, then fix stage 3 (e.g. a triangle limit for the
  twig tubes).
- MIR2_T157 (usable): stage 2b removes a limb re-linked by a gravity link (coverage
  84 -> 56%). Review the verdict or the cleaning rule.
- Review the flagged trees (10 allometry outliers, borderline verdicts).
- Nine usable trees have more than 5% hanging wood (three above 20%): review them in Unity
  and decide whether a hanging-share limit belongs in the validator.
- Four MIR2 rejects whose far share (0.37-0.56) comes from a second large part of the tree
  (two main limbs separated in the scan): visual review.
- Crotch error on the hand-cut trees is larger than on their extracted twins; reason unknown.

## Field data and validation

- January flights before/after pruning: pruning ground truth + time series.
- Plan A field data: extract measurements from the raw drone data / Metashape products.
- Validator external check (kappa, confusion matrix) if a second rater is agreed.

## Evaluation extensions

- Degradation test: thin the cloud, hide one side, drop thin branches; run ours +
  TreeQSM; see how far each metric holds.
- Synthetic tree with known skeleton: topology error (Mei 2017 metric) + ground truth
  for the degradation test.
- Run AdTree (github.com/tudelft3d/AdTree) as a third baseline, as FitTree does.
- FitTree metrics on our 6 trees: trunk points vs model mean/RMS/Hausdorff, crown
  alpha-shape distance, blue-red error maps (ours vs TreeQSM vs AdTree).
- Tune TreeQSM for sparse clouds (bigger patches) so the comparison is fair to it.
- Sensitivity runs (check D in docs/qsm_plan.md).

## Method extensions

- Branch geometry: smoothed TreeQSM/PyTLidar above the crotch (keep our trunk, crotch,
  order rule) OR own cylinder refit + twig recovery.
- Generative completion of missing wood on the CSIC GPU (Joao: go ahead). Target = the
  30-40% of scan points our model does not explain + long gaps. Idea from GrowFields:
  one latent per branch in its own frame as the prior; before/after pruning pairs for
  training.
- TreeStructor (Zhou et al., IEEE TGRS 2025; sent by Joao): code
  github.com/lewkesy/treestructor_official (MIT, pretrained checkpoint, inference +
  training); library = 5.8 GB .pkl of RSCNN tree-part features on Drive (pickle: load
  only in an isolated env). Mesh-connection step not released (EvoEngine; authors offer
  to run it). (a) Run inference on MIR1_T08 / MIR2_T133 / MIR2_T181 and compare the
  part segmentation and retrieved parts with ours (py3.8 + torch 1.13/CUDA 11.7 +
  custom kernels, Y-up; built for ~40k points per tree). (b) Check whether the .pkl /
  EvoEngine synthetic trees are usable as training data for our own model.

## Reading

- FitTree (Xu et al. 2026, IJDE; in papers/): method sections 3.2-3.4.
