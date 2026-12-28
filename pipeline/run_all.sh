#!/usr/bin/env bash
# Phases 1-3 + validation + branch order (06_qsm) + mesh continuity check for each tree: pipeline/run_all.sh <tree> [...]
#   <tree> is one of
#     a Stage 0 tree by id (MIR2_T013): its cloud work/<PLOT>/trees/<id>/00_tree.laz exists once run_plot.sh <PLOT>
#       has run Stage 0
#     a given tree by id (Tree_001): its cloud is <DATA>/trees_unzipped/trees/<id>.laz (ORCHARD_DATA)
#     any single-tree cloud as a file (path/to/mytree.laz): the id is the file name, outputs in work/given/trees/<id>/
#       (a name like MIR3_T51 is read as that plot tree and goes to its folder)
#   folders: pipeline/pipeline_paths.py
# For a whole plot use pipeline/run_plot.sh <PLOT> (Stage 0, these phases, packaging, exports, checks).
# DEBUG=1: also write the debug output (skeleton PNGs, 03_tree.blend, preview renders; ~5 MB per tree)
# PY: Python to use (default: python from the active environment)
# ORCHARD_WORK=work/variants/<name>: a variant (evaluation/variant.py); its clouds are linked from work/, so Phase 1 is
#   skipped, and stages 2 / 2b get the variant's options (pipeline_paths.py args)
# SKIP_PREPARE=1: keep the existing Phase 1 clouds (rebuild from stage 2 on)
set -euo pipefail
ARGS=()   # cloud files are named from where the script is called, so resolve them before the cd
for T in "$@"; do if [[ $T == *.laz || $T == *.las ]]; then ARGS+=("$(realpath -m "$T")"); else ARGS+=("$T"); fi; done
cd "$(dirname "$0")/.."
PY=${PY:-python}
PLOT_FLAG=(); DEBUG_FLAG=()
if [[ ${DEBUG:-0} == 1 ]]; then PLOT_FLAG=(--plot); DEBUG_FLAG=(--debug); fi
for T in "${ARGS[@]}"; do
  if [[ $T == *.laz || $T == *.las ]]; then   # a cloud given as a file
    SRC=$T; T=$(basename "${T%.*}")
    W=$($PY pipeline/pipeline_paths.py dir "$T")
  else
    SRC=$($PY pipeline/pipeline_paths.py source "$T")
    W=$($PY pipeline/pipeline_paths.py dir "$T")
  fi
  echo "=== $T"
  if [[ -z ${ORCHARD_WORK:-} && ${SKIP_PREPARE:-0} != 1 && ! -f $SRC ]]; then
    if [[ $T =~ ^(.+)_T[0-9]+$ ]]; then
      echo "no cloud for $T at $SRC: trees of a plot are cut by Stage 0, run pipeline/run_plot.sh ${BASH_REMATCH[1]} first" >&2
    else
      echo "no cloud for $T at $SRC: put $T.laz there (ORCHARD_DATA sets the data folder) or give the file's path" >&2
    fi
    exit 1
  fi
  if [[ -z ${ORCHARD_WORK:-} && ${SKIP_PREPARE:-0} != 1 ]]; then $PY pipeline/01_prepare.py "$SRC" "$W" > /dev/null; fi
  read -ra A2 <<< "$($PY pipeline/pipeline_paths.py args 02_skeleton)"
  read -ra A2B <<< "$($PY pipeline/pipeline_paths.py args 02b_clean_skeleton)"
  $PY pipeline/02_skeleton.py "$W" "${PLOT_FLAG[@]}" "${A2[@]}" > /dev/null
  $PY pipeline/02b_clean_skeleton.py "$W" "${PLOT_FLAG[@]}" "${A2B[@]}" | tr -d '\n ' | grep -oE '"(branches|trunk_profile)":(\{[^}]*\}|[0-9]+)' | tr '\n' ' '; echo
  $PY pipeline/validate_trees.py "$T" | tail -1
  $PY pipeline/06_qsm.py "$W" "${PLOT_FLAG[@]}" | grep -oE '"n_scaffolds": [0-9]+'
  blender -b --factory-startup --python pipeline/03_mesh_blender.py -- "$W" "${DEBUG_FLAG[@]}" 2>&1 \
    | grep -oE '"(triangles|wood_parts|boundary_edges|trunk_levels)": [0-9]+|Traceback.*|Error:.*' | tr '\n' ' '; echo
  $PY pipeline/check_mesh.py "$W" 2>/dev/null | grep -oE '"flying_parts": [0-9]+, "flying_tris": [0-9]+' || echo "mesh check failed"
done
