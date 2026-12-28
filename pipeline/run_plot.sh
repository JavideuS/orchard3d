#!/usr/bin/env bash
# One plot, end to end:  pipeline/run_plot.sh <PLOT>      (PLOT = MIR1, MIR2, ... or "given")
#
#   1. Stage 0     00_extract_trees.py <DATA>/<PLOT>.laz work/<PLOT> --plot   (not for "given")
#                  DATA: ORCHARD_DATA, by default Dataset/ next to the repo (pipeline_paths.py)
#   2. trees       run_all.sh (Phases 1-3 + validation) on every tree that needs it: no 04_tree.glb
#                  yet, or a tree cloud newer than it (Stage 0 rewrites a tree only when its points
#                  change), so an interrupted run carries on where it stopped
#   3. validate    validate_trees.py --plot <PLOT>   (applies reviews/<PLOT>.json)
#   4. package     04_package.py --usable-only -> packages/<PLOT>/TreePackages
#   5. export      05_export_clouds.py -> exports/<PLOT>/                       (not for "given")
#   6. checks      Blender work/<PLOT>/check_by_verdict.blend; Unity Assets/TreeChecks/<PLOT>/ (built
#                  in batch mode if the project is free, otherwise when Unity next opens it)
#
# Logs: work/<PLOT>/logs/. Environment: REDO=1 reruns every tree; DEBUG=1 keeps debug output
# (skeleton PNGs, 03_tree.blend, preview renders); FROM=<n> starts at step n (e.g. FROM=3);
# PY=<python> picks the interpreter (default: python from the active environment).
set -euo pipefail
cd "$(dirname "$0")/.."
P=${1:?usage: pipeline/run_plot.sh <PLOT>}
PY=${PY:-python}; export PY
LOGS=work/$P/logs
mkdir -p "$LOGS"
FROM=${FROM:-1}
step() { echo "[$(date +%H:%M:%S)] $P: $*"; }

if [[ $FROM -le 1 && $P != given ]]; then
  CLOUD=$($PY pipeline/pipeline_paths.py cloud "$P")
  if [[ ! -f $CLOUD ]]; then
    echo "no plot cloud at $CLOUD: put <PLOT>.laz in the data folder, or point ORCHARD_DATA at the folder that has it" >&2
    exit 1
  fi
  step "1 Stage 0 (log $LOGS/00_extract.log)"
  $PY -u pipeline/00_extract_trees.py "$CLOUD" "work/$P" --plot > "$LOGS/00_extract.log" 2>&1
  grep -E '^(tree ids|tree files|trees:|done)' "$LOGS/00_extract.log" | sed 's/^/    /'
fi
mapfile -t TREES < <($PY pipeline/pipeline_paths.py trees "$P")

if [[ $FROM -le 2 ]]; then
  TODO=()
  for T in "${TREES[@]}"; do
    D=$($PY pipeline/pipeline_paths.py dir "$T"); S=$($PY pipeline/pipeline_paths.py source "$T")
    if [[ ${REDO:-0} == 1 || ! -f $D/04_tree.glb || $S -nt $D/04_tree.glb ]]; then TODO+=("$T"); fi
  done
  step "2 trees: ${#TODO[@]} of ${#TREES[@]} to (re)build (log $LOGS/trees.log)"
  if [[ ${#TODO[@]} -gt 0 ]]; then
    pipeline/run_all.sh "${TODO[@]}" >> "$LOGS/trees.log" 2>&1
    if grep -qE 'Traceback|Error:' "$LOGS/trees.log"; then echo "    errors in $LOGS/trees.log"; fi
  fi
fi

if [[ $FROM -le 3 ]]; then
  step "3 validate (log $LOGS/validate.log)"
  $PY pipeline/validate_trees.py --plot "$P" > "$LOGS/validate.log"
  awk 'NR>1{print $2}' "$LOGS/validate.log" | sort | uniq -c | tr '\n' ' ' | sed 's/^/    /'; echo
fi

if [[ $FROM -le 4 ]]; then
  step "4 package usable trees"
  $PY pipeline/04_package.py "${TREES[@]}" --usable-only --out "packages/$P/TreePackages" > "$LOGS/package.log" 2>&1
  tail -1 "$LOGS/package.log" | sed 's/^/    /'
fi

if [[ $FROM -le 5 && $P != given ]]; then
  step "5 export clouds"
  $PY pipeline/05_export_clouds.py "$P" > "$LOGS/export.log" 2>&1
  tail -1 "$LOGS/export.log" | sed 's/^/    /'
fi

if [[ $FROM -le 6 ]]; then
  step "6 check scenes"
  COLS=$(( ${#TREES[@]} > 60 ? 10 : 6 ))
  blender -b --factory-startup --python pipeline/make_check_scene.py -- "work/$P/check_by_verdict.blend" \
    "${TREES[@]}" --cols $COLS --by-verdict > "$LOGS/check_blender.log" 2>&1
  grep '^saved' "$LOGS/check_blender.log" | sed 's/^/    /'
  $PY unity/unity_check_scene.py "$P" --build 2>&1 | grep -E '^(/|built|batch|Nothing|[A-Za-z0-9_]+: no )' | sed 's/^/    /'
fi
step "done"
