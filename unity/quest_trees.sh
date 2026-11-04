#!/usr/bin/env bash
# Add pipeline trees to the simulator on a Quest WITHOUT replacing the team's trees.
#
#   unity/quest_trees.sh status            what is on the headset now
#   unity/quest_trees.sh push [DIR]        back up the headset manifest, merge our trees into it, copy them
#   unity/quest_trees.sh restore [BACKUP]  put the backed-up manifest back and remove our tree folders
#
# DIR defaults to packages/quest/TreePackages (built with: 04_package.py ... --id-prefix TP_
# --out packages/quest/TreePackages). Backups go to backups/quest/<timestamp>/.
# The app id comes from Player Settings; override with APP=... if it changes.
# Only files are copied: the bark shader/material are part of the app build, not of the packages.
set -euo pipefail
cd "$(dirname "$0")/.."

APP="${APP:-com.UnityTechnologies.com.unity.template.urpblank}"
REMOTE="/sdcard/Android/data/$APP/files/TreePackages"
OURS_DEFAULT="packages/quest/TreePackages"

need_device() {
  local n
  n=$(adb devices | awk 'NR>1 && $2=="device"' | wc -l)
  if [ "$n" -ne 1 ]; then
    echo "Need exactly one authorised headset (adb devices shows $n). Plug it in and accept 'Allow USB debugging'." >&2
    adb devices >&2
    exit 1
  fi
}

remote_exists() { adb shell "[ -e '$1' ] && echo yes || echo no" | tr -d '\r'; }

cmd="${1:-status}"
case "$cmd" in
  status)
    need_device
    echo "App folder: $REMOTE"
    if [ "$(remote_exists "$REMOTE")" = yes ]; then
      adb shell ls -la "$REMOTE"
      if [ "$(remote_exists "$REMOTE/tree_manifest.json")" = yes ]; then
        adb shell cat "$REMOTE/tree_manifest.json" | python3 -c 'import json,sys; m=json.load(sys.stdin); print("manifest trees:", [t.get("treeId") for t in m.get("trees", [])])'
      fi
    else
      echo "No TreePackages folder yet (has the app been started once? is APP=$APP right?)"
    fi
    ;;

  push)
    OURS="${2:-$OURS_DEFAULT}"
    [ -f "$OURS/tree_manifest.json" ] || { echo "No $OURS/tree_manifest.json (run 04_package.py with --out $OURS)" >&2; exit 1; }
    need_device
    [ "$(remote_exists "/sdcard/Android/data/$APP/files")" = yes ] || {
      echo "App files folder not found on the headset: start the app once (or check APP=$APP)." >&2; exit 1; }

    BK="backups/quest/$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$BK"
    if [ "$(remote_exists "$REMOTE/tree_manifest.json")" = yes ]; then
      adb pull "$REMOTE/tree_manifest.json" "$BK/tree_manifest.json" > /dev/null < /dev/null
      echo "Backed up the headset manifest -> $BK/tree_manifest.json"
    else
      echo '{"trees": []}' > "$BK/tree_manifest.json"
      echo "No manifest on the headset yet (backup records an empty one)"
    fi
    echo "$APP" > "$BK/app_id.txt"

    python3 - "$BK/tree_manifest.json" "$OURS/tree_manifest.json" "$BK/merged_manifest.json" "$BK/our_tree_ids.txt" <<'EOF'
import json, sys
theirs, ours, out, ids_out = sys.argv[1:]
m = json.load(open(theirs))
o = json.load(open(ours))
keep = [t for t in m.get("trees", []) if t["treeId"] not in {x["treeId"] for x in o["trees"]}]
clash = [t["treeId"] for t in m.get("trees", []) if t["treeId"] in {x["treeId"] for x in o["trees"]}]
m.setdefault("datasetName", o.get("datasetName"))
m.setdefault("coordinateFrame", o.get("coordinateFrame"))
m["trees"] = keep + o["trees"]
json.dump(m, open(out, "w"), indent=2)
open(ids_out, "w").write("\n".join(x["treeId"] for x in o["trees"]) + "\n")
print(f"Merged manifest: {len(keep)} existing + {len(o['trees'])} ours = {len(m['trees'])} trees"
      + (f" (replaced earlier copies of ours: {clash})" if clash else ""))
EOF

    # Quest (Android 12+) refuses `adb push <folder>` into another app's data folder
    # ("remote secure_mkdirs failed: Operation not permitted"), but a shell mkdir plus
    # single-file pushes work. chmod so the app can also write its pointcloud.ply / metadata.json.
    # (adb reads stdin, so it must never run inside a `while read` loop: use an array)
    adb shell mkdir -p "$REMOTE" < /dev/null
    mapfile -t IDS < "$BK/our_tree_ids.txt"
    for id in "${IDS[@]}"; do
      [ -n "$id" ] || continue
      adb shell mkdir -p "$REMOTE/$id" < /dev/null
      for f in "$OURS/$id"/*; do
        adb push "$f" "$REMOTE/$id/$(basename "$f")" > /dev/null < /dev/null
      done
      adb shell chmod -R a+rwX "$REMOTE/$id" < /dev/null
      n_local=$(ls "$OURS/$id" | wc -l)
      n_remote=$(adb shell ls "$REMOTE/$id" < /dev/null | tr -d '\r' | grep -c .)
      [ "$n_remote" -ge "$n_local" ] || { echo "Copy of $id incomplete ($n_remote/$n_local files); manifest NOT switched." >&2; exit 1; }
      echo "  copied $id ($n_local files)"
    done
    # only now switch the manifest, so a failed copy never leaves entries pointing at missing files
    adb push "$BK/merged_manifest.json" "$REMOTE/tree_manifest.json" > /dev/null
    echo "Done. Restart the app on the headset. Undo with: unity/quest_trees.sh restore $BK"
    ;;

  restore)
    BK="${2:-$(ls -d backups/quest/*/ 2>/dev/null | sort | tail -1)}"
    BK="${BK%/}"
    [ -n "$BK" ] && [ -f "$BK/tree_manifest.json" ] || { echo "No backup found (backups/quest/<timestamp>/)" >&2; exit 1; }
    need_device
    if [ -f "$BK/app_id.txt" ]; then APP=$(cat "$BK/app_id.txt"); REMOTE="/sdcard/Android/data/$APP/files/TreePackages"; fi
    # restore their manifest, and drop any of our entries it may contain (if the backup was
    # taken after an earlier push)
    python3 - "$BK/tree_manifest.json" "$BK/our_tree_ids.txt" "$BK/restored_manifest.json" <<'EOF2'
import json, sys
m = json.load(open(sys.argv[1]))
ours = set(open(sys.argv[2]).read().split()) if len(sys.argv) > 2 else set()
ours |= {t["treeId"] for t in m.get("trees", []) if t["treeId"].startswith("TP_")}
m["trees"] = [t for t in m.get("trees", []) if t["treeId"] not in ours]
json.dump(m, open(sys.argv[3], "w"), indent=2)
print(f"Restoring manifest with {len(m['trees'])} trees")
EOF2
    adb push "$BK/restored_manifest.json" "$REMOTE/tree_manifest.json" > /dev/null < /dev/null
    echo "Restored the manifest from $BK"
    if [ -f "$BK/our_tree_ids.txt" ]; then
      mapfile -t IDS < "$BK/our_tree_ids.txt"
      for id in "${IDS[@]}"; do
        case "$id" in */*|..*|"") continue ;; esac   # only plain folder names
        adb shell rm -rf "$REMOTE/$id" < /dev/null
        echo "  removed $id"
      done
    fi
    echo "Done. Restart the app on the headset."
    ;;

  *)
    sed -n '2,12p' "$0"; exit 1 ;;
esac
