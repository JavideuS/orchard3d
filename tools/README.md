# tools/

Development checks. None of them is needed to run the pipeline.

| File | What it checks |
|---|---|
| `regression_check.py snapshot\|compare` | Reruns must give byte-identical files: snapshot the tree folders, change code, rerun, compare (stage 1-3 files, validation and stage 7; defaults to the 6 hand-cut trees) |
| `check_extraction.py [PLOT]` | Stage 0 against the hand-cut trees: recall and precision per tree, point by point |
| `export_work.py` | A lean copy of `work/` for sharing (the files a reader needs, no debug output) |

Typical use before committing a change to a stage:

```bash
python tools/regression_check.py snapshot --dir backups/regression/before
# ... change code, rerun pipeline/run_all.sh on the trees ...
python tools/regression_check.py compare --dir backups/regression/before
```
