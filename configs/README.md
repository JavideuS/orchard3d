# configs/

Per-plot overrides for Stage 0 (`pipeline/00_extract_trees.py`), one `<PLOT>.json` per plot that needs them. Keys are the constant names at the top of that script; anything not listed keeps its default. A plot without a file uses the defaults (MIR1 has none).

```json
{
  "_note": "why this plot needs it",
  "TRUNK_MAX_WIDTH_M": 0.9
}
```

Keys starting with `_` are comments.
