"""Score the crotch / scaffold rules against the hand labels (reviews/crotch_labels.json).

    python evaluation/eval_labels.py [--recompute] [--tune] [--hybrid] [--since 2026-11-19]

Labels come from evaluation/label_crotch.py (crotch_m = the low end of the drawn line; n_scaffolds =
primary limbs; near_split = a primary limb forks again just above). Rejected trees and trees
without a height are left out.

Per labelled tree it caches (work/labels_eval/cache.pkl, --recompute to rebuild) the slices of
crotch_rule.cloud_crotch (deduplicated cloud), the separation height and the skeleton, so the
rules can be re-scored in seconds:
  fork      06_qsm's first major fork on our skeleton
  split     cloud separation (upper limit)
  widen     cloud widening onset (lower limit), WIDEN_FACTOR as in crotch_rule.py
  rule      crotch_rule.crotch_rule: widen - WIDEN_OFFSET_M, unless that lies more than
            FALSE_SPLIT_M below the fork (a false split on a sparse scan): then fork - FORK_BIAS_M
--tune grid-searches the rule's four parameters, leave-one-plot-out: for each plot the
parameters are chosen on the OTHER plots and scored on it, so the score is not fitted to the
trees it is reported on. It prints the cross-validated error and the parameters chosen on all
plots (to copy into crotch_rule.py).
Scaffolds: 06_qsm.label counts limbs crossing the crotch-zone top (crotch + CROTCH_ZONE_DIAMETERS
trunk diameters); scored with the label's own crotch (counting rule alone) and with the rule's.
"""
import argparse
import importlib.util
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from pipeline_paths import WORK, tree_dir  # noqa: E402

LABELS = ROOT / "reviews" / "crotch_labels.json"
CACHE = WORK / "labels_eval" / "cache.pkl"   # a variant (ORCHARD_WORK) keeps its own


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / file)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


import crotch_rule as br  # noqa: E402
qsm = load("qsm", "06_qsm.py")


def plot_of(t):
    return t.split("_")[0] if "_T" in t else "given"


def build_cache(since=None):
    labels = json.loads(LABELS.read_text())
    if since:                                                # only labels made under the written definitions
        labels = {t: l for t, l in labels.items() if l.get("date", "") >= since}
    out = {}
    for t, l in sorted(labels.items()):
        if l.get("reject") or l.get("crotch_m") is None:
            continue
        w = tree_dir(t)
        cloud = np.asarray(o3d.io.read_point_cloud(str(w / "01_clean.ply")).points)
        sk = json.loads((w / "02_skeleton.json").read_text())
        root = next(n for n in sk["nodes"] if n["parent"] < 0)
        got = {}
        orig = br._widening

        def spy(slices, z0, split_z, centres, log):
            got.update(slices=slices, z0=z0, split_z=split_z, centres=centres)
            return orig(slices, z0, split_z, centres, log)
        br._widening = spy
        try:
            br.cloud_crotch(cloud, np.asarray(root["xyz"][:2], float))
        finally:
            br._widening = orig
        _, _, _, info = qsm.label(sk)
        out[t] = {"plot": plot_of(t), "label": l["crotch_m"], "label_high": l.get("crotch_high_m"),
                  "unsure": bool(l.get("unsure")), "n_scaffolds": l.get("n_scaffolds"),
                  "near_split": bool(l.get("near_split")), "fork": info["major_fork_m"], "sk": sk, **got}
        print("cached", t, flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(out))
    return out


def widen_of(c, factor):
    if "slices" not in c:
        return None
    old = br.WIDEN_FACTOR
    br.WIDEN_FACTOR = factor
    try:
        res, _, _ = br._widening(c["slices"], c["z0"], c["split_z"], c["centres"], [])
    finally:
        br.WIDEN_FACTOR = old
    return res["widen_m"]


def table(cache, p):
    rows = []
    for t, c in cache.items():
        w = widen_of(c, p["WIDEN_FACTOR"])
        rows.append({"tree": t, "plot": c["plot"], "label": c["label"], "unsure": c["unsure"], "fork": c["fork"],
                     "split": c.get("split_z"), "widen": w,
                     "rule": br.crotch_rule(c["fork"], None if w is None else {"widen_m": w, "split_m": c["split_z"]}, p)})
    return pd.DataFrame(rows)


def scores(d, cols=("fork", "split", "widen", "rule")):
    out = []
    for c in cols:
        e = (d[c] - d.label)
        out.append({"estimate": c, "n": int(e.notna().sum()), "bias_m": e.mean(), "MAE_m": e.abs().mean(),
                    "median_abs_m": e.abs().median(), "within_10cm": (e.abs() <= 0.10).mean(),
                    "within_20cm": (e.abs() <= 0.20).mean(),
                    **{f"MAE_{k}": e[d["plot"] == k].abs().mean() for k in sorted(d["plot"].unique())}})
    return pd.DataFrame(out).round(3)


GRID = {"WIDEN_FACTOR": [1.3, 1.4, 1.5, 1.6, 1.8, 2.0], "WIDEN_OFFSET_M": [0.0, 0.025, 0.05, 0.075, 0.10],
        "FALSE_SPLIT_M": [0.25, 0.3, 0.4, 0.5, 0.6, 9.0], "FORK_BIAS_M": [0.1, 0.15, 0.2, 0.25]}


def tune(cache):
    """Leave-one-plot-out grid search of the rule parameters."""
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    widths = {f: {t: widen_of(c, f) for t, c in cache.items()} for f in GRID["WIDEN_FACTOR"]}
    err = np.zeros((len(combos), len(cache)))
    trees = list(cache)
    for k, p in enumerate(combos):
        for j, t in enumerate(trees):
            c = cache[t]; w = widths[p["WIDEN_FACTOR"]][t]
            est = br.crotch_rule(c["fork"], None if w is None else {"widen_m": w, "split_m": c["split_z"]}, p)
            err[k, j] = abs(est - c["label"])
    plots = np.array([cache[t]["plot"] for t in trees])
    cv = np.full(len(trees), np.nan); chosen = {}
    for pl in sorted(set(plots)):
        tr = plots != pl
        best = int(np.argmin(err[:, tr].mean(axis=1)))
        cv[~tr] = err[best, ~tr]; chosen[pl] = combos[best]
    best_all = combos[int(np.argmin(err.mean(axis=1)))]
    return cv, plots, chosen, best_all


def scaffold_scores(cache, crotch_of, zone_values=(0.0, 0.25, 0.5, 1.0)):
    rows = []
    old = qsm.CROTCH_ZONE_DIAMETERS
    try:
        for zd in zone_values:
            qsm.CROTCH_ZONE_DIAMETERS = zd
            for t, c in cache.items():
                if c["n_scaffolds"] is None:
                    continue
                _, _, _, info = qsm.label(c["sk"], crotch_m=crotch_of(t, c))
                rows.append({"zone_diam": zd, "tree": t, "plot": c["plot"], "label": c["n_scaffolds"],
                             "near_split": c["near_split"], "pred": len(info["scaffolds"])})
    finally:
        qsm.CROTCH_ZONE_DIAMETERS = old
    d = pd.DataFrame(rows)
    s = d.assign(ok=d.pred == d.label, over=d.pred > d.label, under=d.pred < d.label).groupby("zone_diam").agg(
        n=("ok", "size"), exact=("ok", "mean"), over=("over", "mean"), under=("under", "mean"))
    near = d[d.near_split].assign(ok=lambda x: x.pred == x.label).groupby("zone_diam").ok.mean().rename("exact_near_split")
    return s.join(near).round(2), d


def primary_count(sk, ztop, share=0.10):
    """Primary limbs: walk the main path (largest subtree) from the base; every side child carrying
    >= share of the wood counts, until the path passes ztop; the main continuation counts as one."""
    xyz = np.array([n["xyz"] for n in sk["nodes"]]); par = np.array([n["parent"] for n in sk["nodes"]])
    kids = qsm._children(par); root = int(np.where(par < 0)[0][0])
    sub = qsm._subtree_len(xyz, par, kids, root); tot = sub[root]
    big = lambda c, p: (sub[c] + np.linalg.norm(xyz[c] - xyz[p])) / tot >= share   # noqa: E731
    cur, n, main = root, 0, None
    while kids[cur]:
        ks = sorted(kids[cur], key=lambda c: -sub[c]); main = ks[0]
        n += sum(big(c, cur) for c in ks[1:])
        if xyz[main][2] > ztop:
            break
        cur = main
    return n + (1 if main is not None and big(main, cur) else 0)


def hybrid_scaffolds(cache):
    """Scaffold counts on the hybrid (work/hybrid/<tree>/) vs ours, for labelled trees that have one."""
    rows = []
    for t, c in cache.items():
        h = ROOT / "work" / "hybrid" / t
        if c["n_scaffolds"] is None or not (h / "06_qsm_graph.json").exists():
            continue
        hg = json.loads((h / "06_qsm_graph.json").read_text()); hs = json.loads((h / "hybrid_skeleton.json").read_text())
        og = json.loads((tree_dir(t) / "06_qsm_graph.json").read_text())
        r = {"tree": t, "plot": c["plot"], "label": c["n_scaffolds"], "near_split": c["near_split"],
             "ours_zone": og["n_scaffolds"], "hybrid_zone": hg["n_scaffolds"]}
        _, _, _, oi = qsm.label(c["sk"])
        r["ours_primary"] = primary_count(c["sk"], oi["major_fork_m"] + 0.25 * 2 * oi["trunk_radius_at_top_m"])
        for k in (0.0, 0.25, 0.5):
            r[f"hybrid_primary_{k}"] = primary_count(hs, hg["crotch_height_m"] + k * 2 * hg["trunk_radius_at_top_m"])
        rows.append(r)
    d = pd.DataFrame(rows)
    if d.empty:
        return d, d
    cols = [x for x in d.columns if x.startswith(("ours_", "hybrid_"))]
    s = pd.DataFrame({cname: {"exact": (d[cname] == d.label).mean(), "over": (d[cname] > d.label).mean(),
                              "under": (d[cname] < d.label).mean(),
                              "exact_near_split": (d[d.near_split][cname] == d[d.near_split].label).mean()}
                      for cname in cols}).T.round(2)
    return s, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--since", help="only labels dated on/after this day (YYYY-MM-DD), e.g. 2026-11-19 = the "
                                    "written definitions in reviews/README.md; implies --recompute")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--hybrid", action="store_true", help="also score scaffold counts on work/hybrid/<tree>/")
    args = ap.parse_args()
    cache = (build_cache(args.since) if args.recompute or args.since or not CACHE.exists()
             else pickle.loads(CACHE.read_bytes()))
    pd.set_option("display.width", 250)
    p = br.CROTCH_RULE_PARAMS
    print(f"{len(cache)} labelled trees; current rule parameters {p}\n")
    d = table(cache, p)
    print("crotch estimate - label (m), current parameters:")
    print(scores(d).to_string(index=False))
    rng = (d.label >= d.widen - p["WIDEN_OFFSET_M"] - 0.05) & (d.label <= d.split + 0.05)
    print(f"\nlabel inside [widen - offset, split] (+-5 cm): {int(rng.sum())}/{len(d)}")
    if args.tune:
        cv, plots, chosen, best_all = tune(cache)
        print("\nleave-one-plot-out (parameters chosen on the other plots):")
        for pl in sorted(chosen):
            e = cv[plots == pl]
            print(f"  {pl:6s} n={len(e):2d}  MAE {e.mean():.3f}  within 10 cm {100 * (e <= 0.10).mean():3.0f}%  "
                  f"within 20 cm {100 * (e <= 0.20).mean():3.0f}%   chosen {chosen[pl]}")
        print(f"  ALL    n={len(cv):2d}  MAE {cv.mean():.3f}  within 10 cm {100 * (cv <= 0.10).mean():3.0f}%  "
              f"within 20 cm {100 * (cv <= 0.20).mean():3.0f}%")
        print(f"parameters chosen on all plots: {best_all}")
        d2 = table(cache, best_all)
        print(scores(d2, ("rule",)).to_string(index=False))
    print("\nscaffold count vs label, by crotch-zone depth (in trunk diameters):")
    s1, _ = scaffold_scores(cache, lambda t, c: c["label"])
    print(" with the LABEL's crotch (counting rule alone):"); print(s1.to_string())
    rule_of = dict(zip(d.tree, d.rule))
    s2, dd = scaffold_scores(cache, lambda t, c: rule_of[t])
    print(" with the RULE's crotch:"); print(s2.to_string())
    if args.hybrid:
        s3, dh = hybrid_scaffolds(cache)
        print(f"\nscaffolds on the hybrid vs ours ({len(dh)} labelled trees with a hybrid):")
        print(s3.to_string())
        if len(dh):
            dh.to_csv(WORK / "labels_eval" / "scaffold_hybrid.csv", index=False)
    out = WORK / "labels_eval"
    d.to_csv(out / "crotch_estimates.csv", index=False); dd.to_csv(out / "scaffold_counts.csv", index=False)
    print(f"\ntables: {out}/crotch_estimates.csv, scaffold_counts.csv")


if __name__ == "__main__":
    main()
