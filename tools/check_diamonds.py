"""Count 'diamonds': node pairs close in 3D but far apart along the tree (path re-joins).

Usage: python tools/check_diamonds.py <skeleton.json> [--near-m 0.06 --path-m 0.5]
"""
import argparse
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("skeleton")
ap.add_argument("--near-m", type=float, default=0.06)
ap.add_argument("--path-m", type=float, default=0.5)
args = ap.parse_args()

nodes = json.load(open(args.skeleton))["nodes"]
xyz = np.array([n["xyz"] for n in nodes])
parent = np.array([n["parent"] for n in nodes])
radius = np.array([n["radius"] for n in nodes])
c = np.where(parent >= 0)[0]
w = np.linalg.norm(xyz[c] - xyz[parent[c]], axis=1)
g = coo_matrix((w, (c, parent[c])), shape=(len(xyz),) * 2)
pairs = np.array(sorted(cKDTree(xyz).query_pairs(args.near_m)))
if len(pairs) == 0:
    print("close pairs: 0"); raise SystemExit
src = np.unique(pairs[:, 0])
dist = dijkstra(g, directed=False, indices=src, limit=args.path_m * 1.01)
row = {s: i for i, s in enumerate(src)}
path = np.array([dist[row[a], b] for a, b in pairs])
bad = pairs[path > args.path_m]
print(f"close pairs (<{args.near_m} m in 3D): {len(pairs)}, of which far along tree (>{args.path_m} m): {len(bad)}")
print(f"nodes involved: {len(np.unique(bad))}, median radius there {np.median(radius[np.unique(bad)]) if len(bad) else 0:.3f} m")
