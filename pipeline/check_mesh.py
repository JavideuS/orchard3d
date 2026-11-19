"""Continuity check of the final mesh: no flying pieces.

    python pipeline/check_mesh.py <tree_dir> [--mesh 04_tree.glb] [--gap-mm 5]

The mesh is built from many loose parts on purpose (the remeshed wood plus one tube per thin
twig, touching it), so loose parts by themselves are fine. A part is FLYING when nothing else
lies within --gap-mm of it: no vertex of any other part, and, going through the touching parts, it
is not connected to the largest connected group (the tree). Writes <tree_dir>/03_mesh_check.json:
    parts, flying_parts, flying_tris (and their share of the mesh), flying_max_gap_mm, and the
    centre and size of each flying part (for finding them in a viewer)
and prints one line. validate_trees.py reads it (flying_share) when it exists.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

GAP_MM = 20.0   # twig tubes start a few mm off the remeshed limb surface (smoothing shrinks it): not a break


def surface_points(V, T, tri_part, spacing):
    """Points over every triangle (vertices, plus barycentric samples about `spacing` apart on large
    triangles), each with its part id."""
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    longest = np.maximum.reduce([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)])
    k = np.clip(np.ceil(longest / spacing).astype(int), 1, 40)   # grid steps per triangle edge
    P, L = [V[T.ravel()]], [np.repeat(tri_part, 3)]
    for kk in np.unique(k[k > 1]):
        sel = np.where(k == kk)[0]
        uv = np.array([(i / kk, j / kk) for i in range(kk + 1) for j in range(kk + 1 - i)])
        pts = A[sel, None] + uv[None, :, 0, None] * (B[sel, None] - A[sel, None]) + uv[None, :, 1, None] * (C[sel, None] - A[sel, None])
        P.append(pts.reshape(-1, 3)); L.append(np.repeat(tri_part[sel], len(uv)))
    return np.vstack(P), np.concatenate(L)


def check(mesh_path, gap_mm=GAP_MM, with_parts=False):
    m = o3d.io.read_triangle_mesh(str(mesh_path))
    V = np.asarray(m.vertices); T = np.asarray(m.triangles)
    tri_part, _, _ = m.cluster_connected_triangles()
    tri_part = np.asarray(tri_part)
    n = int(tri_part.max()) + 1 if len(tri_part) else 0
    vpart = np.full(len(V), -1); vpart[T.ravel()] = np.repeat(tri_part, 3)
    used = vpart >= 0
    # parts that touch are linked. Compared on points spread over the SURFACE, not on vertices: twig
    # tubes have few vertices along their length (rings 5-10 cm apart), so two tubes that cross
    # mid-segment touch without any vertex near the other (that made touching twigs look "flying")
    Vu, Pu = surface_points(V, T, tri_part, gap_mm / 1000.0 / 2)
    pairs = cKDTree(Vu).query_pairs(gap_mm / 1000.0, output_type="ndarray")
    pairs = pairs[Pu[pairs[:, 0]] != Pu[pairs[:, 1]]]
    a, b = Pu[pairs[:, 0]], Pu[pairs[:, 1]]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    ncomp, comp = connected_components(g, directed=False)
    tris0 = np.bincount(tri_part, minlength=n)
    # the tree = the connected group holding the most triangles (not the lowest vertex: a speck can sit
    # lower than the trunk base, which made the whole tree "flying" on MIR2_T092)
    base = int(np.argmax(np.bincount(comp, weights=tris0)))
    base = int(np.where(comp == base)[0][0])
    tris = np.bincount(tri_part, minlength=n)
    flying = [p for p in range(n) if comp[p] != comp[base]]
    kd_main = cKDTree(Vu[np.isin(Pu, np.where(comp == comp[base])[0])])
    out = []
    for p in flying:
        pv = V[vpart == p]
        d = kd_main.query(Vu[Pu == p])[0].min()
        out.append({"part": int(p), "tris": int(tris[p]), "centre": [round(float(x), 3) for x in pv.mean(axis=0)],
                    "size_m": round(float(np.ptp(pv, axis=0).max()), 3), "gap_mm": round(float(d) * 1000, 1)})
    out.sort(key=lambda r: -r["tris"])
    if with_parts:                                            # for drawing: mesh, triangle -> part, flying part ids
        return m, tri_part, set(flying)
    return {"mesh": Path(mesh_path).name, "parts": n, "connected_groups": int(ncomp), "flying_parts": len(out),
            "flying_tris": int(sum(r["tris"] for r in out)),
            "flying_share": round(float(sum(r["tris"] for r in out)) / max(len(T), 1), 4),
            "flying_max_gap_mm": max((r["gap_mm"] for r in out), default=0.0), "gap_mm": gap_mm, "flying": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree_dir", type=Path)
    ap.add_argument("--mesh", default="04_tree.glb")
    ap.add_argument("--gap-mm", type=float, default=GAP_MM)
    args = ap.parse_args()
    r = check(args.tree_dir / args.mesh, args.gap_mm)
    (args.tree_dir / "03_mesh_check.json").write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ("parts", "flying_parts", "flying_tris", "flying_share", "flying_max_gap_mm")}))


if __name__ == "__main__":
    main()
