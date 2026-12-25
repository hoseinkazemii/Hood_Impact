"""Accuracy of Deviator's ID-free change-node detector on the hood and every B1/B3/B4 campaign design.

Datasets:
  hood   the 72 local edits of design 6 (Data/HoodImpact_LocalEdits): design 6's inner panel
         with the generator's dz added (design_changes/N<n>_changed_nodes.csv)
  B1-B4  every design of the campaign plan (data_generation/benchmarks/plan), rebuilt with
         the generator and checked against the plan's checksum
Each design is compared with its base by detect_edit (deviator.models.change_detection), which
sees only the two boundaries (node order shuffled). Node IDs are used here only to build the
designs and to score the result.

Truth is geometric, with the detector's own floor (1e-3 x the base's median boundary edge:
hood 0.01 mm, B1 0.69 um, B3 0.75 um, B4 0.5 um):
  reference side  base boundary nodes off the edited boundary by >= floor: geometry removed or moved
  edited side     edited boundary nodes off the base boundary: geometry added or moved
It is also scored against the generator's own change nodes ("tokens": the boundary nodes the
generator moved). Some of those only slide along a boundary that did not change; without node
IDs they are invisible, so token recall counts them as misses while geometric recall does not.

Conditions:
  morph                   the design as in the dataset (same mesh as the base, nodes shuffled)
  remesh_cad              the edited boundary re-discretized at ~1.4x the base cell size on a
                          smooth stand-in for the CAD shape (B1-B4: spline resample at 1.37x;
                          hood: gmsh remesh at 14 mm projected onto a butterfly subdivision)
  remesh_cad + 1% noise   plus Gaussian noise along the normal, sigma = 1% of the base cell size
No-edit pairs (base vs its own remesh_cad, with 0/1/3% noise) count false flags.

Detectors: "new" (relative floor + support across the sides, the default) and "previous"
(floor 0.01 mm, no support), on the same designs and truth.

  python evaluate_change_detection.py [--parts hood,B1,B3,B4] [--splits ...] [--limit N] [--workers 16]

Writes runs/change_detection/<stamp>/: per_design.csv, summary.csv (by split), overall.csv
(splits pooled), no_edit.csv, failures.txt. Needs gmsh and pyvista for the hood's remesh.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from deviator.data.abaqus import INNER_PANEL_ELSET, Deck
from deviator.models.change_detection import Surface, detect_edit, deviation_floor, mesh_boundary, triangulate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "data_generation" / "benchmarks"))
import campaign as C  # noqa: E402
from common import CHANGE_TOL_MM  # noqa: E402

PARTS = ("hood", "B1", "B3", "B4")
DETECTORS = {"new": {}, "previous": {"floor_mm": 0.01, "support_cells": 0.0}}
TESTS = (("morph", 0.0), ("remesh_cad", 0.0), ("remesh_cad", 0.01))
NO_EDIT_NOISE = (0.0, 0.01, 0.03)
SPLIT_ORDER = ("all", "train", "val", "test", "ood_combo", "ood_extent", "siblings")
HOOD_DATA = ROOT / "Data" / "HoodImpact_LocalEdits"
HOOD_REMESH_RATIO = 1.4  # x the hood's 10 mm cells: 14 mm
RESAMPLE = 1.37          # benchmarks: new boundary spacing / base spacing, so no node lands on an old one
CORNER_DEG = 30.0        # 2D resampling keeps nodes with a sharper turn (a remesher keeps corners)
FEATURE_ANGLE_DEG = 20.0  # gmsh patch split; at 40 degrees the hood's main panel fails to mesh
_STATE = {}


# ---- the hood: design 6's inner panel, its CAD stand-in and remesh -------------------------------
def load_reference(deck_path):
    """(node IDs, {ID: row}, (N, 3) points, faces as row tuples) of design 6's inner panel."""
    deck = Deck(str(deck_path))
    elements = [deck.elems[e] for e in deck.elsets[INNER_PANEL_ELSET]]
    ids = np.array(sorted({n for e in elements for n in e}), dtype=np.int64)
    row = {int(n): i for i, n in enumerate(ids)}
    faces = [tuple(row[n] for n in e) for e in elements]
    points = np.array([deck.nodes[int(n)] for n in ids], dtype=np.float64)
    return ids, row, points, faces


def butterfly(points, faces, flat=None):
    """(points, triangles, flat) of one interpolating butterfly subdivision step.

    Butterfly rings next to sharp bends, which a CAD surface does not do, so the new
    point of every edge whose stencil touches a sharp edge (dihedral > the feature
    angle) or the boundary stays at the flat midpoint. ``flat`` = (new point index,
    edge ends) from design 6; pass it back for an edited design so both use one
    feature set.
    """
    import pyvista as pv

    triangles = triangulate(faces)
    mesh = pv.PolyData(points, np.hstack((np.full((len(triangles), 1), 3), triangles)).ravel())
    fine = mesh.subdivide(1, subfilter="butterfly")
    fine_points = np.asarray(fine.points, dtype=np.float64)
    if not np.allclose(fine_points[:len(points)], points, atol=1e-6):
        raise RuntimeError("Butterfly output does not start with the input points")
    if flat is None:
        surface = Surface(points, [tuple(t) for t in triangles])
        edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
        owner = np.tile(np.arange(len(triangles)), 3)
        edges = np.sort(edges, axis=1)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges, owner = edges[order], owner[order]
        unique, start, count = np.unique(edges, axis=0, return_index=True, return_counts=True)
        sharp_node = np.zeros(len(points), bool)
        for (a, b), s, c in zip(unique, start, count):
            if c != 2 or abs(surface.normals[owner[s]] @ surface.normals[owner[s + 1]]) < math.cos(
                    math.radians(FEATURE_ANGLE_DEG)):
                sharp_node[[a, b]] = True
        # Stencil reach: the edge's ends and the far corners of its two triangles.
        far = {}
        for t in triangles:
            for i in range(3):
                key = tuple(sorted((t[i], t[(i + 1) % 3])))
                far.setdefault(key, []).append(t[(i + 2) % 3])
        near_sharp = np.array([sharp_node[a] or sharp_node[b] or sharp_node[far[(a, b)]].any()
                               for a, b in unique])
        # Linear subdivision numbers its new points like butterfly does and puts each
        # exactly at its edge's midpoint: match edges to new points through it.
        linear = mesh.subdivide(1, subfilter="linear")
        if not np.array_equal(linear.faces, fine.faces):
            raise RuntimeError("Linear and butterfly subdivision number their points differently")
        midpoints = 0.5 * (points[unique[:, 0]] + points[unique[:, 1]])
        gap, index = cKDTree(np.asarray(linear.points, dtype=np.float64)[len(points):]).query(midpoints)
        if gap.max() > 1e-3 or len(np.unique(index)) != len(index):  # VTK keeps float32 points
            raise RuntimeError("Could not match subdivision points to their edges")
        flat = (index[near_sharp] + len(points), unique[near_sharp])
    new_index, ends = flat
    fine_points[new_index] = 0.5 * (points[ends[:, 0]] + points[ends[:, 1]])
    return fine_points, fine.faces.reshape(-1, 4)[:, 1:].copy(), flat


def ground_truth(changes_dir, design, row, points):
    """(rows, dz) of design N<design> from the generator's csv, checked against the deck."""
    table = pd.read_csv(Path(changes_dir) / f"N{design}_changed_nodes.csv")
    rows = np.array([row[int(n)] for n in table["label"]], dtype=np.int64)
    error = np.abs(points[rows] - table[["x", "y", "z_design6"]].to_numpy(np.float64)).max()
    if error > 0.05:
        raise ValueError(f"N{design}: csv base coordinates differ from design 6 by {error:.3g} mm")
    return rows, table["dz"].to_numpy(np.float64)


REMESH_ANGLES_DEG = (FEATURE_ANGLE_DEG, 22.0, 18.0, 25.0, 15.0)  # gmsh retries; see remesh()


def remesh(points, faces, size_mm):
    """Independent quad-dominant gmsh remesh: (points, faces, patch angle used).

    gmsh's discrete reparametrization occasionally fails on a patch layout
    ("Wrong topology of boundary mesh") or leaves a patch unmeshed; the next patch
    angle in REMESH_ANGLES_DEG is tried then.
    """
    errors = []
    for angle in REMESH_ANGLES_DEG:
        try:
            return (*_remesh_once(points, faces, size_mm, angle), angle)
        except Exception as error:  # gmsh raises plain Exception
            errors.append(f"{angle:g} deg: {error}")
    raise RuntimeError("gmsh could not remesh at any patch angle: " + "; ".join(errors))


def _remesh_once(points, faces, size_mm, angle_deg):
    import gmsh

    triangles = triangulate(faces)
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("edited")
        entity = gmsh.model.addDiscreteEntity(2)
        gmsh.model.mesh.addNodes(2, entity, list(range(1, len(points) + 1)), points.ravel().tolist())
        gmsh.model.mesh.addElementsByType(entity, 2, [], (triangles + 1).ravel().tolist())
        gmsh.model.mesh.classifySurfaces(math.radians(angle_deg), True, True, math.pi)
        gmsh.model.mesh.createGeometry()
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.8 * size_mm)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size_mm)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.model.mesh.generate(2)
        empty = [tag for _, tag in gmsh.model.getEntities(2)
                 if not sum(len(n) for n in gmsh.model.mesh.getElements(2, tag)[2])]
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        types, _, element_nodes = gmsh.model.mesh.getElements(2)
    finally:
        gmsh.finalize()
    if empty:
        raise RuntimeError(f"gmsh left surfaces {empty} unmeshed")
    tags = np.asarray(tags, dtype=np.int64)
    lookup = np.full(tags.max() + 1, -1, dtype=np.int64)
    lookup[tags] = np.arange(len(tags))
    blocks = [lookup[np.asarray(nodes, dtype=np.int64)].reshape(-1, {2: 3, 3: 4}[int(kind)])
              for kind, nodes in zip(types, element_nodes)]
    used = np.unique(np.concatenate([b.ravel() for b in blocks]))
    compact = np.full(len(tags), -1, dtype=np.int64)
    compact[used] = np.arange(len(used))
    new_points = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)[used]
    new_faces = [tuple(f) for b in blocks for f in compact[b].tolist()]
    return new_points, new_faces


# ---- the benchmarks: 2D boundaries resampled on a spline ----------------------------------------
def loops(surface: Surface):
    """Closed node loops of a curve boundary (every node has two segments)."""
    neighbours = [[] for _ in surface.points]
    for a, b in surface.cells:
        neighbours[a].append(b)
        neighbours[b].append(a)
    if any(len(n) != 2 for n in neighbours):
        raise ValueError("2D boundary is not a set of closed loops")
    seen, out = np.zeros(len(surface.points), bool), []
    for start in range(len(surface.points)):
        if seen[start]:
            continue
        loop, previous, node = [start], -1, start
        seen[start] = True
        while True:
            nxt = neighbours[node][0] if neighbours[node][0] != previous else neighbours[node][1]
            if nxt == start:
                break
            loop.append(nxt)
            seen[nxt] = True
            previous, node = node, nxt
        out.append(np.array(loop))
    return out


def resample_curve(surface: Surface, spacing, smooth):
    """New closed-loop boundary through the same shape: corners kept, runs between them
    resampled at ``spacing`` (linear along the polyline, or a cubic spline if smooth)."""
    points, faces = [], []
    for loop in loops(surface):
        p = surface.points[loop, :2]
        before, after = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
        cosine = np.einsum("ij,ij->i", before, after) / (np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1))
        corner = np.flatnonzero(np.arccos(np.clip(cosine, -1, 1)) > math.radians(CORNER_DEG))
        if len(corner) == 0:
            runs = [np.append(np.arange(len(p)), 0)]  # one closed smooth run
        else:
            runs = [np.arange(c, (corner[(k + 1) % len(corner)] - c) % len(p) + c + 1) % len(p)
                    if len(corner) > 1 else np.append(np.arange(c, c + len(p)) % len(p), c)
                    for k, c in enumerate(corner)]
        start = len(points)
        for run in runs:
            q = p[run]
            arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))))
            count = max(int(round(arc[-1] / spacing)), 1)
            # Interior samples offset by half a step: none falls on an old node.
            s = (np.arange(count) + 0.5) * arc[-1] / count
            if smooth and len(q) >= 4:
                closed = len(corner) == 0
                spline = CubicSpline(arc, q, bc_type="periodic" if closed else "not-a-knot")
                new = spline(s)
            else:
                new = np.column_stack([np.interp(s, arc, q[:, i]) for i in range(2)])
            if len(corner):
                points.append(q[0])  # the corner itself
            points.extend(new)
        n = len(points) - start
        faces.extend((start + i, start + (i + 1) % n) for i in range(n))
    return Surface(np.array(points), faces)


# ---- shared: shuffling, noise, transfer and scoring ---------------------------------------------
def shuffle_surface(surface: Surface, rng):
    """Same boundary with node order and cell order permuted; returns (Surface, perm)."""
    perm = rng.permutation(len(surface.points))
    inverse = np.empty_like(perm)
    inverse[perm] = np.arange(len(perm))
    faces = [tuple(inverse[list(f)]) for f in surface.faces]
    faces = [faces[i] for i in rng.permutation(len(faces))]
    return Surface(surface.points[perm], faces), perm


def normals_at_nodes(surface: Surface):
    normals = np.zeros_like(surface.points)
    for corner in range(surface.cells.shape[1]):
        normals[surface.cells[:, corner]] = surface.normals
    return normals


def interpolate(surface: Surface, values, query):
    """Node ``values`` of ``surface`` at the closest points to ``query`` (barycentric)."""
    closest, triangle = surface.closest(query)
    corners = surface.points[surface.triangles[triangle]]
    v0, v1, v2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], closest - corners[:, 0]
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    determinant = d00 * d11 - d01 * d01
    determinant = np.where(np.abs(determinant) > 0, determinant, 1.0)
    b = (d11 * d20 - d01 * d21) / determinant
    c = (d00 * d21 - d01 * d20) / determinant
    weights = np.clip(np.stack((1 - b - c, b, c), axis=1), 0, 1)
    weights /= weights.sum(1, keepdims=True)
    return (weights * values[surface.triangles[triangle]]).sum(1)


def carry(surface: Surface, values, query):
    """Node ``values`` of ``surface`` at the closest points to ``query``: linear along a
    segment, barycentric in a triangle."""
    if surface.dim == 2:
        return interpolate(surface, values, query)
    closest, cell = surface.closest(query)
    a, b = surface.points[surface.cells[cell, 0]], surface.points[surface.cells[cell, 1]]
    t = np.clip(np.einsum("ij,ij->i", closest - a, b - a) / np.maximum(np.einsum("ij,ij->i", b - a, b - a), 1e-24),
                0, 1)
    return (1 - t) * values[surface.cells[cell, 0]] + t * values[surface.cells[cell, 1]]


def gap(nodes: Surface, other: Surface):
    return np.linalg.norm(nodes.points - other.closest(nodes.points)[0], axis=1)


def ring(mask, edges):
    out = mask.copy()
    out[edges[mask[edges[:, 0]], 1]] = True
    out[edges[mask[edges[:, 1]], 0]] = True
    return out


def score(pred, truth, deviation, edges, distance):
    tp, fp, fn = pred & truth, pred & ~truth, ~pred & truth
    far = fp & ~ring(truth, edges)
    energy = np.square(deviation)
    return {"n_true": int(truth.sum()), "n_pred": int(pred.sum()), "tp": int(tp.sum()), "fp": int(fp.sum()),
            "fn": int(fn.sum()), "fp_far": int(far.sum()),
            "fp_far_distance_max_mm": float(distance[far].max()) if far.any() else 0.0,
            "fn_deviation_max_mm": float(deviation[fn].max()) if fn.any() else 0.0,
            "energy_recall": float(energy[tp].sum() / energy[truth].sum()) if truth.any() else float("nan")}


# ---- evaluation -------------------------------------------------------------------------------


def state(key):
    """Base boundary and helpers of one dataset, built once per process."""
    if key in _STATE:
        return _STATE[key]
    if key == "hood":
        _, row, points, faces = load_reference(HOOD_DATA / "inp_files" / "HoodImpact_1.inp")
        reference = Surface(points, faces)
        cad_points, cad_triangles, flat = butterfly(points, faces)
        s = {"points": points, "faces": faces, "row": row, "cad_flat": flat,
             "cad": Surface(cad_points, cad_triangles), "on_boundary": np.ones(len(points), bool)}
    else:
        fam = C.family(key)
        base = np.asarray(fam.base_xyz, np.float64)
        reference, reference_nodes = mesh_boundary(base, fam.elements)
        on_boundary = np.zeros(len(base), bool)
        on_boundary[np.asarray(fam.boundary, int)] = True
        s = {"fam": fam, "base": base, "reference_nodes": reference_nodes, "on_boundary": on_boundary}
    cell = float(np.median(reference.element_size()[0]))
    s.update(reference=reference, edges=reference.edges(), cell=cell, floor=deviation_floor(reference),
             remesh=cell * (HOOD_REMESH_RATIO if key == "hood" else RESAMPLE))
    _STATE[key] = s
    return s


def noisy(surface, fraction, cell, rng):
    """Gaussian noise along the node normals, sigma = fraction x the base cell size."""
    if not fraction:
        return surface
    normals = normals_at_nodes(surface)
    return Surface(surface.points + fraction * cell * rng.standard_normal(len(surface.points))[:, None] * normals,
                   surface.faces)


def remesh_cad(key, s, edited_points):
    """The edited design re-discretized on a smooth stand-in for its CAD shape."""
    if key == "hood":
        new_points, new_faces, _ = remesh(edited_points, s["faces"], s["remesh"])
        cad_points, cad_triangles, _ = butterfly(edited_points, s["faces"], s["cad_flat"])
        return Surface(Surface(cad_points, cad_triangles).closest(new_points)[0], new_faces)
    edited, _ = mesh_boundary(edited_points, s["fam"].elements)
    return resample_curve(edited, s["remesh"], True)


def score_design(key, s, common, edited_points, tokens, move, rng):
    """Rows of one edited design: every condition x detector x side.

    edited_points: the edited mesh (same nodes as the base); tokens: (Nb,) generator change
    nodes per reference boundary node; move: (Nb, 3) their true displacement.
    """
    reference, floor = s["reference"], s["floor"]
    if key == "hood":
        edited = Surface(edited_points, s["faces"])
    else:
        edited, edited_nodes = mesh_boundary(edited_points, s["fam"].elements)
        if not np.array_equal(edited_nodes, s["reference_nodes"]):
            raise RuntimeError("boundary nodes differ from the base")
    deviation_reference = gap(reference, edited)   # base node -> edited boundary
    deviation_edited = gap(edited, reference)      # edited node -> base boundary
    truth_reference = deviation_reference >= floor
    common = {**common, "floor_mm": floor, "boundary_nodes": len(tokens), "tokens": int(tokens.sum()),
              "tokens_slid": int((tokens & (deviation_edited < floor)).sum()),
              "max_move_mm": float(np.linalg.norm(move, axis=1).max()),
              "max_deviation_mm": float(max(deviation_reference.max(), deviation_edited.max()))}
    moved = tokens & (np.linalg.norm(move, axis=1) >= floor)
    rows, cad = [], None
    for test, noise in TESTS:
        if test == "morph":
            candidate, dev_edited = edited, deviation_edited
        else:
            if cad is None:
                cad = remesh_cad(key, s, edited_points)
            candidate = noisy(cad, noise, s["cell"], rng)
            dev_edited = carry(edited, deviation_edited, cad.points)
        truth_edited = dev_edited >= floor
        shuffled, perm = shuffle_surface(candidate, rng)
        candidate_edges = perm[shuffled.edges()]
        name = test if not noise else f"{test} + {noise:.0%} noise"
        for detector, options in DETECTORS.items():
            on_reference, on_edited = detect_edit(reference, shuffled, **options)
            pred_edited, distance_edited, supported_edited = (np.zeros(len(perm), bool), np.zeros(len(perm)),
                                                              np.zeros(len(perm), bool))
            pred_edited[perm], distance_edited[perm] = on_edited.changed, on_edited.distance
            supported_edited[perm] = on_edited.supported
            head = {**common, "test": name, "detector": detector}
            ref_row = {**head, "side": "reference",
                       **score(on_reference.changed, truth_reference, deviation_reference, s["edges"],
                                     on_reference.distance),
                       "supported": int(on_reference.supported.sum()),
                       "supported_true": int((on_reference.supported & truth_reference).sum()),
                       "token_found": int((on_reference.changed & tokens).sum())}
            ed_row = {**head, "side": "edited",
                      **score(pred_edited, truth_edited, dev_edited, candidate_edges, distance_edited),
                      "supported": int(supported_edited.sum()),
                      "supported_true": int((supported_edited & truth_edited).sum())}
            if test == "morph":  # same nodes as the base: the generator's tokens can be scored directly
                ed_row["token_found"] = int((pred_edited & tokens).sum())
                ed_row["pred_not_token"] = int((pred_edited & ~tokens).sum())
                # Token vectors: the detector's offset vs the generator's displacement, base side.
                hit = on_reference.changed & moved
                if hit.any():
                    offset = on_reference.closest[hit] - reference.points[hit]
                    true = move[hit]
                    size = np.linalg.norm(offset, axis=1) * np.linalg.norm(true, axis=1)
                    ref_row["offset_ratio_median"] = float(np.median(np.linalg.norm(offset, axis=1)
                                                                     / np.linalg.norm(true, axis=1)))
                    ref_row["offset_cos_median"] = float(np.median(np.einsum("ij,ij->i", offset, true)
                                                                   / np.maximum(size, 1e-30)))
            rows += [ref_row, ed_row]
    return rows


def evaluate_benchmark_design(job):
    key, record = job
    s = state(key)
    rng = np.random.default_rng(zlib.crc32(f"{key}/{record['design']}".encode()))
    xyz = np.asarray(s["fam"].geometry(record["params"]), np.float64)
    checksum = C.checksum(key, xyz)
    if abs(checksum - record["checksum"]) > 1e-6 * max(1.0, record["checksum"]):
        raise RuntimeError(f"{key} {record['design']}: mesh differs from the plan")
    move = (xyz - s["base"])
    tokens_mesh = (np.linalg.norm(move, axis=1) > CHANGE_TOL_MM) & s["on_boundary"]
    common = {"benchmark": key, "split": record["split"], "design": record["design"], "edit": record["edit"],
              "n_features": record.get("n_features", 0),
              "tokens_off_boundary": int(tokens_mesh.sum() - tokens_mesh[s["reference_nodes"]].sum())}
    if "sibling" in record:
        common["sibling_level"] = record["sibling"]["level"]
    move3 = np.zeros((len(s["reference_nodes"]), 3))
    move3[:, :2] = move[s["reference_nodes"]]
    return score_design(key, s, common, xyz, tokens_mesh[s["reference_nodes"]], move3, rng)


def evaluate_hood_design(job):
    _, record = job
    s = state("hood")
    number = int(record["design"].lstrip("N"))
    rng = np.random.default_rng(zlib.crc32(f"hood/{record['design']}".encode()))
    rows, dz = ground_truth(HOOD_DATA / "design_changes", number, s["row"], s["points"])
    move = np.zeros((len(s["points"]), 3))
    move[rows, 2] = dz
    common = {"benchmark": "hood", "split": "all", "design": record["design"], "edit": record["edit"],
              "n_features": 1, "tokens_off_boundary": 0}
    return score_design("hood", s, common, s["points"] + move, move[:, 2] != 0, move, rng)


def evaluate(job):
    return evaluate_hood_design(job) if job[0] == "hood" else evaluate_benchmark_design(job)


def no_edit(key):
    """Base vs its own remesh_cad: every flag is false."""
    s = state(key)
    rng = np.random.default_rng(zlib.crc32(f"{key}/no-edit".encode()))
    base_points = s["points"] if key == "hood" else s["base"]
    cad = remesh_cad(key, s, base_points)
    out = []
    for noise in NO_EDIT_NOISE:
        candidate = noisy(cad, noise, s["cell"], rng)
        shuffled, _ = shuffle_surface(candidate, rng)
        for detector, options in DETECTORS.items():
            on_reference, on_edited = detect_edit(s["reference"], shuffled, **options)
            out.append({"benchmark": key, "test": f"base vs its own remesh_cad + {noise:.0%} noise",
                        "detector": detector, "reference_nodes": len(s["reference"].points),
                        "flagged_reference": int(on_reference.changed.sum()), "edited_nodes": len(shuffled.points),
                        "flagged_edited": int(on_edited.changed.sum()),
                        "supported": int(on_reference.supported.sum() + on_edited.supported.sum())})
    return out


def summarize(frame, keys):
    rows = []
    for key, g in frame.groupby(keys, sort=False):
        tp, fp, fn = g["tp"].sum(), g["fp"].sum(), g["fn"].sum()
        row = dict(zip(keys, key))
        row.update({"designs": len(g), "true_nodes_median": float(g["n_true"].median()),
                    "true_nodes_total": int(g["n_true"].sum()), "found_nodes_total": int(g["n_pred"].sum()),
                    "recall": tp / (tp + fn) if tp + fn else np.nan, "precision": tp / (tp + fp) if tp + fp else np.nan,
                    "precision_near": 1 - g["fp_far"].sum() / (tp + fp) if tp + fp else np.nan,
                    "designs_all_found_pct": 100 * float((g["fn"] == 0).mean()),
                    "designs_nothing_found_pct": 100 * float(((g["tp"] == 0) & (g["n_true"] > 0)).mean()),
                    "designs_no_false_flag_pct": 100 * float((g["fp"] == 0).mean()),
                    "design_recall_min": float((g["tp"] / g["n_true"].where(g["n_true"] > 0)).min()),
                    "missed_deviation_max_mm": float(g["fn_deviation_max_mm"].max()),
                    "far_false_flags": int(g["fp_far"].sum()), "energy_recall_min": float(g["energy_recall"].min()),
                    "supported_nodes": int(g["supported"].sum()), "supported_true": int(g["supported_true"].sum())})
        if g["token_found"].notna().any():
            row["tokens_total"] = int(g["tokens"].sum())
            row["token_recall"] = g["token_found"].sum() / g["tokens"].sum()
            row["tokens_slid_pct"] = 100 * g["tokens_slid"].sum() / g["tokens"].sum()
            if "pred_not_token" in g and g["pred_not_token"].notna().any():
                row["flagged_not_token"] = int(g["pred_not_token"].sum())
        if "offset_ratio_median" in g and g["offset_ratio_median"].notna().any():
            row["offset_ratio_median"] = float(g["offset_ratio_median"].median())
            row["offset_cos_median"] = float(g["offset_cos_median"].median())
        rows.append(row)
    out = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate((*PARTS, *SPLIT_ORDER, "new", "previous", "reference", "edited"))}
    return out.sort_values([k for k in ("benchmark", "detector", "test", "side", "split") if k in keys],
                           key=lambda c: c.map(order).fillna(len(order)) if c.name != "test" else c, kind="stable")


def hood_records(limit):
    table = pd.read_csv(HOOD_DATA / "local_edit_designs.csv")
    records = [{"design": str(r["design"]), "split": "all", "edit": f"{r['variant_name']}: {r['description']}"}
               for _, r in table.iterrows()]
    return records[:limit] if limit else records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, default=C.PLAN)
    parser.add_argument("--parts", default=",".join(PARTS))
    parser.add_argument("--splits", default=",".join(SPLIT_ORDER[1:]))
    parser.add_argument("--limit", type=int, default=0, help="at most N designs per dataset and split (0 = all)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.output_dir or ROOT / "runs" / "change_detection" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    keys, splits = args.parts.split(","), set(args.splits.split(","))
    jobs = [("hood", r) for r in hood_records(args.limit)] if "hood" in keys else []
    for key in (k for k in keys if k != "hood"):
        records = [json.loads(line) for line in open(args.plan / f"designs_{key}.jsonl")]
        for split in SPLIT_ORDER[1:]:
            chosen = [r for r in records if r["split"] == split and split in splits]
            jobs += [(key, r) for r in (chosen[:args.limit] if args.limit else chosen)]
    jobs.sort(key=lambda j: {"hood": 0, "B1": 1}.get(j[0], 2))  # the slow remeshes and morphs first
    print(f"{len(jobs)} designs, {args.workers} workers -> {out}", flush=True)
    rows, failures, start = [], [], time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        nulls = [pool.submit(no_edit, key) for key in keys]
        futures = {pool.submit(evaluate, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                rows += future.result()
            except Exception:  # reported, the rest go on
                job = futures[future]
                failures.append(f"{job[0]} {job[1]['design']}: {traceback.format_exc(limit=3)}")
            if done % 500 == 0 or done == len(jobs) or (done <= 72 and done % 24 == 0):
                print(f"  {done}/{len(jobs)} designs, {time.time() - start:.0f} s, {len(failures)} failed", flush=True)
        null = pd.DataFrame([r for f in nulls for r in f.result()])
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_design.csv", index=False)
    null.to_csv(out / "no_edit.csv", index=False)
    summarize(frame, ["benchmark", "split", "test", "side", "detector"]).to_csv(out / "summary.csv", index=False)
    overall = summarize(frame, ["benchmark", "detector", "test", "side"])
    overall.to_csv(out / "overall.csv", index=False)
    (out / "failures.txt").write_text("\n".join(failures) + "\n")
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 500):
        print(null.to_string(index=False))
        print(overall.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"{len(failures)} failures; wrote {out}")
    return out


if __name__ == "__main__":
    main()
