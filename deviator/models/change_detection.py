"""Find where a local design edit changed the geometry, without node IDs.

Inputs are two meshes in one coordinate frame: the reference design (the one already
simulated) and the edited design. They need not share node numbers, node order,
element layout or mesh density: the edited design may be remeshed.

A geometric change is a move of the domain's boundary, so both designs are reduced
to their boundary first (mesh_boundary):
  shell (S3/S4 in 3D)        the elements themselves (a surface)
  2D solid (CPS4, DC2D4...)  element edges used by one element (closed curves)
  3D solid (C3D8, C3D4)      element faces used by one element (the skin)
Interior nodes of a solid carry no geometry: after a remesh they correspond to
nothing, so they are never reported. A morph that drags them along is not a change.

    on_reference, on_edited, ref_nodes, new_nodes = detect_mesh_edit(
        ref_xyz, ref_elements, new_xyz, new_elements)
    ref_nodes[on_reference.changed]       # reference mesh nodes on a moved boundary
    -on_reference.displacement            # where that boundary went (per boundary node)

Method: two-way point-to-boundary deviation with a discretization tolerance.
1. For every boundary node of one design, find the closest point on the other
   design's boundary (exact, VTK cell locator on triangles or line segments).
   Displacement = node - closest point; signed deviation = displacement along the
   closest cell's normal.
2. Noise floor sigma = 1.4826 * MAD of the signed deviations. An edit moves a few
   percent of the boundary, so the median and MAD see only meshing noise.
3. Chordal tolerance. Straight cells cut across curved boundary, so two meshes of one
   unchanged boundary differ there by about c * L^2 / 8 each (c the curvature, L the
   cell size). c comes from the reference only (the edit adds curvature, which must
   not raise the tolerance where the edit is): the angle between neighbouring cells /
   their size, over smooth joints. Sharper joints (> feature_deg) are corners or
   feature lines that a remesher keeps, so they add none.
   tolerance = c * (L_own^2 + L_other^2) / 8. When most reference boundary nodes
   coincide with edited ones the two share one discretization (a morph) and the
   tolerance is zero.
4. Hysteresis along each boundary's own edges: a node is changed when its distance
   exceeds tau_low = max(k_low * sigma, floor) + kappa * tolerance and it is
   connected through such nodes to one above tau_high = max(k_high * sigma,
   2 * floor) + 2 * kappa * tolerance, in a connected region of at least
   min_nodes nodes (10 on a surface, 3 on a curve: about three cells across).
   floor, the smallest deviation reported on a noise-free pair, is a fraction
   (1e-3) of the reference's median boundary edge: 0.01 mm on the hood's 10 mm
   cells, the value the hood was tuned with. No length is set by hand.
5. Support across the sides. A seeded region smaller than min_nodes is kept when
   the closest points of its nodes lie within support_cells (2) edges of a strong
   change of the other design: a changed region whose peak distance reaches
   support_strength (10) x its tau_high. The new top of a shortened fin is such a
   region: one or two nodes after a remesh, next to the removed wall the other side
   finds (B3: > 5000 x tau_high). The strength rule keeps a false region from being
   copied to the other side: the hood's smooth-CAD stand-in leaves a 21-node patch
   that peaks at 1.2-3.3 x tau_high depending on the remesh; real hood edits peak
   at >= 185 x. At 3 x the patch still lent 12-14 false flags to 8 of 72 designs.

Defaults were set on the hood's design 6 against gmsh remeshes of itself (no edit,
so no labels): kappa = 1, feature_deg = 45 flags <= 0.14% of the 18,182 nodes in
clusters of <= 7 nodes; without the tolerance 29-37%. evaluate_change_detection.py
scores the hood and every B1/B3/B4 campaign design, as generated and remeshed.

Edit tokens (edit_tokens, mesh_change): every changed node on either side becomes a
token (anchor, offset), both in the reference design's frame:
  reference node   anchor = the node, offset = its closest point on the edited boundary - the node
  edited node      anchor = its closest point on the reference boundary, offset = the node - anchor
so anchor + offset is always on the edited boundary. This is the node-ID token
(base position, displacement) without the IDs.

Only the normal part of a change is observable. A node that slides along an
unchanged boundary (down a straight wall, say) leaves the shape as it was, and no
method without node correspondence can see it.

``DesignChangeDetector`` (end of this file) is step 1 of Deviator's change path: it
holds the reference design and turns any design into its change record (the tokens),
and it is saved beside a trained model (design_change_detector.npz).
"""
from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Raise when the detection logic changes in a way the settings do not show: saved runs
# (DesignChangeDetector) then refuse to detect new designs differently.
DETECTOR_VERSION = "2026-12-06"
MAD_TO_SIGMA = 1.4826
SHARED_NODE_FRACTION = 0.5  # above this the meshes share a discretization (morph)
MIN_NODES = {1: 3, 2: 10}   # smallest changed region: about three cells across
FLOOR_FRACTION = 1e-3       # smallest reported deviation / the reference's median boundary edge
SUPPORT_CELLS = 2.0         # a small region is kept within this many edges of the other side's change
SUPPORT_STRENGTH = 10.0     # ... if that change peaks at >= this multiple of its tau_high
# Corner order of the faces of first-order solid elements (Abaqus numbering).
SOLID_FACES = {
    8: ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)),  # C3D8
    4: ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)),                                         # C3D4
}


def triangulate(faces) -> np.ndarray:
    """(F, 3) int64 triangles from triangles and quads (an array, or a list of tuples)."""
    triangles = []
    for face in faces:
        face = [int(n) for n in face]
        if len(face) == 3:
            triangles.append(face)
        elif len(face) == 4:
            triangles.extend((face[:3], [face[0], face[2], face[3]]))
        else:
            raise ValueError(f"Faces must have 3 or 4 nodes; got {len(face)}")
    return np.asarray(triangles, dtype=np.int64).reshape(-1, 3)


def mesh_edges(faces) -> np.ndarray:
    """(E, 2) unique undirected cell edges (for quads, the four sides; a segment is its own edge)."""
    pairs = []
    for face in faces:
        face = [int(n) for n in face]
        pairs.extend(zip(face, face[1:] + face[:1]) if len(face) > 2 else [tuple(face)])
    pairs = np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1)
    return np.unique(pairs, axis=0)


class Surface:
    """A boundary as cells that answer closest-point queries: triangles/quads in 3D
    (dim 2), or line segments in the z = 0 plane (dim 1). 2D points get z = 0."""

    def __init__(self, points, faces):
        import pyvista as pv

        points = np.asarray(points, dtype=np.float64)
        if points.ndim == 2 and points.shape[1] == 2:
            points = np.column_stack((points, np.zeros(len(points))))
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("points must be a finite (N, 2) or (N, 3) array")
        self.points = points
        self.faces = [tuple(int(n) for n in f) for f in faces]
        lengths = {len(f) for f in self.faces}
        if lengths == {2}:
            self.dim = 1
            if np.ptp(points[:, 2]) > 1e-9 * max(np.ptp(points), 1.0):
                raise ValueError("Line-segment boundaries must lie in the z = 0 plane")
            self.cells = np.asarray(self.faces, dtype=np.int64).reshape(-1, 2)
            self.polydata = pv.PolyData(points, lines=np.hstack((np.full((len(self.cells), 1), 2),
                                                                 self.cells)).ravel())
            tangent = points[self.cells[:, 1]] - points[self.cells[:, 0]]
            normals = np.column_stack((-tangent[:, 1], tangent[:, 0], np.zeros(len(tangent))))
        elif lengths <= {3, 4}:
            self.dim = 2
            self.cells = triangulate(self.faces)
            self.polydata = pv.PolyData(points, np.hstack((np.full((len(self.cells), 1), 3), self.cells)).ravel())
            corners = points[self.cells]
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        else:
            raise ValueError(f"Cells must be all segments, or triangles/quads; got sizes {sorted(lengths)}")
        if self.cells.size and (self.cells.min() < 0 or self.cells.max() >= len(points)):
            raise ValueError("faces refer to nodes outside points")
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        self.normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)
        self._edges = None
        self._curvature = {}

    @property
    def triangles(self) -> np.ndarray:
        if self.dim != 2:
            raise AttributeError("A curve boundary has segments, not triangles")
        return self.cells

    def closest(self, query) -> tuple[np.ndarray, np.ndarray]:
        """(closest points (Q, 3), cell index (Q,)) on this boundary."""
        query = np.asarray(query, dtype=np.float64)
        if query.shape[1] == 2:
            query = np.column_stack((query, np.zeros(len(query))))
        cell, point = self.polydata.find_closest_cell(query, return_closest_point=True)
        return np.asarray(point, dtype=np.float64).reshape(-1, 3), np.asarray(cell, dtype=np.int64).reshape(-1)

    def edges(self) -> np.ndarray:
        if self._edges is None:
            self._edges = mesh_edges(self.faces)
        return self._edges

    def median_edge(self) -> float:
        """Median cell-edge length (mm)."""
        edges = self.edges()
        return float(np.median(np.linalg.norm(self.points[edges[:, 0]] - self.points[edges[:, 1]], axis=1)))

    def element_size(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean edge length at each node, and the largest of those over each cell's corners."""
        edges = self.edges()
        length = np.linalg.norm(self.points[edges[:, 0]] - self.points[edges[:, 1]], axis=1)
        count = len(self.points)
        total = np.bincount(edges[:, 0], length, count) + np.bincount(edges[:, 1], length, count)
        degree = np.bincount(edges[:, 0], None, count) + np.bincount(edges[:, 1], None, count)
        node = total / np.maximum(degree, 1)
        return node, node[self.cells].max(axis=1)

    def curvature(self, feature_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Largest turning angle / size (rad/mm) over the smooth joints (angle <= feature_deg)
        at each (node, cell). A joint is the edge between two triangles, or the node
        between two segments."""
        if feature_deg not in self._curvature:
            if self.dim == 1:
                self._curvature[feature_deg] = self._curve_curvature(feature_deg)
            else:
                self._curvature[feature_deg] = self._surface_curvature(feature_deg)
        return self._curvature[feature_deg]

    def _surface_curvature(self, feature_deg):
        count = len(self.cells)
        edges = np.concatenate((self.cells[:, [0, 1]], self.cells[:, [1, 2]], self.cells[:, [2, 0]]))
        owner = np.tile(np.arange(count), 3)
        edges = np.sort(edges, axis=1)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges, owner = edges[order], owner[order]
        shared = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
        first, second, pair = owner[shared], owner[shared + 1], edges[shared]
        cosine = np.abs(np.einsum("ij,ij->i", self.normals[first], self.normals[second]))
        theta = np.arccos(np.clip(cosine, 0.0, 1.0))
        length = np.linalg.norm(self.points[pair[:, 0]] - self.points[pair[:, 1]], axis=1)
        value = np.where(theta <= math.radians(feature_deg), theta / np.maximum(length, 1e-12), 0.0)
        node = np.zeros(len(self.points))
        np.maximum.at(node, pair[:, 0], value)
        np.maximum.at(node, pair[:, 1], value)
        cell = np.zeros(count)
        np.maximum.at(cell, first, value)
        np.maximum.at(cell, second, value)
        return node, cell

    def _curve_curvature(self, feature_deg):
        count = len(self.points)
        ends = self.cells.ravel()
        owner = np.repeat(np.arange(len(self.cells)), 2)
        degree = np.bincount(ends, minlength=count)
        order = np.argsort(ends, kind="stable")
        ends, owner = ends[order], owner[order]
        pair = np.flatnonzero((ends[1:] == ends[:-1]) & (degree[ends[:-1]] == 2))
        node_id, first, second = ends[pair], owner[pair], owner[pair + 1]
        cosine = np.abs(np.einsum("ij,ij->i", self.normals[first], self.normals[second]))
        theta = np.arccos(np.clip(cosine, 0.0, 1.0))
        size = 0.5 * (np.linalg.norm(np.diff(self.points[self.cells[first]], axis=1)[:, 0], axis=1)
                      + np.linalg.norm(np.diff(self.points[self.cells[second]], axis=1)[:, 0], axis=1))
        value = np.where(theta <= math.radians(feature_deg), theta / np.maximum(size, 1e-12), 0.0)
        node = np.zeros(count)
        np.maximum.at(node, node_id, value)
        return node, node[self.cells].max(axis=1)


def mesh_boundary(points, elements, kind: str = "auto") -> tuple[Surface, np.ndarray]:
    """(boundary Surface, mesh node index of each boundary node) of a first-order mesh.

    kind: "shell" (the elements are the surface), "solid" (2D: quads/triangles in a
    plane; 3D: C3D8 hexes or C3D4 tets), or "auto": 2D points or a planar mesh with
    3/4-node elements is a 2D solid; 8-node elements are hexes; 3D 4-node elements
    are tets when they have volume, else shell quads; 3D triangles are a shell.
    elements: an (E, k) array of 0-based node indices, or, for a shell that mixes
    triangles and quads (the hood's inner panel), a sequence of node-index tuples.
    """
    points = np.asarray(points, dtype=np.float64)
    if not isinstance(elements, np.ndarray) and len({len(e) for e in elements}) > 1:
        if kind not in ("auto", "shell"):
            raise ValueError("Elements of mixed sizes are supported for shells only")
        return _shell_boundary(points, [tuple(int(n) for n in e) for e in elements])
    elements = np.asarray(elements, dtype=np.int64)
    if elements.ndim != 2:
        raise ValueError("elements must be an (E, k) array of 0-based node indices (one element type)")
    k = elements.shape[1]
    planar = points.shape[1] == 2 or np.ptp(points[:, 2]) <= 1e-9 * max(np.ptp(points), 1.0)
    if kind == "auto":
        if planar and k in (3, 4):
            kind = "solid"
        elif k == 8:
            kind = "solid"
        elif k == 4:
            corners = points[elements[: min(len(elements), 200)]]
            volume = np.abs(np.einsum("ij,ij->i", np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                                      corners[:, 3] - corners[:, 0])) / 6.0
            edge = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
            kind = "solid" if np.median(volume / np.maximum(edge, 1e-12) ** 3) > 1e-3 else "shell"
        elif k == 3:
            kind = "shell"
        else:
            raise ValueError(f"Cannot tell the mesh kind for {k}-node elements; first-order elements only")
    if kind == "shell":
        cells = elements
    elif kind == "solid" and planar:
        sides = np.concatenate([elements[:, [i, (i + 1) % k]] for i in range(k)])
        cells = _unshared(sides)
    elif kind == "solid":
        if k not in SOLID_FACES:
            raise ValueError(f"3D solids must be C3D8 or C3D4; got {k}-node elements")
        faces = np.concatenate([elements[:, list(f)] for f in SOLID_FACES[k]])
        cells = _unshared(faces)
    else:
        raise ValueError(f"kind must be auto, shell or solid; got {kind!r}")
    return _shell_boundary(points, [tuple(c) for c in cells.tolist()])


def _shell_boundary(points, cells) -> tuple[Surface, np.ndarray]:
    """The surface of ``cells`` (node-index tuples) on the nodes they use, and those nodes' mesh rows."""
    used = np.fromiter((n for cell in cells for n in cell), dtype=np.int64)
    if used.size and (used.min() < 0 or used.max() >= len(points)):
        raise ValueError("elements refer to nodes outside points")
    node_index = np.unique(used)
    local = np.full(len(points), -1, dtype=np.int64)
    local[node_index] = np.arange(len(node_index))
    return Surface(points[node_index], [tuple(local[list(cell)]) for cell in cells]), node_index


def _unshared(faces):
    """Faces (rows of node indices) that occur once, ignoring orientation."""
    key = np.sort(faces, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return faces[counts[inverse.ravel()] == 1]


@dataclass
class ChangeDetection:
    """Per-node result for the boundary nodes of one design against the other's boundary."""

    changed: np.ndarray       # (N,) bool
    distance: np.ndarray      # (N,) mm, node to the other boundary
    signed: np.ndarray        # (N,) mm, along the closest cell's normal
    displacement: np.ndarray  # (N, 3) mm, node - closest point
    closest: np.ndarray       # (N, 3) mm, closest point on the other boundary
    tolerance: np.ndarray     # (N,) mm, chordal tolerance before kappa
    sigma: float              # robust noise floor, mm
    tau_low: np.ndarray       # (N,) mm
    tau_high: np.ndarray      # (N,) mm
    shared_fraction: float    # reference nodes that coincide with an edited node
    floor: float              # mm, smallest deviation reported on a noise-free pair
    region: np.ndarray        # (N,) seeded region of each node, -1 outside every seeded region
    small: np.ndarray         # (N,) bool, in a seeded region below min_nodes (not changed unless supported)
    supported: np.ndarray     # (N,) bool, small-region nodes kept by the other side's change (step 5)


def noise_sigma(signed) -> float:
    signed = np.asarray(signed, dtype=np.float64)
    return float(MAD_TO_SIGMA * np.median(np.abs(signed - np.median(signed))))


def seeded_regions(low, high, edges, count) -> tuple[np.ndarray, np.ndarray]:
    """(region label of each node, -1 if none; node count of each label) of the regions
    of ``low`` nodes, connected along ``edges``, that hold a ``high`` node."""
    low = np.asarray(low, dtype=bool)
    high = np.asarray(high, dtype=bool) & low
    keep = low[edges[:, 0]] & low[edges[:, 1]]
    pairs = edges[keep]
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    _, label = connected_components(graph, directed=False)
    seeded = np.zeros(label.max() + 1, dtype=bool)
    seeded[label[high]] = True
    size = np.bincount(label[low], minlength=len(seeded))
    return np.where(low & seeded[label], label, -1), size


def hysteresis(low, high, edges, count, min_nodes: int = 1) -> np.ndarray:
    """Nodes in ``low`` connected through ``low`` nodes to a node in ``high``, in
    connected regions of at least ``min_nodes`` nodes."""
    region, size = seeded_regions(low, high, edges, count)
    return (region >= 0) & (size[np.maximum(region, 0)] >= min_nodes)


def deviation_floor(reference: Surface, fraction: float = FLOOR_FRACTION) -> float:
    """Smallest deviation (mm) reported on a noise-free pair: ``fraction`` x the reference's median edge."""
    return fraction * reference.median_edge()


def shared_node_fraction(reference: Surface, edited: Surface) -> float:
    """Fraction of reference nodes with an edited node at the same position (1e-6 of the size)."""
    scale = float(np.linalg.norm(reference.points.max(0) - reference.points.min(0)))
    distance, _ = cKDTree(edited.points).query(reference.points)
    return float((distance <= 1e-6 * scale).mean())


def _detect(nodes: Surface, other: Surface, tolerance_of, k_low, k_high, floor_mm, kappa, min_nodes, shared):
    closest, cell = other.closest(nodes.points)
    displacement = nodes.points - closest
    distance = np.linalg.norm(displacement, axis=1)
    signed = np.einsum("ij,ij->i", displacement, other.normals[cell])
    tolerance = tolerance_of(cell)
    # Noise and chordal tolerance add. On a uniformly curved part (a pipe) sigma
    # also absorbs some sag, which costs sensitivity there; every alternative tried
    # (sigma beyond the tolerance, sigma on near-flat nodes, max instead of sum, any
    # kappa) flagged nodes on no-edit pairs (evaluate_change_detection.py, no_edit.csv).
    sigma = noise_sigma(signed)
    tau_low = max(k_low * sigma, floor_mm) + kappa * tolerance
    tau_high = max(k_high * sigma, 2.0 * floor_mm) + 2.0 * kappa * tolerance
    region, size = seeded_regions(distance > tau_low, distance > tau_high, nodes.edges(), len(nodes.points))
    seeded = region >= 0
    changed = seeded & (size[np.maximum(region, 0)] >= min_nodes)
    return ChangeDetection(changed, distance, signed, displacement, closest, tolerance, sigma, tau_low, tau_high,
                           shared, floor_mm, region, seeded & ~changed, np.zeros(len(changed), bool))


def _strong(detection: ChangeDetection, strength: float) -> np.ndarray:
    """Changed nodes in regions whose peak distance reaches ``strength`` x their tau_high."""
    if not detection.changed.any():
        return detection.changed.copy()
    peak = np.zeros(detection.region.max() + 1)
    np.maximum.at(peak, detection.region[detection.changed],
                  (detection.distance / detection.tau_high)[detection.changed])
    return detection.changed & (peak[np.maximum(detection.region, 0)] >= strength)


def _support(detection: ChangeDetection, other: Surface, other_strong, reach: float) -> None:
    """Keep the small regions of ``detection`` whose closest points on ``other`` lie
    within ``reach`` of a node of a strong change of ``other`` (step 5)."""
    if not detection.small.any() or not other_strong.any():
        return
    small = np.flatnonzero(detection.small)
    distance, _ = cKDTree(other.points[other_strong]).query(detection.closest[small], distance_upper_bound=reach)
    regions = np.unique(detection.region[small[np.isfinite(distance)]])
    detection.supported = detection.small & np.isin(detection.region, regions)
    detection.changed = detection.changed | detection.supported


def detect_edit(reference: Surface, edited: Surface, k_low: float = 3.0, k_high: float = 6.0,
                floor_fraction: float = FLOOR_FRACTION, kappa: float = 1.0, feature_deg: float = 45.0,
                min_nodes: int | None = None, support_cells: float = SUPPORT_CELLS,
                support_strength: float = SUPPORT_STRENGTH,
                floor_mm: float | None = None) -> tuple[ChangeDetection, ChangeDetection]:
    """(changes at the reference boundary nodes, changes at the edited boundary nodes).

    floor_fraction: smallest deviation reported on a noise-free pair, as a fraction of
    the reference's median boundary edge (1e-3: 0.01 mm on the hood's 10 mm cells).
    floor_mm overrides it with a length (the detector before 2026-12-06 used 0.01 mm).
    kappa: multiple of the chordal tolerance (0 = none).
    feature_deg: joints sharper than this are kept corners / feature lines.
    min_nodes: smallest changed region kept (default 10 on a surface, 3 on a curve).
    support_cells: a smaller seeded region is kept when it lies within this many median
    edges of the other side's change (0 = never; the detector before 2026-12-06).
    support_strength: only a change whose peak distance reaches this multiple of its
    tau_high lends support.
    """
    if reference.dim != edited.dim:
        raise ValueError("Both boundaries must be curves, or both surfaces")
    min_nodes = MIN_NODES[reference.dim] if min_nodes is None else min_nodes
    floor = deviation_floor(reference, floor_fraction) if floor_mm is None else float(floor_mm)
    if not 0 < k_low <= k_high or not floor > 0 or kappa < 0 or min_nodes < 1 or support_cells < 0:
        raise ValueError("Need 0 < k_low <= k_high, a positive floor, kappa >= 0, min_nodes >= 1 "
                         "and support_cells >= 0")
    shared = shared_node_fraction(reference, edited)
    if shared >= SHARED_NODE_FRACTION:
        kappa = 0.0  # one discretization: no chordal error between the two
    curvature_node, curvature_cell = reference.curvature(feature_deg)
    size_reference_node, size_reference_cell = reference.element_size()
    size_edited_node, size_edited_cell = edited.element_size()
    options = (k_low, k_high, floor, kappa, min_nodes, shared)
    on_reference = _detect(
        reference, edited,
        lambda cell: curvature_node * (size_reference_node ** 2 + size_edited_cell[cell] ** 2) / 8.0,
        *options)
    on_edited = _detect(
        edited, reference,
        lambda cell: curvature_cell[cell] * (size_edited_node ** 2 + size_reference_cell[cell] ** 2) / 8.0,
        *options)
    if support_cells > 0:
        reference_strong = _strong(on_reference, support_strength)
        edited_strong = _strong(on_edited, support_strength)
        _support(on_reference, edited, edited_strong, support_cells * edited.median_edge())
        _support(on_edited, reference, reference_strong, support_cells * reference.median_edge())
    return on_reference, on_edited


def detector_settings(**options) -> dict:
    """Every setting detect_edit decides with, defaults resolved (JSON-ready).

    Two detections with equal settings, kind and meshes give the same tokens;
    deviator.DesignChangeDetector hashes this record into its signature.
    """
    import inspect

    parameters = inspect.signature(detect_edit).parameters
    unknown = set(options) - (set(parameters) - {"reference", "edited"})
    if unknown:
        raise ValueError(f"Unknown detector options {sorted(unknown)}")
    settings = {name: options.get(name, p.default) for name, p in parameters.items()
                if name not in ("reference", "edited")}
    settings.update(version=DETECTOR_VERSION, min_nodes_default={str(k): v for k, v in MIN_NODES.items()},
                    shared_node_fraction=SHARED_NODE_FRACTION, mad_to_sigma=MAD_TO_SIGMA)
    return settings


@dataclass
class EditTokens:
    """Change tokens in the reference design's frame (see the module docstring)."""

    anchor: np.ndarray  # (M, 3) mm, on the reference boundary
    offset: np.ndarray  # (M, 3) mm, anchor + offset is on the edited boundary
    side: np.ndarray    # (M,) int8, 0 = a reference node, 1 = an edited node
    node: np.ndarray    # (M,) int64, the token's node on its own side (boundary index, or mesh row from mesh_tokens)

    def __len__(self):
        return len(self.side)


def edit_tokens(reference: Surface, edited: Surface, on_reference: ChangeDetection,
                on_edited: ChangeDetection) -> EditTokens:
    """Tokens of every changed node: the reference side's first, each side in node order."""
    r, e = np.flatnonzero(on_reference.changed), np.flatnonzero(on_edited.changed)
    return EditTokens(
        anchor=np.concatenate((reference.points[r], on_edited.closest[e])),
        offset=np.concatenate((on_reference.closest[r] - reference.points[r], on_edited.displacement[e])),
        side=np.concatenate((np.zeros(len(r), np.int8), np.ones(len(e), np.int8))),
        node=np.concatenate((r, e)).astype(np.int64))


def mesh_tokens(reference_points, reference_elements, edited_points, edited_elements, kind: str = "auto",
                **options) -> EditTokens:
    """edit_tokens of two meshes' boundaries; ``node`` is the mesh row on the token's side."""
    return boundary_tokens(*mesh_boundary(reference_points, reference_elements, kind),
                           *mesh_boundary(edited_points, edited_elements, kind), **options)


def boundary_tokens(reference: Surface, reference_nodes, edited: Surface, edited_nodes, **options) -> EditTokens:
    """edit_tokens of two boundaries from mesh_boundary; ``node`` is the mesh row on the token's side."""
    tokens = edit_tokens(reference, edited, *detect_edit(reference, edited, **options))
    on_reference = tokens.side == 0
    rows = np.empty_like(tokens.node)
    rows[on_reference] = reference_nodes[tokens.node[on_reference]]
    rows[~on_reference] = edited_nodes[tokens.node[~on_reference]]
    tokens.node = rows
    return tokens


def change_record(tokens: EditTokens) -> dict:
    """The model's change record (deviator "edit" tokens) of ``tokens``.

    "static" (M, 6) float32: anchor x, y, z and offset dx, dy, dz in mm (z = 0 for a 2D
    section); "side" (M,) int8; "rows" (M,) int64: ``node`` of an edited-side token (its
    row in the edited mesh), -1 for a reference-side token (a node of the reference only).
    """
    return {"static": np.concatenate((tokens.anchor, tokens.offset), axis=1).astype(np.float32),
            "side": tokens.side.astype(np.int8), "rows": np.where(tokens.side == 1, tokens.node, -1).astype(np.int64)}


def mesh_change(reference_points, reference_elements, edited_points, edited_elements, kind: str = "auto",
                **options) -> dict:
    """change_record of an edited mesh against the reference mesh (domain boundaries)."""
    return change_record(mesh_tokens(reference_points, reference_elements, edited_points, edited_elements, kind,
                                     **options))


def surface_change(reference: Surface, edited: Surface, **options) -> dict:
    """change_record of two surfaces; "rows" are the edited surface's node indices (the mesh
    rows when the surface is a shell mesh's own elements on all its nodes, as the hood's)."""
    return change_record(edit_tokens(reference, edited, *detect_edit(reference, edited, **options)))


def detect_mesh_edit(reference_points, reference_elements, edited_points, edited_elements,
                     kind: str = "auto", **options):
    """detect_edit on the two meshes' boundaries.

    Returns (on_reference, on_edited, reference_nodes, edited_nodes): the detections
    are per boundary node, and *_nodes give each boundary node's index in its mesh.
    """
    reference, reference_nodes = mesh_boundary(reference_points, reference_elements, kind)
    edited, edited_nodes = mesh_boundary(edited_points, edited_elements, kind)
    on_reference, on_edited = detect_edit(reference, edited, **options)
    return on_reference, on_edited, reference_nodes, edited_nodes


# ---------------------------------------------------------------- step 1 of Deviator's change path
DETECTOR_FILE = "design_change_detector.npz"
# Columns of a change record's "static" rows: the anchor on the reference and the offset to the design, in mm.
STATIC_CHANNELS = ("base_x", "base_y", "base_z", "dx", "dy", "dz")


def _flat_cells(cells) -> tuple[np.ndarray, np.ndarray]:
    """(node indices, offsets) of ``cells``: an (E, k) array, or node-index tuples of mixed sizes."""
    if isinstance(cells, np.ndarray):
        if cells.ndim != 2:
            raise ValueError("cells must be an (E, k) array or a sequence of node-index tuples")
        cells = cells.astype(np.int64)
        return cells.ravel(), np.arange(0, cells.size + 1, max(cells.shape[1], 1), dtype=np.int64)
    sizes = [len(cell) for cell in cells]
    nodes = np.fromiter((int(node) for cell in cells for node in cell), dtype=np.int64, count=sum(sizes))
    return nodes, np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)


def _cells(nodes, offsets):
    """Inverse of _flat_cells: an (E, k) array if every cell has k nodes, else node-index tuples."""
    sizes = np.diff(offsets)
    if len(sizes) and (sizes == sizes[0]).all():
        return nodes.reshape(-1, int(sizes[0]))
    return [tuple(nodes[a:b].tolist()) for a, b in zip(offsets[:-1], offsets[1:])]


def empty_change() -> dict:
    """The change record of a design identical to the reference: no tokens."""
    return {"static": np.zeros((0, len(STATIC_CHANNELS)), np.float32), "side": np.zeros(0, np.int8),
            "rows": np.zeros(0, np.int64)}


class DesignChangeDetector:
    """Step 1 of Deviator's change path: a design's change nodes, from its geometry alone.

    Holds the reference design, its nodes (N, 3) in mm (a 2D section with z = 0)
    and its cells (0-based node rows: an (E, k) array, or tuples for a shell that
    mixes triangles and quads), and the detector settings. ``detect(points,
    cells)`` compares the design's boundary with the reference's
    (detect_edit, no node IDs) and returns its change record: "static"
    (M, 6) float32, the anchor on the reference and the offset to the design in mm
    (STATIC_CHANNELS); "side" 0 for a changed reference node, 1 for a changed node
    of the design; "rows" the design's mesh row of a side-1 token, -1 for side 0.

    kind: "shell" (the cells are the surface: the hood's inner panel), "solid" (the
    boundary of a 2D or 3D solid: B1-B4), or "auto" (mesh_boundary).
    The settings are stored resolved, so a saved detector keeps finding tokens as
    it did in training even if the code's defaults change; ``signature`` hashes
    the reference, kind and settings, so tokens found elsewhere (a benchmark
    bundle) are used only when an identical detector found them.
    """

    def __init__(self, points, cells, kind: str = "auto", **options):
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or not np.isfinite(self.points).all():
            raise ValueError("The reference design's points must be a finite (N, 3) array in mm")
        if kind not in ("auto", "shell", "solid"):
            raise ValueError(f"kind must be auto, shell or solid; got {kind!r}")
        self.cell_nodes, self.cell_offsets = _flat_cells(cells)
        self.cells = _cells(self.cell_nodes, self.cell_offsets)
        self.kind = kind
        self.settings = detector_settings(**options)
        self.options = {key: value for key, value in self.settings.items()
                        if key not in ("version", "min_nodes_default", "shared_node_fraction", "mad_to_sigma")}
        digest = hashlib.blake2b(digest_size=16)
        digest.update(json.dumps({"kind": kind, "settings": self.settings}, sort_keys=True).encode("utf-8"))
        for array in (self.points, self.cell_nodes, self.cell_offsets):
            digest.update(str(array.shape).encode("ascii"))
            digest.update(np.ascontiguousarray(array).tobytes())
        self.signature = digest.hexdigest()
        self._reference = mesh_boundary(self.points, self.cells, kind)  # fails here on an unreadable reference

    def __getstate__(self):  # the boundary holds VTK data; rebuilt after unpickling (worker processes)
        state = self.__dict__.copy()
        state["_reference"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reference = mesh_boundary(self.points, self.cells, self.kind)

    def describe(self) -> dict:
        """JSON-ready: what the detector compares against and with which settings."""
        return {"signature": self.signature, "kind": self.kind, "settings": self.settings,
                "reference_nodes": len(self.points), "reference_cells": len(self.cell_offsets) - 1,
                "reference_boundary_nodes": len(self._reference[1]), "file": DETECTOR_FILE}

    def detect(self, points, cells) -> dict:
        """The change record of the design with nodes ``points`` (N, 3) mm and ``cells``."""
        points = np.ascontiguousarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("A design's points must be a finite (N, 3) array in mm")
        nodes, offsets = _flat_cells(cells)
        if (points.shape == self.points.shape and np.array_equal(points, self.points)
                and np.array_equal(nodes, self.cell_nodes) and np.array_equal(offsets, self.cell_offsets)):
            return empty_change()
        edited = mesh_boundary(points, _cells(nodes, offsets), self.kind)
        return change_record(boundary_tokens(*self._reference, *edited, **self.options))

    def detect_many(self, designs, workers: int = 1, progress=None, every: int = 1000) -> list[dict]:
        """detect for every (points, cells) of ``designs``, in ``workers`` processes, in order.

        progress: called with the number done after every ``every`` designs.
        """
        designs = list(designs)
        found = []
        pool = (ProcessPoolExecutor(min(workers, len(designs)), initializer=_start_detector_worker,
                                    initargs=(self,)) if workers > 1 and len(designs) > 1 else None)
        try:
            results = (pool.map(_detect_in_worker, designs, chunksize=max(1, min(32, len(designs) // (4 * workers))))
                       if pool else (self.detect(points, cells) for points, cells in designs))
            for change in results:
                found.append(change)
                if progress is not None and len(found) % every == 0:
                    progress(len(found))
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
        return found

    def save(self, path) -> None:
        np.savez(path, points=self.points, cell_nodes=self.cell_nodes, cell_offsets=self.cell_offsets,
                 kind=np.array(self.kind), settings=np.array(json.dumps(self.settings, sort_keys=True)),
                 signature=np.array(self.signature))

    @classmethod
    def load(cls, path) -> "DesignChangeDetector":
        """The saved detector, with the settings it was saved with (not the code's current defaults)."""
        with np.load(Path(path), allow_pickle=False) as saved:
            settings = json.loads(str(saved["settings"]))
            options = {key: value for key, value in settings.items()
                       if key not in ("version", "min_nodes_default", "shared_node_fraction", "mad_to_sigma")}
            detector = cls(saved["points"], _cells(saved["cell_nodes"], saved["cell_offsets"]), str(saved["kind"]),
                           **options)
            stored = str(saved["signature"])
        if detector.signature != stored:
            raise ValueError(f"{path}: the change-node detector it was saved with differs from this code's "
                             f"(detector version {settings.get('version')!r} vs "
                             f"{detector.settings.get('version')!r}, or fixed constants changed); its tokens for "
                             "a new design would not match the training designs'")
        return detector


_WORKER_DETECTOR = None


def _start_detector_worker(detector):
    global _WORKER_DETECTOR
    _WORKER_DETECTOR = detector


def _detect_in_worker(design):
    return _WORKER_DETECTOR.detect(*design)


def same_change(a: dict, b: dict, tolerance_mm: float = 1e-5) -> bool:
    """True if two change records hold the same tokens (sides, rows, and static within ``tolerance_mm``)."""
    return (np.array_equal(np.asarray(a["side"]), np.asarray(b["side"]))
            and np.array_equal(np.asarray(a["rows"]), np.asarray(b["rows"]))
            and np.asarray(a["static"]).shape == np.asarray(b["static"]).shape
            and np.allclose(a["static"], b["static"], rtol=0.0, atol=tolerance_mm))


def change_summary(changes, name=str) -> dict:
    """{name(design): token counts and largest offset} of ``{design: change}``."""
    return {name(design): {"change_nodes": len(change["static"]),
                           "reference_side": int((np.asarray(change["side"]) == 0).sum()),
                           "design_side": int((np.asarray(change["side"]) == 1).sum()),
                           "max_offset_mm": float(np.linalg.norm(np.asarray(change["static"])[:, 3:6], axis=1)
                                                  .max(initial=0.0))}
            for design, change in sorted(changes.items())}
