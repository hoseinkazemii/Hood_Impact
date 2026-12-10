"""ID-free change-node detection (detect_change_nodes.py) on synthetic shells."""
import numpy as np
import pytest

pytest.importorskip("pyvista")

from detect_change_nodes import (  # noqa: E402
    Surface, deviation_floor, detect_edit, edit_tokens, hysteresis, mesh_change, mesh_edges, triangulate,
)


def grid(n, size=200.0, height=None):
    """Quad grid on [0, size]^2; z = height(x, y) or 0."""
    axis = np.linspace(0.0, size, n)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    z = np.zeros_like(x) if height is None else height(x, y)
    points = np.stack((x.ravel(), y.ravel(), z.ravel()), axis=1)
    index = np.arange(n * n).reshape(n, n)
    faces = [(index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1])
             for i in range(n - 1) for j in range(n - 1)]
    return points, faces


def bump(x, y):
    return 5.0 * np.exp(-((x - 100.0) ** 2 + (y - 100.0) ** 2) / (2 * 12.0 ** 2))


def test_triangulate_and_edges():
    assert triangulate([(0, 1, 2, 3), (3, 2, 4)]).tolist() == [[0, 1, 2], [0, 2, 3], [3, 2, 4]]
    assert len(mesh_edges([(0, 1, 2, 3)])) == 4


def test_hysteresis_keeps_seeded_regions_only():
    edges = np.array([[0, 1], [1, 2], [3, 4]])
    low = np.array([1, 1, 1, 1, 1], bool)
    high = np.array([0, 0, 1, 0, 0], bool)
    assert hysteresis(low, high, edges, 5).tolist() == [True, True, True, False, False]
    assert not hysteresis(low, high, edges, 5, min_nodes=4).any()


def test_morphed_mesh_is_exact_and_order_free():
    points, faces = grid(41)
    reference = Surface(points, faces)
    moved = points.copy()
    moved[:, 2] = bump(moved[:, 0], moved[:, 1])
    assert deviation_floor(reference) == pytest.approx(0.005)  # 1e-3 x the 5 mm cells
    truth = moved[:, 2] >= deviation_floor(reference)
    perm = np.random.default_rng(0).permutation(len(points))
    inverse = np.argsort(perm)
    edited = Surface(moved[perm], [tuple(inverse[list(f)]) for f in faces])
    on_reference, on_edited = detect_edit(reference, edited)
    assert on_reference.shared_fraction > 0.5
    assert np.array_equal(on_reference.changed, truth)
    assert np.array_equal(on_edited.changed[inverse], truth)
    # A reference node's displacement is its offset to the edited surface: the normal
    # part of the true vertical move, so a little shorter on the bump's slopes.
    lift = -on_reference.displacement[truth, 2]
    assert (lift > 0).all() and (on_reference.distance[truth] <= moved[truth, 2] + 1e-9).all()
    assert (on_reference.distance[truth] >= 0.9 * moved[truth, 2]).all()


def test_remeshed_design_finds_the_bump_and_nothing_else():
    points, faces = grid(41)  # 5 mm reference
    reference = Surface(points, faces)
    new_points, new_faces = grid(29, height=bump)  # ~7.1 mm, no node in common away from corners
    on_reference, on_edited = detect_edit(reference, Surface(new_points, new_faces))
    assert on_reference.shared_fraction < 0.5
    height = bump(points[:, 0], points[:, 1])
    assert on_reference.changed[height > 0.5].all()   # every node that moved > 0.5 mm
    # The coarse facets straddle the bump's tail by ~0.01 mm: far from it, nothing.
    assert not on_reference.changed[height < 0.001].any()
    new_height = bump(new_points[:, 0], new_points[:, 1])
    assert on_edited.changed[new_height > 0.5].all()
    assert not on_edited.changed[new_height < 0.001].any()


def test_no_edit_on_curved_remesh_flags_nothing():
    def flange(x, y):
        # Flat plate bending up past x = 130 mm (curvature 0.008 / mm), like a hood fillet.
        return 0.004 * np.maximum(x - 130.0, 0.0) ** 2

    reference = Surface(*grid(41, height=flange))   # 5 mm
    remeshed = Surface(*grid(23, height=flange))    # 9.1 mm: chords sag up to ~0.08 mm
    on_reference, on_edited = detect_edit(reference, remeshed)
    assert on_reference.distance.max() > 0.04  # the chordal gap is real
    assert not on_reference.changed.any() and not on_edited.changed.any()
    on_reference, _ = detect_edit(reference, remeshed, kappa=0.0)
    assert on_reference.changed.any()  # without the tolerance the fillet would be flagged


def test_floor_is_relative_to_the_mesh():
    """The same edit on a 10x larger part, meshed 10x coarser, flags the same nodes."""
    points, faces = grid(41)
    moved = points.copy()
    moved[:, 2] = bump(moved[:, 0], moved[:, 1])
    small = detect_edit(Surface(points, faces), Surface(moved, faces))
    large = detect_edit(Surface(10 * points, faces), Surface(10 * moved, faces))
    assert large[0].floor == pytest.approx(10 * small[0].floor)
    assert np.array_equal(small[0].changed, large[0].changed) and np.array_equal(small[1].changed, large[1].changed)


def polyline(vertices, spacing):
    """A 2D boundary through ``vertices``, cut into segments of at most ``spacing`` mm."""
    points = []
    for a, b in zip(np.asarray(vertices[:-1], float), np.asarray(vertices[1:], float)):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing - 1e-9)))
        points += [a + (b - a) * k / n for k in range(n)]
    points = np.array(points + [np.asarray(vertices[-1], float)])
    return Surface(points, [(k, k + 1) for k in range(len(points) - 1)])


def fin(height):
    """A 1.5 mm thick fin on a 100 mm base line."""
    return [(0, 0), (49.25, 0), (49.25, height), (50.75, height), (50.75, 0), (100, 0)]


def test_support_keeps_the_top_of_a_shortened_fin():
    reference = polyline(fin(30.0), 0.375)
    edited = polyline(fin(10.0), 1.0)    # remeshed: the 1.5 mm top has one node off the old walls
    top = np.flatnonzero(np.all(np.isclose(edited.points[:, :2], [50.0, 10.0]), axis=1))
    on_reference, on_edited = detect_edit(reference, edited, support_cells=0)
    removed = on_reference.changed
    assert removed[(reference.points[:, 1] > 10.5)].all() and not on_edited.changed.any()  # top: 1 node < 3
    on_reference, on_edited = detect_edit(reference, edited)
    assert np.array_equal(on_reference.changed, removed)
    assert np.flatnonzero(on_edited.changed).tolist() == top.tolist() == np.flatnonzero(on_edited.supported).tolist()
    # Only a strong change lends support.
    _, weak = detect_edit(reference, edited, support_strength=1e12)
    assert not weak.changed.any()
    # The same fin remeshed without an edit: nothing anywhere.
    on_reference, on_edited = detect_edit(reference, polyline(fin(30.0), 1.0))
    assert not on_reference.changed.any() and not on_edited.changed.any()


def test_tokens_anchor_on_the_reference_and_reach_the_edited_boundary():
    reference = polyline(fin(30.0), 0.375)
    edited = polyline(fin(10.0), 1.0)
    on_reference, on_edited = detect_edit(reference, edited)
    tokens = edit_tokens(reference, edited, on_reference, on_edited)
    assert len(tokens) == on_reference.changed.sum() + on_edited.changed.sum()
    assert np.bincount(tokens.side).tolist() == [on_reference.changed.sum(), on_edited.changed.sum()]
    ends = tokens.anchor + tokens.offset
    assert np.abs(edited.closest(ends)[0] - ends).max() < 1e-9      # every token ends on the edited boundary
    assert np.abs(reference.closest(tokens.anchor)[0] - tokens.anchor).max() < 1e-9  # and starts on the reference
    removed = tokens.side == 0
    assert (tokens.offset[removed, 1] <= 0).all()  # the removed wall's offsets point down or sideways
    np.testing.assert_allclose(ends[~removed], edited.points[tokens.node[~removed]])


def test_mesh_change_gives_rows_of_the_edited_mesh():
    x, y = np.meshgrid(np.arange(9.0), np.arange(4.0))
    base = np.c_[x.ravel(), y.ravel()]
    elements = np.array([[9 * r + c, 9 * r + c + 1, 9 * (r + 1) + c + 1, 9 * (r + 1) + c]
                         for r in range(3) for c in range(8)])
    moved_rows = [30, 31, 32]  # three neighbouring top nodes
    edited = base.copy()
    edited[moved_rows, 1] += 0.6
    change = mesh_change(base, elements, edited, elements)
    own, base_side = change["side"] == 1, change["side"] == 0
    assert change["static"].shape == (6, 6) and change["static"].dtype == np.float32
    assert change["rows"][own].tolist() == moved_rows and (change["rows"][base_side] == -1).all()
    np.testing.assert_allclose(change["static"][own, :2] + change["static"][own, 3:5], edited[moved_rows], atol=1e-6)
    np.testing.assert_allclose(change["static"][base_side, :2], base[moved_rows])
    assert not np.any(change["static"][:, [2, 5]])  # z = 0 for a 2D section
    assert len(mesh_change(base, elements, base.copy(), elements)["static"]) == 0
