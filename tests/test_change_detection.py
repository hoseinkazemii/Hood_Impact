"""Deviator's change-node detector (deviator.models.change_detection) and its use inside the model.

The first part checks the ID-free detection on synthetic shells; the second the detector as
step 1 of Deviator: saved with a run, registering designs, detecting a new design on first use.
"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

pytest.importorskip("pyvista")

from deviator.models.change_detection import (  # noqa: E402
    DETECTOR_FILE, DesignChangeDetector, Surface, deviation_floor, detect_edit, edit_tokens, hysteresis, mesh_change,
    mesh_edges, same_change, surface_change, triangulate,
)
from deviator.models.deviator import Deviator, register_design_changes  # noqa: E402
from toy_data import GRID, INNER_PANEL  # noqa: E402


# ---------------------------------------------------------------- detection on synthetic shells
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


# ---------------------------------------------------------------- the detector as Deviator's step 1
QUADS = np.array([(GRID * j + i, GRID * j + i + 1, GRID * (j + 1) + i + 1, GRID * (j + 1) + i)
                  for j in range(GRID - 1) for i in range(GRID - 1)], dtype=np.int64)
TRIANGLES = np.concatenate((QUADS[:, [0, 1, 2]], QUADS[:, [0, 2, 3]]))
KWARGS = dict(width=16, num_heads=2, num_latents=4, latent_layers=1, temporal_layers=1, dropout=0.0,
              neighborhood_layers=0)


def lifted(i0, j0, dz, size=4):
    """The 6 x 6 panel with a size x size block lifted by dz."""
    mesh = INNER_PANEL.astype(np.float32).copy()
    for j in range(j0, j0 + size):
        mesh[GRID * j + i0:GRID * j + i0 + size, 2] += dz
    return mesh


def detector(**options):
    return DesignChangeDetector(INNER_PANEL, QUADS, kind="shell", **options)


class DetectorTest(unittest.TestCase):
    def test_tokens_are_the_detectors_and_the_reference_has_none(self):
        edited = lifted(1, 1, 2.0)
        change = detector().detect(edited, QUADS)
        self.assertTrue(same_change(change, surface_change(Surface(INNER_PANEL, QUADS), Surface(edited, QUADS)), 0.0))
        self.assertEqual(((change["side"] == 0).sum(), (change["side"] == 1).sum()), (16, 16))
        self.assertEqual(len(detector().detect(INNER_PANEL, QUADS)["static"]), 0)

    def test_a_remeshed_design_needs_no_node_ids(self):
        # The same lifted panel, meshed with triangles and its nodes in reverse order.
        order = np.arange(len(INNER_PANEL))[::-1]
        position = np.argsort(order)
        edited = lifted(1, 1, 2.0)[order]
        change = detector().detect(edited, position[TRIANGLES])
        own = change["side"] == 1
        self.assertEqual(int(own.sum()), 16)
        np.testing.assert_allclose(change["static"][own, :3] + change["static"][own, 3:], edited[change["rows"][own]],
                                   atol=1e-5)
        np.testing.assert_allclose(change["static"][own, 3:], np.tile([0.0, 0.0, 2.0], (16, 1)), atol=1e-5)
        self.assertTrue((change["static"][:, 5] > 0).all())

    def test_mixed_triangles_and_quads_read_as_one_shell(self):
        cells = [tuple(c) for c in QUADS[:12]] + [tuple(c) for c in TRIANGLES[12:25]] + \
                [tuple(c) for c in TRIANGLES[37:]]
        mixed = DesignChangeDetector(INNER_PANEL, cells, kind="shell")
        self.assertIsInstance(mixed.cells, list)
        self.assertEqual(int((mixed.detect(lifted(1, 1, 2.0), cells)["side"] == 1).sum()), 16)

    def test_saved_detector_keeps_its_settings_and_refuses_another_code(self):
        original = detector(support_strength=5.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / DETECTOR_FILE
            original.save(path)
            loaded = DesignChangeDetector.load(path)
            self.assertEqual(loaded.signature, original.signature)
            self.assertEqual(loaded.options["support_strength"], 5.0)
            self.assertTrue(same_change(loaded.detect(lifted(0, 2, -1.5), QUADS),
                                        original.detect(lifted(0, 2, -1.5), QUADS), 0.0))
            # Defaults changed in the code after the run: the saved detector still uses its own.
            with mock.patch("deviator.models.change_detection.SUPPORT_STRENGTH", 99.0):
                self.assertEqual(DesignChangeDetector.load(path).options["support_strength"], 5.0)
            # A change the settings cannot show (the detector version) is refused.
            with mock.patch("deviator.models.change_detection.DETECTOR_VERSION", "later"):
                with self.assertRaisesRegex(ValueError, "detector it was saved with differs"):
                    DesignChangeDetector.load(path)

    def test_signature_names_reference_and_settings(self):
        self.assertEqual(detector().signature, detector().signature)
        self.assertNotEqual(detector().signature, detector(support_strength=5.0).signature)
        self.assertNotEqual(detector().signature, DesignChangeDetector(lifted(0, 0, 1.0), QUADS, "shell").signature)
        with self.assertRaisesRegex(ValueError, "Unknown detector options"):
            detector(threshold=1.0)

    def test_workers_give_the_serial_tokens(self):
        designs = [(lifted(i, j, 1.0 + i), QUADS) for i, j in ((0, 0), (2, 2), (1, 0))]
        serial = detector().detect_many(designs)
        parallel = detector().detect_many(designs, workers=2)
        self.assertTrue(all(same_change(a, b, 0.0) for a, b in zip(serial, parallel)))


class RegistrationTest(unittest.TestCase):
    def setUp(self):
        self.meshes = [INNER_PANEL.astype(np.float32), lifted(0, 0, 2.0), lifted(2, 2, 3.0)]
        self.model = SimpleNamespace(design_changes=None, change_detector=detector())

    def register(self, cached=None):
        return register_design_changes(self.model, self.meshes, [0, 1, 2], lambda mesh: mesh, lambda d: QUADS,
                                       cached=cached)

    def test_detects_every_design_and_binds_its_mesh(self):
        changes, summary = self.register()
        self.assertEqual(summary["tokens"], "detected")
        self.assertEqual(summary["designs_without_tokens"], [0])
        self.assertEqual([len(changes[d]["static"]) for d in (0, 1, 2)], [0, 32, 32])
        self.assertEqual(self.model.design_changes.lookup(self.meshes[2]), 2)

    def test_cached_tokens_need_the_same_detector(self):
        changes, _ = self.register()
        signature = self.model.change_detector.signature
        _, summary = self.register(cached=(signature, changes))
        self.assertTrue(summary["tokens"].startswith("cached"))
        _, summary = self.register(cached=("another detector", changes))
        self.assertTrue(summary["tokens"].startswith("detected (the cached tokens came from another detector"))
        stale = {d: {**c, "static": c["static"] * 2} for d, c in changes.items()}
        stale_changes, summary = self.register(cached=(signature, stale))
        self.assertEqual(summary["tokens"], "detected (re-detected cached designs differ)")
        self.assertTrue(same_change(stale_changes[1], changes[1], 0.0))


class ModelStageTest(unittest.TestCase):
    def test_a_new_design_is_detected_on_first_use_and_then_read(self):
        torch.manual_seed(0)
        model = Deviator(**KWARGS).eval()
        mean, scale = INNER_PANEL.mean(0), np.maximum(INNER_PANEL.std(0), 1e-6)
        model.set_scalers(mean, scale, 0.0, 1.0)
        model.set_change_displacement_scale(2.0)
        with self.assertRaisesRegex(RuntimeError, "Set model.change_detector"):
            model.register_design(INNER_PANEL, QUADS, INNER_PANEL)
        model.change_detector = detector()
        for readout in model.change_readouts:  # make the readouts act
            torch.nn.init.normal_(readout.output.weight, std=0.5)
        normalize = lambda mesh: torch.as_tensor(((mesh - mean) / scale).astype(np.float32))  # noqa: E731

        def predict(mesh):
            n = normalize(mesh)
            time = torch.linspace(-1, 1, 4)
            return model(n, torch.zeros(len(n), dtype=torch.long), torch.zeros(1, 2), time,
                         torch.zeros(len(time), dtype=torch.long), batch_size=1)

        self.assertEqual(len(model.register_design(INNER_PANEL, QUADS, normalize(INNER_PANEL))), 0)  # the reference
        new = lifted(1, 1, 2.0)
        with self.assertRaisesRegex(KeyError, "not registered"):
            predict(new)
        static = model.register_design(new, QUADS, normalize(new))
        self.assertEqual(len(static), 32)
        with mock.patch.object(model.change_detector, "detect", side_effect=AssertionError("detected twice")):
            np.testing.assert_array_equal(model.register_design(new, QUADS, normalize(new)), static)
        with torch.no_grad():
            self.assertFalse(torch.allclose(predict(new), predict(INNER_PANEL)))
        self.assertEqual(list(model.design_changes.counts), [0, 32])


