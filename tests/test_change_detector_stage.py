"""Step 1 of Deviator: the change-node detector inside the model."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from detect_change_nodes import Surface, surface_change
from deviator import (
    DETECTOR_FILE, DesignChangeDetector, Deviator, register_design_changes, same_change,
)

from toy_local_edits import GRID, INNER_PANEL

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
            with mock.patch("detect_change_nodes.SUPPORT_STRENGTH", 99.0):
                self.assertEqual(DesignChangeDetector.load(path).options["support_strength"], 5.0)
            # A change the settings cannot show (the detector version) is refused.
            with mock.patch("detect_change_nodes.DETECTOR_VERSION", "later"):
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
        model.set_coordinate_scalers(mean, scale, mean[:2], scale[:2])
        model.set_change_displacement_scale(2.0)
        with self.assertRaisesRegex(RuntimeError, "no change-node detector"):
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


if __name__ == "__main__":
    unittest.main()
