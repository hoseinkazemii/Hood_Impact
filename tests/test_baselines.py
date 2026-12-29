"""The literature baselines (deviator/models) beside Deviator, their load conditioning, and parity with PhysicsNeMo.

The parity tests load PhysicsNeMo's own weights into the ports and compare outputs. They
need physicsnemo (torch>=2.13, so not in the training venv) and are skipped without it:
    pip install --no-deps nvidia-physicsnemo  (in a scratch venv with einops, jaxtyping,
    torch_geometric), then run this file there. MeshGraphNet's PyG path also wants
    torch_scatter; a stub distribution with torch.scatter_reduce is put on sys.path.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from deviator.models.baselines import BASELINE_DEFAULTS, BASELINE_MODELS, resolve_baseline_options
from deviator.models.change_detection import STATIC_CHANNELS
from deviator.models.deviator import DesignChangeTable, Deviator
from deviator.models.geotransolver import GeoTransolver, ball_query_points
from deviator.models.meshgraphnet import MeshEdgeTable, MeshGraphNet, cell_edges, register_mesh_graphs
from deviator.models.neighborhood import device_neighbors
from deviator.models.network import SharedNetwork
from deviator.models.transolver import Transolver

SMALL_OPTIONS = {
    "transolver": {"n_layers": 2, "n_hidden": 16, "n_head": 2, "slice_num": 4},
    "geotransolver": {"n_layers": 2, "n_hidden": 16, "n_head": 2, "slice_num": 4, "radii": [0.3, 0.9],
                      "neighbors_in_radius": [3, 6], "n_hidden_local": 4},
    "meshgraphnet": {"processor_size": 2, "hidden_dim_processor": 8, "hidden_dim_node_encoder": 8,
                     "hidden_dim_edge_encoder": 8, "hidden_dim_node_decoder": 8},
}
KWARGS = dict(width=16, num_heads=2, num_latents=4, latent_layers=1, temporal_layers=1, dropout=0.0)
MODELS = ("deviator", *BASELINE_MODELS)


def grid(nx=5, ny=4):
    """A flat nx-by-ny node grid (mm) and its quads (0-based rows)."""
    x, y = np.meshgrid(np.arange(nx) * 10.0, np.arange(ny) * 10.0, indexing="ij")
    nodes = np.stack((x.ravel(), y.ravel(), np.zeros(nx * ny)), axis=1)
    quads = [(i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1)
             for i in range(nx - 1) for j in range(ny - 1)]
    return nodes, np.asarray(quads, np.int64)


class CellEdgeTests(unittest.TestCase):
    def test_quads_triangles_and_hexes(self):
        _, quads = grid(3, 2)  # 2 quads sharing one side: 7 sides, 14 directed edges
        edges = cell_edges(quads)
        self.assertEqual(edges.shape, (2, 14))
        self.assertEqual({tuple(e) for e in edges.T}, {tuple(e) for e in edges[::-1].T})
        mixed = cell_edges([(0, 1, 2), (1, 3, 4, 2)])  # triangle + quad sharing side 1-2
        self.assertEqual(mixed.shape[1], 2 * 6)
        hexes = cell_edges(np.arange(8)[None])
        self.assertEqual(hexes.shape[1], 24)
        with self.assertRaisesRegex(ValueError, "outside"):
            cell_edges(quads, node_count=4)
        with self.assertRaisesRegex(ValueError, "5-node"):
            cell_edges(np.arange(5)[None])

    def test_edge_table_binds_meshes_and_round_trips(self):
        nodes, quads = grid()
        meshes = [torch.as_tensor(nodes, dtype=torch.float32), torch.as_tensor(nodes + 1.0, dtype=torch.float32)]
        table = MeshEdgeTable()
        self.assertEqual(table.register(meshes[0], quads), table.register(meshes[1], quads))
        self.assertEqual(len(table.connectivities), 1)
        with tempfile.TemporaryDirectory() as directory:
            table.save(Path(directory) / "edges.npz")
            loaded = MeshEdgeTable.load(Path(directory) / "edges.npz")
        torch.testing.assert_close(loaded.edges(meshes[1]), torch.as_tensor(cell_edges(quads)))
        with self.assertRaisesRegex(KeyError, "no registered edges"):
            loaded.edges(meshes[0] + 5)


class BallQueryTests(unittest.TestCase):
    def test_nearest_points_within_radius_by_distance_zero_elsewhere(self):
        torch.manual_seed(0)
        points = torch.rand(1, 40, 3)
        found = ball_query_points(points, points, 0.3, 6)
        for q in range(40):
            distance = (points[0] - points[0, q]).norm(dim=1)
            order = distance.argsort()[:6]
            inside = distance[order] <= 0.3
            expected = torch.where(inside[:, None], points[0, order], torch.zeros(()))
            torch.testing.assert_close(found[0, q], expected)
        # Precomputed nearest-neighbour indices (more columns than needed) give the same result.
        neighbors = device_neighbors(points[0], 10)
        torch.testing.assert_close(ball_query_points(points, points, 0.3, 6, neighbors), found)
        # Fewer points than requested neighbours: zero padding.
        self.assertEqual(ball_query_points(points[:, :4], points[:, :4], 1.0, 6).shape, (1, 4, 6, 3))


class ModelDefinitionTests(unittest.TestCase):
    def test_options_and_what_each_model_may_be_given(self):
        self.assertEqual(resolve_baseline_options("transolver", {"n_layers": 2})["n_layers"], 2)
        self.assertEqual(resolve_baseline_options("geotransolver", None)["radii"], [0.05, 0.25])
        with self.assertRaisesRegex(ValueError, "Unknown transolver options"):
            resolve_baseline_options("transolver", {"radii": [0.1]})
        with self.assertRaisesRegex(ValueError, "The baselines are"):
            resolve_baseline_options("pointnet", None)
        with self.assertRaisesRegex(ValueError, "node_encoder must be one of"):
            SharedNetwork(**KWARGS, node_encoder="knn")
        with self.assertRaisesRegex(ValueError, "neighborhood_layers belong to Deviator"):
            SharedNetwork(**KWARGS, node_encoder="transolver", neighborhood_layers=2)
        with self.assertRaisesRegex(ValueError, "node_encoder_options are a baseline's"):
            SharedNetwork(**KWARGS, node_encoder_options={"n_layers": 2})
        with self.assertRaisesRegex(ValueError, "Deviator's node encoder is its neighborhood attention"):
            Deviator(**KWARGS, node_encoder="transolver")

    def test_deviator_builds_its_own_node_encoder(self):
        model = Deviator(**KWARGS, neighborhood_layers=1)
        self.assertEqual((model.node_encoder, model.baseline_encoder, model.change_path), ("neighborhood", None, True))
        self.assertEqual(model.node_embedding[0].in_features, 3)
        self.assertEqual(len(model.neighborhood_blocks), 1)
        self.assertEqual(len(Deviator(**KWARGS).neighborhood_blocks), 2)  # the default when not given

    def test_baselines_have_no_change_path(self):
        for name in BASELINE_MODELS:
            with self.subTest(model=name):
                model = SharedNetwork(**KWARGS, node_encoder=name)
                self.assertFalse(model.change_path)
                self.assertFalse([key for key in model.state_dict() if "change" in key])
                self.assertIsNone(model.node_embedding)
                self.assertEqual(model.node_encoder_options, resolve_baseline_options(name, None))

    def test_ablation_is_the_network_without_the_change_path(self):
        torch.manual_seed(5)
        network = SharedNetwork(**KWARGS, neighborhood_layers=1)
        torch.manual_seed(5)
        ablation = Deviator(**KWARGS, neighborhood_layers=1, change_path=False)
        self.assertEqual(list(ablation.state_dict()), list(network.state_dict()))
        for (name, value), other in zip(ablation.state_dict().items(), network.state_dict().values()):
            torch.testing.assert_close(value, other, rtol=0, atol=0, msg=name)
        with self.assertRaisesRegex(RuntimeError, "no change path"):
            ablation.register_design(np.zeros((3, 3)), [(0, 1, 2)], torch.zeros(3, 3))

    def test_base_geometry_widens_a_baselines_node_input_only(self):
        first_layer = {"transolver": "net.preprocess", "geotransolver": "net.preprocess.0",
                       "meshgraphnet": "net.node_encoder"}
        for name in BASELINE_MODELS:
            with self.subTest(model=name):
                shapes = []
                for base_geometry in (False, True):
                    model = SharedNetwork(**KWARGS, node_encoder=name, node_encoder_options=SMALL_OPTIONS[name],
                                          base_geometry=base_geometry)
                    shapes.append({key: tuple(value.shape) for key, value in model.state_dict().items()})
                changed = {key: (shapes[0][key], shapes[1][key]) for key in shapes[0] if shapes[0][key] != shapes[1][key]}
                self.assertEqual(list(shapes[0]), list(shapes[1]))
                (key, (without, given)), = changed.items()  # one weight matrix: the first layer over the node features
                self.assertTrue(key.startswith(f"baseline_encoder.{first_layer[name]}"), key)
                self.assertEqual((without[1], given[1], without[0]), (3, 6, given[0]))
        with self.assertRaisesRegex(ValueError, "Deviator compares a design with the base design"):
            Deviator(**KWARGS, base_geometry=True)

    def test_node_encoder_parameter_counts(self):
        counts = {name: SharedNetwork(**KWARGS, node_encoder=name).node_encoder_parameter_count()
                  for name in BASELINE_MODELS}
        self.assertGreater(counts["geotransolver"], counts["transolver"])
        model = Deviator(**KWARGS)
        self.assertEqual(model.node_encoder_parameter_count(),
                         sum(p.numel() for p in model.node_embedding.parameters())
                         + sum(p.numel() for p in model.neighborhood_blocks.parameters()))
        self.assertEqual(set(BASELINE_DEFAULTS), set(BASELINE_MODELS))


class ToyDesigns:
    """Three toy designs of one quad grid, and each model built for them."""

    def setUp(self):
        nodes, self.quads = grid()
        moved = nodes.copy()
        moved[[6, 7, 11], 2] += [4.0, 6.0, 2.0]  # design 1 raises three nodes
        other = nodes.copy()
        other[[13, 14], 2] -= 5.0  # design 2 lowers two others
        self.raw = [nodes, moved, other]
        static = np.zeros((3, 3, len(STATIC_CHANNELS)), np.float32)
        for design, (changed, offsets) in enumerate((([], []), ([6, 7, 11], [4.0, 6.0, 2.0]), ([13, 14], [-5.0, -5.0]))):
            static[design, :len(changed), :3] = nodes[changed]
            static[design, :len(changed), 5] = offsets
        self.table = DesignChangeTable([0, 1, 2], static, [0, 3, 2])
        self.mean, self.scale = nodes.mean(axis=0), np.array([14.0, 11.0, 1.0])
        self.meshes = [torch.as_tensor((mesh - self.mean) / self.scale, dtype=torch.float32) for mesh in self.raw]
        for design, mesh in enumerate(self.meshes):
            self.table.register(mesh, design)
        self.load = torch.tensor([[0.2, -0.3], [0.2, -0.3], [-0.5, 0.4]])

    def model(self, name, **kwargs):
        """Deviator (with its change tokens registered) or a baseline, seeded."""
        torch.manual_seed(3)
        if name == "deviator":
            model = Deviator(**KWARGS, neighborhood_layers=1, neighborhood_k=6, **kwargs)
            if model.change_path:
                model.set_change_displacement_scale(5.0)
                model.design_changes = self.table
        else:
            model = SharedNetwork(**KWARGS, node_encoder=name, node_encoder_options=SMALL_OPTIONS[name],
                                         **kwargs)
        model.set_scalers(self.mean, self.scale, 0.0, 1.0)
        register_mesh_graphs(model, self.raw, [0, 1, 2], lambda mesh: (mesh - self.mean) / self.scale,
                             lambda design: self.quads)
        return model

    def predict(self, model, meshes=None, load=None, displacement=None):
        meshes = self.meshes if meshes is None else meshes
        load = self.load[:len(meshes)] if load is None else load
        mesh_batch = torch.cat([torch.full((len(mesh),), b) for b, mesh in enumerate(meshes)])
        time = torch.linspace(-1, 1, 5).repeat(len(meshes))
        time_batch = torch.arange(len(meshes)).repeat_interleave(5)
        extra = {} if displacement is None else {"displacement": torch.cat(displacement)}
        return model(torch.cat(meshes), mesh_batch, load, time, time_batch,
                     batch_size=len(meshes), **extra).reshape(len(meshes), -1)

    @staticmethod
    def open_change_path(model):
        """Deviator's readouts start at zero; give them weights so the change path acts."""
        with torch.no_grad():
            for block in getattr(model, "change_readouts", ()):
                block.output.weight.normal_()


class ModelTests(ToyDesigns, unittest.TestCase):
    def test_every_model_trains_and_reads_the_geometry(self):
        for name in MODELS:
            with self.subTest(model=name):
                model = self.model(name)
                self.open_change_path(model)
                model.train()
                output = self.predict(model)
                self.assertTrue(torch.isfinite(output).all())
                output.square().mean().backward()
                encoder = model.baseline_encoder or model.node_embedding
                grads = [p.grad for p in encoder.parameters() if p.grad is not None]
                self.assertTrue(grads and any(g.abs().sum() > 0 for g in grads))
                if name == "deviator":
                    self.assertTrue(all(block.output.weight.grad.abs().sum() > 0 for block in model.change_readouts))
                model.eval()
                with torch.no_grad():
                    output = self.predict(model)
                    # Designs 0 and 1 differ only in three z coordinates (and, for Deviator, the change tokens).
                    self.assertGreater((output[1] - output[0]).abs().max().item(), 1e-6)
                    # The output of one sample does not depend on the rest of the batch.
                    alone = self.predict(model, self.meshes[1:2])
                torch.testing.assert_close(alone[0], output[1], rtol=1e-4, atol=1e-5)

    def test_base_geometry_reads_each_designs_own_displacement(self):
        displacement = [torch.as_tensor((mesh - self.raw[0]) / 5.0, dtype=torch.float32) for mesh in self.raw]
        for name in BASELINE_MODELS:
            with self.subTest(model=name):
                model = self.model(name, base_geometry=True).eval()
                with torch.no_grad():
                    output = self.predict(model, displacement=displacement)
                    # The same mesh with another displacement: that sample changes, the others do not.
                    swapped = self.predict(model, displacement=[displacement[0], displacement[2], displacement[2]])
                    alone = self.predict(model, self.meshes[1:2], displacement=displacement[1:2])
                self.assertGreater((swapped[1] - output[1]).abs().max().item(), 1e-7)
                torch.testing.assert_close(swapped[[0, 2]], output[[0, 2]], rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(alone[0], output[1], rtol=1e-4, atol=1e-5)
                with self.assertRaisesRegex(ValueError, "displacement is the input of a baseline"):
                    self.predict(model)
                with self.assertRaisesRegex(ValueError, "displacement is the input of a baseline"):
                    self.predict(self.model(name), displacement=displacement)
                with self.assertRaisesRegex(ValueError, "displacement must have the mesh's shape"):
                    self.predict(model, displacement=[part[:, :2] for part in displacement])

    def test_meshgraphnet_needs_registered_edges(self):
        model = self.model("meshgraphnet")
        model.mesh_graphs = None
        with self.assertRaisesRegex(RuntimeError, "no mesh edges"):
            self.predict(model)


class LoadConditioningTests(ToyDesigns, unittest.TestCase):
    """The load location reaches every model the same way: FiLM on the shared pooling queries, nowhere else."""

    LOADS = torch.tensor([[0.2, -0.3]]), torch.tensor([[-0.9, 0.7]])

    def responses(self, model):
        model.eval()
        with torch.no_grad():
            return [self.predict(model, self.meshes[1:2], load) for load in self.LOADS]

    def test_the_load_enters_every_model_only_through_the_pooling_film(self):
        modules = {}
        for name in MODELS:
            with self.subTest(model=name):
                model = self.model(name)
                self.open_change_path(model)  # Deviator's change path acts, and must not read the load
                modules[name] = [(key, tuple(value.shape)) for key, value in model.named_parameters()
                                 if key.startswith(("load_embedding", "load_film"))]
                # The FiLM starts at identity: then no other part of the model sees the load location.
                first, second = self.responses(model)
                torch.testing.assert_close(first, second, rtol=0, atol=0)
                with torch.no_grad():
                    model.load_film.affine.weight.normal_()
                first, second = self.responses(model)
                self.assertGreater((first - second).abs().max().item(), 1e-7)
        # The same load embedding and FiLM, of the same shapes, in every model.
        self.assertEqual(len({tuple(entries) for entries in modules.values()}), 1)


class TrainerRoundTripTests(unittest.TestCase):
    """Each baseline and the ablation through train_hood.py on the toy campaign: train, save, reload, predict."""

    def test_baselines_and_ablation_train_reload_and_predict(self):
        import pandas as pd

        from deviator.data.hood import HoodGeometry
        from deviator.inference import Predictor
        from deviator.models.change_detection import DETECTOR_FILE
        from deviator.models.deviator import TABLE_FILE
        from deviator.models.meshgraphnet import GRAPH_FILE
        from toy_data import impact, mesh, training_args, write_dataset
        from train_hood import main

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory() as directory:
            root = write_dataset(Path(directory) / "data")
            geometry, _, _ = HoodGeometry.from_manifest(root / "manifest_local_edits.csv", root / "inp_files")
            runs = [(name, ["--model", name, "--model-options", json.dumps(SMALL_OPTIONS[name])], False)
                    for name in BASELINE_MODELS]
            runs.append(("deviator", ["--change-path", "false"], True))
            for name, flags, deviator in runs:
                with self.subTest(model=name):
                    run_dir = Path(directory) / name
                    main(training_args(root, run_dir, "--epochs", "1", "--dropout", "0", *flags, deviator=deviator))
                    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["architecture"]
                    if deviator:
                        self.assertEqual((saved["name"], saved["kwargs"]["change_path"]), ("Deviator", False))
                    else:
                        self.assertEqual(saved["name"], {"transolver": "Transolver", "geotransolver": "GeoTransolver",
                                                         "meshgraphnet": "MeshGraphNet"}[name])
                        self.assertEqual(saved["kwargs"]["node_encoder"], name)
                        self.assertEqual(saved["kwargs"]["node_encoder_options"],
                                         resolve_baseline_options(name, SMALL_OPTIONS[name]))
                        self.assertFalse([key for key in saved["kwargs"]
                                          if key.startswith(("neighborhood", "design_change", "change"))])
                    # No change path: no change nodes detected or saved.
                    self.assertFalse((run_dir / TABLE_FILE).exists() or (run_dir / DETECTOR_FILE).exists())
                    self.assertEqual((run_dir / GRAPH_FILE).is_file(), name == "meshgraphnet")
                    predictor = Predictor.from_run(run_dir)
                    self.assertFalse(predictor.model.change_path)
                    exported = pd.read_csv(run_dir / "test_acceleration_histories.csv")
                    rows = exported[exported["sample"] == 142 * 4 + 1]
                    np.testing.assert_allclose(predictor.predict(mesh(4), impact(1)), rows["acceleration_pred_g"],
                                               rtol=2e-5, atol=2e-5)
                    # A hood the run never saw: only MeshGraphNet needs its cells (for the mesh edges).
                    unseen = mesh(4)
                    unseen[:3, 2] += 1.0
                    if name == "meshgraphnet":
                        with self.assertRaisesRegex(ValueError, "cells"):
                            predictor.predict(unseen, impact(1))
                        prediction = predictor.predict(unseen, impact(1), cells=geometry.cells(4))
                    else:
                        prediction = predictor.predict(unseen, impact(1))
                    self.assertTrue(np.isfinite(prediction).all())

    def test_baselines_with_the_base_geometry_train_reload_and_predict(self):
        import pandas as pd

        from deviator.data.dataset import SCALERS_FILE, Scalers
        from deviator.inference import Predictor
        from toy_data import CHANGES, INNER_PANEL, impact, mesh, training_args, write_dataset
        from train_hood import main

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory() as directory:
            root = write_dataset(Path(directory) / "data")
            for name in BASELINE_MODELS:
                with self.subTest(model=name):
                    run_dir = Path(directory) / name
                    main(training_args(root, run_dir, "--epochs", "1", "--dropout", "0", "--model", name,
                                       "--model-options", json.dumps(SMALL_OPTIONS[name]), "--base-geometry", "true",
                                       deviator=False))
                    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                    self.assertTrue(config["architecture"]["kwargs"]["base_geometry"])
                    # N1 and N2 train: 16 nodes each, moved by 2 and 3 mm. Design 6 is the base.
                    scale = float(np.sqrt((2.0 ** 2 + 3.0 ** 2) / 2))
                    self.assertAlmostEqual(config["base_geometry"]["scale_mm"], scale, places=6)
                    scalers = Scalers.load_from(run_dir / SCALERS_FILE)
                    np.testing.assert_array_equal(scalers.base_mesh, INNER_PANEL)
                    displacement = scalers.transform_displacement(mesh(4))
                    self.assertEqual(np.count_nonzero(displacement[:, 2]), len(CHANGES["N4"]))
                    self.assertAlmostEqual(float(displacement[:, 2].min()), -2.5 / scale, places=6)
                    self.assertFalse(displacement[:, :2].any())
                    predictor = Predictor.from_run(run_dir)
                    exported = pd.read_csv(run_dir / "test_acceleration_histories.csv")
                    rows = exported[exported["sample"] == 142 * 4 + 1]
                    np.testing.assert_allclose(predictor.predict(mesh(4), impact(1)), rows["acceleration_pred_g"],
                                               rtol=2e-5, atol=2e-5)
                    with self.assertRaisesRegex(ValueError, "base design's node rows"):
                        predictor.scalers.transform_displacement(mesh(4)[:-1])

    def test_options_of_another_model_are_refused(self):
        from toy_data import training_args
        from train_hood import parse_args

        for argv in (["--model", "transolver", "--neighborhood-k", "3"],
                     ["--model", "meshgraphnet", "--change-path", "false"],
                     ["--model-options", '{"n_layers": 2}'],
                     ["--base-geometry", "true"],
                     ["--model", "transolver", "--model-options", '{"radii": [0.1]}']):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                parse_args(training_args("data", "run", *argv, deviator=False))
        args = parse_args(training_args("data", "run", "--model", "geotransolver", deviator=False))
        self.assertEqual(args.model_options, resolve_baseline_options("geotransolver", None))


# --------------------------------------------------------------------------- parity with PhysicsNeMo

HAS_PHYSICSNEMO = importlib.util.find_spec("physicsnemo") is not None
_STUB_DIR = None


def setUpModule():
    """Before any physicsnemo import: a torch_scatter stub so PhysicsNeMo's PyG path is enabled."""
    global _STUB_DIR
    if not HAS_PHYSICSNEMO or importlib.util.find_spec("torch_scatter") is not None:
        return
    _STUB_DIR = tempfile.TemporaryDirectory()
    root = Path(_STUB_DIR.name)
    (root / "torch_scatter").mkdir()
    (root / "torch_scatter" / "__init__.py").write_text(
        "import torch\n"
        "def scatter(src, index, dim=0, dim_size=None, reduce='sum'):\n"
        "    assert dim == 0\n"
        "    size = int(index.max()) + 1 if dim_size is None else dim_size\n"
        "    out = src.new_zeros((size, *src.shape[1:]))\n"
        "    expanded = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)\n"
        "    return out.scatter_reduce(0, expanded, src, reduce=reduce, include_self=False)\n", encoding="utf-8")
    info = root / "torch_scatter-2.1.2.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: torch_scatter\nVersion: 2.1.2\n", encoding="utf-8")
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()


def tearDownModule():
    if _STUB_DIR is not None:
        sys.path.remove(_STUB_DIR.name)
        _STUB_DIR.cleanup()


@unittest.skipUnless(HAS_PHYSICSNEMO, "physicsnemo is not installed (it needs torch>=2.13)")
class PhysicsNeMoParityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(2, 60, 7)
        self.positions = torch.rand(2, 60, 3)

    def test_transolver(self):
        from physicsnemo.models.transolver import Transolver as Upstream

        options = dict(n_layers=3, n_hidden=32, n_head=4, slice_num=8, mlp_ratio=2, dropout=0.0, act="gelu")
        torch.manual_seed(1)
        upstream = Upstream(functional_dim=4, embedding_dim=3, out_dim=16, use_te=False, **options).eval()
        torch.manual_seed(1)
        ours = Transolver(7, 16, **options).eval()
        # Same module order: the same seed gives PhysicsNeMo's initial weights.
        for name, value in upstream.state_dict().items():
            torch.testing.assert_close(ours.state_dict()[name], value, rtol=0, atol=0, msg=name)
        with torch.no_grad():
            ours.load_state_dict(upstream.state_dict(), strict=True)
            for block in ours.blocks:  # move off the initial temperatures and biases
                block.Attn.temperature.uniform_(0.3, 2.0)
            upstream.load_state_dict(ours.state_dict(), strict=True)
            expected = upstream(self.x[..., 3:], embedding=self.x[..., :3])
            torch.testing.assert_close(ours(self.x), expected, rtol=1e-5, atol=1e-5)

    def test_geotransolver_with_multiscale_ball_queries(self):
        import physicsnemo.nn.module.ball_query as ball_query
        from physicsnemo.models.geotransolver import GeoTransolver as Upstream

        # PhysicsNeMo picks its Warp kernel when warp is installed: the same neighbours in
        # another order, which the flattened-neighbour MLP sees. Compare with the torch backend.
        search = ball_query.radius_search
        ball_query.radius_search = lambda *args, **kwargs: search(*args, implementation="torch", **kwargs)
        self.addCleanup(setattr, ball_query, "radius_search", search)
        for mixing in ("weighted", "concat_project"):
            options = dict(n_layers=2, n_hidden=32, n_head=4, slice_num=8, mlp_ratio=2, dropout=0.0, act="gelu",
                           include_local_features=True, radii=[0.15, 0.4], neighbors_in_radius=[4, 9],
                           n_hidden_local=8, state_mixing_mode=mixing)
            upstream = Upstream(functional_dim=7, out_dim=16, geometry_dim=3, use_te=False, **options).eval()
            ours = GeoTransolver(7, 16, **options).eval()
            with torch.no_grad():
                ours.load_state_dict(upstream.state_dict(), strict=True)
                for block in ours.blocks:
                    block.Attn.temperature.uniform_(0.3, 2.0)
                    if mixing == "weighted":
                        block.Attn.state_mixing.fill_(0.7)
                upstream.load_state_dict(ours.state_dict(), strict=True)
                expected = upstream(self.x, local_positions=self.positions, geometry=self.positions)
                torch.testing.assert_close(ours(self.x, self.positions), expected, rtol=1e-5, atol=1e-5)
                # The path the model takes: one mesh, nearest-neighbour indices computed once per design.
                neighbors = device_neighbors(self.positions[0], 9)
                graphs = {4: neighbors, 9: neighbors}
                torch.testing.assert_close(ours(self.x[:1], self.positions[:1], graphs), expected[:1],
                                           rtol=1e-5, atol=1e-5)

    def test_ball_query(self):
        from physicsnemo.nn.functional import radius_search

        points = self.positions[:1]
        _, upstream = radius_search(points, points, 0.2, 7, return_points=True, implementation="torch")
        torch.testing.assert_close(ball_query_points(points, points, 0.2, 7), upstream.reshape(1, 60, 7, 3))

    def test_meshgraphnet(self):
        from physicsnemo.models.meshgraphnet import MeshGraphNet as Upstream
        from torch_geometric.data import Data

        nodes, quads = grid(6, 5)
        edges = torch.as_tensor(cell_edges(quads))
        features = torch.randn(len(nodes), 7)
        edge_features = torch.randn(edges.shape[1], 4)
        for aggregation in ("sum", "mean"):
            options = dict(processor_size=3, hidden_dim_processor=16, hidden_dim_node_encoder=16,
                           hidden_dim_edge_encoder=16, hidden_dim_node_decoder=16, aggregation=aggregation)
            torch.manual_seed(2)
            upstream = Upstream(7, 4, 5, **options).eval()
            torch.manual_seed(2)
            ours = MeshGraphNet(7, 4, 5, **options).eval()
            for name, value in upstream.state_dict().items():
                torch.testing.assert_close(ours.state_dict()[name], value, rtol=0, atol=0, msg=name)
            graph = Data(edge_index=edges, num_nodes=len(nodes))
            with torch.no_grad():
                expected = upstream(features, edge_features, graph)
                torch.testing.assert_close(ours(features, edge_features, edges), expected, rtol=1e-5, atol=1e-5)
            # Recomputing the processor in backward changes nothing but memory.
            ours.train()
            checkpointed = MeshGraphNet(7, 4, 5, checkpoint_processor=True, **options).train()
            checkpointed.load_state_dict(ours.state_dict())
            for model in (ours, checkpointed):
                model.zero_grad()
                model(features, edge_features, edges).square().sum().backward()
            for (name, a), b in zip(ours.named_parameters(), checkpointed.parameters()):
                torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-6, msg=name)


if __name__ == "__main__":
    unittest.main()
