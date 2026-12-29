"""A trained run as a predictor: a design's raw mesh and load location in, its response out.

    predictor = Predictor.from_run("runs/hood/<run>")
    acceleration = predictor.predict(mesh_xyz, impact_xy, cells=inner_panel_elements)

A design the run was not trained on needs its ``cells`` (elements as rows of ``mesh_xyz``):
Deviator's change-node detector then compares it with the run's reference design, without
node IDs, and MeshGraphNet reads its mesh edges from them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .data.dataset import SCALERS_FILE, Scalers
from .models import build_model, saved_model
from .models.change_detection import DETECTOR_FILE, DesignChangeDetector
from .models.deviator import TABLE_FILE, DesignChangeTable
from .models.meshgraphnet import GRAPH_FILE, MeshEdgeTable
from .training import BEST_CHECKPOINT
from .utils import read_json

TIMES_FILE = "prediction_times.npy"


class Predictor:
    """Inference in physical units at the run's output times (``time_points``)."""

    def __init__(self, model, scalers, time_points, device="cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.scalers = scalers
        self.time_points = np.asarray(time_points, dtype=np.float32).copy()

    @classmethod
    def from_run(cls, run_dir, device="cpu", neighbor_cache_dir=None, checkpoint=BEST_CHECKPOINT):
        run_dir = Path(run_dir)
        model, kwargs = saved_model(read_json(run_dir / "config.json"))
        network = build_model(model, kwargs)
        state = torch.load(run_dir / checkpoint, map_location="cpu", weights_only=True)
        network.load_state_dict(state["model_state_dict"], strict=True)
        if network.change_path:
            network.design_changes = DesignChangeTable.load(run_dir / TABLE_FILE)
            network.change_detector = DesignChangeDetector.load(run_dir / DETECTOR_FILE)
        if network.needs_mesh_edges:
            network.mesh_graphs = MeshEdgeTable.load(run_dir / GRAPH_FILE)
        if network.neighborhood_blocks and neighbor_cache_dir is not None:
            network.neighbor_cache.directory = Path(neighbor_cache_dir).expanduser()
        scalers = Scalers.load_from(run_dir / SCALERS_FILE)
        return cls(network, scalers, np.load(run_dir / TIMES_FILE, allow_pickle=False), device=device)

    @torch.no_grad()
    def predict(self, mesh_xyz, load_xy, time_points=None, cells=None):
        """The response at ``time_points`` (default: the run's output times) of one design under one load."""
        mesh = np.asarray(mesh_xyz, dtype=np.float32)
        load = np.asarray(load_xy, dtype=np.float32)
        times = self.time_points if time_points is None else np.asarray(time_points, dtype=np.float32)
        if mesh.ndim != 2 or mesh.shape[1] != 3 or not len(mesh):
            raise ValueError("mesh_xyz must have shape (N, 3), with at least one node")
        if load.shape != (2,):
            raise ValueError("load_xy must have shape (2,), in the mesh's coordinate frame")
        if times.ndim != 1 or not len(times) or np.any(np.diff(times) <= 0):
            raise ValueError("time_points must be a nonempty, strictly increasing vector")
        if not all(np.isfinite(array).all() for array in (mesh, load, times)):
            raise ValueError("Mesh, load and times must all be finite")

        def tensor(array):
            return torch.as_tensor(array, dtype=torch.float32, device=self.device)

        model = self.model
        normalized_mesh = tensor(self.scalers.transform_mesh(mesh))
        if model.change_path and (model.design_changes is None or not model.design_changes.known(normalized_mesh)):
            if cells is None:
                raise ValueError("This design is not one the run was trained on: pass its cells (elements as rows "
                                 "of mesh_xyz) so the change-node detector can compare it with the reference")
            model.register_design(mesh, cells, normalized_mesh)
        if model.needs_mesh_edges and (model.mesh_graphs is None or not model.mesh_graphs.known(normalized_mesh)):
            if cells is None:
                raise ValueError("MeshGraphNet reads the design's mesh edges: pass its cells")
            model.register_mesh_graph(normalized_mesh, cells)
        if model.neighborhood_blocks:
            model.neighbor_cache.register_geometry(mesh, normalized_mesh * model.mesh_scale, model.neighborhood_k)
        # A baseline of the side experiment reads the design's displacement from the base design, node by node.
        displacement = tensor(self.scalers.transform_displacement(mesh)) if model.base_geometry else None
        prediction = model(normalized_mesh, torch.zeros(len(mesh), dtype=torch.long, device=self.device),
                           tensor(self.scalers.transform_load(load)).unsqueeze(0),
                           tensor(self.scalers.transform_time(times)),
                           torch.zeros(len(times), dtype=torch.long, device=self.device), batch_size=1,
                           displacement=displacement)
        return self.scalers.inverse_transform_response(prediction.cpu().numpy())
