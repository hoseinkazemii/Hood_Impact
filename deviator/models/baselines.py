"""The literature baselines as node encoders of the shared network: Transolver, GeoTransolver, MeshGraphNet.

A baseline is ``SharedNetwork(node_encoder=<name>)`` (network.py): the baseline's model maps
the node coordinates (N, 3) to node features (N, width) in place of Deviator's
neighborhood attention. Everything else is the same for every model: the load-conditioned
(FiLM) pooling into latent tokens, latent mixing and the Fourier time decoder. The
baselines have no change path: no change-node detection, no change readout, no change
information of any kind, and, like Deviator's node encoder, no load input (the load enters
only through the shared pooling).

The one exception is the side experiment ``base_geometry=True`` (--base-geometry true, never the
main comparison): the baseline also reads each node's displacement from the base design, three
more node features beside its coordinates; nothing else in the model changes.

The models are ports of NVIDIA PhysicsNeMo 2.3.0 (transolver.py, geotransolver.py,
meshgraphnet.py), copied rather than imported because PhysicsNeMo needs torch>=2.13 and
MeshGraphNet needs PyTorch Geometric. GeoTransolver's ball-query distances and
MeshGraphNet's edge features use isotropic units: centred mesh coordinates divided by the
largest axis scale of the mesh scaler; MeshGraphNet's edge offsets and lengths are further
divided by the mesh's median edge length.
"""
from __future__ import annotations

import json

import torch
from torch import Tensor, nn

from .geotransolver import GeoTransolver
from .meshgraphnet import MeshGraphNet
from .transolver import Transolver

# --model names of the baselines, and their names in papers and config.json.
BASELINE_MODELS = ("transolver", "geotransolver", "meshgraphnet")
BASELINE_NAMES = {"transolver": "Transolver", "geotransolver": "GeoTransolver", "meshgraphnet": "MeshGraphNet"}

# PhysicsNeMo's defaults, except GeoTransolver's include_local_features (upstream False):
# the multi-scale ball-query features are what makes it geometry-aware.
BASELINE_DEFAULTS = {
    "transolver": {"n_layers": 4, "n_hidden": 256, "n_head": 8, "slice_num": 32, "mlp_ratio": 4,
                   "dropout": 0.0, "act": "gelu"},
    "geotransolver": {"n_layers": 4, "n_hidden": 256, "n_head": 8, "slice_num": 32, "mlp_ratio": 4,
                      "dropout": 0.0, "act": "gelu", "include_local_features": True,
                      "radii": [0.05, 0.25], "neighbors_in_radius": [8, 32], "n_hidden_local": 32,
                      "state_mixing_mode": "weighted"},
    "meshgraphnet": {"processor_size": 15, "mlp_activation_fn": "relu", "num_layers_node_processor": 2,
                     "num_layers_edge_processor": 2, "hidden_dim_processor": 128, "hidden_dim_node_encoder": 128,
                     "num_layers_node_encoder": 2, "hidden_dim_edge_encoder": 128, "num_layers_edge_encoder": 2,
                     "hidden_dim_node_decoder": 128, "num_layers_node_decoder": 2, "aggregation": "sum",
                     # Memory only (outputs unchanged): recompute each edge+node step in backward,
                     # PhysicsNeMo's num_processor_checkpoint_segments = processor_size. An 18k-node
                     # hood needs it: ~5 GB of edge activations per sample without it.
                     "checkpoint_processor": True},
}


def resolve_baseline_options(model: str, options: dict | None) -> dict:
    """The baseline's full option dict: PhysicsNeMo defaults overridden by ``options``."""
    if model not in BASELINE_MODELS:
        raise ValueError(f"The baselines are {BASELINE_MODELS}; got {model!r}")
    options = dict(options or {})
    unknown = sorted(set(options) - set(BASELINE_DEFAULTS[model]))
    if unknown:
        raise ValueError(f"Unknown {model} options {unknown}; known: {sorted(BASELINE_DEFAULTS[model])}")
    resolved = {**BASELINE_DEFAULTS[model], **options}
    return json.loads(json.dumps(resolved))  # plain JSON values (lists, not tuples), as config.json stores them


class BaselineNodeEncoder(nn.Module):
    """One baseline as the shared network's node encoder: node coordinates (N, 3) -> node features (N, width).

    ``features`` (N, in_dim): the normalized mesh (3), the input Deviator's node encoder
    reads too; with the side experiment's base_geometry, also each node's displacement
    from the base design (6). ``positions`` (N, 3): the mesh in isotropic units (centred, divided by the
    mesh scaler's largest axis scale), for GeoTransolver's ball queries and
    MeshGraphNet's edge features. ``neighbors``: (N, K) nearest-node indices in
    ascending distance, K = the largest ball-query count (GeoTransolver only).
    ``edges``: (2, E) mesh edges (MeshGraphNet only).
    """

    def __init__(self, model: str, width: int, options: dict, in_dim: int = 3):
        super().__init__()
        options = resolve_baseline_options(model, options)
        self.model = model
        if model == "transolver":
            self.net = Transolver(in_dim, width, **options)
        elif model == "geotransolver":
            self.net = GeoTransolver(in_dim, width, **options)
        else:
            self.net = MeshGraphNet(in_dim, 4, width, **options)

    @property
    def ball_query_count(self) -> int:
        """K of the kNN graph GeoTransolver's ball queries need (0: none needed)."""
        if self.model != "geotransolver" or not self.net.include_local_features:
            return 0
        return max(self.net.neighbors_in_radius)

    def forward(self, features: Tensor, positions: Tensor, neighbors: Tensor | None = None,
                edges: Tensor | None = None) -> Tensor:
        if self.model == "transolver":
            return self.net(features[None])[0]
        if self.model == "geotransolver":
            graphs = None if neighbors is None else {k: neighbors for k in self.net.neighbors_in_radius}
            return self.net(features[None], positions[None], graphs)[0]
        if edges is None:
            raise ValueError("MeshGraphNet needs the mesh edges")
        src, dst = edges
        offset = positions[src] - positions[dst]
        length = offset.norm(dim=-1, keepdim=True)
        # Offsets in units of this mesh's median edge length (no length set by hand).
        scale = length.median().detach().clamp_min(1e-12)
        return self.net(features, torch.cat((offset, length), dim=-1) / scale, edges)
