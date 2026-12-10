"""The literature baselines Deviator is compared with: Transolver, GeoTransolver, MeshGraphNet.

Each baseline is the shared network of mesh_impact_history.py (MeshImpactHistoryNet)
with the baseline's model as the node encoder, in place of Deviator's neighborhood
attention. Everything else is the same for every model: the impact-conditioned
(FiLM) pooling into latent tokens, latent mixing and the Fourier time decoder.
The baselines have no change path: no change-node detection, no change readout,
no change information of any kind; they read the mesh (and the impact location,
through the shared pooling) exactly as Deviator's network does. Every baseline
maps the node coordinates (N, 3) to node features (N, width), which the shared
pooling reads.

The three models are ports of NVIDIA PhysicsNeMo 2.3.0 (Apache-2.0,
https://github.com/NVIDIA/physicsnemo), copied rather than imported because
PhysicsNeMo needs torch>=2.13 and MeshGraphNet needs PyTorch Geometric. Module
and parameter names are PhysicsNeMo's, so upstream weights load unchanged
(tests/test_baseline_models.py checks the outputs against PhysicsNeMo with
copied weights). Only the paths these runs use are ported: unstructured mesh,
no Transformer Engine, no Transolver++ ("plus"), no time input, no activation
checkpointing except MeshGraphNet's processor segments.

* Transolver (Wu et al., ICML 2024; physicsnemo.models.transolver). Physics
  attention: nodes are softly assigned to ``slice_num`` slices per head,
  attention runs among slice tokens, and the result is broadcast back. The
  Transolver code in PhysicsNeMo is modified from https://github.com/thuml/Transolver,
  which carries this notice:

      MIT License

      Copyright (c) 2024 THUML @ Tsinghua University

      Permission is hereby granted, free of charge, to any person obtaining a copy
      of this software and associated documentation files (the "Software"), to deal
      in the Software without restriction, including without limitation the rights
      to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
      copies of the Software, and to permit persons to whom the Software is
      furnished to do so, subject to the following conditions:

      The above copyright notice and this permission notice shall be included in all
      copies or substantial portions of the Software.

      THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
      IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
      FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
      AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
      LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
      OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
      SOFTWARE.

* GeoTransolver (physicsnemo.models.geotransolver). Transolver blocks whose
  slice tokens also cross-attend to a geometry context (GALE), built from the
  mesh points and, with ``include_local_features`` (on here: the multi-scale
  part of the method), from ball queries at several radii, which also add
  per-node local features. The geometry is the mesh itself. Ball queries use
  PhysicsNeMo's torch semantics: the K nearest points within the radius, by
  distance, zero vectors for the rest (the Warp kernel PhysicsNeMo uses on GPU
  returns the same set in another order). Distances are in isotropic units:
  centred mesh coordinates divided by the largest axis scale of the mesh scaler.
* MeshGraphNet (Pfaff et al., ICLR 2021; physicsnemo.models.meshgraphnet).
  Encode-process-decode message passing on the mesh edges, taken from the
  element connectivity (``cell_edges``), both directions. Edge features: the
  offset between the two nodes and its length, in units of the mesh's median
  edge length (Deviator's neighborhood attention measures its offsets the same
  way). Scatter sums use index_add, not torch_scatter.

No baseline receives the impact location: as for Deviator's node encoder, it
enters only through the shared FiLM pooling (mesh_impact_history.py).

Copyright of the PhysicsNeMo code: NVIDIA CORPORATION & AFFILIATES, Apache License 2.0.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from mesh_neighborhood import NeighborGraphCache

# --model names of the baselines, and their names in papers and config.json.
BASELINE_MODELS = ("transolver", "geotransolver", "meshgraphnet")
BASELINE_NAMES = {"transolver": "Transolver", "geotransolver": "GeoTransolver", "meshgraphnet": "MeshGraphNet"}
GRAPH_FILE = "mesh_graph_edges.npz"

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

ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh, "elu": nn.ELU}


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


def _activation(name: str) -> nn.Module:
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {name!r}; known: {sorted(ACTIVATIONS)}")
    return ACTIVATIONS[name]()


# --------------------------------------------------------------------------- Transolver


class Mlp(nn.Module):
    """physicsnemo.nn.Mlp without batch norm, spectral norm or Transformer Engine: ``layers`` Sequential."""

    def __init__(self, in_features: int, hidden_features: int | list[int], out_features: int,
                 act_layer: str | type[nn.Module] = "gelu", drop: float = 0.0):
        super().__init__()
        hidden = [hidden_features] if isinstance(hidden_features, int) else list(hidden_features)
        activation = _activation(act_layer) if isinstance(act_layer, str) else act_layer()
        dims = [in_features, *hidden, out_features]
        layers: list[nn.Module] = []
        for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            is_last = index == len(dims) - 2
            layers.append(nn.Linear(in_dim, out_dim))
            if not is_last:
                layers.append(activation)
            if drop != 0:
                layers.append(nn.Dropout(drop))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


def _project_input(x, project_x, heads, dim_head, project_fx=None):
    """(B, N, C) -> (B, N, heads, dim_head) projections, as physics_attention._project_input."""
    px = project_x(x).unflatten(-1, (heads, dim_head))
    if project_fx is None:
        return px
    return px, project_fx(x).unflatten(-1, (heads, dim_head))


def _compute_slices_from_projections(slice_projections, fx, temperature):
    """Slice weights (B, N, H, S) and slice tokens (B, H, S, D); Transolver's softmax path (plus=False)."""
    clamped_temp = torch.clamp(temperature, min=0.5, max=5).to(slice_projections.dtype)
    slice_weights = F.softmax(slice_projections / clamped_temp, dim=-1).to(slice_projections.dtype)
    slice_norm = slice_weights.sum(1) + 0.01
    normed_weights = slice_weights / slice_norm[:, None, :, :]
    slice_token = torch.matmul(normed_weights.permute(0, 2, 3, 1), fx.permute(0, 2, 1, 3))
    return slice_weights, slice_token


class PhysicsAttentionIrregularMesh(nn.Module):
    """Physics attention on an unstructured mesh (physicsnemo.nn.module.physics_attention)."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0, slice_num: int = 64):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim, self.dim_head, self.heads = dim, dim_head, heads
        self.scale = dim_head ** -0.5
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.ones([1, 1, heads, 1]) * 0.5)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        torch.nn.init.orthogonal_(self.in_project_slice.weight)
        self.qkv_project = nn.Linear(dim_head, 3 * dim_head, bias=False)
        self.out_linear = nn.Linear(inner_dim, dim)
        self.out_dropout = nn.Dropout(dropout)
        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_fx = nn.Linear(dim, inner_dim)

    def project_input_onto_slices(self, x):
        return _project_input(x, self.in_project_x, self.heads, self.dim_head, self.in_project_fx)

    def _compute_slices_from_projections(self, slice_projections, fx):
        return _compute_slices_from_projections(slice_projections, fx, self.temperature)

    def _compute_slice_attention_sdpa(self, slice_tokens):
        qkv = self.qkv_project(slice_tokens).unflatten(-1, (3, self.dim_head))
        q, k, v = qkv.unbind(3)
        return F.scaled_dot_product_attention(q, k, v, is_causal=False)

    def _project_attention_outputs(self, out_slice_token, slice_weights):
        out_x = torch.einsum("bths,bhsd->bthd", slice_weights, out_slice_token).flatten(-2)
        return self.out_dropout(self.out_linear(out_x))

    def forward(self, x: Tensor) -> Tensor:
        x_mid, fx_mid = self.project_input_onto_slices(x)
        slice_weights, slice_tokens = self._compute_slices_from_projections(self.in_project_slice(x_mid), fx_mid)
        return self._project_attention_outputs(self._compute_slice_attention_sdpa(slice_tokens), slice_weights)


class TransolverBlock(nn.Module):
    def __init__(self, num_heads: int, hidden_dim: int, dropout: float, act: str = "gelu", mlp_ratio: int = 4,
                 last_layer: bool = False, out_dim: int = 1, slice_num: int = 32):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = PhysicsAttentionIrregularMesh(hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads,
                                                  dropout=dropout, slice_num=slice_num)
        self.ln_mlp1 = nn.Sequential(nn.LayerNorm(hidden_dim),
                                     Mlp(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, act_layer=act))
        if last_layer:
            self.ln_mlp2 = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, out_dim))

    def forward(self, fx: Tensor) -> Tensor:
        fx = self.Attn(self.ln_1(fx)) + fx
        fx = self.ln_mlp1(fx) + fx
        return self.ln_mlp2(fx) if self.last_layer else fx


class Transolver(nn.Module):
    """physicsnemo.models.transolver.Transolver on an unstructured mesh (B, N, C_in) -> (B, N, out_dim).

    Upstream concatenates (embedding, fx); here the caller passes that
    concatenation as one input of ``in_dim`` channels.
    """

    def __init__(self, in_dim: int, out_dim: int, n_layers: int = 4, n_hidden: int = 256, dropout: float = 0.0,
                 n_head: int = 8, act: str = "gelu", mlp_ratio: int = 4, slice_num: int = 32):
        super().__init__()
        if n_hidden % n_head:
            raise ValueError(f"Transolver requires n_hidden % n_head == 0; got {n_hidden}, {n_head}")
        if n_layers < 1:
            raise ValueError("Transolver needs at least one layer")
        self.preprocess = Mlp(in_dim, n_hidden * 2, n_hidden, act_layer=act)
        self.n_hidden = n_hidden
        self.blocks = nn.ModuleList([
            TransolverBlock(num_heads=n_head, hidden_dim=n_hidden, dropout=dropout, act=act, mlp_ratio=mlp_ratio,
                            out_dim=out_dim, slice_num=slice_num, last_layer=index == n_layers - 1)
            for index in range(n_layers)
        ])
        self.apply(self._init_weights)  # overrides the orthogonal slice init, as upstream

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def forward(self, fx: Tensor) -> Tensor:
        fx = self.preprocess(fx)
        for block in self.blocks:
            fx = block(fx)
        return fx


# --------------------------------------------------------------------------- GeoTransolver


def ball_query_points(points: Tensor, queries: Tensor, radius: float, max_points: int,
                      neighbors: Tensor | None = None) -> Tensor:
    """(B, Q, max_points, 3): for each query, its ``max_points`` nearest points within ``radius``.

    PhysicsNeMo's radius_search(points, queries, radius, max_points,
    return_points=True), torch backend: neighbours sorted by distance, absolute
    coordinates, zeros where fewer points are in range. ``neighbors`` (Q, K),
    K >= max_points, the precomputed nearest points of every query in
    ascending distance, skips the search (B must be 1).
    """
    batch = points.shape[0]
    if neighbors is None:
        found = []
        for b in range(batch):
            k = min(max_points, points.shape[1])
            found.append(torch.cat([torch.cdist(queries[b, start:start + 4096], points[b])
                                    .topk(k, dim=1, largest=False).indices
                                    for start in range(0, queries.shape[1], 4096)]))
        neighbors = torch.stack(found)
    else:
        if batch != 1:
            raise ValueError("Precomputed neighbors serve one mesh (batch 1)")
        neighbors = neighbors[None, :, :max_points]
    gathered = torch.stack([points[b][neighbors[b]] for b in range(batch)])  # (B, Q, k, 3)
    inside = (gathered - queries[:, :, None, :]).norm(dim=-1) <= radius
    gathered = torch.where(inside[..., None], gathered, gathered.new_zeros(()))
    if gathered.shape[2] < max_points:
        gathered = F.pad(gathered, (0, 0, 0, max_points - gathered.shape[2]))
    return gathered


class GALE(PhysicsAttentionIrregularMesh):
    """Physics attention whose slice tokens also cross-attend to the geometry context (physicsnemo.nn.GALE)."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0, slice_num: int = 64,
                 context_dim: int = 0, state_mixing_mode: str = "weighted"):
        super().__init__(dim, heads, dim_head, dropout, slice_num)
        self.cross_q = nn.Linear(dim_head, dim_head)
        self.cross_k = nn.Linear(context_dim, dim_head)
        self.cross_v = nn.Linear(context_dim, dim_head)
        self.state_mixing_mode = state_mixing_mode
        if state_mixing_mode == "weighted":
            self.state_mixing = nn.Parameter(torch.tensor(0.0))
        elif state_mixing_mode == "concat_project":
            self.concat_project = nn.Sequential(nn.Linear(2 * dim_head, dim_head), nn.GELU())
        else:
            raise ValueError(f"Invalid state_mixing_mode {state_mixing_mode!r}; expected weighted or concat_project")

    def forward(self, x: Tensor, context: Tensor | None = None) -> Tensor:
        x_mid, fx_mid = self.project_input_onto_slices(x)
        slice_weights, slice_tokens = self._compute_slices_from_projections(self.in_project_slice(x_mid), fx_mid)
        out = self._compute_slice_attention_sdpa(slice_tokens)
        if context is not None:
            cross = F.scaled_dot_product_attention(self.cross_q(slice_tokens), self.cross_k(context),
                                                   self.cross_v(context), is_causal=False)
            if self.state_mixing_mode == "weighted":
                weight = torch.sigmoid(self.state_mixing)
                out = weight * out + (1 - weight) * cross
            else:
                out = self.concat_project(torch.cat([out, cross], dim=-1))
        return self._project_attention_outputs(out, slice_weights)


class GALEBlock(nn.Module):
    """physicsnemo.nn.GALEBlock for one stream; ``last_layer`` is stored but unused, as upstream."""

    def __init__(self, num_heads: int, hidden_dim: int, dropout: float, act: str = "gelu", mlp_ratio: int = 4,
                 last_layer: bool = False, slice_num: int = 32, context_dim: int = 0,
                 state_mixing_mode: str = "weighted"):
        super().__init__()
        self.last_layer = last_layer
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.Attn = GALE(hidden_dim, heads=num_heads, dim_head=hidden_dim // num_heads, dropout=dropout,
                         slice_num=slice_num, context_dim=context_dim, state_mixing_mode=state_mixing_mode)
        self.ln_mlp1 = nn.Sequential(nn.LayerNorm(hidden_dim),
                                     Mlp(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, act_layer=act))

    def forward(self, fx: Tensor, global_context: Tensor | None) -> Tensor:
        fx = self.Attn(self.ln_1(fx), global_context) + fx
        return self.ln_mlp1(fx) + fx


class ContextProjector(nn.Module):
    """Points (B, N, C) -> slice tokens (B, heads, slices, dim_head) (geotransolver.context_projector)."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, dropout: float = 0.0, slice_num: int = 64):
        super().__init__()
        inner_dim = dim_head * heads
        self.dim_head, self.heads = dim_head, heads
        self.scale = dim_head ** -0.5
        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_fx = nn.Linear(dim, inner_dim)
        self.softmax = nn.Softmax(dim=-1)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        self.temperature = nn.Parameter(torch.ones([1, 1, heads, 1]) * 0.5)

    def forward(self, x: Tensor) -> Tensor:
        projected_x, feature_projection = _project_input(x, self.in_project_x, self.heads, self.dim_head,
                                                         self.in_project_fx)
        return _compute_slices_from_projections(self.in_project_slice(projected_x), feature_projection,
                                                self.temperature)[1]


class GeometricFeatureProcessor(nn.Module):
    """Ball query at one radius, flattened neighbour coordinates, MLP, tanh."""

    def __init__(self, radius: float, neighbors_in_radius: int, feature_dim: int, hidden_dim: int):
        super().__init__()
        self.radius, self.neighbors_in_radius = float(radius), int(neighbors_in_radius)
        self.mlp = Mlp(feature_dim * neighbors_in_radius, [hidden_dim, hidden_dim // 2], hidden_dim,
                       act_layer=nn.GELU)

    def forward(self, query_points: Tensor, key_features: Tensor, neighbors: Tensor | None = None) -> Tensor:
        # BQWarp(query_points, key_features): radius_search(points=query_points, queries=key_features).
        found = ball_query_points(query_points, key_features, self.radius, self.neighbors_in_radius, neighbors)
        return torch.tanh(self.mlp(found.flatten(-2)))


class MultiScaleFeatureExtractor(nn.Module):
    def __init__(self, geometry_dim: int, radii, neighbors_in_radius, hidden_dim: int, n_head: int, dim_head: int,
                 dropout: float = 0.0, slice_num: int = 64):
        super().__init__()
        self.num_scales = len(radii)
        self.processors = nn.ModuleList([
            GeometricFeatureProcessor(radii[i], neighbors_in_radius[i], geometry_dim, hidden_dim)
            for i in range(self.num_scales)])
        self.tokenizers = nn.ModuleList([
            ContextProjector(hidden_dim, n_head, dim_head, dropout, slice_num) for _ in range(self.num_scales)])


class GlobalContextBuilder(nn.Module):
    """Geometry context of one stream: multi-scale ball-query tokens (optional), then the geometry's own tokens."""

    def __init__(self, geometry_dim: int, radii, neighbors_in_radius, n_hidden_local: int, n_hidden: int,
                 n_head: int, dropout: float, slice_num: int, include_local_features: bool):
        super().__init__()
        dim_head = n_hidden // n_head
        context_dim = 0
        if include_local_features:
            self.local_extractors = nn.ModuleList([MultiScaleFeatureExtractor(
                geometry_dim, radii, neighbors_in_radius, n_hidden_local, n_head, dim_head, dropout, slice_num)])
            context_dim += dim_head * len(radii)
        else:
            self.local_extractors = None
        self.geometry_tokenizer = ContextProjector(geometry_dim, n_head, dim_head, dropout, slice_num)
        context_dim += dim_head
        self.global_tokenizer = None
        self._context_dim = context_dim

    def get_context_dim(self) -> int:
        return self._context_dim

    def build_context(self, positions: Tensor, geometry: Tensor, neighbors=None):
        """(context (B, H, S, context_dim), local features (B, N, n_hidden_local * scales) or None).

        Upstream calls each processor twice, once with the geometry points as
        queries (context) and once with the node positions as queries (local
        features). The geometry here is the mesh itself, so both calls are the
        same function of the same points; it runs once and serves both.
        ``neighbors``: {K: (N, >=K) nearest-node indices}, or None to search.
        """
        context_parts, local_features = [], None
        if self.local_extractors is not None:
            extractor = self.local_extractors[0]
            local_features = []
            for processor, tokenizer in zip(extractor.processors, extractor.tokenizers):
                index = None if neighbors is None else neighbors[processor.neighbors_in_radius]
                features = processor(positions, geometry, index)
                context_parts.append(tokenizer(features))
                local_features.append(features)
            local_features = torch.cat(local_features, dim=-1)
        context_parts.append(self.geometry_tokenizer(geometry))
        return torch.cat(context_parts, dim=-1), local_features


class GeoTransolver(nn.Module):
    """physicsnemo.models.geotransolver.GeoTransolver, one stream, geometry = the mesh points, no global input."""

    def __init__(self, in_dim: int, out_dim: int, n_layers: int = 4, n_hidden: int = 256, dropout: float = 0.0,
                 n_head: int = 8, act: str = "gelu", mlp_ratio: int = 4, slice_num: int = 32,
                 include_local_features: bool = True, radii=(0.05, 0.25), neighbors_in_radius=(8, 32),
                 n_hidden_local: int = 32, state_mixing_mode: str = "weighted", geometry_dim: int = 3):
        super().__init__()
        if n_head <= 0 or n_hidden % n_head:
            raise ValueError(f"GeoTransolver requires n_hidden % n_head == 0; got {n_hidden}, {n_head}")
        if len(radii) != len(neighbors_in_radius) or not len(radii):
            raise ValueError("radii and neighbors_in_radius need one entry per scale")
        if any(r <= 0 for r in radii) or any(int(k) < 1 for k in neighbors_in_radius):
            raise ValueError("Ball-query radii and neighbour counts must be positive")
        self.include_local_features = include_local_features
        self.radii = list(radii) if include_local_features else []
        self.neighbors_in_radius = [int(k) for k in neighbors_in_radius] if include_local_features else []
        self.context_builder = GlobalContextBuilder(geometry_dim, radii, neighbors_in_radius, n_hidden_local,
                                                    n_hidden, n_head, dropout, slice_num, include_local_features)
        context_dim = self.context_builder.get_context_dim()
        self.preprocess = nn.ModuleList([Mlp(in_dim, n_hidden * 2, n_hidden, act_layer=act)])
        self.n_hidden = n_hidden
        effective_hidden = n_hidden + n_hidden_local * len(self.radii)
        self.blocks = nn.ModuleList([
            GALEBlock(num_heads=n_head, hidden_dim=effective_hidden, dropout=dropout, act=act, mlp_ratio=mlp_ratio,
                      slice_num=slice_num, last_layer=index == n_layers - 1, context_dim=context_dim,
                      state_mixing_mode=state_mixing_mode)
            for index in range(n_layers)])
        self.ln_mlp_out = nn.ModuleList([nn.Sequential(nn.LayerNorm(effective_hidden),
                                                       nn.Linear(effective_hidden, out_dim))])

    def forward(self, local_embedding: Tensor, local_positions: Tensor, neighbors=None) -> Tensor:
        """local_embedding (B, N, in_dim); local_positions (B, N, 3), also the geometry."""
        context, local_features = self.context_builder.build_context(local_positions, local_positions, neighbors)
        x = self.preprocess[0](local_embedding)
        if local_features is not None:
            x = torch.cat([x, local_features], dim=-1)
        for block in self.blocks:
            x = block(x, context)
        return self.ln_mlp_out[0](x)


# --------------------------------------------------------------------------- MeshGraphNet


class MeshGraphMLP(nn.Module):
    """Linear-act blocks, a last Linear, then LayerNorm (none for the decoder): ``model`` Sequential."""

    def __init__(self, input_dim: int, output_dim: int = 512, hidden_dim: int = 512, hidden_layers: int = 1,
                 activation_fn: nn.Module | None = None, norm_type: str | None = "LayerNorm"):
        super().__init__()
        activation_fn = activation_fn if activation_fn is not None else nn.SiLU()
        layers = [nn.Linear(input_dim, hidden_dim), activation_fn]
        self.hidden_layers = hidden_layers
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), activation_fn]
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.norm_type = norm_type
        if norm_type is not None:
            layers.append(nn.LayerNorm(output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


class MeshGraphEdgeMLPConcat(MeshGraphMLP):
    def __init__(self, efeat_dim: int, src_dim: int, dst_dim: int, output_dim: int, hidden_dim: int,
                 hidden_layers: int, activation_fn: nn.Module, norm_type: str | None):
        super().__init__(efeat_dim + src_dim + dst_dim, output_dim, hidden_dim, hidden_layers, activation_fn,
                         norm_type)

    def forward(self, efeat: Tensor, nfeat: Tensor, edges: Tensor) -> Tensor:
        src, dst = edges
        return self.model(torch.cat((efeat, nfeat[src], nfeat[dst]), dim=1))


class MeshEdgeBlock(nn.Module):
    def __init__(self, input_dim_nodes: int, input_dim_edges: int, output_dim: int, hidden_dim: int,
                 hidden_layers: int, activation_fn: nn.Module, norm_type: str | None = "LayerNorm"):
        super().__init__()
        self.edge_mlp = MeshGraphEdgeMLPConcat(input_dim_edges, input_dim_nodes, input_dim_nodes, output_dim,
                                               hidden_dim, hidden_layers, activation_fn, norm_type)

    def forward(self, efeat: Tensor, nfeat: Tensor, edges: Tensor):
        return self.edge_mlp(efeat, nfeat, edges) + efeat, nfeat


def aggregate_and_concat(efeat: Tensor, nfeat: Tensor, edges: Tensor, aggregation: str) -> Tensor:
    """Sum or mean of the incoming edge features at each destination node, then the node's own features."""
    dst = edges[1]
    summed = efeat.new_zeros(nfeat.shape[0], efeat.shape[1]).index_add(0, dst, efeat)
    if aggregation == "mean":
        count = torch.bincount(dst, minlength=nfeat.shape[0]).clamp_min(1).to(efeat.dtype)
        summed = summed / count[:, None]
    elif aggregation != "sum":
        raise ValueError(f"aggregation must be sum or mean; got {aggregation!r}")
    return torch.cat((summed, nfeat), dim=-1)


class MeshNodeBlock(nn.Module):
    def __init__(self, aggregation: str, input_dim_nodes: int, input_dim_edges: int, output_dim: int,
                 hidden_dim: int, hidden_layers: int, activation_fn: nn.Module, norm_type: str | None = "LayerNorm"):
        super().__init__()
        self.aggregation = aggregation
        self.node_mlp = MeshGraphMLP(input_dim_nodes + input_dim_edges, output_dim, hidden_dim, hidden_layers,
                                     activation_fn, norm_type)

    def forward(self, efeat: Tensor, nfeat: Tensor, edges: Tensor):
        return efeat, self.node_mlp(aggregate_and_concat(efeat, nfeat, edges, self.aggregation)) + nfeat


class MeshGraphNetProcessor(nn.Module):
    def __init__(self, processor_size: int, input_dim_node: int, input_dim_edge: int, num_layers_node: int,
                 num_layers_edge: int, aggregation: str, activation_fn: nn.Module, checkpoint_segments: int = 0):
        """checkpoint_segments: as upstream, 0 = no recomputation, else the processor_layers are
        recomputed in backward in that many equal segments."""
        super().__init__()
        self.processor_size = processor_size
        edge_blocks = [MeshEdgeBlock(input_dim_node, input_dim_edge, input_dim_edge, input_dim_edge,
                                     num_layers_edge, activation_fn) for _ in range(processor_size)]
        node_blocks = [MeshNodeBlock(aggregation, input_dim_node, input_dim_edge, input_dim_edge, input_dim_edge,
                                     num_layers_node, activation_fn) for _ in range(processor_size)]
        self.processor_layers = nn.ModuleList([layer for pair in zip(edge_blocks, node_blocks) for layer in pair])
        count = len(self.processor_layers)
        self.recompute = checkpoint_segments > 0
        if self.recompute and count % checkpoint_segments:
            raise ValueError("Processor layers must be a multiple of num_processor_checkpoint_segments")
        size = count // checkpoint_segments if self.recompute else count
        self.checkpoint_segments = [(start, start + size) for start in range(0, count, size)]

    def _run(self, start: int, stop: int, nfeat: Tensor, efeat: Tensor, edges: Tensor):
        for module in self.processor_layers[start:stop]:
            efeat, nfeat = module(efeat, nfeat, edges)
        return efeat, nfeat

    def forward(self, nfeat: Tensor, efeat: Tensor, edges: Tensor) -> Tensor:
        recompute = self.recompute and self.training and torch.is_grad_enabled()
        for start, stop in self.checkpoint_segments:
            if recompute:
                efeat, nfeat = checkpoint(self._run, start, stop, nfeat, efeat, edges, use_reentrant=False,
                                          preserve_rng_state=False)
            else:
                efeat, nfeat = self._run(start, stop, nfeat, efeat, edges)
        return nfeat


class MeshGraphNet(nn.Module):
    """physicsnemo.models.meshgraphnet.MeshGraphNet: encode, ``processor_size`` edge+node steps, decode.

    ``edges`` is the (2, E) (source, destination) index of the PyG graph upstream reads.
    """

    def __init__(self, input_dim_nodes: int, input_dim_edges: int, output_dim: int, processor_size: int = 15,
                 mlp_activation_fn: str = "relu", num_layers_node_processor: int = 2,
                 num_layers_edge_processor: int = 2, hidden_dim_processor: int = 128,
                 hidden_dim_node_encoder: int = 128, num_layers_node_encoder: int = 2,
                 hidden_dim_edge_encoder: int = 128, num_layers_edge_encoder: int = 2,
                 hidden_dim_node_decoder: int = 128, num_layers_node_decoder: int = 2, aggregation: str = "sum",
                 num_processor_checkpoint_segments: int = 0, checkpoint_processor: bool = False):
        super().__init__()
        if processor_size < 1:
            raise ValueError("processor_size must be at least 1")
        if aggregation not in ("sum", "mean"):
            raise ValueError(f"aggregation must be sum or mean; got {aggregation!r}")
        self.input_dim_nodes, self.input_dim_edges, self.output_dim = input_dim_nodes, input_dim_edges, output_dim
        activation_fn = _activation(mlp_activation_fn)
        self.edge_encoder = MeshGraphMLP(input_dim_edges, hidden_dim_processor, hidden_dim_edge_encoder,
                                         num_layers_edge_encoder, activation_fn)
        self.node_encoder = MeshGraphMLP(input_dim_nodes, hidden_dim_processor, hidden_dim_node_encoder,
                                         num_layers_node_encoder, activation_fn)
        self.node_decoder = MeshGraphMLP(hidden_dim_processor, output_dim, hidden_dim_node_decoder,
                                         num_layers_node_decoder, activation_fn, norm_type=None)
        self.processor = MeshGraphNetProcessor(processor_size, hidden_dim_processor, hidden_dim_processor,
                                               num_layers_node_processor, num_layers_edge_processor, aggregation,
                                               activation_fn,
                                               processor_size if checkpoint_processor
                                               else num_processor_checkpoint_segments)

    def forward(self, node_features: Tensor, edge_features: Tensor, edges: Tensor) -> Tensor:
        edge_features = self.edge_encoder(edge_features)
        node_features = self.node_encoder(node_features)
        return self.node_decoder(self.processor(node_features, edge_features, edges))


# --------------------------------------------------------------------------- the node encoder


class BaselineNodeEncoder(nn.Module):
    """One baseline as MeshImpactHistoryNet's node encoder: node coordinates (N, 3) -> node features (N, width).

    ``features`` (N, 3): the normalized mesh, the input Deviator's node encoder
    reads too. ``positions`` (N, 3): the mesh in isotropic units (centred, divided by the
    mesh scaler's largest axis scale), for GeoTransolver's ball queries and
    MeshGraphNet's edge features. ``neighbors``: (N, K) nearest-node indices in
    ascending distance, K = the largest ball-query count (GeoTransolver only).
    ``edges``: (2, E) mesh edges (MeshGraphNet only).
    """

    def __init__(self, model: str, width: int, options: dict):
        super().__init__()
        options = resolve_baseline_options(model, options)
        self.model = model
        in_dim = 3  # the node's coordinates, as Deviator's node encoder reads them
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


# --------------------------------------------------------------------------- mesh edges


def _cell_rows(cells):
    """[(cell size, (E_k, k) int64 array)] of ``cells``: an (E, k) array or node-index tuples of mixed sizes."""
    if isinstance(cells, np.ndarray):
        if cells.ndim != 2:
            raise ValueError("cells must be an (E, k) array or a sequence of node-index tuples")
        return [(cells.shape[1], cells.astype(np.int64))]
    groups = {}
    for cell in cells:
        groups.setdefault(len(cell), []).append(tuple(int(node) for node in cell))
    return [(size, np.asarray(rows, np.int64)) for size, rows in sorted(groups.items())]


# Edges of each cell type by corner position: polygons (triangles, quads) are cycles; an
# 8-node cell is a hexahedron (Abaqus C3D8 corner order).
HEX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def cell_edges(cells, node_count: int | None = None) -> np.ndarray:
    """(2, E) int64 mesh edges of ``cells`` (0-based node rows), both directions, each once, sorted.

    Triangles and quads (shells, 2D sections) contribute their sides; 8-node
    cells their 12 hexahedron edges.
    """
    pairs = []
    for size, rows in _cell_rows(cells):
        if size in (3, 4):
            corners = [(i, (i + 1) % size) for i in range(size)]
        elif size == 8:
            corners = HEX_EDGES
        else:
            raise ValueError(f"Mesh edges are defined for 3-, 4- and 8-node cells; got {size}-node cells")
        for a, b in corners:
            pairs.append(np.stack((rows[:, a], rows[:, b]), axis=1))
    pairs = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]  # collapsed (degenerate) sides
    pairs = np.unique(np.concatenate((pairs, pairs[:, ::-1])), axis=0)
    if node_count is not None and len(pairs) and (pairs.min() < 0 or pairs.max() >= node_count):
        raise ValueError(f"Cells refer to node rows outside 0..{node_count - 1}")
    return np.ascontiguousarray(pairs.T)


def _array_digest(*arrays) -> str:
    digest = hashlib.blake2b(digest_size=16)
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(f"{array.shape}{array.dtype.str}".encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


class MeshEdgeTable:
    """Mesh edges of every registered design, found from the design's normalized coordinates.

    As DesignChangeTable: a design is recognized by the digest of the
    normalized float32 mesh the network reads. Designs that share their cells
    (every hood design; every design of a benchmark) share one edge set.
    """

    def __init__(self, connectivities=None, index_of=None):
        self.connectivities = [np.asarray(edges, np.int64) for edges in (connectivities or [])]
        self.index_of = dict(index_of or {})
        self._by_cells = {_array_digest(edges): index for index, edges in enumerate(self.connectivities)}
        self._tensors = {}

    @staticmethod
    def digest(mesh) -> str:
        return NeighborGraphCache.geometry_digest(NeighborGraphCache.points(mesh))

    def register(self, normalized_mesh, cells, edges=None) -> int:
        """Bind a design's normalized mesh to the edges of its cells (or to ``edges``); returns the edge set."""
        node_count = len(NeighborGraphCache.points(normalized_mesh))
        edges = cell_edges(cells, node_count) if edges is None else np.asarray(edges, np.int64)
        if edges.ndim != 2 or edges.shape[0] != 2 or (edges.size and (edges.min() < 0 or edges.max() >= node_count)):
            raise ValueError(f"Edges must be a (2, E) array of node rows 0..{node_count - 1}")
        key = _array_digest(edges)
        index = self._by_cells.get(key)
        if index is None:
            index = self._by_cells[key] = len(self.connectivities)
            self.connectivities.append(edges)
        digest = self.digest(normalized_mesh)
        if self.index_of.setdefault(digest, index) != index:
            raise ValueError("This mesh is already registered with other cells")
        return index

    def known(self, mesh) -> bool:
        return self.digest(mesh) in self.index_of

    def edges(self, mesh: Tensor) -> Tensor:
        """(2, E) long edges of the registered mesh ``mesh`` (normalized, as the network reads it)."""
        index = self.index_of.get(self.digest(mesh))
        if index is None:
            raise KeyError("This mesh has no registered edges: MeshGraphNet needs the design's cells. Training "
                           "registers its designs; register a new one with model.register_mesh_graph(normalized_"
                           "mesh, cells) (HistoryPredictor.predict does this when given cells).")
        key = (index, str(mesh.device))
        if key not in self._tensors:
            self._tensors[key] = torch.as_tensor(self.connectivities[index], device=mesh.device)
        return self._tensors[key]

    def save(self, path) -> None:
        keys = sorted(self.index_of)
        arrays = {f"edges_{i}": edges for i, edges in enumerate(self.connectivities)}
        np.savez(path, count=np.int64(len(self.connectivities)), digests=np.array(keys, dtype=str),
                 digest_index=np.array([self.index_of[key] for key in keys], dtype=np.int64), **arrays)

    @classmethod
    def load(cls, path) -> "MeshEdgeTable":
        with np.load(Path(path), allow_pickle=False) as saved:
            connectivities = [saved[f"edges_{i}"] for i in range(int(saved["count"]))]
            index_of = dict(zip(saved["digests"].tolist(), saved["digest_index"].tolist()))
        return cls(connectivities, index_of)


def register_mesh_graphs(model, meshes, designs, transform_mesh, cells) -> dict | None:
    """Register every design's mesh edges with a model that reads them (MeshGraphNet).

    meshes: raw (N, 3) meshes of the runs; designs: each run's design;
    transform_mesh: the training scaler; cells: a function of the design ID.
    Fills ``model.mesh_graphs``; returns a summary, or None for other models.
    """
    if not getattr(model, "needs_mesh_edges", False):
        return None
    table = MeshEdgeTable()
    # Designs that share one cells object (every hood design, every benchmark design) share
    # its edges; the object is kept in the dict, so its id is not reused while it is in use.
    cached_edges = {}
    seen = set()
    for mesh, design in zip(meshes, designs):
        design = int(design)
        if design in seen:
            continue
        seen.add(design)
        design_cells = cells(design)
        if id(design_cells) not in cached_edges:
            cached_edges[id(design_cells)] = (design_cells, cell_edges(design_cells, len(mesh)))
        normalized = np.asarray(transform_mesh(np.asarray(mesh)), dtype=np.float32)
        table.register(normalized, None, edges=cached_edges[id(design_cells)][1])
    model.mesh_graphs = table
    return {"file": GRAPH_FILE, "registered_designs": len(seen), "edge_sets": len(table.connectivities),
            "directed_edges": [int(edges.shape[1]) for edges in table.connectivities],
            "edges": "element sides (3/4-node cells) or hexahedron edges (8-node cells), both directions"}
