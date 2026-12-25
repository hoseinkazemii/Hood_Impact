"""GeoTransolver, ported from physicsnemo.models.geotransolver (PhysicsNeMo 2.3.0).

Transolver blocks whose slice tokens also cross-attend to a geometry context (GALE), built
from the mesh points and, with ``include_local_features`` (on here: the multi-scale part of
the method), from ball queries at several radii, which also add per-node local features.
The geometry is the mesh itself; one stream, no global input. Ball queries follow
PhysicsNeMo's torch semantics: the K nearest points within the radius, by distance, zero
vectors for the rest (PhysicsNeMo's GPU Warp kernel returns the same set in another order).

Copyright of the PhysicsNeMo code: NVIDIA CORPORATION & AFFILIATES, Apache License 2.0.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import Mlp
from .transolver import PhysicsAttentionIrregularMesh, _compute_slices_from_projections, _project_input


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
