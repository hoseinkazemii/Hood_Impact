"""The shared network: unstructured mesh + load location -> response history.

Every model of the comparison is this network with its own node encoder:

    node encoder         mesh (N, 3) -> node features (N, width); the load is not an input
    load-conditioned     learned latent queries, FiLM-modulated by the load location,
      pooling            cross-attend to all node features -> latent memory tokens
    latent mixing        self-attention among the memory tokens
    time decoder         Fourier features of physical time; each block cross-attends to
                         the memory and runs self-attention across the requested times

* Deviator (deviator.py) uses ``node_encoder="neighborhood"``: a per-node embedding refined
  by attention over each node's k nearest neighbours (neighborhood.py). Deviator adds its
  change path (change-node detection and a readout of the changed nodes).
* The literature baselines (baselines.py) use ``node_encoder`` = "transolver",
  "geotransolver" or "meshgraphnet" (options in ``node_encoder_options``) and have no
  change path.

So the models differ only in the node encoder and Deviator's change path; the load
conditioning, pooling, latent mixing and decoder are the same code for all of them.

``forward`` takes the flattened batches of ``deviator.data.dataset.collate``. ``time``
holds output-grid coordinates, never a measured response.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .baselines import BASELINE_MODELS, BaselineNodeEncoder, resolve_baseline_options
from .meshgraphnet import MeshEdgeTable
from .neighborhood import NeighborGraphCache, NeighborhoodAttentionBlock

# "neighborhood": Deviator's node encoder; the others are the literature baselines.
NODE_ENCODERS = ("neighborhood", *BASELINE_MODELS)
# The load location: (x, y) of the impact point (hood) or of the load point (benchmarks).
LOAD_DIM = 2


class LatentMixingBlock(nn.Module):
    """Exchange information among the compact mesh tokens."""

    def __init__(self, width: int, num_heads: int, dropout: float):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        normalized = self.attention_norm(tokens)
        update = self.attention(normalized, normalized, normalized, need_weights=False)[0]
        tokens = tokens + self.dropout(update)
        return tokens + self.dropout(self.feedforward(self.feedforward_norm(tokens)))


class HistoryDecoderBlock(nn.Module):
    """Read the mesh memory and couple all requested times within each history."""

    def __init__(self, width: int, num_heads: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self.time_norm = nn.LayerNorm(width)
        self.time_attention = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: Tensor, memory: Tensor, padding_mask: Tensor) -> Tensor:
        normalized_memory = self.memory_norm(memory)
        update = self.cross_attention(self.query_norm(queries), normalized_memory, normalized_memory,
                                      need_weights=False)[0]
        queries = queries + self.dropout(update)
        normalized_time = self.time_norm(queries)
        update = self.time_attention(normalized_time, normalized_time, normalized_time,
                                     key_padding_mask=padding_mask, need_weights=False)[0]
        queries = queries + self.dropout(update)
        return queries + self.dropout(self.feedforward(self.feedforward_norm(queries)))


class FiLM(nn.Module):
    """Condition-dependent scale and shift of every feature, starting at identity."""

    def __init__(self, width: int):
        super().__init__()
        self.affine = nn.Linear(width, 2 * width)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, tokens: Tensor, condition: Tensor) -> Tensor:
        scale_delta, shift = self.affine(condition).chunk(2, dim=-1)
        return tokens * (1 + scale_delta) + shift


class SharedNetwork(nn.Module):
    """Node encoder, load-conditioned pooling, latent mixing and a time decoder.

    Node encoder (``encode_nodes``; it reads the mesh only):

    * "neighborhood" (Deviator's): every node is embedded from its normalized XYZ, and
      ``neighborhood_layers`` (2 if not given) blocks of attention over each node's
      ``neighborhood_k`` nearest neighbours refine the embeddings. Neighbour offsets are
      measured in units of the mesh's median distance to its k-th neighbour.
    * a literature baseline (baselines.BaselineNodeEncoder, options in
      ``node_encoder_options``); MeshGraphNet reads each design's mesh edges from
      ``mesh_graphs`` (a MeshEdgeTable, see register_mesh_graph). ``base_geometry=True``
      (a side experiment, baselines only) adds each node's displacement from the base design
      to its input features (``displacement`` in forward).

    Load conditioning, the same for every node encoder and every model: the load location
    (normalized, (2,)) is embedded once (``load_embedding``) and FiLM-modulates the
    ``num_latents`` learned pooling queries (``load_film``), which pool all node features
    into memory tokens. The node encoder never receives the load, and the decoder reads
    only the pooled memory, so the load only chooses where the queries read. Pooling costs
    O(N * L) for N nodes and L latents.

    Time queries embed sine/cosine pairs of physical time (recovered with the training time
    scaler) at ``fourier_num_frequencies`` log-spaced frequencies between
    ``fourier_min_frequency_hz`` and ``fourier_max_frequency_hz``.
    """

    # Only Deviator (deviator.py) has a change path.
    change_path = False

    def __init__(
        self,
        width: int = 128,
        num_heads: int = 4,
        num_latents: int = 256,
        latent_layers: int = 3,
        temporal_layers: int = 2,
        dropout: float = 0.1,
        neighborhood_layers: int | None = None,
        neighborhood_k: int = 256,
        neighborhood_chunk_size: int = 1024,
        fourier_num_frequencies: int = 6,
        fourier_min_frequency_hz: float = 20.0,
        fourier_max_frequency_hz: float = 640.0,
        node_encoder: str = "neighborhood",
        node_encoder_options: dict | None = None,
        base_geometry: bool = False,
    ):
        super().__init__()
        integer_options = {
            "width": width, "num_heads": num_heads, "num_latents": num_latents,
            "latent_layers": latent_layers, "temporal_layers": temporal_layers,
            "neighborhood_k": neighborhood_k, "neighborhood_chunk_size": neighborhood_chunk_size,
            "fourier_num_frequencies": fourier_num_frequencies,
        }
        for name, value in integer_options.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if width % num_heads:
            raise ValueError("width must be divisible by num_heads")
        if num_latents < 2:
            raise ValueError("num_latents must be at least 2")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        for name, frequency in (("fourier_min_frequency_hz", fourier_min_frequency_hz),
                                ("fourier_max_frequency_hz", fourier_max_frequency_hz)):
            if isinstance(frequency, bool) or not math.isfinite(frequency) or frequency <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if fourier_max_frequency_hz < fourier_min_frequency_hz:
            raise ValueError("fourier_max_frequency_hz must be at least fourier_min_frequency_hz")
        if fourier_num_frequencies == 1 and fourier_min_frequency_hz != fourier_max_frequency_hz:
            raise ValueError("A single Fourier frequency requires equal minimum and maximum frequencies")
        if node_encoder not in NODE_ENCODERS:
            raise ValueError(f"node_encoder must be one of {NODE_ENCODERS}; got {node_encoder!r}")
        if node_encoder == "neighborhood":
            if node_encoder_options:
                raise ValueError("node_encoder_options are a baseline's (PhysicsNeMo) options; the neighborhood "
                                 "encoder takes neighborhood_layers and neighborhood_k")
            node_encoder_options = None
            neighborhood_layers = 2 if neighborhood_layers is None else neighborhood_layers
            if base_geometry:
                raise ValueError("base_geometry is a baseline's extra input; Deviator compares a design with the "
                                 "base design in its change path")
        else:
            if neighborhood_layers:
                raise ValueError(f"neighborhood_layers belong to Deviator's node encoder; "
                                 f"node_encoder={node_encoder!r} has none")
            neighborhood_layers = 0
            node_encoder_options = resolve_baseline_options(node_encoder, node_encoder_options)
        if isinstance(neighborhood_layers, bool) or not isinstance(neighborhood_layers, int) or neighborhood_layers < 0:
            raise ValueError("neighborhood_layers must be a nonnegative integer")

        self.width = width
        self.num_heads = num_heads
        self.num_latents = num_latents
        self.attention_dropout = dropout
        self.neighborhood_k = neighborhood_k
        self.node_encoder = node_encoder
        self.node_encoder_options = node_encoder_options
        self.base_geometry = bool(base_geometry)

        # The training mesh scaler, kept in the checkpoint: neighbour offsets and the
        # baselines' isotropic positions are measured in physical (unscaled) proportions.
        self.register_buffer("mesh_mean", torch.zeros(3))
        self.register_buffer("mesh_scale", torch.ones(3))

        # Module creation order fixes the seeded initial weights; keep it.
        self.node_embedding = None
        if node_encoder == "neighborhood":
            self.node_embedding = nn.Sequential(
                nn.Linear(3, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width),
            )
        self.load_embedding = nn.Sequential(nn.Linear(LOAD_DIM, width), nn.GELU(), nn.Linear(width, width))
        self.latent_queries = nn.Parameter(torch.empty(num_latents, width))
        nn.init.normal_(self.latent_queries, std=0.02)
        self.query_norm = nn.LayerNorm(width)
        self.mesh_query = nn.Linear(width, width)
        self.mesh_key_value = nn.Linear(width, 2 * width)
        self.mesh_output = nn.Linear(width, width)
        self.mesh_dropout = nn.Dropout(dropout)
        self.latent_blocks = nn.ModuleList([LatentMixingBlock(width, num_heads, dropout)
                                            for _ in range(latent_layers)])
        self.memory_norm = nn.LayerNorm(width)

        # Fourier phases use physical time, reconstructed from the training time scaler.
        self.time_feature_count = 2 * fourier_num_frequencies
        frequencies = [fourier_min_frequency_hz * (fourier_max_frequency_hz / fourier_min_frequency_hz)
                       ** (i / max(fourier_num_frequencies - 1, 1)) for i in range(fourier_num_frequencies)]
        frequency_tensor = torch.tensor(frequencies, dtype=torch.float32)
        if not torch.isfinite(frequency_tensor).all() or not (frequency_tensor > 0).all():
            raise ValueError("Fourier frequencies must be finite and positive in float32")
        self.register_buffer("time_frequencies_hz", frequency_tensor)
        self.register_buffer("time_mean", torch.zeros(()))
        self.register_buffer("time_scale", torch.ones(()))
        self.time_embedding = nn.Sequential(nn.Linear(self.time_feature_count, width), nn.GELU(),
                                            nn.Linear(width, width))
        self.decoder_blocks = nn.ModuleList([HistoryDecoderBlock(width, num_heads, dropout)
                                             for _ in range(temporal_layers)])
        self.output_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                         nn.Linear(width, 1))
        self.neighborhood_blocks = nn.ModuleList([
            NeighborhoodAttentionBlock(width, num_heads, dropout, neighborhood_chunk_size)
            for _ in range(neighborhood_layers)
        ])
        # Plain attribute, never a buffer: the graph is derived from the inputs.
        self.neighbor_cache = NeighborGraphCache() if neighborhood_layers else None
        self.load_film = FiLM(width)
        # A baseline's node encoder, created last so Deviator's seeded weights do not depend on it.
        self.baseline_encoder = None
        self.ball_query_cache = None
        self.mesh_graphs = None  # MeshEdgeTable; plain attribute, derived from the designs' cells
        self.needs_mesh_edges = node_encoder == "meshgraphnet"
        if node_encoder != "neighborhood":
            self.baseline_encoder = BaselineNodeEncoder(node_encoder, width, node_encoder_options,
                                                        in_dim=6 if self.base_geometry else 3)
            if self.baseline_encoder.ball_query_count:
                # GeoTransolver's ball queries: exact nearest neighbours on the training device, kept per mesh.
                self.ball_query_cache = NeighborGraphCache(capacity=256, device_knn=True)

    def node_encoder_parameter_count(self) -> int:
        """Parameters of the node encoder (the part that differs between Deviator's network and a baseline)."""
        if self.baseline_encoder is not None:
            return sum(p.numel() for p in self.baseline_encoder.parameters())
        return (sum(p.numel() for p in self.node_embedding.parameters())
                + sum(p.numel() for p in self.neighborhood_blocks.parameters()))

    @torch.no_grad()
    def set_scalers(self, mesh_mean, mesh_scale, time_mean: float, time_scale: float) -> None:
        """Copy the training mesh and time scalers into the model's buffers."""
        for name, values in (("mesh_mean", mesh_mean), ("mesh_scale", mesh_scale)):
            reference = getattr(self, name)
            value = torch.as_tensor(values, device=reference.device, dtype=reference.dtype)
            if value.shape != reference.shape or not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain {reference.numel()} finite values")
            if name == "mesh_scale" and not (value > 0).all():
                raise ValueError("mesh_scale must be strictly positive")
            reference.copy_(value)
        if not math.isfinite(time_mean) or not math.isfinite(time_scale) or time_scale <= 0:
            raise ValueError("The time scaler must have a finite mean and a finite positive scale")
        self.time_mean.fill_(float(time_mean))
        self.time_scale.fill_(float(time_scale))

    def time_features(self, normalized_time: Tensor) -> Tensor:
        """Map normalized times (...,) to [sin, cos](2*pi*f*t) per frequency, (..., C)."""
        physical_time = normalized_time * self.time_scale + self.time_mean
        phases = 2 * math.pi * physical_time.unsqueeze(-1) * self.time_frequencies_hz
        return torch.stack((phases.sin(), phases.cos()), dim=-1).flatten(-2)

    def _encode_neighborhoods(self, mesh: Tensor, nodes: Tensor) -> Tensor:
        """Neighborhood attention over all nodes (each node's nearest neighbours), in input order.

        The graph depends only on the mesh, so it is built once per design and reused
        for every load (train_hood.py registers the raw-XYZ graphs for persistent reuse).
        """
        # Undo the anisotropic standardization; the omitted mean is a common translation.
        coordinates = mesh * self.mesh_scale
        if len(coordinates) < 2:
            raise ValueError(f"Neighborhood attention needs at least two nodes; got {len(coordinates)}")
        neighbors = self.neighbor_cache.neighbors(coordinates, self.neighborhood_k)
        # Offsets in units of this mesh's median distance to its k-th neighbour (no length set by hand).
        radius = (coordinates[neighbors[:, -1]] - coordinates).norm(dim=-1).median().detach()
        coordinates = coordinates / radius.clamp_min(1e-6)
        for block in self.neighborhood_blocks:
            nodes = block(nodes, coordinates, neighbors)
        return nodes

    def baseline_positions(self, mesh: Tensor) -> Tensor:
        """The normalized mesh in isotropic units: centred, divided by the largest axis scale."""
        return mesh * (self.mesh_scale / self.mesh_scale.max())

    def register_mesh_graph(self, normalized_mesh, cells) -> None:
        """Bind a design's mesh edges (from its cells) to its normalized mesh; MeshGraphNet only (else nothing)."""
        if not self.needs_mesh_edges:
            return
        if self.mesh_graphs is None:
            self.mesh_graphs = MeshEdgeTable()
        if not self.mesh_graphs.known(normalized_mesh):
            self.mesh_graphs.register(normalized_mesh, cells)

    def encode_nodes(self, mesh: Tensor, displacement: Tensor | None = None) -> Tensor:
        """(N, width) node features of one normalized mesh (N, 3), with ``base_geometry`` also of its
        nodes' displacement from the base design (N, 3). The load is not an input."""
        if self.baseline_encoder is None:
            nodes = self.node_embedding(mesh)
            if self.neighborhood_blocks:
                nodes = self._encode_neighborhoods(mesh, nodes)
            return nodes
        positions = self.baseline_positions(mesh)
        neighbors = edges = None
        if self.ball_query_cache is not None:
            neighbors = self.ball_query_cache.neighbors(positions, self.baseline_encoder.ball_query_count)
        if self.needs_mesh_edges:
            if self.mesh_graphs is None:
                raise RuntimeError("MeshGraphNet has no mesh edges: register the designs' cells first "
                                   "(meshgraphnet.register_mesh_graphs, or register_mesh_graph)")
            edges = self.mesh_graphs.edges(mesh)
        features = mesh if displacement is None else torch.cat((mesh, displacement), dim=-1)
        return self.baseline_encoder(features, positions, neighbors, edges)

    def _encode_mesh(self, mesh: Tensor, condition: Tensor, displacement: Tensor | None = None) -> Tensor:
        """(num_latents, width) memory tokens of one mesh under one load.

        The node features come from the mesh alone; the load enters here, the same way
        for every model: FiLM on the pooling queries (``condition``).
        """
        nodes = self.encode_nodes(mesh, displacement)
        # Normalize before modulation so no immediate LayerNorm removes the FiLM scale/shift.
        query = self.mesh_query(self.load_film(self.query_norm(self.latent_queries), condition))
        head_width = self.width // self.num_heads
        query = query.reshape(self.num_latents, self.num_heads, head_width).transpose(0, 1)
        key, value = self.mesh_key_value(nodes).chunk(2, dim=-1)
        key = key.reshape(-1, self.num_heads, head_width).transpose(0, 1)
        value = value.reshape(-1, self.num_heads, head_width).transpose(0, 1)
        update = F.scaled_dot_product_attention(
            query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0),
            dropout_p=self.attention_dropout if self.training else 0.0,
        )
        update = update.squeeze(0).transpose(0, 1).reshape(self.num_latents, self.width)
        return self.mesh_dropout(self.mesh_output(update))

    def _decoder_context(self, mesh: Tensor, mesh_batch: Tensor, batch_size: int):
        """A second memory the decoder reads after each block; none here (the baselines).

        Deviator (deviator.py) returns its change-node tokens here and reads them in
        ``_read_decoder_context``: its change path.
        """
        return None

    def _read_decoder_context(self, index: int, queries: Tensor, context) -> Tensor:
        raise NotImplementedError("_decoder_context returned a context without a reader")

    def _validate_inputs(self, mesh: Tensor, mesh_batch: Tensor, load: Tensor, time: Tensor, time_batch: Tensor,
                         batch_size: int, displacement: Tensor | None = None) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if mesh.ndim != 2 or mesh.shape[1] != 3 or mesh.shape[0] == 0:
            raise ValueError("mesh must have shape (N, 3) with at least one node")
        if load.shape != (batch_size, LOAD_DIM):
            raise ValueError(f"load must have shape (batch_size, {LOAD_DIM})")
        if time.ndim != 1 or time.numel() == 0:
            raise ValueError("time must be a nonempty flat tensor")
        if (displacement is not None) != self.base_geometry:
            raise ValueError("displacement is the input of a baseline with base_geometry=True: give it to that model, "
                             "and to no other")
        inputs = [("mesh", mesh), ("load", load), ("time", time)]
        if displacement is not None:
            if displacement.shape != mesh.shape:
                raise ValueError("displacement must have the mesh's shape (N, 3)")
            inputs.append(("displacement", displacement))
        for name, value in inputs:
            if not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"{name} must contain finite floating-point values")
            if value.device != mesh.device or value.dtype != mesh.dtype:
                raise ValueError("mesh, load, time (and displacement) must share a device and dtype")
        for name, membership, count in (("mesh_batch", mesh_batch, mesh.shape[0]),
                                        ("time_batch", time_batch, time.shape[0])):
            if membership.shape != (count,) or membership.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"{name} must be an integer tensor of shape ({count},)")
            if membership.device != mesh.device:
                raise ValueError(f"{name} must be on the mesh device")
            if (membership < 0).any() or (membership >= batch_size).any():
                raise ValueError(f"{name} contains an invalid sample index")
            if (torch.bincount(membership.long(), minlength=batch_size) == 0).any():
                raise ValueError(f"{name} must include at least one entry for every sample")

    def forward(self, mesh: Tensor, mesh_batch: Tensor, load: Tensor, time: Tensor, time_batch: Tensor,
                batch_size: int | None = None, displacement: Tensor | None = None) -> Tensor:
        """Return one normalized response value per input time, in the same order.

        Args:
            mesh: normalized XYZ nodes, (sum_nodes, 3).
            mesh_batch: sample of every node, (sum_nodes,).
            load: normalized load location of every sample, (B, 2).
            time: normalized output times, (sum_times,).
            time_batch: sample of every time, (sum_times,).
            batch_size: B; inferred from ``load`` when omitted.
            displacement: only with ``base_geometry``: every node's scaled displacement from the
                base design, (sum_nodes, 3).
        """
        if batch_size is None:
            if load.ndim != 2:
                raise ValueError(f"load must have shape (batch_size, {LOAD_DIM})")
            batch_size = load.shape[0]
        self._validate_inputs(mesh, mesh_batch, load, time, time_batch, batch_size, displacement)
        condition = self.load_embedding(load)

        # Encoding each mesh separately avoids padding tens of thousands of nodes;
        # only the compact memory and the short time sequences are batched.
        memory = torch.stack([
            self._encode_mesh(mesh[mesh_batch == b], condition[b],
                              None if displacement is None else displacement[mesh_batch == b])
            for b in range(batch_size)])
        for block in self.latent_blocks:
            memory = block(memory)
        memory = self.memory_norm(memory)

        time_indices = [torch.where(time_batch == b)[0] for b in range(batch_size)]
        sequences = [time[index] for index in time_indices]
        padded_time = pad_sequence(sequences, batch_first=True)
        lengths = torch.tensor([seq.numel() for seq in sequences], device=time.device)
        padding_mask = torch.arange(padded_time.shape[1], device=time.device)[None, :] >= lengths[:, None]
        queries = self.time_embedding(self.time_features(padded_time))
        decoder_context = self._decoder_context(mesh, mesh_batch, batch_size)
        for index, block in enumerate(self.decoder_blocks):
            queries = block(queries, memory, padding_mask)
            if decoder_context is not None:
                queries = self._read_decoder_context(index, queries, decoder_context)
        padded_output = self.output_head(queries).squeeze(-1)

        # Back to the input time order, without predictions for padded positions.
        output = padded_output.new_zeros(time.shape)
        for b, index in enumerate(time_indices):
            output = output.index_copy(0, index, padded_output[b, :index.numel()])
        return output
