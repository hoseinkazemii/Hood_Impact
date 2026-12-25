"""MeshGraphNet (Pfaff et al., ICLR 2021), ported from physicsnemo.models.meshgraphnet (PhysicsNeMo 2.3.0).

Encode-process-decode message passing on the mesh edges, taken from the element
connectivity (``cell_edges``), both directions. Scatter sums use index_add, not
torch_scatter, so PyTorch Geometric is not needed. ``MeshEdgeTable`` keeps each
registered design's edges, found from its normalized mesh as the network reads it.

Copyright of the PhysicsNeMo code: NVIDIA CORPORATION & AFFILIATES, Apache License 2.0.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .layers import activation
from .neighborhood import NeighborGraphCache

GRAPH_FILE = "mesh_graph_edges.npz"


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
        activation_fn = activation(mlp_activation_fn)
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
                           "mesh, cells) (Predictor.predict does this when given cells).")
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
