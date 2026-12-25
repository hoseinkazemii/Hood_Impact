"""Deviator: a surrogate that learns how local geometry edits change a response (this work).

Deviator predicts a response history (the hood's headform acceleration; a benchmark's
curve) from a design's mesh and the load location. It is the shared network of network.py
(node encoder, load-conditioned pooling, latent mixing, time decoder) with Deviator's own
node encoder (attention over each node's nearest neighbours, ``node_encoder="neighborhood"``)
and its change path, which the literature baselines (baselines.py) do not have. The change
path runs in two steps:

1. Change-node detection (change_detection.DesignChangeDetector). The detector holds the
   reference design (nodes in mm and cells) and finds, from geometry alone, which boundary
   nodes of a design differ from it (point-to-boundary deviation, no node IDs, so the design
   may be meshed differently). Every changed node of either design becomes an edit token:
   its anchor on the reference and its offset to the design. Detection runs once per
   design, on the CPU, and the tokens are kept by the design's normalized mesh
   (:class:`DesignChangeTable`): training registers every design
   (:func:`register_design_changes`), and a new design is registered on first use
   (:meth:`Deviator.register_design`). The detector is saved beside the checkpoint with its
   settings, so a trained model finds a new design's change nodes exactly as it found the
   training designs'.
2. Change readout. Pooling compresses ~18k hood nodes into 256 tokens, and a local edit
   moves only 50-377 of them, so the pooled memory hardly changes between a design and its
   edits. The change nodes therefore skip pooling: each becomes its own token, and after
   every decoder block the time queries read these tokens with a second cross-attention
   (:class:`ChangeReadout`) whose output projection starts at zero, so a new model starts
   as exactly the network without the change path.

Token inputs: the anchor, normalized as the network's mesh input, and the offset divided by
one isotropic length, ``change_displacement_scale`` (the RMS offset length of the training
designs' tokens). Nothing in them is tied to an axis or to the hood. A learned null token,
whose value is zero, lets attention look away from the edit; a design without change nodes
(the base design itself) has only the null token, so every readout adds exactly nothing and
the prediction is that of the network without the change path.

Ablation (``change_path=False``): Deviator without its change path (no detection, no tokens,
no readouts): the shared network with Deviator's node encoder alone. Comparing the two
measures what the change path adds.

The table of change nodes (design_change_nodes.npz) and the detector
(design_change_detector.npz) are saved beside the checkpoint; neither is in the state dict.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .change_detection import STATIC_CHANNELS, same_change
from .neighborhood import NeighborGraphCache
from .network import SharedNetwork

TABLE_FILE = "design_change_nodes.npz"
TOKEN_INPUTS = 6  # anchor (3) and offset (3)


class DesignChangeTable:
    """Change-node rows of every registered design, found from the design's normalized coordinates.

    ``static`` is (designs, max nodes, 6): anchor and offset in mm, zero-padded past
    ``counts``. ``register`` binds the normalized mesh of a design to its row of the table.
    """

    def __init__(self, designs, static, counts, index_of=None):
        self.designs = np.asarray(designs, dtype=np.int64)
        self.static = np.asarray(static, dtype=np.float32)
        self.counts = np.asarray(counts, dtype=np.int64)
        if self.static.ndim != 3 or self.static.shape[0] != len(self.designs) or self.static.shape[2] != len(STATIC_CHANNELS):
            raise ValueError(f"static must have shape (designs, nodes, {len(STATIC_CHANNELS)})")
        if self.counts.shape != self.designs.shape or (self.counts > self.static.shape[1]).any():
            raise ValueError("counts must give one node count per design, within the padded width")
        self.index_of = dict(index_of or {})
        self._tensors = {}

    @classmethod
    def from_changes(cls, changes):
        """Build from {design: change record} (DesignChangeDetector.detect output)."""
        designs = sorted(changes)
        counts = [len(changes[design]["static"]) for design in designs]
        static = np.zeros((len(designs), max(counts + [1]), len(STATIC_CHANNELS)), np.float32)
        for index, design in enumerate(designs):
            static[index, :counts[index]] = changes[design]["static"]
        return cls(designs, static, counts)

    @staticmethod
    def digest(mesh):
        return NeighborGraphCache.geometry_digest(NeighborGraphCache.points(mesh))

    def register(self, mesh, design):
        matches = np.flatnonzero(self.designs == design)
        if not len(matches):
            raise KeyError(f"Design {design} is not in the design-change table")
        key, index = self.digest(mesh), int(matches[0])
        if self.index_of.setdefault(key, index) != index:
            raise ValueError(f"Design {design} has the same coordinates as design "
                             f"{self.designs[self.index_of[key]]}")
        return key

    def known(self, mesh) -> bool:
        return self.digest(mesh) in self.index_of

    def lookup(self, mesh):
        index = self.index_of.get(self.digest(mesh))
        if index is None:
            raise KeyError("This design is not registered. Training registers its designs; register a new one "
                           "with model.register_design(mesh_mm, cells, normalized_mesh), which detects its "
                           "change nodes (Predictor.predict does this when given the design's cells).")
        return index

    def change(self, index) -> np.ndarray:
        """The static rows (M, 6) of table row ``index``."""
        return self.static[index, :self.counts[index]]

    def add(self, static, design=None) -> int:
        """Append one design's static rows (a design registered after training); returns its row."""
        static = np.asarray(static, np.float32).reshape(-1, len(STATIC_CHANNELS))
        if design is None:
            design = int(self.designs.max()) + 1 if len(self.designs) else 0
        if int(design) in set(self.designs.tolist()):
            raise ValueError(f"Design {design} is already in the design-change table")
        width = max(self.static.shape[1], len(static), 1)
        padded = np.zeros((len(self.designs) + 1, width, len(STATIC_CHANNELS)), np.float32)
        padded[:-1, :self.static.shape[1]] = self.static
        padded[-1, :len(static)] = static
        self.designs = np.append(self.designs, np.int64(design))
        self.static, self.counts = padded, np.append(self.counts, np.int64(len(static)))
        self._tensors = {}
        return len(self.designs) - 1

    def tensors(self, device):
        """(static, valid) on ``device``: (designs, nodes, channels) and (designs, nodes)."""
        key = str(device)
        if key not in self._tensors:
            static = torch.as_tensor(self.static, device=device)
            counts = torch.as_tensor(self.counts, device=device)
            valid = torch.arange(static.shape[1], device=device)[None, :] < counts[:, None]
            self._tensors[key] = (static, valid)
        return self._tensors[key]

    def save(self, path):
        keys = sorted(self.index_of)
        np.savez(path, designs=self.designs, static=self.static, counts=self.counts,
                 channels=np.array(STATIC_CHANNELS), digests=np.array(keys, dtype=str),
                 digest_index=np.array([self.index_of[key] for key in keys], dtype=np.int64))

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as saved:
            if tuple(saved["channels"].tolist()) != STATIC_CHANNELS:
                raise ValueError(f"{path} stores channels {saved['channels'].tolist()}, expected {list(STATIC_CHANNELS)}")
            index_of = dict(zip(saved["digests"].tolist(), saved["digest_index"].tolist()))
            return cls(saved["designs"], saved["static"], saved["counts"], index_of)

    def same_as(self, other):
        return (np.array_equal(self.designs, other.designs) and np.array_equal(self.counts, other.counts)
                and np.array_equal(self.static, other.static) and self.index_of == other.index_of)


class ChangeReadout(nn.Module):
    """Time queries read the change-node tokens. The output projection starts at zero.

    Each token's value is multiplied by ``gate``: 0 for the null token, 1 for a change node,
    so a design without change nodes gets no update.
    """

    def __init__(self, width: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_width = width // num_heads
        self.dropout_p = dropout
        self.query_norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        # No bias: zero values must give a zero update.
        self.output = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.output.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: Tensor, tokens: Tensor, gate: Tensor, valid: Tensor) -> Tensor:
        """queries (B, T, W); tokens (B, M, W); gate (B, M); valid (B, M)."""
        batch, steps, width = queries.shape

        def heads(values):
            return values.reshape(batch, -1, self.num_heads, self.head_width).transpose(1, 2)

        key, value = self.key_value(tokens).chunk(2, dim=-1)
        update = F.scaled_dot_product_attention(
            heads(self.query(self.query_norm(queries))), heads(key), heads(value * gate.unsqueeze(-1)),
            attn_mask=valid[:, None, None, :],
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        return queries + self.dropout(self.output(update.transpose(1, 2).reshape(batch, steps, width)))


class Deviator(SharedNetwork):
    """Deviator: the shared network with the neighborhood-attention node encoder, and the change path.

    The node encoder is always Deviator's own (``node_encoder`` is not an argument; the
    baselines are SharedNetwork with theirs). ``change_path=False`` is the ablation.
    """

    def __init__(self, change_path: bool = True, **kwargs):
        if not isinstance(change_path, bool):
            raise ValueError(f"change_path must be True or False; got {change_path!r}")
        for key in ("node_encoder", "node_encoder_options"):
            if key in kwargs:
                raise ValueError(f"Deviator's node encoder is its neighborhood attention; {key} chooses a "
                                 "baseline's (SharedNetwork)")
        super().__init__(**kwargs)
        self.change_path = change_path
        # Added after every module of the shared network, so one seed gives that network
        # the same initial weights with or without the change path.
        width = self.width
        if change_path:
            self.change_embedding = nn.Sequential(
                nn.Linear(TOKEN_INPUTS, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width),
            )
            self.change_null_token = nn.Parameter(torch.empty(1, 1, width))
            nn.init.normal_(self.change_null_token, std=0.02)
            self.change_norm = nn.LayerNorm(width)
            self.change_readouts = nn.ModuleList([
                ChangeReadout(width, self.num_heads, self.attention_dropout) for _ in self.decoder_blocks
            ])
            # Set from the training designs before use; NaN until then.
            self.register_buffer("change_displacement_scale", torch.full((), float("nan")))
        else:
            self.change_embedding = self.change_null_token = self.change_norm = None
            self.change_readouts = nn.ModuleList()
        # Step 1 (DesignChangeDetector) and the change nodes it found per registered design
        # (DesignChangeTable). Plain attributes, never in the state dict: derived from geometry.
        self.change_detector = None
        self.design_changes = None

    @torch.no_grad()
    def set_change_displacement_scale(self, scale_mm: float) -> None:
        """The one length (mm) every token offset is divided by."""
        if not self.change_path:
            raise ValueError("Deviator without its change path has no edit tokens")
        if not math.isfinite(scale_mm) or scale_mm <= 0:
            raise ValueError("The change displacement scale must be finite and positive")
        self.change_displacement_scale.fill_(float(scale_mm))

    def register_design(self, mesh_mm, cells, normalized_mesh, design=None) -> np.ndarray:
        """Step 1 for one design: find its change nodes and bind them to its normalized mesh.

        mesh_mm (N, 3): the design's nodes in mm; cells: its cells as node rows;
        normalized_mesh: the mesh exactly as the network reads it (the run's scaler
        applied, float32). A design registered before is not detected again. Returns its
        tokens' static rows (M, 6): anchor and offset in mm.
        """
        if not self.change_path:
            raise RuntimeError("This Deviator has no change path (the ablation); it detects no change nodes")
        if self.change_detector is None:
            raise RuntimeError("Set model.change_detector (DesignChangeDetector) before registering designs")
        normalized = NeighborGraphCache.points(normalized_mesh)
        if self.design_changes is not None and self.design_changes.known(normalized):
            return self.design_changes.change(self.design_changes.lookup(normalized))
        change = self.change_detector.detect(mesh_mm, cells)
        if self.design_changes is None:
            self.design_changes = DesignChangeTable.from_changes({})
        index = self.design_changes.add(change["static"], design)
        self.design_changes.register(normalized, int(self.design_changes.designs[index]))
        return change["static"]

    def change_features(self, static: Tensor) -> Tensor:
        """Token inputs (B, M, 6) from static rows (B, M, 6) in mm: normalized anchor, scaled offset."""
        if not torch.isfinite(self.change_displacement_scale):
            raise RuntimeError("Set the edit tokens' displacement scale (set_change_displacement_scale) first")
        anchor, offset = static[..., :3], static[..., 3:6]
        return torch.cat(((anchor - self.mesh_mean) / self.mesh_scale,
                          offset / self.change_displacement_scale), dim=-1)

    def _decoder_context(self, mesh: Tensor, mesh_batch: Tensor, batch_size: int):
        if not self.change_path:
            return None
        if self.design_changes is None:
            raise RuntimeError("Deviator has no design_changes table; training registers its designs "
                               f"(step 1, the change-node detector), and saved runs keep it in {TABLE_FILE}")
        index = torch.tensor([self.design_changes.lookup(mesh[mesh_batch == b]) for b in range(batch_size)],
                             device=mesh.device)
        static, valid = self.design_changes.tensors(mesh.device)
        static, valid = static[index].to(mesh.dtype), valid[index]
        tokens = self.change_embedding(self.change_features(static))
        tokens = torch.cat((self.change_null_token.expand(batch_size, -1, -1), tokens), dim=1)
        valid = torch.cat((valid.new_ones(batch_size, 1), valid), dim=1)
        # Zero value for the null token only: no edit, no update.
        gate = torch.cat((static.new_zeros(batch_size, 1), static.new_ones(batch_size, static.shape[1])), dim=1)
        return self.change_norm(tokens), gate, valid

    def _read_decoder_context(self, index: int, queries: Tensor, context) -> Tensor:
        return self.change_readouts[index](queries, *context)


def change_displacement_rms(changes, designs) -> float:
    """RMS offset length (mm) of the moved change nodes of ``designs``: the tokens' displacement scale."""
    lengths = [np.linalg.norm(np.asarray(changes[design]["static"][:, 3:6], dtype=np.float64), axis=1)
               for design in designs if design in changes]
    lengths = np.concatenate(lengths) if lengths else np.zeros(0)
    lengths = lengths[lengths > 0]
    if not len(lengths):
        raise ValueError("The training designs move no change node, so edit tokens have no displacement scale")
    return float(np.sqrt(np.mean(np.square(lengths))))


def register_design_changes(model, meshes, designs, transform_mesh, cells, cached=None, workers: int = 1):
    """Step 1 for the loaded runs: every design's change nodes, found by ``model.change_detector``.

    meshes: raw (N, 3) mm meshes of the runs; designs: each run's design; transform_mesh: the
    training scaler; cells: a function of the design ID giving its cells. cached:
    (signature, {design: change}) found earlier (a benchmark bundle); used only if the
    signature is this detector's and three re-detected designs agree, else every design is
    detected here in ``workers`` processes. Every edited-side token is checked against its
    design's own mesh. Fills ``model.design_changes``; returns ({design: change}, summary).
    """
    detector = model.change_detector
    if detector is None:
        raise RuntimeError("Set model.change_detector (DesignChangeDetector) before registering designs")
    first = {}
    for mesh, design in zip(meshes, designs):
        first.setdefault(int(design), mesh)
    order = sorted(first)
    changes, source = None, "detected"
    if cached is not None:
        signature, stored = cached
        if signature != detector.signature:
            source = "detected (the cached tokens came from another detector)"
        elif not all(design in stored for design in order):
            source = "detected (the cache lacks some designs)"
        else:
            edited = [design for design in order if len(stored[design]["static"])]
            probe = [edited[int(i)] for i in np.linspace(0, len(edited) - 1, min(3, len(edited)))] if edited else []
            if all(same_change(detector.detect(first[d], cells(d)), stored[d]) for d in probe):
                changes = {design: stored[design] for design in order}
                source = f"cached (same detector signature; {len(probe)} designs re-detected and identical)"
            else:
                source = "detected (re-detected cached designs differ)"
    if changes is None:
        found = detector.detect_many([(first[design], cells(design)) for design in order], workers)
        changes = dict(zip(order, found))
    table = DesignChangeTable.from_changes(changes)
    checked, worst = set(), 0.0
    for mesh, design in zip(meshes, designs):
        change = changes[int(design)]
        own = np.asarray(change["rows"]) >= 0
        expected = change["static"][own, :3] + change["static"][own, 3:6]
        error = float(np.abs(np.asarray(mesh)[change["rows"][own]] - expected).max()) if own.any() else 0.0
        if error > 1e-2:
            raise ValueError(f"Design {design}: its change tokens differ from its own mesh by {error:.3g} mm")
        worst = max(worst, error)
        normalized = np.asarray(transform_mesh(np.asarray(mesh)), dtype=np.float32)
        checked.add(table.register(normalized, int(design)))
    model.design_changes = table
    counts = [len(changes[design]["static"]) for design in order]
    return changes, {"registered_meshes": len(checked), "registered_designs": order, "tokens": source,
                     "tokens_per_design": {"min": int(min(counts)), "median": float(np.median(counts)),
                                           "max": int(max(counts))},
                     "designs_without_tokens": [d for d, n in zip(order, counts) if not n],
                     "max_row_check_error_mm": worst, "table_file": TABLE_FILE,
                     "detector": detector.describe()}
