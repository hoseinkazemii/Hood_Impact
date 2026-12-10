"""Deviator: a surrogate that learns how local geometry edits change a response (this work).

Deviator predicts a response history (the hood's headform acceleration; a
benchmark's curve) from a design's mesh and the load location. It is the shared
network of mesh_impact_history.py (node encoder, impact-conditioned pooling,
latent mixing, time decoder) with Deviator's own node encoder (attention over
each node's nearest neighbours, ``node_encoder="neighborhood"``) and its change
path, which the literature baselines (baseline_models.py: Transolver,
GeoTransolver, MeshGraphNet) do not have. The change path runs in two steps:

1. Change-node detector (:class:`DesignChangeDetector`, since 2026-12-07). It holds
   the reference design (nodes in mm and cells) and finds, from geometry alone,
   which boundary nodes of a design differ from it (detect_change_nodes: point-to-
   surface deviation, no node IDs, so the design may be meshed differently). Every
   changed node of either design becomes an edit token. It runs once per design,
   on the CPU, and its tokens are kept by the design's normalized mesh
   (:class:`DesignChangeTable`), as the neighbor graphs are: training registers
   every design (``register_design_changes``), and a new design is registered on
   first use (``model.register_design``, HistoryPredictor.predict with ``cells``).
   The detector is saved beside the checkpoint (design_change_detector.npz) with
   its settings, so a trained model finds a new design's change nodes exactly as
   it found the training designs'.
2. The change readout: the time queries read those tokens directly.

Pooling compresses the ~18k inner-panel nodes into 256 tokens, and a local edit
moves only 50-377 of them, so the pooled memory hardly changes between a design
and its edits. Here the edited ("change") nodes skip pooling: each becomes its
own token, and after every decoder block the time queries read these tokens
with a second cross-attention (:class:`ChangeReadout`) whose output projection
starts at zero, so a new model starts as exactly the network without the
change path.

Ablation (``change_path=False``, since 2026-12-10): Deviator without its change
path (no detection, no change tokens, no readouts), the shared network with
Deviator's node encoder alone. Comparing it with Deviator measures what the
change path adds; the baselines never have one.

Token inputs (``design_change_features``):

* ``"edit"`` (default, since 2026-11-24): the node's position in the reference
  design, normalized as the network's mesh input, and its 3D displacement
  from there divided by one isotropic length, ``change_displacement_scale``
  (the trainer sets it to the RMS displacement length of the training
  designs' change nodes). Nothing in it is tied to an axis or to the hood.
  Since 2026-12-06 the change nodes come from detect_change_nodes (no node
  IDs): the changed nodes of both designs, each as an anchor on the
  reference and the offset from it to the edited design (normal part only).
  The null token's value is zero, so a design without change nodes gets no
  update from the readouts; its key still lets attention look away from the
  edit, which sets how strongly the edit acts at each time.
* ``"xyz"``: the node's coordinates in this design, normalized as the mesh
  (runs before 2026-11-24).

A design without change nodes (the base design itself) has only the null
token. With "edit" tokens its value is zero, so every readout adds exactly
nothing and the prediction is that of the network without the change path.
Training on the base design (``--train-on-base-design``) therefore teaches
that network the unedited response and leaves the readouts to carry the edits.

Change locality (``change_locality=True``, since 2026-11-28): each readout head
lowers its attention score for a change node by ``w * r**2``, where ``r`` is the
node's distance from the load point (the impact point) and ``w`` a learned
per-head rate (stored as log w). The null token is not penalized, so an edit far
from the impact sends the attention to the null token and adds nothing. Distances
are taken in the coordinates the load point is given in (x, y for the hood's
vertical impact), in the network's normalized mesh units, so no length is set
by hand. Starting rates are spread over the heads (0.5 to 32, ranges of about
1.4 to 0.18 normalized units) and every rate is learned; a head that needs a
long reach drives its rate to zero. Use it only when the load location is an
input that varies between samples. A problem with one fixed load (the B1-B4
benchmarks) has nothing to measure distances from; leave it off there, which
is exactly the readout without locality. It is the only place Deviator reads
the load location outside the shared pooling, so comparisons with the
baselines leave it off (the default; sweep.py refuses it): every model then
receives the load location through the same FiLM pooling and nowhere else.

The model recognizes a design by its normalized coordinates, as the
neighbor-graph cache does. ``design_changes`` (a :class:`DesignChangeTable`)
maps the digest of each registered design to its change nodes, and
``change_detector`` finds them; the trainer saves both beside the checkpoint
(design_change_nodes.npz, design_change_detector.npz). Neither is part of the
state dict.
"""
from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mesh_impact_history import MeshImpactHistoryNet, saved_model_kwargs
from mesh_neighborhood import NeighborGraphCache

TABLE_FILE = "design_change_nodes.npz"
DETECTOR_FILE = "design_change_detector.npz"
# Columns of a design change's "static" rows: reference-hood position and the
# design's displacement from it, in mm.
STATIC_CHANNELS = ("base_x", "base_y", "base_z", "dx", "dy", "dz")
# Tables saved before 2026-11-27 also carried three panel-gap channels, zero on
# the local-edit set; DesignChangeTable.load drops them.
LEGACY_STATIC_CHANNELS = (*STATIC_CHANNELS, "base_gap", "gap_change", "outer")
CHANGE_FEATURES = ("edit", "xyz")
CHANGE_INPUTS = {"xyz": 3, "edit": 6}
# Keyword arguments of earlier saved runs that now have only one supported value.
RETIRED_KWARGS = {"design_change_layers": 0, "design_change_displacement_gate": False}
IGNORED_KWARGS = ("design_change_fourier_octaves",)
# Starting locality rates w of the readout heads (normalized mesh units^-2),
# log-spaced over the heads, like the radial pooling priors of earlier runs.
CHANGE_LOCALITY_INITIAL_RATES = (0.5, 32.0)


def saved_deviator_kwargs(kwargs: dict, *, format_version: int) -> dict:
    """Constructor kwargs of a saved Deviator run (see saved_model_kwargs).

    Runs saved before 2026-12-10 call Deviator by its earlier class name, DesignChangeHistoryNet.
    """
    kwargs = saved_model_kwargs(kwargs, format_version=format_version)
    if format_version == 1:
        # Configs saved before these keys existed used impact-relative tokens and the gate.
        kwargs = {"design_change_features": "impact_relative", "design_change_displacement_gate": True, **kwargs}
    if kwargs.get("design_change_features") not in CHANGE_FEATURES:
        raise ValueError("This run used impact-relative change tokens (before 2026-10-26), "
                         "which were removed from the code")
    for key, supported in RETIRED_KWARGS.items():
        value = kwargs.pop(key, supported)
        if value != supported:
            raise ValueError(f"This run used {key}={value!r}, an option removed from the code")
    for key in IGNORED_KWARGS:
        kwargs.pop(key, None)
    return kwargs


def _flat_cells(cells) -> tuple[np.ndarray, np.ndarray]:
    """(node indices, offsets) of ``cells``: an (E, k) array, or node-index tuples of mixed sizes."""
    if isinstance(cells, np.ndarray):
        if cells.ndim != 2:
            raise ValueError("cells must be an (E, k) array or a sequence of node-index tuples")
        cells = cells.astype(np.int64)
        return cells.ravel(), np.arange(0, cells.size + 1, max(cells.shape[1], 1), dtype=np.int64)
    sizes = [len(cell) for cell in cells]
    nodes = np.fromiter((int(node) for cell in cells for node in cell), dtype=np.int64, count=sum(sizes))
    return nodes, np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)


def _cells(nodes, offsets):
    """Inverse of _flat_cells: an (E, k) array if every cell has k nodes, else node-index tuples."""
    sizes = np.diff(offsets)
    if len(sizes) and (sizes == sizes[0]).all():
        return nodes.reshape(-1, int(sizes[0]))
    return [tuple(nodes[a:b].tolist()) for a, b in zip(offsets[:-1], offsets[1:])]


def empty_change() -> dict:
    """The change record of a design identical to the reference: no tokens."""
    return {"static": np.zeros((0, len(STATIC_CHANNELS)), np.float32), "side": np.zeros(0, np.int8),
            "rows": np.zeros(0, np.int64)}


class DesignChangeDetector:
    """Step 1 of Deviator's change path: a design's change nodes, from its geometry alone.

    Holds the reference design, its nodes (N, 3) in mm (a 2D section with z = 0)
    and its cells (0-based node rows: an (E, k) array, or tuples for a shell that
    mixes triangles and quads), and the detector settings. ``detect(points,
    cells)`` compares the design's boundary with the reference's
    (detect_change_nodes, no node IDs) and returns its change record: "static"
    (M, 6) float32, the anchor on the reference and the offset to the design in mm
    (STATIC_CHANNELS); "side" 0 for a changed reference node, 1 for a changed node
    of the design; "rows" the design's mesh row of a side-1 token, -1 for side 0.

    kind: "shell" (the cells are the surface: the hood's inner panel), "solid" (the
    boundary of a 2D or 3D solid: B1-B4), or "auto" (detect_change_nodes.mesh_boundary).
    The settings are stored resolved, so a saved detector keeps finding tokens as
    it did in training even if the code's defaults change; ``signature`` hashes
    the reference, kind and settings, so tokens found elsewhere (a benchmark
    bundle) are used only when an identical detector found them.
    """

    def __init__(self, points, cells, kind: str = "auto", **options):
        from detect_change_nodes import detector_settings, mesh_boundary

        self.points = np.ascontiguousarray(points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or not np.isfinite(self.points).all():
            raise ValueError("The reference design's points must be a finite (N, 3) array in mm")
        if kind not in ("auto", "shell", "solid"):
            raise ValueError(f"kind must be auto, shell or solid; got {kind!r}")
        self.cell_nodes, self.cell_offsets = _flat_cells(cells)
        self.cells = _cells(self.cell_nodes, self.cell_offsets)
        self.kind = kind
        self.settings = detector_settings(**options)
        self.options = {key: value for key, value in self.settings.items()
                        if key not in ("version", "min_nodes_default", "shared_node_fraction", "mad_to_sigma")}
        digest = hashlib.blake2b(digest_size=16)
        digest.update(json.dumps({"kind": kind, "settings": self.settings}, sort_keys=True).encode("utf-8"))
        for array in (self.points, self.cell_nodes, self.cell_offsets):
            digest.update(str(array.shape).encode("ascii"))
            digest.update(np.ascontiguousarray(array).tobytes())
        self.signature = digest.hexdigest()
        self._reference = mesh_boundary(self.points, self.cells, kind)  # fails here on an unreadable reference

    def __getstate__(self):  # the boundary holds VTK data; rebuilt after unpickling (worker processes)
        state = self.__dict__.copy()
        state["_reference"] = None
        return state

    def __setstate__(self, state):
        from detect_change_nodes import mesh_boundary

        self.__dict__.update(state)
        self._reference = mesh_boundary(self.points, self.cells, self.kind)

    def describe(self) -> dict:
        """JSON-ready: what the detector compares against and with which settings."""
        return {"signature": self.signature, "kind": self.kind, "settings": self.settings,
                "reference_nodes": len(self.points), "reference_cells": len(self.cell_offsets) - 1,
                "reference_boundary_nodes": len(self._reference[1]), "file": DETECTOR_FILE}

    def detect(self, points, cells) -> dict:
        """The change record of the design with nodes ``points`` (N, 3) mm and ``cells``."""
        from detect_change_nodes import boundary_tokens, change_record, mesh_boundary

        points = np.ascontiguousarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("A design's points must be a finite (N, 3) array in mm")
        nodes, offsets = _flat_cells(cells)
        if (points.shape == self.points.shape and np.array_equal(points, self.points)
                and np.array_equal(nodes, self.cell_nodes) and np.array_equal(offsets, self.cell_offsets)):
            return empty_change()
        edited = mesh_boundary(points, _cells(nodes, offsets), self.kind)
        return change_record(boundary_tokens(*self._reference, *edited, **self.options))

    def detect_many(self, designs, workers: int = 1, progress=None, every: int = 1000) -> list[dict]:
        """detect for every (points, cells) of ``designs``, in ``workers`` processes, in order.

        progress: called with the number done after every ``every`` designs.
        """
        designs = list(designs)
        found = []
        pool = (ProcessPoolExecutor(min(workers, len(designs)), initializer=_start_detector_worker,
                                    initargs=(self,)) if workers > 1 and len(designs) > 1 else None)
        try:
            results = (pool.map(_detect_in_worker, designs, chunksize=max(1, min(32, len(designs) // (4 * workers))))
                       if pool else (self.detect(points, cells) for points, cells in designs))
            for change in results:
                found.append(change)
                if progress is not None and len(found) % every == 0:
                    progress(len(found))
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
        return found

    def save(self, path) -> None:
        np.savez(path, points=self.points, cell_nodes=self.cell_nodes, cell_offsets=self.cell_offsets,
                 kind=np.array(self.kind), settings=np.array(json.dumps(self.settings, sort_keys=True)),
                 signature=np.array(self.signature))

    @classmethod
    def load(cls, path) -> "DesignChangeDetector":
        """The saved detector, with the settings it was saved with (not the code's current defaults)."""
        with np.load(Path(path), allow_pickle=False) as saved:
            settings = json.loads(str(saved["settings"]))
            options = {key: value for key, value in settings.items()
                       if key not in ("version", "min_nodes_default", "shared_node_fraction", "mad_to_sigma")}
            detector = cls(saved["points"], _cells(saved["cell_nodes"], saved["cell_offsets"]), str(saved["kind"]),
                           **options)
            stored = str(saved["signature"])
        if detector.signature != stored:
            raise ValueError(f"{path}: the change-node detector it was saved with differs from this code's "
                             f"(detector version {settings.get('version')!r} vs "
                             f"{detector.settings.get('version')!r}, or fixed constants changed); its tokens for "
                             "a new design would not match the training designs'")
        return detector


_WORKER_DETECTOR = None


def _start_detector_worker(detector):
    global _WORKER_DETECTOR
    _WORKER_DETECTOR = detector


def _detect_in_worker(design):
    return _WORKER_DETECTOR.detect(*design)


def same_change(a: dict, b: dict, tolerance_mm: float = 1e-5) -> bool:
    """True if two change records hold the same tokens (sides, rows, and static within ``tolerance_mm``)."""
    return (np.array_equal(np.asarray(a["side"]), np.asarray(b["side"]))
            and np.array_equal(np.asarray(a["rows"]), np.asarray(b["rows"]))
            and np.asarray(a["static"]).shape == np.asarray(b["static"]).shape
            and np.allclose(a["static"], b["static"], rtol=0.0, atol=tolerance_mm))


def change_summary(changes, name=str) -> dict:
    """{name(design): token counts and largest offset} of ``{design: change}``."""
    return {name(design): {"change_nodes": len(change["static"]),
                           "reference_side": int((np.asarray(change["side"]) == 0).sum()),
                           "design_side": int((np.asarray(change["side"]) == 1).sum()),
                           "max_offset_mm": float(np.linalg.norm(np.asarray(change["static"])[:, 3:6], axis=1)
                                                  .max(initial=0.0))}
            for design, change in sorted(changes.items())}


class DesignChangeTable:
    """Change-node rows of every registered design, found from the design's normalized coordinates.

    ``static`` is (designs, max nodes, len(STATIC_CHANNELS)) in mm, zero-padded
    past ``counts``. ``register`` binds the normalized mesh of a design to its
    row of the table.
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
                           "change nodes (HistoryPredictor.predict does this when given the design's cells).")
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
            channels, static = tuple(saved["channels"].tolist()), saved["static"]
            if channels == LEGACY_STATIC_CHANNELS and not static[..., len(STATIC_CHANNELS):].any():
                static, channels = static[..., :len(STATIC_CHANNELS)], STATIC_CHANNELS
            if channels != STATIC_CHANNELS:
                raise ValueError(f"{path} stores channels {list(channels)}, expected {list(STATIC_CHANNELS)}")
            index_of = dict(zip(saved["digests"].tolist(), saved["digest_index"].tolist()))
            return cls(saved["designs"], static, saved["counts"], index_of)

    def same_as(self, other):
        return (np.array_equal(self.designs, other.designs) and np.array_equal(self.counts, other.counts)
                and np.array_equal(self.static, other.static) and self.index_of == other.index_of)


class ChangeReadout(nn.Module):
    """Time queries read the change-node tokens. The output projection starts at zero.

    With a ``gate`` each value is multiplied by it; "edit" tokens gate only the
    null token, by zero, so a design without an edit gets no update.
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

    def forward(self, queries: Tensor, tokens: Tensor, gate: Tensor | None, valid: Tensor,
                bias: Tensor | None = None) -> Tensor:
        """queries (B, T, W); tokens (B, M, W); gate (B, M) or None; valid (B, M);
        bias (B, heads, M) or None, added to every query's attention scores."""
        batch, steps, width = queries.shape

        def heads(values):
            return values.reshape(batch, -1, self.num_heads, self.head_width).transpose(1, 2)

        key, value = self.key_value(tokens).chunk(2, dim=-1)
        if gate is not None:
            value = value * gate.unsqueeze(-1)
        if bias is None:
            mask = valid[:, None, None, :]
        else:
            mask = bias.masked_fill(~valid[:, None, :], float("-inf"))[:, :, None, :].to(queries.dtype)
        update = F.scaled_dot_product_attention(
            heads(self.query(self.query_norm(queries))), heads(key), heads(value),
            attn_mask=mask,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        return queries + self.dropout(self.output(update.transpose(1, 2).reshape(batch, steps, width)))


class Deviator(MeshImpactHistoryNet):
    """Deviator: the shared network with the neighborhood-attention node encoder, and the change path.

    The node encoder is always Deviator's own (``node_encoder`` is not an
    argument; the literature baselines are MeshImpactHistoryNet with theirs).
    change_path: the change-node detector and the change readouts (default);
    False is the ablation without them.
    """

    def __init__(self, design_change_features: str = "edit", change_locality: bool = False,
                 change_path: bool = True, **kwargs):
        if design_change_features not in CHANGE_FEATURES:
            raise ValueError(f"design_change_features must be one of {CHANGE_FEATURES}; got {design_change_features!r}")
        for name, value in (("change_locality", change_locality), ("change_path", change_path)):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be True or False; got {value!r}")
        if change_locality and not change_path:
            raise ValueError("change_locality acts on the change readouts; it needs change_path=True")
        for key in ("node_encoder", "node_encoder_options"):
            if key in kwargs:
                raise ValueError(f"Deviator's node encoder is its neighborhood attention; {key} chooses a "
                                 "baseline's (MeshImpactHistoryNet)")
        super().__init__(**kwargs)
        self.design_change_features = design_change_features
        self.change_locality = change_locality
        self.change_path = change_path
        # Added after every module of the shared network, so one seed gives that network
        # the same initial weights as MeshImpactHistoryNet. Registration order is the
        # parameter order (optimizer state of saved checkpoints); keep it.
        width = self.width
        if change_path:
            self.change_embedding = nn.Sequential(
                nn.Linear(CHANGE_INPUTS[design_change_features], width), nn.GELU(),
                nn.Linear(width, width), nn.LayerNorm(width),
            )
            self.change_null_token = nn.Parameter(torch.empty(1, 1, width))
            nn.init.normal_(self.change_null_token, std=0.02)
            self.change_norm = nn.LayerNorm(width)
            self.change_readouts = nn.ModuleList([
                ChangeReadout(width, self.num_heads, self.attention_dropout) for _ in self.decoder_blocks
            ])
        else:
            self.change_embedding = self.change_null_token = self.change_norm = None
            self.change_readouts = nn.ModuleList()
        # Step 1 (DesignChangeDetector) and the change nodes it found per registered design
        # (DesignChangeTable). Plain attributes, never in the state dict: derived from geometry.
        self.change_detector = None
        self.design_changes = None
        if change_path and design_change_features == "edit":
            # Set from the training designs before use; NaN until then.
            self.register_buffer("change_displacement_scale", torch.full((), float("nan")))
        self.change_log_rate = None
        if change_locality:
            # (readouts, heads) log of the rate w in the score penalty w * r^2. Drawn
            # from no random generator, so seeded weights are unchanged.
            low, high = CHANGE_LOCALITY_INITIAL_RATES
            rates = torch.logspace(math.log10(low), math.log10(high), self.num_heads)
            self.change_log_rate = nn.Parameter(rates.log().repeat(len(self.change_readouts), 1))

    @torch.no_grad()
    def set_change_displacement_scale(self, scale_mm: float) -> None:
        """The one length (mm) every displacement of an "edit" token is divided by."""
        if not self.change_path or self.design_change_features != "edit":
            raise ValueError("Only design_change_features='edit' tokens of the change path carry displacements")
        if not math.isfinite(scale_mm) or scale_mm <= 0:
            raise ValueError("The change displacement scale must be finite and positive")
        self.change_displacement_scale.fill_(float(scale_mm))

    def register_design(self, mesh_mm, cells, normalized_mesh, design=None) -> np.ndarray:
        """Step 1 for one design: find its change nodes and bind them to its normalized mesh.

        mesh_mm (N, 3): the design's nodes in mm; cells: its cells as node rows;
        normalized_mesh: the mesh exactly as the network will read it (the run's
        scaler applied, float32). A design registered before is not detected again.
        Returns its tokens' static rows (M, 6): anchor and offset in mm.
        """
        if not self.change_path:
            raise RuntimeError("This Deviator has no change path (the ablation); it detects no change nodes")
        if self.change_detector is None:
            raise RuntimeError("This model has no change-node detector (runs before 2026-12-07 saved none); "
                               "it can read only the designs it was trained with")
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
        """Token inputs from static rows (B, M, 6) in mm.

        "edit": (B, M, 6), the node's reference position normalized as the mesh,
        then its displacement / change_displacement_scale. "xyz": (B, M, 3), the
        node's coordinates in this design, normalized as the mesh.
        """
        base, displacement = static[..., :3], static[..., 3:6]
        if self.design_change_features == "xyz":
            return (base + displacement - self.mesh_mean) / self.mesh_scale
        if not torch.isfinite(self.change_displacement_scale):
            raise RuntimeError("Set the edit tokens' displacement scale (set_change_displacement_scale) first")
        return torch.cat(((base - self.mesh_mean) / self.mesh_scale,
                          displacement / self.change_displacement_scale), dim=-1)

    def _decoder_context(self, mesh: Tensor, mesh_batch: Tensor, indentor: Tensor, batch_size: int):
        if not self.change_path:
            return None
        if self.design_changes is None:
            raise RuntimeError("Deviator has no design_changes table; the trainer registers its "
                               f"designs (step 1, the change-node detector), and saved runs keep it in {TABLE_FILE}")
        index = torch.tensor([self.design_changes.lookup(mesh[mesh_batch == b]) for b in range(batch_size)],
                             device=mesh.device)
        static, valid = self.design_changes.tensors(mesh.device)
        static, valid = static[index].to(mesh.dtype), valid[index]
        tokens = self.change_embedding(self.change_features(static))
        tokens = torch.cat((self.change_null_token.expand(batch_size, -1, -1), tokens), dim=1)
        valid = torch.cat((valid.new_ones(batch_size, 1), valid), dim=1)
        gate = None
        if self.design_change_features == "edit":
            # Zero value for the null token only: no edit, no update.
            gate = torch.cat((static.new_zeros(batch_size, 1), static.new_ones(batch_size, static.shape[1])), dim=1)
        distance_squared = self.change_distance_squared(static, indentor) if self.change_locality else None
        return self.change_norm(tokens), gate, valid, distance_squared

    def change_distance_squared(self, static: Tensor, indentor: Tensor) -> Tensor:
        """(B, M) squared distance of each change node from the load point, in normalized mesh units.

        The load point (``indentor``, normalized by the impact scaler) has D
        coordinates; they are the first D mesh axes (x, y for the hood), and the
        distance uses those axes. Both points are mapped to the mesh scaler's
        units, the coordinates the network itself reads.
        """
        dims = indentor.shape[1]
        load = (indentor * self.impact_scale + self.impact_mean - self.mesh_mean[:dims]) / self.mesh_scale[:dims]
        position = (static[..., :dims] - self.mesh_mean[:dims]) / self.mesh_scale[:dims]
        return (position - load[:, None, :]).square().sum(dim=-1)

    def _read_decoder_context(self, index: int, queries: Tensor, context) -> Tensor:
        tokens, gate, valid, distance_squared = context
        bias = None
        if distance_squared is not None:
            # The null token (column 0) is never penalized.
            rate = self.change_log_rate[index].exp()
            penalty = -rate[None, :, None] * distance_squared[:, None, :]
            bias = torch.cat((penalty.new_zeros(penalty.shape[0], penalty.shape[1], 1), penalty), dim=2)
        return self.change_readouts[index](queries, tokens, gate, valid, bias)


def change_displacement_rms(changes, designs) -> float:
    """RMS displacement length (mm) of the moved change nodes of ``designs``: the "edit" tokens' scale."""
    lengths = [np.linalg.norm(np.asarray(changes[design]["static"][:, 3:6], dtype=np.float64), axis=1)
               for design in designs if design in changes]
    lengths = np.concatenate(lengths) if lengths else np.zeros(0)
    lengths = lengths[lengths > 0]
    if not len(lengths):
        raise ValueError("The training designs move no change node, so edit tokens have no displacement scale")
    return float(np.sqrt(np.mean(np.square(lengths))))


def register_design_changes(model, meshes, designs, transform_mesh, cells, cached=None, workers: int = 1):
    """Step 1 for the loaded runs: every design's change nodes, found by ``model.change_detector``.

    meshes: raw (N, 3) mm meshes of the runs; designs: each run's design;
    transform_mesh: the training scaler; cells: a function of the design ID giving
    its cells. cached: (signature, {design: change}) found earlier (a benchmark
    bundle); used only if the signature is this detector's and three re-detected
    designs agree, else every design is detected here in ``workers`` processes.
    Every edited-side token is checked against its design's own mesh. Fills
    ``model.design_changes``; returns ({design: change}, summary).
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
