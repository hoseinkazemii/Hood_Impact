"""The hood local-edit dataset (Data/HoodImpact_LocalEdits): design 6 and 72 local edits of it.

Every edited hood is design 6 (HoodImpact_31.inp of the delivered set) with some
inner-panel nodes moved in z; design_changes/<design>_changed_nodes.csv lists them:
label, x, y, z_design6, dz (mm). Each edit N1..N72 was solved at 20 impact locations
(16 near the edit, 2 mirror twins, 2 far), design 6 ("D6") at all 142. The model
dataset uses the 16 near and 2 twin locations per edit.

Inputs and target (no simulated response is ever an input):
  mesh      the inner panel of one design-6 deck with the design's dz added at the listed
            nodes (which equals the design's own decks); only the inner panel, as the full
            node block holds the headform at a location-dependent position
  load      the impact point (x, y) in mm
  response  the headform acceleration (g), SAE-1000 filtered, 1000 points to ~25 ms,
            subsampled with ``time_subsample_stride`` (16: 63 points)

Change tokens are not read here: Deviator's first step (DesignChangeDetector, with design
6's inner panel as the reference) finds them from each design's mesh and elements, without
node IDs. The listed labels only build the design's mesh.

Sample numbers: a run of design Nn at location L is 142 * n + L, with design 6 as design 0,
so (sample - 1) // 142 is the design and a slot is the same location in every design.

Design 6 is the reference the edit effects are measured from (deviator.metrics.hood). By
default it is not trained on; with ``include_base`` its 142 runs are also training samples
(design 0, no change nodes). It is never held out.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .abaqus import INNER_PANEL_ELSET, Deck

DEFAULT_ROOT = Path("Data") / "HoodImpact_LocalEdits"
BASE_DESIGN = "D6"
BASE_DESIGN_ID = 0  # design ID (and sample-number block) of design 6
LOCATIONS = 142
EDITED_LOCATIONS = 18  # near + twin locations of each edit in the model dataset
MANIFEST_FILE = "manifest_local_edits.csv"
CHANGES_DIR = "design_changes"
# The base deck's z must match the change tables' z_design6 to this tolerance.
BASE_MATCH_TOLERANCE_MM = 1e-3
# Test N54 and validation N55: the strongest, most repeatable edit effects.
DEFAULT_TEST_DESIGNS = (54,)
DEFAULT_VAL_DESIGNS = (55,)


@dataclass
class HoodData:
    """Where the dataset is and how its curves are sampled."""

    inp_dir: str = str(DEFAULT_ROOT / "inp_files")
    manifest_path: str = str(DEFAULT_ROOT / MANIFEST_FILE)
    acceleration_dir: str = str(DEFAULT_ROOT / "output_history_acc")
    max_train_time: Optional[float] = None  # seconds; None keeps the whole history
    time_subsample_stride: int = 16

    def __post_init__(self):
        if not isinstance(self.time_subsample_stride, int) or self.time_subsample_stride < 1:
            raise ValueError("time_subsample_stride must be a positive integer")
        if self.max_train_time is not None and (not np.isfinite(self.max_train_time) or self.max_train_time <= 0):
            raise ValueError("max_train_time must be finite and positive")

    def curve_path(self, run: int) -> Path:
        return Path(self.acceleration_dir) / f"HoodImpact_{int(run)}_SAE1000_interp1000.csv"

    def load_curve(self, run: int) -> tuple[np.ndarray, np.ndarray]:
        """(time in s, acceleration in g) of one run, cut at max_train_time and subsampled."""
        frame = pd.read_csv(self.curve_path(run))
        time = frame["Time"].values.astype(np.float32)
        acceleration = frame["A(in g)"].values.astype(np.float32)
        if self.max_train_time is not None:
            keep = time <= self.max_train_time
            time, acceleration = (time[keep], acceleration[keep]) if keep.sum() >= 2 else (time[:2], acceleration[:2])
        stride = self.time_subsample_stride
        return time[::stride], acceleration[::stride]

    def describe(self) -> dict:
        return {"dataset": "hood", **{key: str(Path(getattr(self, key)).resolve())
                                      for key in ("inp_dir", "manifest_path", "acceleration_dir")},
                "max_train_time": self.max_train_time, "time_subsample_stride": self.time_subsample_stride}


def design_number(name: str) -> int:
    """'N54' -> 54; the base 'D6' -> 0."""
    if name == BASE_DESIGN:
        return BASE_DESIGN_ID
    if not (isinstance(name, str) and name.startswith("N") and name[1:].isdigit() and int(name[1:]) > 0):
        raise ValueError(f"Unknown local-edit design name {name!r}")
    return int(name[1:])


def design_name(number: int) -> str:
    return BASE_DESIGN if int(number) == BASE_DESIGN_ID else f"N{int(number)}"


def sample_number(design: int, location: int) -> int:
    if not 1 <= int(location) <= LOCATIONS:
        raise ValueError(f"Impact location must be in 1..{LOCATIONS}; got {location}")
    return LOCATIONS * int(design) + int(location)


def sample_design(sample: int) -> int:
    return (int(sample) - 1) // LOCATIONS


def sample_location(sample: int) -> int:
    return (int(sample) - 1) % LOCATIONS + 1


def load_manifest(path) -> pd.DataFrame:
    """The run manifest with ``design_id`` and ``sample`` added, sorted by sample."""
    manifest = pd.read_csv(path)
    missing = {"run", "design", "location", "role", "x_mm", "y_mm"} - set(manifest.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    manifest["design_id"] = manifest["design"].map(design_number)
    manifest["sample"] = [sample_number(d, loc) for d, loc in zip(manifest["design_id"], manifest["location"])]
    if manifest["sample"].duplicated().any() or manifest["run"].duplicated().any():
        raise ValueError(f"{path} repeats a (design, location) pair or a run number")
    return manifest.sort_values("sample").reset_index(drop=True)


def dataset_rows(manifest, include_base=False):
    """The modeled runs: every role but "far"; design 6's runs only with ``include_base``."""
    rows = manifest[manifest["role"] != "far"]
    return rows if include_base else rows[rows["design"] != BASE_DESIGN]


def design_classes(root) -> pd.DataFrame:
    """Per design: class (crease / softening notch / deepening), site and sign, from the DOE tables."""
    meta = pd.read_csv(Path(root) / "local_edit_designs.csv").set_index("design")
    doe = pd.read_csv(Path(root) / "local_edit_doe.csv")
    site = doe.groupby("design")["site"].apply(lambda s: "+".join(sorted(set(s))))
    sign = np.where(meta["dz_max_mm"] > 0.5, 1, -1)
    cls = np.where(meta["variant"].isin(["K", "KH"]), "crease", np.where(sign < 0, "deepening", "softening notch"))
    return pd.DataFrame({"site": site.reindex(meta.index), "sign": sign, "class": cls,
                         "variant": meta["variant"], "kind": meta["kind"]}, index=meta.index)


def base_deck_path(inp_dir, manifest: pd.DataFrame) -> Path:
    """The deck of the first design-6 run; every design-6 deck has the same hood."""
    base_runs = manifest.loc[manifest["design"] == BASE_DESIGN, "run"]
    if base_runs.empty:
        raise ValueError("The manifest has no design-6 run to take the base hood from")
    return Path(inp_dir) / f"HoodImpact_{int(base_runs.min())}.inp"


def read_inner_panel(deck) -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    """(node IDs, float32 XYZ, elements as rows) of a deck's inner panel, nodes in file order."""
    parsed = Deck(str(deck))
    panel = parsed.elset_nodes(INNER_PANEL_ELSET)
    ids = np.array([node for node in parsed.nodes if node in panel], dtype=np.int64)
    xyz = np.array([parsed.nodes[node] for node in ids], dtype=np.float32)
    row_of = {int(node): row for row, node in enumerate(ids)}
    faces = [tuple(row_of[int(n)] for n in parsed.elems[e]) for e in parsed.elsets[INNER_PANEL_ELSET]]
    if not faces or len({n for face in faces for n in face}) != len(ids):
        raise ValueError(f"{deck}: the inner panel's elements do not use exactly its nodes")
    return ids, xyz, faces


def read_changes(changes_dir, design: str) -> pd.DataFrame:
    path = Path(changes_dir) / f"{design}_changed_nodes.csv"
    table = pd.read_csv(path)
    if list(table.columns[:5]) != ["label", "x", "y", "z_design6", "dz"]:
        raise ValueError(f"{path}: expected columns label, x, y, z_design6, dz")
    return table


class HoodGeometry:
    """Design 6's inner panel plus each design's edit: one mesh per design, and the panel's elements."""

    def __init__(self, base_ids, base_xyz, changes_dir, faces=None):
        self.base_ids = np.asarray(base_ids, dtype=np.int64)
        self.base_xyz = np.asarray(base_xyz, dtype=np.float32)
        self.changes_dir = Path(changes_dir)
        # Inner-panel elements as row tuples: the cells of every design (the edits move nodes only).
        self.faces = faces
        self.row_of = {int(node): row for row, node in enumerate(self.base_ids)}
        self._meshes = {}

    @classmethod
    def from_manifest(cls, manifest_path, inp_dir):
        """(geometry, manifest, base deck path) of a dataset."""
        manifest = load_manifest(manifest_path)
        deck = base_deck_path(inp_dir, manifest)
        ids, xyz, faces = read_inner_panel(deck)
        return cls(ids, xyz, Path(manifest_path).parent / CHANGES_DIR, faces), manifest, deck

    def _edit(self, design: int) -> tuple[np.ndarray, np.ndarray]:
        """(rows, dz) of design ``design`` from its table, checked against the base deck."""
        if design == BASE_DESIGN_ID:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        table = read_changes(self.changes_dir, design_name(design))
        outside = [int(n) for n in table["label"] if int(n) not in self.row_of]
        if outside:
            raise ValueError(f"{design_name(design)}: changed nodes {outside[:5]} are not in the inner panel")
        rows = np.array([self.row_of[int(n)] for n in table["label"]], dtype=np.int64)
        listed = table[["x", "y", "z_design6"]].to_numpy(np.float64)
        error = float(np.abs(self.base_xyz[rows].astype(np.float64) - listed).max()) if len(rows) else 0.0
        if error > BASE_MATCH_TOLERANCE_MM:
            raise ValueError(f"{design_name(design)}: the base deck differs from z_design6 by {error:.3g} mm; "
                             "it is not design 6")
        dz = table["dz"].to_numpy(np.float32)
        if np.abs(dz).min(initial=1.0) <= 0:
            raise ValueError(f"{design_name(design)}: a listed node has dz = 0")
        return rows, dz

    def cells(self, design: int):
        """The inner panel's elements as row tuples (one set for every design)."""
        if self.faces is None:
            raise ValueError("The inner panel's elements are not loaded (use HoodGeometry.from_manifest)")
        return self.faces

    def mesh(self, design: int) -> np.ndarray:
        """(N, 3) float32 inner-panel mesh of design ``design``, shared by all its runs."""
        if design not in self._meshes:
            rows, dz = self._edit(design)
            mesh = self.base_xyz.copy()
            mesh[rows, 2] += dz
            mesh.setflags(write=False)
            self._meshes[design] = mesh
        return self._meshes[design]


def load_hood_data(hood: HoodData, geometry: HoodGeometry, manifest, include_base=False):
    """The data dict (deviator.data.dataset) of the modeled runs; design 6's only if ``include_base``.

    A missing curve is an error.
    """
    rows = dataset_rows(manifest, include_base)
    data = {"meshes": [], "loads": [], "times": [], "responses": [], "samples": [], "designs": [],
            "source_runs": []}
    for row in rows.itertuples():
        times, acceleration = hood.load_curve(int(row.run))
        data["meshes"].append(geometry.mesh(int(row.design_id)))
        data["loads"].append([row.x_mm, row.y_mm])
        data["times"].append(times)
        data["responses"].append(acceleration)
        data["samples"].append(int(row.sample))
        data["designs"].append(int(row.design_id))
        data["source_runs"].append(int(row.run))
    data["loads"] = np.array(data["loads"], dtype=np.float32)
    return data


def hood_splits(data, test_designs, val_designs):
    """Design-wise train/validation/test split of the runs that loaded."""
    test_ids, val_ids = set(test_designs), set(val_designs)
    if not test_ids or not val_ids:
        raise ValueError("Validation and test design lists must both be nonempty")
    if test_ids & val_ids:
        raise ValueError(f"Validation and test design IDs overlap: {sorted(test_ids & val_ids)}")
    if BASE_DESIGN_ID in test_ids | val_ids:
        raise ValueError("Design 6 (design ID 0) is the base hood the edits are measured from; it cannot be held out")
    design_ids = set(data["designs"])
    missing = (test_ids | val_ids) - design_ids
    if missing:
        raise ValueError(f"Requested held-out designs have no loaded runs: {sorted(missing)}; "
                         f"loaded designs: {sorted(design_ids)}")
    split = {"train": {"design_ids": sorted(design_ids - test_ids - val_ids), "samples": []},
             "validation": {"design_ids": sorted(val_ids), "samples": []},
             "test": {"design_ids": sorted(test_ids), "samples": []}}
    for sample, design in zip(data["samples"], data["designs"]):
        name = "test" if design in test_ids else "validation" if design in val_ids else "train"
        split[name]["samples"].append(int(sample))
    for name, group in split.items():
        if not group["samples"]:
            raise ValueError(f"The {name} split is empty; choose held-out designs leaving training data")
    return split


def base_reference_runs(hood: HoodData):
    """Design 6 at every location: (locations (L,), impact XY (L, 2) mm, times (T,), curves (L, T) in g).

    Sampled like the training curves. Read only after training, as the reference the edit
    effects are measured from; never a network input.
    """
    manifest = load_manifest(hood.manifest_path)
    base = manifest[manifest["design"] == BASE_DESIGN].sort_values("location")
    if base.empty:
        raise ValueError("The manifest has no design-6 runs to use as the reference")
    curves, times = [], None
    for row in base.itertuples():
        run_times, acceleration = hood.load_curve(int(row.run))
        if times is None:
            times = run_times
        elif not np.array_equal(times, run_times):
            raise ValueError("Design-6 curves do not share one time grid")
        curves.append(np.asarray(acceleration, dtype=np.float64))
    return (base["location"].to_numpy(np.int64), base[["x_mm", "y_mm"]].to_numpy(np.float64),
            times, np.stack(curves))


def base_reference_curves(hood: HoodData):
    """{location: acceleration} of design 6, sampled like the training curves, and their times."""
    locations, _, times, curves = base_reference_runs(hood)
    return dict(zip(locations.tolist(), curves)), times
