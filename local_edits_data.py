"""Local-edit dataset (Data/HoodImpact_LocalEdits): design 6 and 72 local edits of it.

Every edited hood is design 6 (HoodImpact_31.inp of the 60-design set) with some
inner-panel nodes moved in z. design_changes/<design>_changed_nodes.csv lists
them: label, x, y, z_design6, dz (mm). Each edit N1..N72 was solved at 20
impact locations (16 near the edit, 2 mirror twins, 2 far), design 6 ("D6") at
all 142. Every run used the same Abaqus time step, a 1.0 mm headform start gap
and 8 cores. The model dataset uses the 16 near and 2 twin locations per edit.

Meshes. Training reads one design-6 deck only: the mesh of design Nn is the
inner panel of that deck with dz added at the listed nodes, which equals the
design's own decks (preflight_local_edits.py checks this). Only the inner panel
is supported, as the full node block holds the headform at a location-dependent
position.

Change tokens are not read here: Deviator's first step
(deviator.DesignChangeDetector, with design 6's inner panel as the
reference) finds them from each design's inner panel and its elements, without
node IDs. The listed labels only build the design's mesh, the stand-in for
reading its own deck.

Sample numbers. The trainer identifies a run's design as (number - 1) // 142
(the 142 Euro-NCAP grid locations), so a run of design Nn at location L gets the
sample number 142 * n + L, with design 6 as design 0. A slot then means the same impact
location in every design, and ``--test-designs 54`` means N54. The manifest run
number (the Abaqus job and curve file number) is kept alongside it.

Design 6 is the reference the edit effects are measured from
(local_edit_metrics.py). By default it is left out of training, validation,
test and the scalers; with the trainer's ``--train-on-base-design true`` its
142 runs are also training samples (design ID 0, no change nodes). It is never
a network input and never held out.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DESIGN = "D6"
BASE_DESIGN_ID = 0  # design ID (and sample-number block) of design 6
LOCATIONS = 142
MANIFEST_FILE = "manifest_local_edits.csv"
CHANGES_DIR = "design_changes"
# The base deck's z must match the change tables' z_design6 to this tolerance.
BASE_MATCH_TOLERANCE_MM = 1e-3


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


def base_deck_path(inp_dir, manifest: pd.DataFrame) -> Path:
    """The deck of the first design-6 run; every design-6 deck has the same hood."""
    base_runs = manifest.loc[manifest["design"] == BASE_DESIGN, "run"]
    if base_runs.empty:
        raise ValueError("The manifest has no design-6 run to take the base hood from")
    return Path(inp_dir) / f"HoodImpact_{int(base_runs.min())}.inp"


def base_inner_panel(deck) -> tuple[np.ndarray, np.ndarray]:
    """(node IDs, float32 XYZ) of the inner panel, in the row order training uses."""
    from utils.utils import inner_panel_node_ids, read_inp_nodes

    ids, coords = read_inp_nodes(deck)
    keep = np.isin(ids, inner_panel_node_ids(deck))
    return ids[keep], coords[keep]


def inner_panel_faces(deck, node_ids) -> list[tuple[int, ...]]:
    """The inner panel's elements as rows of ``node_ids`` (the training row order)."""
    import sys

    from utils.utils import INNER_PANEL_ELSET

    sys.path.insert(0, str(Path(__file__).resolve().parent / "abaqus_scripts"))
    from inp_geom import Deck

    parsed = Deck(str(deck))
    row_of = {int(node): row for row, node in enumerate(node_ids)}
    faces = [tuple(row_of[int(n)] for n in parsed.elems[e]) for e in parsed.elsets[INNER_PANEL_ELSET]]
    if not faces or len({n for face in faces for n in face}) != len(node_ids):
        raise ValueError(f"{deck}: the inner panel's elements do not use exactly its nodes")
    return faces


def read_changes(changes_dir, design: str) -> pd.DataFrame:
    path = Path(changes_dir) / f"{design}_changed_nodes.csv"
    table = pd.read_csv(path)
    if list(table.columns[:5]) != ["label", "x", "y", "z_design6", "dz"]:
        raise ValueError(f"{path}: expected columns label, x, y, z_design6, dz")
    return table


class LocalEditGeometry:
    """Design-6 inner panel plus each design's edit: one mesh per design, and the panel's elements."""

    def __init__(self, base_ids, base_xyz, changes_dir, faces=None):
        self.base_ids = np.asarray(base_ids, dtype=np.int64)
        self.base_xyz = np.asarray(base_xyz, dtype=np.float32)
        self.changes_dir = Path(changes_dir)
        # Inner-panel elements as row tuples, the cells of every design (the edits move nodes only).
        self.faces = faces
        self.row_of = {int(node): row for row, node in enumerate(self.base_ids)}
        self._meshes = {}

    @classmethod
    def from_manifest(cls, manifest_path, inp_dir):
        manifest = load_manifest(manifest_path)
        deck = base_deck_path(inp_dir, manifest)
        ids, xyz = base_inner_panel(deck)
        return cls(ids, xyz, Path(manifest_path).parent / CHANGES_DIR, inner_panel_faces(deck, ids)), manifest, deck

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
            raise ValueError("The inner panel's elements are not loaded (use LocalEditGeometry.from_manifest)")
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


def dataset_rows(manifest, include_base=False):
    """Select modeled impacts by their role in each design, optionally including D6 references."""
    rows = manifest[manifest["role"] != "far"]
    return rows if include_base else rows[rows["design"] != BASE_DESIGN]


def load_local_edit_data(preprocessor, include_base=False):
    """Training records of the retained edited runs, numbered by sample; design 6 only if ``include_base``.

    Reads ``config.impact_coords_path`` (the manifest), one design-6 deck in
    ``config.inp_dir`` and the curves in ``config.acceleration_dir`` with the
    configured time cutoff and stride. A missing curve is an error.
    """
    config = preprocessor.config
    geometry, manifest, _ = LocalEditGeometry.from_manifest(config.impact_coords_path, config.inp_dir)
    rows = dataset_rows(manifest, include_base)
    data = {"mesh_geometries": [], "indentor_positions": [], "time_arrays": [], "accelerations": [],
            "run_numbers": [], "source_runs": []}
    for row in rows.itertuples():
        times, accel = preprocessor.load_acceleration_history(int(row.run))
        data["mesh_geometries"].append(geometry.mesh(int(row.design_id)))
        data["indentor_positions"].append([row.x_mm, row.y_mm])
        data["time_arrays"].append(times)
        data["accelerations"].append(accel)
        data["run_numbers"].append(int(row.sample))
        data["source_runs"].append(int(row.run))
    data["indentor_positions"] = np.array(data["indentor_positions"], dtype=np.float32)
    return data


def base_reference_curves(preprocessor):
    """{location: acceleration} of design 6, sampled like the training curves, and their times."""
    locations, _, times, curves = base_reference_runs(preprocessor)
    return dict(zip(locations.tolist(), curves)), times


def base_reference_runs(preprocessor):
    """Design 6 at every location: (locations (L,), impact XY (L, 2) mm, times (T,), curves (L, T) in g).

    Sampled like the training curves. Read only after training, as the reference
    the edit effects in local_edit_metrics.json are measured from; never a network input.
    """
    manifest = load_manifest(preprocessor.config.impact_coords_path)
    base = manifest[manifest["design"] == BASE_DESIGN].sort_values("location")
    if base.empty:
        raise ValueError("The manifest has no design-6 runs to use as the reference")
    curves, times = [], None
    for row in base.itertuples():
        run_times, accel = preprocessor.load_acceleration_history(int(row.run))
        if times is None:
            times = run_times
        elif not np.array_equal(times, run_times):
            raise ValueError("Design-6 curves do not share one time grid")
        curves.append(np.asarray(accel, dtype=np.float64))
    return (base["location"].to_numpy(np.int64), base[["x_mm", "y_mm"]].to_numpy(np.float64),
            times, np.stack(curves))
