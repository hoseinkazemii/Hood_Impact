"""A toy local-edit campaign on disk, in the layout of Data/HoodImpact_LocalEdits.

Design 6 ("D6") is solved at locations 1-3 and the edits N1-N4 at locations 1-2
(``full=True``: D6 at all 142 locations and every edit at 18, the campaign's shape).
The deck's inner panel is a 6 x 6 node grid, 1 mm apart (nodes 20-55, row by row);
the rest is headform and outer skin, interleaved with it in the node block. Each
edit lifts or sinks a 4 x 4 block of the panel, so the change-node detector sees a
16-node region on each side (its smallest region on a surface is 10 nodes).
With TRAINING_ARGS, N4 is the test design, N3 validation and N1-N2 training.
"""
from pathlib import Path

import numpy as np
import pandas as pd

GRID, FIRST_LABEL = 6, 20


def inner_label(i, j):
    """Node label of the inner-panel grid point (x = i, y = j) mm."""
    return FIRST_LABEL + GRID * j + i


INNER_PANEL = np.array([[i, j, 0.0] for j in range(GRID) for i in range(GRID)], dtype=np.float32)


def deck_text():
    """Headform (1-3), inner panel (20-55, S4) and outer skin (10-12), nodes interleaved."""
    lines = ["*HEADING", "*NODE", "1, 0.0, 0.0, 90.0", "2, 1.0, 0.0, 90.0"]
    for k, (x, y, z) in enumerate(INNER_PANEL):
        lines.append(f"{FIRST_LABEL + k}, {x:.1f}, {y:.1f}, {z:.1f}")
        lines += {1: ["10, 0.0, 0.0, 5.0"], 3: ["3, 0.0, 1.0, 90.0"], 5: ["11, 1.0, 0.0, 5.0", "12, 1.0, 1.0, 5.0"]}.get(k, [])
    quads = [(inner_label(i, j), inner_label(i + 1, j), inner_label(i + 1, j + 1), inner_label(i, j + 1))
             for j in range(GRID - 1) for i in range(GRID - 1)]
    lines += ["*ELEMENT, TYPE=S3R", "100, 1, 2, 3", "*ELEMENT, TYPE=S3R", "200, 10, 11, 12", "*ELEMENT, TYPE=S4"]
    lines += [f"{300 + e}, {a}, {b}, {c}, {d}" for e, (a, b, c, d) in enumerate(quads)]
    ids = [str(300 + e) for e in range(len(quads))]
    lines += ['*ELSET, ELSET="Rigid Body1_2-1-3"', "100", '*ELSET, ELSET="Hood_Outer-1-2"', "200",
              '*ELSET, ELSET="Hood_Inner-1-2"'] + [", ".join(ids[k:k + 10]) for k in range(0, len(ids), 10)]
    return "\n".join(lines) + "\n"


def block(i0, j0, dz, size=4):
    """Change-table rows (label, x, y, z_design6, dz) of the size x size block from grid point (i0, j0)."""
    return [(inner_label(i, j), float(i), float(j), 0.0, dz)
            for j in range(j0, j0 + size) for i in range(i0, i0 + size)]


DECK = deck_text()
RAW_TIMES = np.linspace(0.0, 0.007, 8)
# label, x, y, z_design6, dz
CHANGES = {"N1": block(0, 0, 2.0), "N2": block(2, 2, 3.0), "N3": block(0, 2, -1.5), "N4": block(2, 0, -2.5)}
# Options every model takes (data, split, the shared network); TRAINING_ARGS adds Deviator's own.
SHARED_TRAINING_ARGS = ["--test-designs", "4", "--val-designs", "3", "--batch-size", "2",
                        "--time-subsample-stride", "1", "--width", "16", "--num-heads", "2", "--num-latents", "4",
                        "--latent-layers", "1", "--temporal-layers", "1", "--fourier-max-frequency-hz", "400",
                        "--device", "cpu", "--wandb-mode", "disabled"]
TRAINING_ARGS = [*SHARED_TRAINING_ARGS, "--neighborhood-k", "3"]


def curve(design, location):
    shape = np.sin(np.pi * RAW_TIMES / RAW_TIMES[-1])
    return 50.0 * shape * (1.0 + 0.1 * location) + 4.0 * design * shape ** 2


def impact(location):
    return [100.0 * location, 0.5]


def mesh(design):
    """Inner-panel mesh of edit Nn (design 0 = D6)."""
    result = INNER_PANEL.copy()
    for label, *_, dz in CHANGES.get(f"N{design}", ()):
        result[label - FIRST_LABEL, 2] += dz
    return result


def write_dataset(root, base_gain=1.0, full=False):
    """Write the campaign under ``root``; design 6's curves are scaled by ``base_gain``.

    ``full`` gives the real campaign's run counts (what train_hood.py --preflight requires).
    """
    root = Path(root)
    for name in ("inp_files", "output_history_acc", "design_changes"):
        (root / name).mkdir(parents=True)
    (root / "inp_files" / "HoodImpact_1.inp").write_text(DECK)
    rows, run = [], 0
    base, edited = (range(1, 143), range(1, 19)) if full else ((1, 2, 3), (1, 2))
    for design, locations in [("D6", base), *((name, edited) for name in CHANGES)]:
        for location in locations:
            run += 1
            x, y = impact(location)
            rows.append({"run": run, "design": design, "location": location, "role": "near",
                         "x_mm": x, "y_mm": y, "dist_to_edit_mm": 10.0 * location})
            number = 0 if design == "D6" else int(design[1:])
            accel = curve(number, location) * (base_gain if design == "D6" else 1.0)
            pd.DataFrame({"Time": RAW_TIMES, "A(in g)": accel}).to_csv(
                root / "output_history_acc" / f"HoodImpact_{run}_SAE1000_interp1000.csv", index=False)
    pd.DataFrame(rows).to_csv(root / "manifest_local_edits.csv", index=False)
    for design, changes in CHANGES.items():
        pd.DataFrame(changes, columns=["label", "x", "y", "z_design6", "dz"]).to_csv(
            root / "design_changes" / f"{design}_changed_nodes.csv", index=False)
    pd.DataFrame({"design": list(CHANGES), "kind": "single", "variant": "S",
                  "dz_max_mm": [2.0, 3.0, 0.0, 0.0], "dz_min_mm": [0.0, 0.0, -1.5, -2.5]}).to_csv(
        root / "local_edit_designs.csv", index=False)
    pd.DataFrame({"design": list(CHANGES), "site": ["s1", "s1", "s2", "s1"]}).to_csv(
        root / "local_edit_doe.csv", index=False)
    return root


def training_args(root, run_dir, *extra, deviator=True):
    """train_hood.py arguments for the toy campaign; ``extra`` overrides earlier options.

    deviator=False leaves out Deviator's own options (a baseline refuses them).
    """
    root = Path(root)
    return ["--inp-dir", str(root / "inp_files"), "--manifest", str(root / "manifest_local_edits.csv"),
            "--acceleration-dir", str(root / "output_history_acc"),
            *(TRAINING_ARGS if deviator else SHARED_TRAINING_ARGS), "--output-dir", str(run_dir), *extra]
