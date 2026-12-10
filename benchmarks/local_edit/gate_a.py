"""Gate A: write the local calibration decks for B1-B4 (solve them with run_jobs.py).

    python gate_a.py B1 B2 B3 B4 [--out D:\\Papers\\Hood_Impact\\LocalEditBenchmarks\\gateA] [--random 40]

Per benchmark, every design at every standard load position:
  base                      the family base
  r00..r39                  random designs from the training distribution (1-2 features)
  sw_size_1..6, sw_pos_1..6 one size and one position sweep (one parameter varied)
  null_1..3                 nodes moved, shape unchanged (mesh-motion noise)
  rerun_same/init/max       the base again: identical, half first increment, half largest increment
  fine_*                    the base and 3 designs on a 1.5x finer mesh (discretisation check)
  B2 only: ov_intrados, ov_crown (hand-placed overlays) and cpu4_base (the base on 4 cores, for speed)
<out>/<benchmark>/designs.json lists the records, preview.png draws the edits and their tokens.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2_elbow as E  # noqa: E402
import doe_b1_plate  # noqa: E402
import doe_b2_elbow  # noqa: E402
import doe_b3_heatsink  # noqa: E402
import doe_b4_beam  # noqa: E402
from common import DATA_ROOT, boundary_faces  # noqa: E402
from doe import MIN_QUALITY, draw, write_design  # noqa: E402

FAMILIES = {"B1": doe_b1_plate.Family, "B2": doe_b2_elbow.Family, "B3": doe_b3_heatsink.Family,
            "B4": doe_b4_beam.Family}
BASE_PARAMS = {"B1": lambda: {"holes": doe_b1_plate.P.BASE, "edited_holes": [], "n_features": 0},
               "B2": lambda: {"patches": [], "n_features": 0},
               "B3": lambda: {"fin_heights_mm": list(doe_b3_heatsink.H.BASE), "groups": [], "n_features": 0},
               "B4": lambda: {"features": [], "n_features": 0}}
FINE_PICKS = {"B1": ["sw_size_6", "sw_pos_3", "r00"], "B2": ["sw_size_6", "sw_pos_3", "r00"],
              "B3": ["sw_size_1", "sw_pos_3", "r00"], "B4": ["sw_size_6", "sw_pos_3", "r00"]}
REFINE = 1.5


def build(key, out, n_random):
    fam = FAMILIES[key]()
    positions = fam.POSITIONS
    records, params_of = [], {}

    def add(name, params, xyz, group, edit, family=fam, **kw):
        params_of[name] = params
        where = family.positions_for(params) if hasattr(family, "positions_for") else positions
        records.append(write_design(family, out, name, params, xyz, group=group, edit=edit, positions=where, **kw))

    add("base", BASE_PARAMS[key](), fam.base_xyz, "base", "family base")
    designs, stats = draw(fam, n_random, "gateA")
    for i, (params, xyz, _) in enumerate(designs):
        extra = {"proxy": fam.proxy(params)} if hasattr(fam, "proxy") else {}
        add(f"r{i:02d}", params, xyz, "random", fam.describe(params), extra=extra)
    for sweep, items in fam.sweeps().items():
        for i, (label, value, params) in enumerate(items, 1):
            xyz = fam.geometry(params)
            if fam.quality(xyz) < MIN_QUALITY:
                print(f"  warning: {key} sweep {sweep} {label}: quality {fam.quality(xyz):.2f}")
            add(f"sw_{'size' if sweep == 'size' else 'pos'}_{i}", params, xyz, f"sweep_{sweep}", label,
                extra={"sweep": sweep, "sweep_value": value})
    for i in range(3):
        xyz, info = fam.null_morph(i)
        add(f"null_{i + 1}", BASE_PARAMS[key](), xyz, "null", f"null morph {info}", extra={"null_morph": info})
    for name, solver, text in (("rerun_same", None, "base, identical rerun"),
                               ("rerun_init", {"initial": 0.5}, "base, half first increment"),
                               ("rerun_max", {"maximum": 0.5}, "base, half largest increment")):
        add(name, BASE_PARAMS[key](), fam.base_xyz, "rerun", text, solver=solver)
    if hasattr(fam, "extras"):
        for name, text, params in fam.extras():
            add(name, params, fam.geometry(params), "extra", text)
    if key == "B2":
        add("cpu4_base", BASE_PARAMS[key](), fam.base_xyz, "speed", "base on 4 cores", cpus=4)
    fine = FAMILIES[key](refine=REFINE)
    add("fine_base", BASE_PARAMS[key](), fine.base_xyz, "fine", "base, 1.5x finer mesh", family=fine)
    for name in FINE_PICKS[key]:
        add(f"fine_{name}", params_of[name], fine.geometry(params_of[name]), "fine",
            f"{name} on the 1.5x finer mesh", family=fine, extra={"coarse_twin": name})
    folder = out / fam.BENCHMARK
    (folder / "designs.json").write_text(json.dumps(records, indent=2))
    preview(key, fam, folder, [r for r in records if r["group"] in ("random", "sweep_size", "sweep_position")])
    runs = sum(len(r["positions"]) for r in records)
    random = [r for r in records if r["group"] == "random"]
    print(f"{fam.BENCHMARK}: {len(records)} designs, {runs} runs -> {folder}")
    print(f"  random draws: {stats['tried']} tried, {stats['rule']} broke a rule, {stats['quality']} poor mesh")
    print(f"  tokens per random design: min {min(r['change_nodes'] for r in random)}, median "
          f"{int(np.median([r['change_nodes'] for r in random]))}, max {max(r['change_nodes'] for r in random)}; "
          f"morph nodes median {int(np.median([r['morph_nodes'] for r in random]))}; "
          f"worst Jacobian {min(r['min_scaled_jacobian'] for r in random):.2f}")
    nf = [r["params"]["n_features"] for r in random]
    print(f"  features: {nf.count(1)} with 1, {nf.count(2)} with 2")


def preview(key, fam, folder, records):
    cols = 4 if key in ("B1", "B3") else (2 if key == "B4" else 4)
    rows = int(np.ceil(len(records) / cols))
    if key == "B2":
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.3 * rows), squeeze=False)
        o = fam.outer
        for ax, r in zip(axes.flat, records):
            mesh = np.load(folder / r["design"] / f"{r['design']}_mesh.npz")
            radial = np.linalg.norm(mesh["xyz"][o] - fam.base_xyz[o], axis=1)
            sign = np.zeros(len(o))
            for p in r["params"]["patches"]:
                hit = fam.footprint(p)
                sign[hit] = 1 if p["kind"] == "overlay" else -1
            ax.scatter(fam.s[o], fam.theta[o], c=radial * sign / E.T * 100, cmap="RdBu", vmin=-75, vmax=75, s=1.2,
                       lw=0)
            for edge in (E.TANGENT, E.TANGENT + E.ARC):
                ax.axvline(edge, color="0.5", lw=0.6, ls="--")
            ax.set_xlim(E.TANGENT - E.FINE_LENGTH, E.TANGENT + E.ARC + E.FINE_LENGTH)
            ax.set_ylim(0, 360)
            ax.set_yticks([0, 180, 360], ["intr.", "extr.", ""], fontsize=6)
            ax.tick_params(labelsize=6)
            ax.set_title(f"{r['design']}: {r['edit']}\n{r['change_nodes']} tokens", fontsize=6.5, loc="left")
    else:
        window = {"B1": ((55, 145), (0, 60)), "B3": ((0, 100), (0, 50)), "B4": ((0, 200), (-6, 21))}[key]
        (x0, x1), (y0, y1) = window
        width = 4.2 * cols if key != "B4" else 8.0 * cols
        fig, axes = plt.subplots(rows, cols, figsize=(width, rows * (width / cols) * (y1 - y0) / (x1 - x0) + rows * 0.45),
                                 squeeze=False)
        faces = boundary_faces(fam.elements)
        edges = np.array([f[2] for f in faces])
        for ax, r in zip(axes.flat, records):
            mesh = np.load(folder / r["design"] / f"{r['design']}_mesh.npz")
            xyz = mesh["xyz"]
            ax.add_collection(LineCollection(xyz[edges], colors="0.2", linewidths=0.5))
            tok = mesh["change_node_ids"] - 1
            ax.scatter(xyz[tok, 0], xyz[tok, 1], s=2, c="#d81f12", lw=0)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(f"{r['design']}: {r['edit']}  ({r['change_nodes']} tokens)", fontsize=6.5, loc="left")
    for ax in axes.flat[len(records):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(folder / "preview.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmarks", nargs="+", choices=sorted(FAMILIES))
    parser.add_argument("--out", type=Path, default=DATA_ROOT / "gateA")
    parser.add_argument("--random", type=int, default=40)
    args = parser.parse_args()
    for key in args.benchmarks:
        build(key, args.out, args.random)


if __name__ == "__main__":
    main()
