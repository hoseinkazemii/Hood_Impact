"""Design lists for the local-edit dataset (B1-B4): Sobol draws, splits and deck writing.

Each benchmark module (doe_b1_plate, doe_b2_elbow, doe_b3_heatsink, doe_b4_beam)
defines a ``Family`` with the same interface:

    fam = Family(refine=1.0)          the family's one base mesh (refine 1.5 = elements 1.5x smaller)
    fam.sample(u, n_features, extent) one point of the unit cube -> edit parameters, or None if the
                                      edit breaks a geometric rule (it is then skipped)
    fam.geometry(params)              the base mesh with its nodes moved onto the edited shape
    fam.null_morph(i)                 nodes moved, shape unchanged (the noise-floor check)
    fam.write_inp(path, xyz, title, position, solver)
    fam.sweeps()                      {name: [(label, value, params)]}, one parameter varied at a time
    fam.describe(params)              one line for plots and records

Every split draws from its own scrambled Sobol stream, so the lists never share a
design, and a list can be extended later (more points from the same stream)
without changing anything already solved. Designs whose morphed mesh falls below
MIN_QUALITY (smallest scaled corner Jacobian) are skipped like rule-breaking ones;
nothing is ever dropped after solving.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import save_design

SEEDS = {"train": 11, "val": 12, "test": 13, "ood_combo": 14, "ood_extent": 15, "siblings": 16, "gateA": 101}
MIN_QUALITY = 0.25


def union(u, intervals):
    """Map u in [0, 1) uniformly (by length) onto a union of intervals [(lo, hi), ...]."""
    lengths = np.array([hi - lo for lo, hi in intervals], dtype=float)
    target = float(u) * lengths.sum()
    for (lo, hi), length in zip(intervals, lengths):
        if target <= length:
            return lo + target
        target -= length
    return intervals[-1][1]


def sobol(dim, seed, block=1024):
    """Endless scrambled Sobol points, drawn in power-of-two blocks."""
    from scipy.stats import qmc

    engine = qmc.Sobol(d=dim, scramble=True, seed=seed)
    while True:
        yield from engine.random(block)


def draw(fam, n, stream, *, n_features=None, extent=False, max_tries=200_000):
    """The first ``n`` admissible designs of a Sobol stream: [(params, xyz, quality)] and the counts."""
    out, stats = [], {"tried": 0, "rule": 0, "quality": 0}
    for u in sobol(fam.DIM, SEEDS[stream] if isinstance(stream, str) else int(stream)):
        stats["tried"] += 1
        if stats["tried"] > max_tries:
            raise RuntimeError(f"{fam.KEY}: only {len(out)} of {n} designs after {max_tries} draws")
        params = fam.sample(u, n_features=n_features, extent=extent)
        if params is None:
            stats["rule"] += 1
            continue
        xyz = fam.geometry(params)
        quality = fam.quality(xyz)
        if quality < MIN_QUALITY:
            stats["quality"] += 1
            continue
        out.append((params, xyz, quality))
        if len(out) == n:
            return out, stats
    return out, stats


def job_name(name, position):
    return name if position is None else f"{name}_p{int(round(position)):03d}"


def write_design(fam, root, name, params, xyz, *, group, edit, positions, solver=None, cpus=1, extra=None):
    """One design folder: <name>_mesh.npz, <name>.json and one deck per load position."""
    folder = Path(root) / fam.BENCHMARK / name
    record = save_design(
        folder, name, benchmark=fam.BENCHMARK, family="A", base="base", edit=edit, params=params, xyz=xyz,
        base_xyz=fam.base_xyz, elements=fam.elements, etype=fam.ETYPE, boundary=fam.boundary,
        extra={"group": group, "refine": fam.refine, "positions": list(positions), "solver": solver or {},
               "min_scaled_jacobian": round(fam.quality(xyz), 3), **(extra or {})})
    for position in positions:
        stem = job_name(name, position)
        title = f"{fam.BENCHMARK} {name}" + ("" if position is None else f" load at {position} mm") + f": {edit}"
        fam.write_inp(folder / f"{stem}.inp", xyz, title, position=position, solver=solver)
        if cpus != 1:
            (folder / f"{stem}.job.json").write_text(json.dumps({"cpus": cpus}))
    return record


def scaled_increments(default, solver):
    """Abaqus *STATIC / *HEAT TRANSFER data line with the first and largest increments scaled."""
    initial, period, minimum, maximum = default
    solver = solver or {}
    initial *= solver.get("initial", 1.0)
    maximum *= solver.get("maximum", 1.0)
    return f"{initial:g}, {period:g}, {minimum:g}, {maximum:g}"
