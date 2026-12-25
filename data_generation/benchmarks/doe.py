"""Design lists for the local-edit benchmarks (B1, B3, B4): Sobol streams, splits and job names.

Each benchmark module (doe_b1_plate, doe_b3_heatsink, doe_b4_beam)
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

import numpy as np

SEEDS = {"train": 11, "val": 12, "test": 13, "ood_combo": 14, "ood_extent": 15, "siblings": 16}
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


def job_name(name, position):
    return name if position is None else f"{name}_p{int(round(position)):03d}"


def scaled_increments(default, solver):
    """Abaqus *STATIC / *HEAT TRANSFER data line with the first and largest increments scaled."""
    initial, period, minimum, maximum = default
    solver = solver or {}
    initial *= solver.get("initial", 1.0)
    maximum *= solver.get("maximum", 1.0)
    return f"{initial:g}, {period:g}, {minimum:g}, {maximum:g}"
