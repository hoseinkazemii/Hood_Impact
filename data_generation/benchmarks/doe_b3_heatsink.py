"""B3 dataset family: the 2D aluminium heat sink, one 15 W source, 1-2 fin groups edited per design.

Section as in the pilot (b3_heatsink.py): 100 x 3 mm base, 12 fins 1.5 mm thick
and 30 mm tall, 50 mm deep, 25 C air at 40 W/m^2K on every face but the source.
Change from the pilot: one 15 W source, 10 mm wide, at x = 10, 20, ..., 90 mm
(nine positions; test designs also at the unseen 35 and 65, a mirror pair),
instead of three chips on at once. The source position is the model's load
input. Output: mean source temperature, 0-600 s. (Gate A used 10/30/50/70/90; the
dataset runs every 10 mm so no load position is more than 5 mm from a trained one.)

An edit is a group of 1-5 neighbouring fins given a new height, 3-45 mm and at
least 8 mm from 30 on average, flat or ramped across the group. Groups do not
touch. Out-of-range designs (extent=True) use 1.5-3 or 45-55 mm.

Each fin keeps its node count, so a height edit only rescales the fin's rows;
edit tokens are the moved fin-edge nodes (sides and tip), the fin's interior
nodes are the morph set.
"""
from __future__ import annotations

import numpy as np

import b3_heatsink as H
from common import boundary_faces, boundary_nodes, quad_quality, write_mesh, write_nset, write_surface
from doe import union

POWER, SOURCE_WIDTH = 15.0, 10.0
FIELD_EVERY = 30.0
INCREMENTS = (0.5, H.END_TIME, 1e-5, 5.0)
MIN_MEAN_CHANGE = 8.0


def build(fin_heights, counts, grading=None):
    """Nodes, quads and per-fin node indices (b3_heatsink.build with variable counts and row grading)."""
    nx_edge, nx_fin, nx_gap, ny_base, ny_fin = (counts[k] for k in ("nx_edge", "nx_fin", "nx_gap", "ny_base", "ny_fin"))
    grading = grading or {}
    edges, n_cols = [0.0], []
    for i in range(H.N_FINS):
        left = (i + 0.5) * H.PITCH - H.TF / 2
        edges += [left, left + H.TF]
        n_cols += [nx_edge if i == 0 else nx_gap, nx_fin]
    edges.append(H.W)
    n_cols.append(nx_edge)
    xs, fin_column = [edges[0]], []
    for k, n in enumerate(n_cols):
        if k % 2 == 1:
            fin_column.append(len(xs) - 1)
        xs += list(np.linspace(edges[k], edges[k + 1], n + 1)[1:])
    xs = np.array(xs)
    ncol = len(xs)
    base = np.array([(x, H.TB * j / ny_base) for j in range(ny_base + 1) for x in xs])
    node = lambda c, j: j * ncol + c
    quads = [[node(c, j), node(c + 1, j), node(c + 1, j + 1), node(c, j + 1)]
             for j in range(ny_base) for c in range(ncol - 1)]
    points, fin_nodes = [base], []
    start = len(base)
    for f, c0 in enumerate(fin_column):
        rows = {0: [node(c0 + i, ny_base) for i in range(nx_fin + 1)]}
        block, power = [], grading.get(f, 1.0)
        for j in range(1, ny_fin + 1):
            rows[j] = list(range(start, start + nx_fin + 1))
            block += [(xs[c0 + i], H.TB + fin_heights[f] * (j / ny_fin) ** power) for i in range(nx_fin + 1)]
            start += nx_fin + 1
        points.append(np.array(block))
        fin_nodes.append(np.concatenate([rows[j] for j in range(1, ny_fin + 1)]))
        quads += [[rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]]
                  for j in range(ny_fin) for i in range(nx_fin)]
    return np.vstack(points), np.array(quads), fin_nodes


class Family:
    KEY, BENCHMARK, ETYPE = "B3", "B3_heatsink", "DC2D4"
    FEATURE_DIM = 5
    DIM = 1 + 3 * FEATURE_DIM
    POSITIONS, TEST_POSITIONS = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0], [35.0, 65.0]
    GATE_A_POSITIONS = [10.0, 30.0, 50.0, 70.0, 90.0]

    def __init__(self, refine=1.0):
        self.refine = refine
        self.counts = {k: int(round(v * refine)) for k, v in
                       dict(nx_edge=H.NX_EDGE, nx_fin=H.NX_FIN, nx_gap=H.NX_GAP, ny_base=H.NY_BASE,
                            ny_fin=H.NY_FIN).items()}
        self.base_xyz, self.elements, self.fin_nodes = build(H.BASE, self.counts)
        self.faces = boundary_faces(self.elements)
        self.boundary = boundary_nodes(self.elements)

    def sample(self, u, n_features=None, extent=False):
        n = n_features or (1 if u[0] < 0.5 else 2)
        levels = [(1.5, 3.0), (45.0, 55.0)] if extent else [(3.0, 22.0), (38.0, 45.0)]
        heights, taken, groups = list(H.BASE), np.zeros(H.N_FINS, dtype=bool), []
        for j in range(n):
            v = u[1 + j * self.FEATURE_DIM: 1 + (j + 1) * self.FEATURE_DIM]
            count = 1 + min(int(v[1] * 5), 4)
            starts = [s for s in range(H.N_FINS - count + 1)  # not overlapping or touching another group
                      if not taken[max(s - 1, 0):min(s + count + 1, H.N_FINS)].any()]
            if not starts:
                return None
            start = starts[min(int(v[0] * len(starts)), len(starts) - 1)]
            h1 = union(v[2], levels)
            h2 = union(v[3], levels) if v[4] < 0.4 and count > 1 else h1
            new = np.linspace(h1, h2, count)
            if np.mean(np.abs(new - H.HF)) < MIN_MEAN_CHANGE:
                return None
            heights[start:start + count] = [round(float(h), 3) for h in new]
            taken[start:start + count] = True
            groups.append({"first_fin": start + 1, "fins": count, "height_from": round(h1, 3), "height_to": round(h2, 3)})
        return {"fin_heights_mm": heights, "groups": groups, "n_features": n, "extent": bool(extent)}

    def positions_for(self, params, test=False):
        """Source positions to solve: all nine, plus the two unseen ones for a test design."""
        return self.POSITIONS + (self.TEST_POSITIONS if test else [])

    @staticmethod
    def size_coordinate(u):
        """Index in u of the first group's height (a sibling sweep varies only this)."""
        return 3

    def geometry(self, params):
        return build(params["fin_heights_mm"], self.counts)[0]

    def quality(self, xyz):
        return quad_quality(xyz, self.elements)

    def null_morph(self, i):
        """Grade the node rows of two fins towards the base; every fin keeps its shape."""
        fins = [(2, 3), (5, 6), (9, 10)][i]
        return build(H.BASE, self.counts, grading={f: 1.3 for f in fins})[0], {"fins": [f + 1 for f in fins],
                                                                              "row_grading": 1.3}

    def sweeps(self):
        def group(start, count, h):
            heights = list(H.BASE)
            heights[start:start + count] = [h] * count
            return {"fin_heights_mm": heights, "groups": [{"first_fin": start + 1, "fins": count, "height_from": h,
                                                          "height_to": h}], "n_features": 1, "extent": False}
        return {
            "size": [(f"fins 6-7 at {h:g} mm", h, group(5, 2, h)) for h in (3, 10, 17, 22, 38, 45)],
            "position": [(f"fins {s + 1}-{s + 2} at 10 mm", s + 1.5, group(s, 2, 10.0)) for s in (0, 2, 4, 6, 8, 10)],
        }

    def describe(self, params):
        out = []
        for g in params["groups"]:
            fins = f"fin {g['first_fin']}" if g["fins"] == 1 else f"fins {g['first_fin']}-{g['first_fin'] + g['fins'] - 1}"
            h = f"{g['height_from']:.0f}" if abs(g["height_to"] - g["height_from"]) < 1e-6 else \
                f"{g['height_from']:.0f}->{g['height_to']:.0f}"
            out.append(f"{fins} to {h} mm")
        return "; ".join(out)

    def write_inp(self, path, xyz, title, position=None, solver=None):
        bottom = [f for f in self.faces if np.all(xyz[f[2], 1] < 1e-9)]
        source = [f for f in bottom if abs(xyz[f[2], 0].mean() - position) <= SOURCE_WIDTH / 2]
        in_source = {(f[0], f[1]) for f in source}
        convective = [f for f in self.faces if (f[0], f[1]) not in in_source]
        length = sum(abs(xyz[f[2][1], 0] - xyz[f[2][0], 0]) for f in source)
        flux = POWER * 1e3 / (length * H.DEPTH)  # mW/mm^2, exact source power
        solver = solver or {}
        initial = INCREMENTS[0] * solver.get("initial", 1.0)
        deltmx = 1.0 * solver.get("maximum", 1.0)
        with open(path, "w") as out:
            out.write(f"*HEADING\n{title}\n")
            write_mesh(out, xyz, self.elements, "DC2D4", "SINK")
            out.write(f"*NSET, NSET=ALLN, GENERATE\n1, {len(xyz)}, 1\n")
            write_surface(out, "SOURCE", source)
            write_nset(out, "SOURCE_NODES", sorted({int(n) for f in source for n in f[2]}))
            write_surface(out, "CONV", convective)
            out.write(f"*SOLID SECTION, ELSET=SINK, MATERIAL=AL6063\n{H.DEPTH},\n")
            out.write(f"*MATERIAL, NAME=AL6063\n*CONDUCTIVITY\n{H.CONDUCTIVITY},\n*DENSITY\n{H.DENSITY},\n"
                      f"*SPECIFIC HEAT\n{H.SPECIFIC_HEAT},\n")
            out.write(f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALLN, {H.AMBIENT}\n")
            out.write(f"*STEP, INC=5000\n*HEAT TRANSFER, END=PERIOD, DELTMX={deltmx:g}\n"
                      f"{initial:g}, {INCREMENTS[1]:g}, {INCREMENTS[2]:g}, {INCREMENTS[3]:g}\n")
            out.write(f"*DSFLUX\nSOURCE, S, {flux:.6f}\n")
            out.write(f"*SFILM\nCONV, F, {H.AMBIENT}, {H.FILM}\n")
            out.write(f"*OUTPUT, FIELD, TIME INTERVAL={FIELD_EVERY}\n*NODE OUTPUT\nNT,\n")
            out.write("*OUTPUT, HISTORY, FREQUENCY=1\n*NODE OUTPUT, NSET=SOURCE_NODES\nNT11,\n*END STEP\n")
