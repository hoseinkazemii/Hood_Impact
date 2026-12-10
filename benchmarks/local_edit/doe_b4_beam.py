"""B4 dataset family: S355 beam, simply supported, pressed by a pad at one of seven positions.

200 x 20 mm, 10 mm thick, plane stress (CPS4) on one structured 0.5 mm grid. CPS4, not
CPS4I: incompatible-mode elements on the skewed notch flanks distorted and aborted every
design with a notch >= 6 mm deep (Gate A); CPS4 changes the base force by 0.06 %.
Supports: distributing couplings on the bottom edge over the last 5 mm at each
end (pin left, roller right, so the span is 195 mm between their centres). Load:
a 10 mm pad on the top edge (distributing coupling) pushed down 2 mm at
x = 40, 60, ..., 160 mm (test designs also at the unseen 50 and 150, a mirror pair);
the pad position is the model's load input. Output: pad force vs pad deflection.

An edit is a 60-degree V-notch (root radius 1 mm, 2-9 mm deep, top or bottom
edge) or a haunch (bottom edge thickened by 3-6 mm over 20-50 mm, cosine
profile), centred at x = 30-170 mm. Rules: features on one edge >= 3 mm apart,
at least 8 mm of beam left at every section, nothing on the supports. The pad
never presses on or next to a top notch (the notch edge stays >= 3 mm from the
pad): a design is not solved at the pad positions its top notches block
(positions_for), and needs at least MIN_POSITIONS of the seven left.
Out-of-range designs (extent=True): notches 9-10.75 mm, haunches 6-6.75 mm over
50-57.5 mm.

Dataset changes after Gate A (which used five pads at 40/70/100/130/160 and rejected
any top notch that touched one of them): seven pads every 20 mm, so no load
position is more than 10 mm from a trained one, and a top notch may sit anywhere
in 30-170 mm instead of only in the gaps between the five pads.

Gate A (2026-12-05) set three of these: the stroke was 4 mm, but past ~2 mm a deep notch
localises and softens and the finer mesh disagreed by up to 30 % (<= 8 % up to 2 mm); features
at x < 30 or > 170 sat where no pad bends the beam (|effect| < 1 %); haunches 2-5 mm over
10-30 mm gave a median 3.6 % (the hinge just moves to the haunch end).

A feature moves whole node columns (nodes stay evenly spaced between the two
edges), so the edit tokens are the moved edge nodes and the columns are the
morph set.
"""
from __future__ import annotations

import numpy as np

import b4_cantilever as C
from common import boundary_faces, boundary_nodes, quad_quality, write_mesh, write_nset, write_s355, write_surface
from doe import scaled_increments

L, H, B = 200.0, 20.0, 10.0
NX, NY = 400, 40
DEFLECTION = 2.0
PAD_WIDTH, SUPPORT = 10.0, 5.0
X_RANGE = (30.0, 170.0)
CLEAR, MIN_LIGAMENT, GAP = 3.0, 8.0, 3.0
MIN_POSITIONS = 4
INCREMENTS = (0.01, 1.0, 1e-6, 0.02)


def notch_half_width(depth):
    return depth * np.tan(C.HALF_ANGLE) + 0.1


def haunch_height(x, f):
    half = f["length"] / 2
    inside = np.abs(x - f["x"]) < half
    return np.where(inside, f["height"] * 0.5 * (1 + np.cos(np.pi * (x - f["x"]) / half)), 0.0)


def profile(x, features):
    """Depth cut from the top edge, and the bottom edge height (notch depth minus haunch)."""
    top, bottom_cut, bump = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    for f in features:
        if f["kind"] == "notch":
            d = C.notch_depth(x, {"x": f["x"], "depth": f["depth"]})
            if f["side"] == "top":
                top = np.maximum(top, d)
            else:
                bottom_cut = np.maximum(bottom_cut, d)
        else:
            bump = np.maximum(bump, haunch_height(x, f))
    return top, bottom_cut - bump


def span(f):
    half = notch_half_width(f["depth"]) if f["kind"] == "notch" else f["length"] / 2
    return f["x"] - half, f["x"] + half


def pad_clear(f, pad):
    """A top notch keeps its edge >= CLEAR from the pad."""
    if f["kind"] != "notch" or f["side"] != "top":
        return True
    lo, hi = span(f)
    return hi <= pad - PAD_WIDTH / 2 - CLEAR or lo >= pad + PAD_WIDTH / 2 + CLEAR


class Family:
    KEY, BENCHMARK, ETYPE = "B4", "B4_beam", "CPS4"
    FEATURE_DIM = 6
    DIM = 1 + 3 * FEATURE_DIM
    POSITIONS, TEST_POSITIONS = [40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0], [50.0, 150.0]
    GATE_A_POSITIONS = [40.0, 70.0, 100.0, 130.0, 160.0]

    def __init__(self, refine=1.0):
        self.refine = refine
        self.nx, self.ny = int(round(NX * refine)), int(round(NY * refine))
        x, y = np.meshgrid(np.linspace(0, L, self.nx + 1), np.linspace(0, H, self.ny + 1))
        self.base_xyz = np.column_stack([x.ravel(), y.ravel()])
        n = lambda i, j: j * (self.nx + 1) + i
        self.elements = np.array([[n(i, j), n(i + 1, j), n(i + 1, j + 1), n(i, j + 1)]
                                  for j in range(self.ny) for i in range(self.nx)])
        self.row = np.repeat(np.arange(self.ny + 1), self.nx + 1)
        self.faces = boundary_faces(self.elements)
        self.boundary = boundary_nodes(self.elements)

    def geometry(self, params):
        top, bottom = profile(self.base_xyz[:, 0], params["features"])
        out = self.base_xyz.copy()
        out[:, 1] = bottom + self.base_xyz[:, 1] / H * (H - top - bottom)
        return out

    def quality(self, xyz):
        return quad_quality(xyz, self.elements)

    def sample(self, u, n_features=None, extent=False):
        n = n_features or (1 if u[0] < 0.5 else 2)
        features = []
        for j in range(n):
            v = u[1 + j * self.FEATURE_DIM: 1 + (j + 1) * self.FEATURE_DIM]
            if v[0] < 0.3:
                height = (6.0 + 0.75 * v[4]) if extent else (3.0 + 3.0 * v[4])
                length = (50.0 + 7.5 * v[5]) if extent else (20.0 + 30.0 * v[5])
                lo = max(X_RANGE[0], SUPPORT + CLEAR + length / 2)  # centre in X_RANGE, footprint off the supports
                hi = min(X_RANGE[1], L - SUPPORT - CLEAR - length / 2)
                f = {"kind": "haunch", "side": "bottom", "x": round(lo + (hi - lo) * v[2], 3),
                     "height": round(height, 4), "length": round(length, 3)}
            else:
                depth = (9.0 + 1.75 * v[3]) if extent else (2.0 + 7.0 * v[3])
                f = {"kind": "notch", "side": "top" if v[1] < 0.5 else "bottom",
                     "x": round(X_RANGE[0] + (X_RANGE[1] - X_RANGE[0]) * v[2], 3), "depth": round(depth, 4)}
            lo, hi = span(f)
            if lo < SUPPORT + CLEAR or hi > L - SUPPORT - CLEAR:
                return None
            features.append(f)
        for a in range(n):
            for b in range(a + 1, n):
                fa, fb = features[a], features[b]
                if fa["side"] == fb["side"]:
                    (alo, ahi), (blo, bhi) = span(fa), span(fb)
                    if alo < bhi + GAP and blo < ahi + GAP:
                        return None
        x = np.linspace(0, L, 4001)
        top, bottom = profile(x, features)
        if (H - top - bottom).min() < MIN_LIGAMENT:
            return None
        params = {"features": features, "n_features": n, "extent": bool(extent)}
        if len(self.positions_for(params)) < MIN_POSITIONS:
            return None
        return params

    def positions_for(self, params, test=False):
        """Pad positions to solve: the standard ones no top notch blocks, plus (test designs) the unseen ones."""
        clear = lambda p: all(pad_clear(f, p) for f in params["features"])
        return [p for p in self.POSITIONS + (self.TEST_POSITIONS if test else []) if clear(p)]

    @staticmethod
    def size_coordinate(u):
        """Index in u of the first feature's size (a sibling sweep varies only this): haunch height or notch depth."""
        return 5 if u[1] < 0.3 else 4

    def null_morph(self, i):
        """Shift node columns by up to half a column spacing in a 20 mm window; the edges stay straight."""
        x0 = [60.0, 100.0, 150.0][i]
        x = self.base_xyz[:, 0]
        amp = L / self.nx / 2
        shift = np.where(np.abs(x - x0) < 10.0, amp * np.sin(2 * np.pi * (x - x0) / 20.0), 0.0)
        out = self.base_xyz.copy()
        out[:, 0] += shift
        return out, {"x": x0, "shift_mm": amp}

    def sweeps(self):
        def notch(x, depth):
            return {"features": [{"kind": "notch", "side": "bottom", "x": x, "depth": depth}], "n_features": 1,
                    "extent": False}
        return {
            "size": [(f"bottom notch at 100 mm, {d:g} mm deep", d, notch(100.0, d)) for d in (2, 3.4, 4.8, 6.2, 7.6, 9)],
            "position": [(f"6 mm bottom notch at {x:g} mm", x, notch(float(x), 6.0)) for x in (30, 58, 86, 114, 142, 170)],
        }

    def describe(self, params):
        out = []
        for f in params["features"]:
            if f["kind"] == "notch":
                out.append(f"{f['side']} notch {f['depth']:.1f} at {f['x']:.0f}")
            else:
                out.append(f"haunch +{f['height']:.1f}/{f['length']:.0f} at {f['x']:.0f}")
        return "; ".join(out)

    def write_inp(self, path, xyz, title, position=None, solver=None):
        bottom = [f for f in self.faces if np.all(self.row[f[2]] == 0)]
        top = [f for f in self.faces if np.all(self.row[f[2]] == self.ny)]
        centre = lambda f: self.base_xyz[f[2], 0].mean()
        left = [f for f in bottom if centre(f) <= SUPPORT]
        right = [f for f in bottom if centre(f) >= L - SUPPORT]
        pad = [f for f in top if abs(centre(f) - position) <= PAD_WIDTH / 2]
        n = len(xyz)
        y_left = xyz[self.row == 0][0, 1]
        with open(path, "w") as out:
            out.write(f"*HEADING\n{title}\n")
            write_mesh(out, xyz, self.elements, self.ETYPE, "BEAM")
            out.write(f"*NODE\n{n + 1}, {SUPPORT / 2:.4f}, {y_left:.4f}\n{n + 2}, {L - SUPPORT / 2:.4f}, 0.\n"
                      f"{n + 3}, {position:.4f}, {H:.4f}\n")
            out.write(f"*NSET, NSET=RPL\n{n + 1},\n*NSET, NSET=RPR\n{n + 2},\n*NSET, NSET=RPP\n{n + 3},\n")
            write_surface(out, "SUPL", left)
            write_surface(out, "SUPR", right)
            write_surface(out, "PAD", pad)
            out.write(f"*SOLID SECTION, ELSET=BEAM, MATERIAL=S355\n{B},\n")
            write_s355(out)
            for name, ref, surface in (("CL", "RPL", "SUPL"), ("CR", "RPR", "SUPR"), ("CP", "RPP", "PAD")):
                out.write(f"*COUPLING, CONSTRAINT NAME={name}, REF NODE={ref}, SURFACE={surface}\n"
                          "*DISTRIBUTING, WEIGHTING METHOD=UNIFORM\n1, 2\n")
            out.write("*BOUNDARY\nRPL, 1, 2, 0.\nRPR, 2, 2, 0.\n")
            out.write(f"*STEP, NLGEOM=YES, INC=2000\n*STATIC\n{scaled_increments(INCREMENTS, solver)}\n")
            out.write(f"*BOUNDARY\nRPP, 2, 2, {-DEFLECTION}\n")
            out.write("*OUTPUT, FIELD, TIME INTERVAL=0.1\n*NODE OUTPUT\nU,\n*ELEMENT OUTPUT, DIRECTIONS=YES\n"
                      "S, LE, PEEQ\n")
            out.write("*OUTPUT, HISTORY, FREQUENCY=1\n*NODE OUTPUT, NSET=RPP\nU2, RF2\n*END STEP\n")
