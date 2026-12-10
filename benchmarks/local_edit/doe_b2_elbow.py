"""B2 dataset family: the 6-inch X65 elbow, intact base, 1-2 wall patches per design.

Setup as in the pilot (b2_elbow.py): closed elbow filled by pumping water until
it bursts; output cavity pressure vs pumped volume. One load case.

A patch is metal loss (35-75 % of the wall, 80 % of patches) or a weld overlay
(+25-60 %, which can raise the burst pressure), 40-200 x 25-100 mm measured on
the outer wall, turned 0-90 deg, anywhere on one half of the circumference (the
elbow is mirror-symmetric) with its footprint inside the fine mesh (bend +-115 mm).
The outer-wall nodes move radially, the through-wall nodes in proportion, the
bore not at all; edit tokens are the moved outer-wall nodes.

A design with metal loss must lower the burst pressure by >= 5 % in the hand
model (DNV-RP-F101 / Lorenz factor, capped by the intact intrados): a shallow
patch on the extrados of an intact elbow never sets the burst pressure. Overlays
have no hand model and are not screened. The screen runs before solving and the
same way for every split.
"""
from __future__ import annotations

import numpy as np

import b2_elbow as E
from common import boundary_faces, boundary_nodes, hex_quality, write_mesh, write_nset, write_surface
from doe import scaled_increments

INCREMENTS = (0.01, 1.0, 2e-4, 0.01)  # x INJECTED_VOLUME mm^3; the 200 mm^3 floor ends a run past the peak
S_LO = E.TANGENT - E.FINE_LENGTH + 5.0
S_HI = E.TANGENT + E.ARC + E.FINE_LENGTH - 5.0
MIN_PROXY_DROP = 0.05


def stations(n_fine, n_graded, n_bend):
    """Centreline positions of the node rings (b2_elbow.stations with variable counts)."""
    lo, hi = 1.0, 2.0
    for _ in range(100):
        q = (lo + hi) / 2
        total = sum((E.FINE_LENGTH / n_fine) * q ** k for k in range(1, n_graded + 1))
        lo, hi = (q, hi) if total < E.GRADED_LENGTH else (lo, q)
    graded = np.cumsum([(E.FINE_LENGTH / n_fine) * q ** k for k in range(n_graded, 0, -1)])
    s = [0.0] + list(graded)
    s += list(E.GRADED_LENGTH + np.linspace(0, E.FINE_LENGTH, n_fine + 1)[1:])
    s += list(E.TANGENT + np.linspace(0, E.ARC, n_bend + 1)[1:])
    s += list(E.TANGENT + E.ARC + np.linspace(0, E.FINE_LENGTH, n_fine + 1)[1:])
    s += list(E.TANGENT + E.ARC + E.FINE_LENGTH + (graded[-1] - graded[::-1])[1:]) + [2 * E.TANGENT + E.ARC]
    return np.array(s)


def template(n_circ, n_wall, n_bend, n_fine, n_graded):
    s = stations(n_fine, n_graded, n_bend)
    theta = np.arange(n_circ) * 360.0 / n_circ
    ss, tt, kk = np.meshgrid(s, theta, np.arange(n_wall + 1), indexing="ij")
    node = lambda i, j, k: (i * n_circ + j % n_circ) * (n_wall + 1) + k
    hexes = []
    for i in range(len(s) - 1):
        for j in range(n_circ):
            for k in range(n_wall):
                bottom = [node(i, j, k), node(i, j + 1, k), node(i, j + 1, k + 1), node(i, j, k + 1)]
                top = [node(i + 1, j, k), node(i + 1, j + 1, k), node(i + 1, j + 1, k + 1), node(i + 1, j, k + 1)]
                hexes.append(bottom + top)
    return ss.ravel(), tt.ravel(), kk.ravel(), np.array(hexes)


def intact_burst():
    return 2 * E.T * E.UTS / (E.OD - E.T) / E.lorenz({"s": E.S_MID_BEND, "theta": 0.0})


class Family:
    KEY, BENCHMARK, ETYPE = "B2", "B2_elbow", "C3D8I"
    FEATURE_DIM = 7
    DIM = 1 + 3 * FEATURE_DIM
    POSITIONS, TEST_POSITIONS = [None], []

    def __init__(self, refine=1.0):
        self.refine = refine
        self.n_wall = int(np.ceil(E.N_WALL * refine - 1e-9))
        counts = dict(n_circ=int(round(E.N_CIRC * refine)), n_wall=self.n_wall, n_bend=int(round(E.N_BEND * refine)),
                      n_fine=int(round(E.N_FINE * refine)), n_graded=int(round(E.N_GRADED * refine)))
        self.counts = counts
        self.s, self.theta, self.k, hexes = template(**counts)
        self.base_xyz = self.coordinates([])
        if hex_quality(self.base_xyz, hexes) < 0:
            hexes = hexes[:, [4, 5, 6, 7, 0, 1, 2, 3]]
        self.elements = hexes
        faces = boundary_faces(hexes)
        self.bore = [f for f in faces if np.all(self.k[f[2]] == 0)]
        self.boundary = boundary_nodes(hexes)
        self.outer = np.where(self.k == self.n_wall)[0]

    # ---- geometry ----------------------------------------------------------------------------
    def coordinates(self, patches, theta=None):
        th = self.theta if theta is None else theta
        loss, add = np.zeros_like(self.s), np.zeros_like(self.s)
        for p in patches:
            change = E.defect_depth(self.s, th, p)
            if p["kind"] == "loss":
                loss = np.maximum(loss, change)
            else:
                add = np.maximum(add, change)
        rho = E.RI + (E.T - loss + add) * self.k / self.n_wall
        centre, e1 = E.frame(self.s)
        t = np.radians(th)[:, None]
        return centre + rho[:, None] * (np.cos(t) * e1 + np.sin(t) * np.array([0.0, 0.0, 1.0]))

    def geometry(self, params):
        return self.coordinates(params["patches"])

    def quality(self, xyz):
        return hex_quality(xyz, self.elements)

    def footprint(self, p):
        o = self.outer
        return E.defect_depth(self.s[o], self.theta[o], p) > 0

    # ---- edits -------------------------------------------------------------------------------
    def sample(self, u, n_features=None, extent=False):
        n = n_features or (1 if u[0] < 0.5 else 2)
        patches = []
        for j in range(n):
            v = u[1 + j * self.FEATURE_DIM: 1 + (j + 1) * self.FEATURE_DIM]
            kind = "overlay" if v[0] < 0.2 else "loss"
            length = (200.0 + 40.0 * v[1]) if extent else (40.0 + 160.0 * v[1])
            width = (100.0 + 19.0 * v[2]) if extent else (25.0 + 75.0 * v[2])
            angle = 90.0 * v[3]
            theta = 180.0 * v[5]
            if kind == "loss":
                depth = (0.75 + 0.10 * v[6]) if extent else (0.35 + 0.40 * v[6])
            else:
                depth = (0.60 + 0.09 * v[6]) if extent else (0.25 + 0.35 * v[6])
            a = np.radians(angle)
            half = 0.5 * (length * abs(np.cos(a)) + width * abs(np.sin(a)))
            metric = min(1.0, (E.RB - E.RO * np.cos(np.radians(theta))) / E.RB)
            lo, hi = S_LO + half / metric, S_HI - half / metric
            if hi <= lo:
                return None
            patches.append({"kind": kind, "s": round(lo + (hi - lo) * v[4], 3), "theta": round(theta, 3),
                            "length": round(length, 3), "width": round(width, 3), "angle": round(angle, 3),
                            "depth": round(depth, 4)})
        if n > 1:
            marks = [self.footprint(p) for p in patches]
            for a in range(n):
                for b in range(a + 1, n):
                    if np.any(marks[a] & marks[b]):
                        return None
        proxy = self.proxy({"patches": patches})
        if any(p["kind"] == "loss" for p in patches) and proxy["change_percent"] > -100 * MIN_PROXY_DROP:
            return None
        return {"patches": patches, "n_features": n, "extent": bool(extent)}

    def proxy(self, params):
        losses = [p for p in params["patches"] if p["kind"] == "loss"]
        burst = min([E.burst_proxy(p) for p in losses] + [intact_burst()])
        return {"burst_MPa": round(burst, 2), "change_percent": round(100 * (burst / intact_burst() - 1), 1),
                "model": "DNV-RP-F101 per loss patch / Lorenz factor, capped by the intact intrados; overlays ignored"}

    def null_morph(self, i):
        """Slide every wall node half a circumferential spacing (tapered) in one area; the wall is unchanged."""
        s0, theta0 = [(E.S_MID_BEND, 10.0), (E.S_MID_BEND, 90.0), (E.TANGENT - 60.0, 45.0)][i]
        spacing = 360.0 / self.counts["n_circ"]
        area = {"s": s0, "theta": theta0, "length": 120.0, "width": 60.0, "angle": 0.0, "depth": spacing / 2 / E.T}
        shift = E.defect_depth(self.s, self.theta, area)  # degrees, tapered to 0 at the edges
        return self.coordinates([], theta=self.theta + shift), {"s": s0, "theta": theta0, "slide_deg": spacing / 2}

    def sweeps(self):
        def one(**change):
            p = {"kind": "loss", "s": E.S_MID_BEND, "theta": 30.0, "length": 100.0, "width": 50.0, "angle": 0.0,
                 "depth": 0.55}
            p.update(change)
            return {"patches": [p], "n_features": 1, "extent": False}
        return {
            "size": [(f"depth {d:.0%}", d, one(depth=d)) for d in (0.35, 0.43, 0.51, 0.59, 0.67, 0.75)],
            "position": [(f"{t:g} deg from intrados", t, one(theta=t)) for t in (0.0, 36.0, 72.0, 108.0, 144.0, 180.0)],
        }

    def extras(self):
        """Hand-placed overlays: on the intrados (should raise burst) and on the crown (should not)."""
        def overlay(theta):
            return {"patches": [{"kind": "overlay", "s": E.S_MID_BEND, "theta": theta, "length": 200.0, "width": 80.0,
                                 "angle": 0.0, "depth": 0.5}], "n_features": 1, "extent": False}
        return [("ov_intrados", "overlay +50 %, 200 x 80 mm on the intrados", overlay(0.0)),
                ("ov_crown", "overlay +50 %, 200 x 80 mm on the crown", overlay(90.0))]

    def describe(self, params):
        out = []
        for p in params["patches"]:
            sign = "-" if p["kind"] == "loss" else "+"
            where = "bend" if E.TANGENT < p["s"] < E.TANGENT + E.ARC else "tangent"
            out.append(f"{p['kind']} {sign}{p['depth']:.0%} {p['length']:.0f}x{p['width']:.0f} "
                       f"at {p['theta']:.0f} deg ({where})")
        return "; ".join(out)

    # ---- deck --------------------------------------------------------------------------------
    def write_inp(self, path, xyz, title, position=None, solver=None):
        ends = np.where((self.s < 1e-9) | (self.s > 2 * E.TANGENT + E.ARC - 1e-6))[0]
        ref = len(xyz) + 1
        with open(path, "w") as out:
            out.write(f"*HEADING\n{title}\n")
            write_mesh(out, xyz, self.elements, "C3D8I", "PIPE")
            out.write(f"*NODE\n{ref}, {-E.TANGENT:.4f}, {-E.TANGENT:.4f}, 0.\n*NSET, NSET=CAVREF\n{ref},\n")
            write_nset(out, "ENDS", ends)
            write_surface(out, "BORE", self.bore)
            out.write("*SOLID SECTION, ELSET=PIPE, MATERIAL=X65\n")
            out.write("*MATERIAL, NAME=X65\n*ELASTIC\n207000., 0.3\n*PLASTIC\n")
            out.write("".join(f"{a}, {b}\n" for a, b in E.X65_PLASTIC))
            out.write(f"*FLUID BEHAVIOR, NAME=WATER\n*FLUID DENSITY\n{E.WATER_DENSITY},\n"
                      f"*FLUID BULK MODULUS\n{E.WATER_BULK},\n")
            out.write("*FLUID CAVITY, NAME=CAVITY, BEHAVIOR=WATER, REF NODE=CAVREF, SURFACE=BORE\n1.0\n")
            out.write("*BOUNDARY\nENDS, ENCASTRE\n")
            out.write(f"*STEP, NLGEOM=YES, INC=5000\n*STATIC\n{scaled_increments(INCREMENTS, solver)}\n")
            out.write(f"*FLUID FLUX\nCAVREF, {E.INJECTED_VOLUME * E.WATER_DENSITY:.6e}\n")
            out.write(f"*OUTPUT, FIELD, TIME INTERVAL={E.FIELD_INTERVAL}\n*NODE OUTPUT\nU,\n"
                      "*ELEMENT OUTPUT, DIRECTIONS=YES\nS, LE, PEEQ\n")
            out.write("*OUTPUT, HISTORY, FREQUENCY=1\n*NODE OUTPUT, NSET=CAVREF\nPCAV, CVOL\n*END STEP\n")
