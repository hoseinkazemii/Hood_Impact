"""B1 dataset family: the S355 plate with five bolt holes, 1-2 holes edited per design.

Setup as in the pilot (b1_plate.py): 200 x 60 x 3 mm plate, left end held,
right end pulled 1.5 mm, output grip force vs elongation. One load case, so
the model's load input is zero.

Each edited hole gets either a new diameter (5-8 or 14-17 mm, at least 3 mm from
the base 11 mm) or becomes a slot (6-12 mm longer, any angle), and half of them
are also moved by up to 6 mm. (Gate A, 2026-12-05: with 7-9 / 13-15 mm and 4-10 mm
slots the median effect was 6.1 %, shrinking one hole gave only +2.5-3.3 %.) A move alone is never an edit: 6 mm changed the force
by only 4 % in the pilot. Rules: hole-to-hole ligaments >= 5 mm (thinner ones squash the
mesh between the holes), >= 4 mm to the
plate edges, holes inside the fine-mesh band. Out-of-range designs (extent=True)
take sizes up to 25 % past those ranges.

Edit tokens are the nodes on the edited holes' edges; the elastic morph moves
the surrounding nodes too (saved as the morph set).

The standard mesh is read from meshes/B1_plate_base_mesh.npz (the gmsh mesh Gate A
solved, frozen so every machine uses the same nodes; no gmsh needed). The 1.5x
finer mesh of the Gate A check is still made with gmsh.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import b1_plate as P
from common import boundary_nodes, quad_quality, write_mesh, write_nset, write_s355
from doe import scaled_increments, union

INCREMENTS = (0.01, 1.0, 1e-6, 0.02)
LIGAMENT, EDGE = 5.0, 4.0
BAND_MARGIN = 4.0
FROZEN_MESH = Path(__file__).resolve().with_name("meshes") / "B1_plate_base_mesh.npz"


def outline(h, n=36):
    """Points on the boundary of a hole / slot (x, y)."""
    r, a, phi = h["d"] / 2, (h["length"] - h["d"]) / 2, np.radians(h["angle"])
    u, v = np.array([np.cos(phi), np.sin(phi)]), np.array([-np.sin(phi), np.cos(phi)])
    b = np.linspace(np.pi / 2, -np.pi / 2, n)
    end = np.cos(b)[:, None] * u + np.sin(b)[:, None] * v
    c = np.array([h["x"], h["y"]])
    return np.vstack([c + a * u + r * end, c - a * u - r * end])


def perimeter_point(h, t):
    """Point at arc-length fraction t (0..1, counter-clockwise from the +axis tip) of a hole / slot outline."""
    r, a, phi = h["d"] / 2, (h["length"] - h["d"]) / 2, np.radians(h["angle"])
    u, v = np.array([np.cos(phi), np.sin(phi)]), np.array([-np.sin(phi), np.cos(phi)])
    c = np.array([h["x"], h["y"]])
    s = (np.asarray(t) % 1.0) * (2 * np.pi * r + 4 * a)
    q = np.pi * r / 2
    pts = np.empty((len(s), 2))
    for i, si in enumerate(s):
        if si < q:  # quarter arc at the +u end
            b = si / r
            pts[i] = c + a * u + r * (np.cos(b) * u + np.sin(b) * v)
        elif si < q + 2 * a:  # straight side, +v
            pts[i] = c + (a - (si - q)) * u + r * v
        elif si < 3 * q + 2 * a:  # half arc at the -u end
            b = np.pi / 2 + (si - q - 2 * a) / r
            pts[i] = c - a * u + r * (np.cos(b) * u + np.sin(b) * v)
        elif si < 3 * q + 4 * a:  # straight side, -v
            pts[i] = c + (-a + (si - 3 * q - 2 * a)) * u - r * v
        else:  # last quarter arc at the +u end
            b = -np.pi / 2 + (si - 3 * q - 4 * a) / r
            pts[i] = c + a * u + r * (np.cos(b) * u + np.sin(b) * v)
    return pts


def morph(xyz, quads, holes):
    """Base mesh -> mesh with ``holes`` (same nodes).

    Like b1_plate.morph, but an edited hole's edge nodes keep their arc-length
    spacing on the new outline (b1_plate projects them radially, which bunches
    them at slot ends and skews the elements there). The nodes within
    MORPH_MARGIN of the old and new hole follow as a stiffened pseudo-solid;
    every hole edge and the plate edges stay fixed otherwise.
    """
    on_hole = [np.where(np.abs(np.hypot(xyz[:, 0] - h["x"], xyz[:, 1] - h["y"]) - h["d"] / 2) < 1e-3)[0]
               for h in P.BASE]
    outer = np.where((xyz[:, 0] < 1e-6) | (xyz[:, 0] > P.L - 1e-6) | (xyz[:, 1] < 1e-6) | (xyz[:, 1] > P.W - 1e-6))[0]
    boundary = set(outer).union(*map(set, on_hole))
    targets, free = {}, set()
    for old, new, nodes in zip(P.BASE, holes, on_hole):
        if all(abs(old[k] - new[k]) < 1e-9 for k in ("x", "y", "d", "length", "angle")):
            continue
        phi = np.arctan2(xyz[nodes, 1] - old["y"], xyz[nodes, 0] - old["x"])
        t = (phi - np.radians(new["angle"])) / (2 * np.pi)
        for n, p in zip(nodes, perimeter_point(new, t)):
            targets[int(n)] = p
        reach = max(old["length"], new["length"]) / 2 + P.MORPH_MARGIN
        a, b = np.array([old["x"], old["y"]]), np.array([new["x"], new["y"]])
        ab = b - a
        tt = np.clip(((xyz - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        dist = np.linalg.norm(xyz - (a + tt[:, None] * ab), axis=1)
        free |= set(np.where(dist <= reach)[0].tolist())
    if not targets:
        return xyz.copy()
    return P.elastic_morph(xyz, quads, targets, free - boundary)


class Family:
    KEY, BENCHMARK, ETYPE = "B1", "B1_plate", "CPS4"
    FEATURE_DIM = 7
    DIM = 1 + 3 * FEATURE_DIM
    POSITIONS, TEST_POSITIONS = [None], []

    def __init__(self, refine=1.0):
        self.refine = refine
        if refine == 1.0 and FROZEN_MESH.exists():
            with np.load(FROZEN_MESH) as m:
                self.base_xyz, self.elements = m["xyz"], m["elements"]
        else:
            self.base_xyz, self.elements = P.base_mesh(P.SIZE_FINE / refine, P.SIZE_COARSE / refine)
        self.boundary = boundary_nodes(self.elements)

    def positions_for(self, params, test=False):
        return self.POSITIONS

    @staticmethod
    def size_coordinate(u):
        """Index in the unit vector u of the first feature's size (a sibling sweep varies only this):
        the new diameter, or the slot's extra length."""
        return 3 if u[2] < 0.5 else 4

    # ---- edits -------------------------------------------------------------------------------
    def sample(self, u, n_features=None, extent=False):
        n = n_features or (1 if u[0] < 0.5 else 2)
        holes = [dict(h) for h in P.BASE]
        free, edited = list(range(len(holes))), []
        for j in range(n):
            v = u[1 + j * self.FEATURE_DIM: 1 + (j + 1) * self.FEATURE_DIM]
            i = free.pop(min(int(v[0] * len(free)), len(free) - 1))
            h = holes[i]
            if v[1] < 0.5:
                d = union(v[2], [(4.25, 5.0), (17.0, 17.75)] if extent else [(5.0, 8.0), (14.0, 17.0)])
                h.update(d=d, length=d)
            else:
                h.update(length=h["d"] + ((12.0 + 1.5 * v[3]) if extent else (6.0 + 6.0 * v[3])),
                         angle=180.0 * v[4])
            shift = (7.5 if extent else 6.0) * max(0.0, 2.0 * v[5] - 1.0)
            if shift > 0:
                phi = 2 * np.pi * v[6]
                h.update(x=h["x"] + shift * np.cos(phi), y=h["y"] + shift * np.sin(phi))
            edited.append(i)
        if not self.admissible(holes):
            return None
        return {"holes": [{k: round(float(val), 4) for k, val in h.items()} for h in holes],
                "edited_holes": sorted(edited), "n_features": n, "extent": bool(extent)}

    def admissible(self, holes):
        shapes = [outline(h) for h in holes]
        for pts in shapes:
            if pts[:, 1].min() < EDGE or pts[:, 1].max() > P.W - EDGE:
                return False
            if pts[:, 0].min() < P.BAND[0] + BAND_MARGIN or pts[:, 0].max() > P.BAND[1] - BAND_MARGIN:
                return False
        for a in range(len(shapes)):
            for b in range(a + 1, len(shapes)):
                gap = np.linalg.norm(shapes[a][:, None, :] - shapes[b][None, :, :], axis=2).min()
                if gap < LIGAMENT:
                    return False
        return True

    def geometry(self, params):
        return morph(self.base_xyz, self.elements, params["holes"])

    def quality(self, xyz):
        return quad_quality(xyz, self.elements)

    def null_morph(self, i):
        """Slide one hole's edge nodes half a node spacing round the hole; the mesh around follows."""
        index = [2, 0, 4][i]
        h = P.BASE[index]
        xyz, quads = self.base_xyz, self.elements
        dist = np.hypot(xyz[:, 0] - h["x"], xyz[:, 1] - h["y"])
        ring = np.where(np.abs(dist - h["d"] / 2) < 1e-3)[0]
        step = np.pi / len(ring)
        phi = np.arctan2(xyz[ring, 1] - h["y"], xyz[ring, 0] - h["x"]) + step
        targets = {int(n): np.array([h["x"] + h["d"] / 2 * np.cos(p), h["y"] + h["d"] / 2 * np.sin(p)])
                   for n, p in zip(ring, phi)}
        free = set(np.where(dist <= h["d"] / 2 + P.MORPH_MARGIN)[0].tolist()) - set(self.boundary.tolist())
        return P.elastic_morph(xyz, quads, targets, free), {"hole": index, "slide_deg": round(np.degrees(step), 2)}

    def sweeps(self):
        def one(**change):
            holes = [dict(h) for h in P.BASE]
            holes[2].update(change)
            return {"holes": holes, "edited_holes": [2], "n_features": 1, "extent": False}
        return {
            "size": [(f"centre hole {d:g} mm", d, one(d=d, length=d)) for d in (5, 6.5, 8, 14, 15.5, 17)],
            "position": [(f"centre hole moved {dy:+g} mm across", dy, one(y=30.0 + dy)) for dy in (-6, -4, -2, 2, 4, 6)],
        }

    def describe(self, params):
        parts = []
        for i in params["edited_holes"]:
            h, b = params["holes"][i], P.BASE[i]
            text = f"h{i} "
            if abs(h["length"] - h["d"]) > 1e-6:
                text += f"slot {h['d']:.0f}x{h['length']:.1f} at {h['angle']:.0f} deg"
            else:
                text += f"d {b['d']:.0f}->{h['d']:.1f}"
            shift = np.hypot(h["x"] - b["x"], h["y"] - b["y"])
            if shift > 1e-6:
                text += f", moved {shift:.1f}"
            parts.append(text)
        return "; ".join(parts)

    def proxy(self, params):
        width = P.net_width(params["holes"])
        return {"net_width_mm": round(width, 2), "change_percent": round(100 * (width / P.net_width(P.BASE) - 1), 1)}

    # ---- deck --------------------------------------------------------------------------------
    def write_inp(self, path, xyz, title, position=None, solver=None):
        left = np.where(xyz[:, 0] < 1e-6)[0]
        right = np.where(xyz[:, 0] > P.L - 1e-6)[0]
        pin = left[np.argmin(np.abs(xyz[left, 1] - P.W / 2))]
        with open(path, "w") as f:
            f.write(f"*HEADING\n{title}\n")
            write_mesh(f, xyz, self.elements, "CPS4", "PLATE")
            write_nset(f, "LEFT", left)
            write_nset(f, "RIGHT", right)
            write_nset(f, "PIN", [pin])
            f.write(f"*SOLID SECTION, ELSET=PLATE, MATERIAL=S355\n{P.T},\n")
            write_s355(f)
            f.write("*BOUNDARY\nLEFT, 1, 1, 0.\nPIN, 2, 2, 0.\n")
            f.write(f"*STEP, NLGEOM=YES, INC=2000\n*STATIC\n{scaled_increments(INCREMENTS, solver)}\n")
            f.write(f"*BOUNDARY\nRIGHT, 1, 1, {P.ELONGATION}\n")
            f.write("*OUTPUT, FIELD, TIME INTERVAL=0.1\n*NODE OUTPUT\nU,\n*ELEMENT OUTPUT, DIRECTIONS=YES\n"
                    "S, LE, PEEQ\n")
            f.write("*OUTPUT, HISTORY, FREQUENCY=1\n*NODE OUTPUT, NSET=RIGHT\nU1, RF1\n*END STEP\n")
