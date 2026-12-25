"""The hood's Abaqus input decks (flat .inp): nodes, shell elements, element and node sets.

NumPy only, so it also runs in the solver environment (data_generation/hood). Deck facts
these utilities rely on (verified on HoodImpact_1.inp / _31.inp):
    * flat .inp (no parts/instances), units mm / tonne / s
    * ONE *NODE block containing hood + impactor nodes, lines "id, x, y, z"
    * shell elements in *ELEMENT, TYPE=S3R and TYPE=S4 blocks
    * hood inner panel     = ELSET "Hood_Inner-1-2" (the only part the models read)
    * hood outer skin      = ELSET "Hood_Outer-1-2"
    * impactor (headform)  = ELSET "Rigid Body1_2-1-3" (rigid, ~286 shells)
    * rigid ref node       = *RIGID BODY, REF NODE=<id>, ELSET="Rigid Body1_2-1-3"
    * NSET "Initial Velocity1" = the ref node only (velocity DOF 3 = -11100 mm/s)
    * the ref node sits at the impact point and the headform is a 165 mm diameter sphere
"""
import re

import numpy as np

INNER_PANEL_ELSET = "Hood_Inner-1-2"
HOOD_OUTER_ELSET = "Hood_Outer-1-2"
IMPACTOR_ELSET = "Rigid Body1_2-1-3"
VELOCITY_NSET = "Initial Velocity1"
HEADFORM_RADIUS = 82.5  # mm (165 mm adult pedestrian headform)


class Deck(object):
    """Parsed .inp: nodes, shell connectivity, elsets/nsets, rigid ref node.

    If keep_lines=True, also stores the raw file lines and the line index of
    every node line so the deck can be rewritten with translated nodes while
    keeping every other byte identical.
    """

    def __init__(self, path, keep_lines=False):
        self.path = path
        self.nodes = {}            # id -> (x, y, z)
        self.elems = {}            # eid -> tuple(node ids)   (S3R + S4 only)
        self.elsets = {}           # name -> [eids]
        self.nsets = {}            # name -> [nids]
        self.rigid_ref = None      # ref node id of the impactor rigid body
        self.lines = [] if keep_lines else None
        self.node_line_idx = {} if keep_lines else None  # node id -> line index
        self._parse(keep_lines)

    def _parse(self, keep_lines):
        mode = None          # 'node' | 'elem' | 'elset' | 'nset' | None
        set_name = None
        set_generate = False

        rigid_re = re.compile(
            r'^\*RIGID BODY.*REF NODE=(\d+).*ELSET="%s"' % re.escape(IMPACTOR_ELSET),
            re.IGNORECASE)

        # newline="" keeps the original line terminators (the delivered decks
        # are CRLF); generated decks then match byte-for-byte outside the
        # translated node lines regardless of the OS this runs on.
        with open(self.path, "r", newline="") as f:
            for i, line in enumerate(f):
                if keep_lines:
                    self.lines.append(line)
                s = line.strip()
                if not s or s.startswith("**"):
                    continue

                if s.startswith("*"):
                    u = s.upper()
                    m = rigid_re.match(s)
                    if m:
                        self.rigid_ref = int(m.group(1))
                        mode = None
                    elif u == "*NODE":
                        mode = "node"
                    elif u.startswith("*ELEMENT") and ("TYPE=S3R" in u or "TYPE=S4" in u.replace(" ", "")):
                        mode = "elem"
                    elif u.startswith("*ELSET"):
                        m2 = re.search(r'ELSET="([^"]+)"', s)
                        set_name = m2.group(1) if m2 else None
                        set_generate = "GENERATE" in u
                        if set_name is not None:
                            self.elsets.setdefault(set_name, [])
                        mode = "elset" if set_name else None
                    elif u.startswith("*NSET"):
                        m2 = re.search(r'NSET="([^"]+)"', s)
                        set_name = m2.group(1) if m2 else None
                        set_generate = "GENERATE" in u
                        if set_name is not None:
                            self.nsets.setdefault(set_name, [])
                        mode = "nset" if set_name else None
                    else:
                        mode = None
                    continue

                if mode == "node":
                    p = s.split(",")
                    if len(p) >= 4:
                        nid = int(p[0])
                        self.nodes[nid] = (float(p[1]), float(p[2]), float(p[3]))
                        if keep_lines:
                            self.node_line_idx[nid] = i
                elif mode == "elem":
                    p = s.split(",")
                    if len(p) >= 4:
                        self.elems[int(p[0])] = tuple(int(a) for a in p[1:] if a.strip())
                elif mode in ("elset", "nset"):
                    target = self.elsets if mode == "elset" else self.nsets
                    vals = [int(a) for a in s.split(",") if a.strip()]
                    if set_generate and len(vals) >= 2:
                        inc = vals[2] if len(vals) > 2 else 1
                        target[set_name].extend(range(vals[0], vals[1] + 1, inc))
                    else:
                        target[set_name].extend(vals)

    # -- convenience -------------------------------------------------------
    def elset_nodes(self, elset_name):
        """Union of node ids used by the elements of an elset."""
        out = set()
        for eid in self.elsets[elset_name]:
            out.update(self.elems[eid])
        return out

    def impactor_node_ids(self):
        """All node ids that must move with the headform."""
        ids = self.elset_nodes(IMPACTOR_ELSET)
        if self.rigid_ref is not None:
            ids.add(self.rigid_ref)
        ids.update(self.nsets.get(VELOCITY_NSET, []))
        return ids

    def coords(self, ids):
        ids = sorted(ids)
        return ids, np.array([self.nodes[i] for i in ids], float)


def format_node_line(nid, x, y, z, terminator):
    """One "id, x, y, z" *NODE data line ending in ``terminator``."""
    # repr() gives the shortest exact round-trip float, matching the deck style;
    # cast defensively -- repr(np.float64) would corrupt the deck.
    return "%d, %r, %r, %r%s" % (nid, float(x), float(y), float(z), terminator)
