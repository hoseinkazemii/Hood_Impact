"""Hood geometry for designing the local edits: the outer skin's height z(x, y) and outline.

The deck parser (Deck, format_node_line) and the deck's set names are shared with training
in deviator/data/abaqus.py and re-exported here for the scripts of data_generation/hood.
"""
import os
import sys
from collections import defaultdict

import numpy as np

REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPOSITORY not in sys.path:
    sys.path.insert(0, REPOSITORY)

from deviator.data.abaqus import (  # noqa: E402
    HEADFORM_RADIUS, HOOD_OUTER_ELSET, IMPACTOR_ELSET, INNER_PANEL_ELSET, VELOCITY_NSET, Deck, format_node_line,
)

__all__ = ["Deck", "OuterSurface", "format_node_line", "HEADFORM_RADIUS", "HOOD_OUTER_ELSET", "IMPACTOR_ELSET",
           "INNER_PANEL_ELSET", "VELOCITY_NSET"]


# ---------------------------------------------------------------------------
# hood outer surface: z(x, y) interpolation + boundary outline
# ---------------------------------------------------------------------------
class OuterSurface(object):
    """Linear interpolation of the hood outer skin height z(x, y) plus the
    plan-view boundary polygon of the outer panel."""

    def __init__(self, deck):
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        node_ids = sorted(deck.elset_nodes(HOOD_OUTER_ELSET))
        pts = np.array([deck.nodes[i] for i in node_ids], float)
        self.xy = pts[:, :2]
        self.z = pts[:, 2]
        self._lin = LinearNDInterpolator(self.xy, self.z)
        self._near = NearestNDInterpolator(self.xy, self.z)
        self.outline = _boundary_polygon(deck, node_ids)

    def surf_z(self, x, y):
        """z of the outer skin at (x, y); nearest-neighbour fallback at edges."""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        z = self._lin(x, y)
        bad = np.isnan(z)
        if bad.any():
            z[bad] = self._near(x[bad], y[bad])
        return z if z.size > 1 else float(z[0])


def _boundary_polygon(deck, outer_node_ids):
    """Ordered XY polygon (closed, (M,2)) of the outer panel's free boundary."""
    edge_count = defaultdict(int)
    for eid in deck.elsets[HOOD_OUTER_ELSET]:
        conn = deck.elems[eid]
        n = len(conn)
        for k in range(n):
            a, b = conn[k], conn[(k + 1) % n]
            edge_count[(min(a, b), max(a, b))] += 1
    boundary = [e for e, c in edge_count.items() if c == 1]

    adj = defaultdict(list)
    for a, b in boundary:
        adj[a].append(b)
        adj[b].append(a)

    unused = set(boundary)
    loops = []
    while unused:
        a, b = next(iter(unused))
        unused.discard((a, b))
        loop = [a, b]
        while True:
            cur, prev = loop[-1], loop[-2]
            nxt = None
            for cand in adj[cur]:
                e = (min(cur, cand), max(cur, cand))
                if cand != prev and e in unused:
                    nxt = cand
                    unused.discard(e)
                    break
            if nxt is None:
                break
            loop.append(nxt)
            if nxt == loop[0]:
                break
        loops.append(loop)

    def perimeter(loop):
        p = np.array([deck.nodes[i][:2] for i in loop])
        return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()

    best = max(loops, key=perimeter)
    poly = np.array([deck.nodes[i][:2] for i in best], float)
    if not np.allclose(poly[0], poly[-1]):
        poly = np.vstack([poly, poly[:1]])
    return poly
