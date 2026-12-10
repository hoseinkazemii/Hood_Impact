"""Accuracy of the ID-free change-node detector (detect_change_nodes.py) over many designs.

Hood: the 72 local edits, scored by verify_change_node_detection.run_design (truth =
the generator's changed nodes). B1-B4: the 5 pilot edits plus --random edits per
benchmark, built with the generators' own morphs (benchmarks/local_edit/b*_*.py) and
spread over every edit kind they support, including small edits near the noise floor.
Truth for B1-B4 is geometric, as in verify_change_node_detection_benchmarks.py: base
boundary nodes off the edited boundary (and edited ones off the base), because the
generators' ID lists also hold interior nodes that a morph drags along.

Conditions, all relative to the base element size (hood ~10 mm):
  same mesh                 the morphed design, node order shuffled (today's data)
  remesh 1.4x               re-discretized boundary, new nodes on the old facets
  remesh 1.4x CAD           the same nodes on a smooth stand-in for the CAD surface
  + 1% / 3% noise           Gaussian noise along the normal, sigma = 1% / 3% of the element size
  remesh 2x / 0.73x CAD     coarser / finer smooth remesh
A no-edit pair per part and condition (base vs a remesh of itself) counts false flags.

  python evaluate_change_node_detection.py [--random 60] [--workers 12] [--parts hood,B1,B2,B3,B4]
Writes runs/change_node_detection_sweep/<stamp>/: per_design.csv, summary.csv (with
recall by size of change), by_kind.csv, no_edit.csv, composition.csv, designs.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import verify_change_node_detection as hood
import verify_change_node_detection_benchmarks as bench
from detect_change_nodes import Surface, detect_edit, mesh_boundary

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "benchmarks" / "local_edit"))
import b1_plate  # noqa: E402
import b2_elbow  # noqa: E402
import b3_heatsink  # noqa: E402
import b4_cantilever  # noqa: E402
from common import hex_quality, quad_quality  # noqa: E402

FLOOR_MM = 0.01
PARTS = {"B1": "B1_plate", "B2": "B2_elbow", "B3": "B3_heatsink", "B4": "B4_cantilever"}
HOOD_SIZES_MM = (14.0, 20.0, 7.3)       # 1.4x, 2x, 0.73x of the ~10 mm hood elements
HOOD_NOISE_MM = (0.0, 0.1, 0.3)         # 1% / 3% of 10 mm
TESTS = [  # condition, remesh ratio (None = same mesh), smooth CAD surface, noise / element size
    ("same mesh", None, None, 0.0),
    ("remesh 1.4x", 1.37, False, 0.0),
    ("remesh 1.4x CAD", 1.37, True, 0.0),
    ("remesh 1.4x CAD + 1% noise", 1.37, True, 0.01),
    ("remesh 1.4x CAD + 3% noise", 1.37, True, 0.03),
    ("remesh 2x CAD", 2.0, True, 0.0),
    ("remesh 0.73x CAD", 0.73, True, 0.0),
]
CONDITIONS = [t[0] for t in TESTS]
HOOD_TESTS = {("same_mesh", 0.0): "same mesh", ("flat_remesh_h14", 0.0): "remesh 1.4x",
              ("cad_remesh_h14", 0.0): "remesh 1.4x CAD", ("cad_remesh_h14", 0.1): "remesh 1.4x CAD + 1% noise",
              ("cad_remesh_h14", 0.3): "remesh 1.4x CAD + 3% noise", ("cad_remesh_h20", 0.0): "remesh 2x CAD",
              ("cad_remesh_h7.3", 0.0): "remesh 0.73x CAD", ("flat_remesh_h20", 0.0): "remesh 2x",
              ("flat_remesh_h7.3", 0.0): "remesh 0.73x"}
SIDES = {"reference": "base", "edited": "new", "reference_naive": "base, nearest-node baseline"}


# ----------------------------------------------------------------- random B1-B4 edits
def _sign(rng):
    return 1.0 if rng.random() < 0.5 else -1.0


def b1_designs(rng, n):
    m = b1_plate
    pilot_kind = {"e1_shift_centre": "move", "e2_slot_across": "slot", "e3_enlarge_row1": "enlarge",
                  "e4_slot_diagonal": "slot", "e5_shrink_centre": "shrink"}
    out = [(name, pilot_kind[name], {"holes": holes}) for name, _, holes in m.DESIGNS[1:]]
    kinds = ["move", "enlarge", "shrink", "slot", "two holes", "small (< 0.5 mm)"]

    def perturb(h, kind):
        if kind == "move":
            a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 6.0)
            h["x"] += r * math.cos(a)
            h["y"] += r * math.sin(a)
        elif kind in ("enlarge", "shrink"):
            h["d"] = h["length"] = rng.uniform(11.5, 15.0) if kind == "enlarge" else rng.uniform(6.0, 10.5)
        elif kind == "slot":
            h["length"], h["angle"] = rng.uniform(13.0, 22.0), rng.uniform(0.0, 180.0)
        else:  # small: diameter or position changed by 0.05-0.5 mm
            if rng.random() < 0.5:
                h["d"] = h["length"] = 11.0 + _sign(rng) * rng.uniform(0.05, 0.5)
            else:
                a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.5)
                h["x"] += r * math.cos(a)
                h["y"] += r * math.sin(a)

    def valid(holes):
        for h in holes:
            e = h["length"] / 2
            if h["y"] - e < 2 or h["y"] + e > m.W - 2 or h["x"] - e < m.BAND[0] + 3 or h["x"] + e > m.BAND[1] - 3:
                return False
        for a in range(len(holes)):
            for b in range(a + 1, len(holes)):
                p, q = holes[a], holes[b]
                if math.hypot(p["x"] - q["x"], p["y"] - q["y"]) - (p["length"] + q["length"]) / 2 < 2.5:
                    return False
        return True

    count = 0
    while count < n:
        kind = kinds[count % len(kinds)]
        holes = [dict(h) for h in m.BASE]
        if kind == "two holes":
            for i in rng.choice(len(holes), 2, replace=False):
                perturb(holes[i], kinds[rng.integers(0, 4)])
        else:
            perturb(holes[rng.integers(0, len(holes))], kind)
        if valid(holes):
            out.append((f"r{count:03d}", kind, {"holes": holes}))
            count += 1
    return out


def b2_designs(rng, n):
    m = b2_elbow
    pilot_kind = {"e1_deepen": "deeper/shallower", "e2_to_intrados": "move around", "e3_to_tangent": "move along",
                  "e4_lengthen": "longer/shorter", "e5_rotate": "rotate"}
    out = [(name, pilot_kind[name], {"defects": d}) for name, _, d in m.DESIGNS[1:]]
    kinds = ["deeper/shallower", "move around", "move along", "longer/shorter", "wider/narrower", "rotate",
             "second defect", "small (< 0.4 mm deep)"]
    s_lo, s_hi = m.GRADED_LENGTH + 60.0, m.TANGENT + m.ARC + m.FINE_LENGTH - 60.0
    count = 0
    while count < n:
        kind = kinds[count % len(kinds)]
        d = dict(m.BASE)
        defects = [d]
        if kind == "deeper/shallower":
            d["depth"] = rng.uniform(0.15, 0.75)
            if abs(d["depth"] - 0.45) < 0.05:
                continue
        elif kind == "move around":
            d["theta"] = (d["theta"] + _sign(rng) * rng.uniform(10.0, 180.0)) % 360.0
        elif kind == "move along":
            d["s"] += _sign(rng) * rng.uniform(20.0, 240.0)
            if not s_lo <= d["s"] <= s_hi:
                continue
        elif kind == "longer/shorter":
            d["length"] = rng.uniform(50.0, 220.0)
            if abs(d["length"] - 100.0) < 10:
                continue
        elif kind == "wider/narrower":
            d["width"] = rng.uniform(20.0, 80.0)
            if abs(d["width"] - 40.0) < 5:
                continue
        elif kind == "rotate":
            d["angle"] = rng.uniform(15.0, 90.0)
        elif kind == "second defect":
            defects.append(dict(s=rng.uniform(s_lo, s_hi), theta=rng.uniform(0.0, 360.0), length=rng.uniform(40, 150),
                                width=rng.uniform(20, 60), depth=rng.uniform(0.2, 0.6), angle=rng.uniform(0, 90)))
        else:
            d["depth"] = 0.45 + _sign(rng) * rng.uniform(0.01, 0.05)  # 0.07-0.36 mm of metal
        out.append((f"r{count:03d}", kind, {"defects": defects}))
        count += 1
    return out


def b3_designs(rng, n):
    m = b3_heatsink
    pilot_kind = {"e1_keepout_centre": "cut", "e2_cut_edge": "cut", "e3_stubs": "cut", "e4_raise_centre": "raise",
                  "e5_ramp": "ramp"}
    out = [(name, pilot_kind[name], {"heights": h}) for name, _, h in m.DESIGNS[1:]]
    kinds = ["cut", "raise", "ramp", "cut + raise", "small (< 2 mm, one fin)"]
    for count in range(n):
        kind = kinds[count % len(kinds)]
        h = list(m.BASE)
        k = int(rng.integers(3, 5)) if kind == "ramp" else int(rng.integers(2, 5)) if kind == "cut + raise" \
            else 1 if kind.startswith("small") else int(rng.integers(1, 5))
        start = int(rng.integers(0, m.N_FINS - k + 1))
        for j in range(k):
            if kind == "cut":
                h[start + j] = rng.uniform(2.0, 26.0)
            elif kind == "raise":
                h[start + j] = rng.uniform(33.0, 50.0)
            elif kind == "cut + raise":
                h[start + j] = rng.uniform(5.0, 25.0) if j % 2 == 0 else rng.uniform(35.0, 48.0)
            elif kind != "ramp":
                h[start + j] = 30.0 + _sign(rng) * rng.uniform(0.1, 2.0)
        if kind == "ramp":
            end = rng.uniform(3.0, 20.0) if rng.random() < 0.6 else rng.uniform(36.0, 50.0)
            for j in range(k):
                h[start + j] = 30.0 + (end - 30.0) * (j + 1) / k
        out.append((f"r{count:03d}", kind, {"heights": h}))
    return out


def b4_designs(rng, n):
    m = b4_cantilever
    pilot_kind = {"e1_deepen": "deeper", "e2_move": "move", "e3_add_pair": "add notch", "e4_shallow": "shallower",
                  "e5_group": "two changes"}
    out = [(name, pilot_kind[name], {"notches": no}) for name, _, no in m.DESIGNS[1:]]
    kinds = ["deeper", "shallower", "move", "add notch", "remove notch", "two changes", "small (< 0.4 mm)"]

    def change(notches, kind):
        i = int(rng.integers(0, len(notches)))
        if kind == "deeper":
            notches[i]["depth"] = min(notches[i]["depth"] + rng.uniform(0.5, 4.0), 9.0)
        elif kind == "shallower":
            notches[i]["depth"] = rng.uniform(0.5, notches[i]["depth"] - 0.5)
        elif kind == "move":
            notches[i]["x"] += _sign(rng) * rng.uniform(2.0, 40.0)
        elif kind == "add notch":
            notches.append(dict(x=rng.uniform(10.0, 150.0), depth=rng.uniform(1.0, 7.0),
                                side="top" if rng.random() < 0.5 else "bottom"))
        elif kind == "remove notch":
            notches.pop(i)
        else:
            notches[i]["depth"] += _sign(rng) * rng.uniform(0.1, 0.4)

    def valid(notches):
        if any(not 10.0 <= no["x"] <= 150.0 or no["depth"] <= 0.3 for no in notches):
            return False
        x = np.linspace(0.0, m.L, 4001)
        top, bottom = m.edge_depths(x, notches)
        if (m.H - top - bottom).min() < 6.0:
            return False
        for a in range(len(notches)):
            for b in range(a + 1, len(notches)):
                p, q = notches[a], notches[b]
                if p["side"] == q["side"] and abs(p["x"] - q["x"]) < 0.6 * (p["depth"] + q["depth"]) + 1.0:
                    return False
        return True

    count = 0
    while count < n:
        kind = kinds[count % len(kinds)]
        notches = [dict(no) for no in m.BASE]
        if kind == "two changes":
            for sub in rng.choice(["deeper", "shallower", "move", "add notch"], 2, replace=False):
                change(notches, str(sub))
        else:
            change(notches, kind)
        if valid(notches):
            out.append((f"r{count:03d}", kind, {"notches": notches}))
            count += 1
    return out


SAMPLERS = {"B1": b1_designs, "B2": b2_designs, "B3": b3_designs, "B4": b4_designs}


# ----------------------------------------------------------------- B1-B4 worker
_BASE = {}


def base_context(part):
    """Base mesh, its boundary and helpers for one benchmark, built once per process."""
    if part not in _BASE:
        b = bench.load(next((bench.DEFAULT_DATA / PARTS[part]).glob("base/*_mesh.npz")))
        reference, nodes = mesh_boundary(b["xyz"], b["elements"])
        ctx = {"xyz": b["xyz"], "elements": b["elements"], "reference": reference, "nodes": nodes,
               "spacing": float(np.median(reference.element_size()[0])), "flat": None}
        if reference.dim == 2:
            _, _, ctx["flat"] = hood.butterfly(reference.points, reference.faces)
        if part == "B2":
            ctx["template"] = b2_elbow.template()[:3]
        elif part == "B4":
            ctx["template"] = b4_cantilever.grid()[0]
        _BASE[part] = ctx
    return _BASE[part]


def build(part, params, ctx):
    """(edited node coordinates, worst element quality, quality limit) from the generator's morph."""
    if part == "B1":
        xyz = b1_plate.morph(ctx["xyz"], ctx["elements"], params["holes"])
        return xyz, quad_quality(xyz, ctx["elements"]), 0.15
    if part == "B2":
        xyz = b2_elbow.coordinates(*ctx["template"], params["defects"])
        return xyz, hex_quality(xyz, ctx["elements"]), 0.2
    if part == "B3":
        xyz = b3_heatsink.build(params["heights"])[0]
        return xyz, quad_quality(xyz, ctx["elements"]), 0.2
    xyz = b4_cantilever.morph(ctx["template"], params["notches"])
    return xyz, quad_quality(xyz, ctx["elements"]), 0.2


def cad_of(ctx, surface):
    if surface.dim == 1:
        return None
    points, triangles, _ = hood.butterfly(surface.points, surface.faces, ctx["flat"])
    return Surface(points, [tuple(t) for t in triangles])


def remesh_pair(ctx, surface, ratio, cad):
    """(flat, smooth) re-discretizations of a boundary at ratio x the base element size."""
    spacing = ctx["spacing"] * ratio
    if surface.dim == 1:
        return bench.resample_curve(surface, spacing, False), bench.resample_curve(surface, spacing, True)
    points, faces, _ = hood.remesh(surface.points, surface.faces, spacing)
    return Surface(points, faces), Surface(cad.closest(points)[0], faces)


def score_side(pred, truth, deviation, edges, distance):
    out = bench.score(pred, truth, deviation, edges, distance)
    for k, (low, high) in enumerate(hood.DZ_BANDS):
        band = truth & (deviation >= low) & (deviation < high)
        out[f"band{k}_n"], out[f"band{k}_tp"] = int(band.sum()), int((band & pred).sum())
    return out


def detect_shuffled(reference, candidate, rng):
    shuffled, perm = bench.shuffle_surface(candidate, rng)
    on_reference, on_edited = detect_edit(reference, shuffled)
    pred, distance = np.zeros(len(perm), bool), np.zeros(len(perm))
    pred[perm], distance[perm] = on_edited.changed, on_edited.distance
    return on_reference, pred, distance, perm[shuffled.edges()]


def run_bench_design(job):
    part, design, kind, params, seed = job
    try:
        ctx = base_context(part)
        rng = np.random.default_rng(seed)
        xyz, quality, limit = build(part, params, ctx)
        info = {"part": part, "design": design, "kind": kind, "min_quality": quality}
        if quality < limit:
            return [], {**info, "skipped": f"element quality {quality:.2f} < {limit}"}, None
        reference = ctx["reference"]
        true_edited, edited_nodes = mesh_boundary(xyz, ctx["elements"])
        if not np.array_equal(edited_nodes, ctx["nodes"]):
            raise RuntimeError("boundary nodes differ from the base")
        dev_reference = bench.gap(reference, true_edited)
        dev_edited = bench.gap(true_edited, reference)
        truth_reference = dev_reference >= FLOOR_MM
        moved = np.linalg.norm(xyz - ctx["xyz"], axis=1) > 1e-4
        on_boundary = moved[ctx["nodes"]]
        composition = {"part": part, "design": design, "id_change_nodes": int(moved.sum()),
                       "interior": int(moved.sum() - on_boundary.sum()), "boundary": int(on_boundary.sum()),
                       "boundary_off": int((on_boundary & truth_reference).sum()),
                       "boundary_slid_only": int((on_boundary & ~truth_reference & (dev_edited < FLOOR_MM)).sum())}
        max_change = float(max(dev_reference.max(), dev_edited.max()))
        info.update(max_change_mm=max_change, n_true_base=int(truth_reference.sum()))
        if max_change < FLOOR_MM:
            return [], {**info, "skipped": "no geometric change"}, composition
        cad = cad_of(ctx, true_edited)
        cache, records = {}, []
        for test, ratio, smooth, noise in TESTS:
            if ratio is None:
                candidate, truth_new, dev_new = true_edited, dev_edited >= FLOOR_MM, dev_edited
            else:
                if ratio not in cache:
                    flat, smooth_surface = remesh_pair(ctx, true_edited, ratio, cad)
                    cache[ratio] = {False: (flat, bench.carry(true_edited, dev_edited, flat.points)),
                                    True: (smooth_surface, bench.carry(true_edited, dev_edited, smooth_surface.points))}
                surface, dev_new = cache[ratio][smooth]
                normals = bench.normals_at_nodes(surface)
                points = surface.points + noise * ctx["spacing"] * rng.standard_normal(len(surface.points))[:, None] * normals
                candidate, truth_new = Surface(points, surface.faces), dev_new >= FLOOR_MM
            on_reference, pred_new, distance_new, edges_new = detect_shuffled(reference, candidate, rng)
            common = {"part": part, "design": design, "kind": kind, "condition": test, "max_change_mm": max_change}
            records.append({**common, "side": "base", "nodes": len(reference.points),
                            **score_side(on_reference.changed, truth_reference, dev_reference, reference.edges(),
                                         on_reference.distance)})
            records.append({**common, "side": "new", "nodes": len(candidate.points),
                            **score_side(pred_new, truth_new, dev_new, edges_new, distance_new)})
        return records, info, composition
    except Exception:
        return [], {"part": part, "design": design, "kind": kind, "skipped": "error: " + traceback.format_exc()}, None


def run_bench_no_edit(job):
    """Base vs a remesh of itself: every flag is false."""
    part, seed = job
    ctx = base_context(part)
    rng = np.random.default_rng(seed)
    reference, cad = ctx["reference"], cad_of(ctx, ctx["reference"])
    rows, cache = [], {}
    for test, ratio, smooth, noise in TESTS:
        if ratio is None:
            continue
        if ratio not in cache:
            cache[ratio] = remesh_pair(ctx, reference, ratio, cad)
        surface = cache[ratio][int(smooth)]
        normals = bench.normals_at_nodes(surface)
        points = surface.points + noise * ctx["spacing"] * rng.standard_normal(len(surface.points))[:, None] * normals
        on_reference, pred_new, _, _ = detect_shuffled(reference, Surface(points, surface.faces), rng)
        rows.append({"part": part, "condition": test, "base_nodes": len(reference.points),
                     "base_false_flags": int(on_reference.changed.sum()), "new_nodes": len(points),
                     "new_false_flags": int(pred_new.sum())})
    return rows


# ----------------------------------------------------------------- hood worker
def run_hood_design(job):
    design, changes_dir = job
    try:
        records, _, _ = hood.run_design((design, changes_dir, list(HOOD_NOISE_MM), list(HOOD_SIZES_MM)))
        note = ""
    except Exception:  # a gmsh failure at one size: keep the others
        records, _, _ = hood.run_design((design, changes_dir, list(HOOD_NOISE_MM), list(HOOD_SIZES_MM[:2])))
        note = "0.73x remesh failed: " + traceback.format_exc(limit=1)
    return records, design, note


def run_hood_no_edit(size):
    w = hood._WORKER
    rng = np.random.default_rng(int(size * 10))
    new_points, new_faces, _ = hood.remesh(w["points"], w["faces"], size)
    cad = Surface(w["cad_points"], [tuple(t) for t in w["cad_triangles"]])
    projected = cad.closest(new_points)[0]
    rows = []
    for name, points, noises in ((f"flat_remesh_h{size:g}", new_points, (0.0,)),
                                 (f"cad_remesh_h{size:g}", projected, HOOD_NOISE_MM if size == HOOD_SIZES_MM[0] else (0.0,))):
        normals = hood.vertex_normals(Surface(points, new_faces))
        for noise in noises:
            label = HOOD_TESTS.get((name, noise))
            if label is None:
                continue
            noisy = points + noise * rng.standard_normal(len(points))[:, None] * normals
            on_reference, pred_new, _, _ = detect_shuffled(w["reference"], Surface(noisy, new_faces), rng)
            rows.append({"part": "Hood", "condition": label, "base_nodes": len(w["points"]),
                         "base_false_flags": int(on_reference.changed.sum()), "new_nodes": len(noisy),
                         "new_false_flags": int(pred_new.sum())})
    return rows


def hood_kinds(data_root):
    table = pd.read_csv(data_root / "local_edit_designs.csv")
    kinds = {}
    for _, row in table.iterrows():
        family = "cut line" if row["kind"] == "cutline" else "beam edit"
        kinds[int(str(row["design"]).lstrip("N"))] = (f"{family}, {row['variant_name']}",
                                                      float(max(abs(row["dz_min_mm"]), abs(row["dz_max_mm"]))))
    return kinds


# ----------------------------------------------------------------- summaries
def summarize(frame, keys):
    rows = []
    for key, g in frame.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        tp, fp, fn, far = (int(g[c].sum()) for c in ("tp", "fp", "fn", "fp_far"))
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        labelled = g[g["n_true"] > 0]
        per_design = labelled["tp"] / labelled["n_true"]
        per_f1 = 2 * labelled["tp"] / (2 * labelled["tp"] + labelled["fp"] + labelled["fn"])
        row = dict(zip(keys, key))
        row.update({"designs": int(g["design"].nunique()), "true_change_nodes": tp + fn, "flagged": tp + fp,
                    "correct": tp, "wrong": fp, "wrong_far": far, "missed": fn,
                    "precision": precision, "precision_near": 1 - far / (tp + fp) if tp + fp else float("nan"),
                    "recall": recall,
                    "f1": 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0,
                    "recall_design_median": float(per_design.median()) if len(per_design) else float("nan"),
                    "recall_design_worst": float(per_design.min()) if len(per_design) else float("nan"),
                    "share_designs_f1_ge_0.9": float((per_f1 >= 0.9).mean()) if len(per_f1) else float("nan"),
                    "designs_nothing_found": int((labelled["tp"] == 0).sum())})
        for k in range(len(hood.DZ_BANDS)):
            n = int(g[f"band{k}_n"].sum())
            row[f"recall_change_{k}"] = g[f"band{k}_tp"].sum() / n if n else float("nan")
            row[f"nodes_change_{k}"] = n
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--random", type=int, default=60, help="random edits per benchmark (plus the 5 pilot edits)")
    parser.add_argument("--parts", default="hood,B1,B2,B3,B4")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    parts = [p.strip() for p in args.parts.split(",")]
    output = args.output_dir or ROOT / "runs" / "change_node_detection_sweep" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    records, infos, compositions, no_edit, notes = [], [], [], [], []
    start = time.time()

    if "hood" in parts:
        data_root = hood.DEFAULT_DATA
        deck, changes_dir = data_root / "inp_files" / "HoodImpact_1.inp", data_root / "design_changes"
        kinds = hood_kinds(data_root)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=hood._init_worker, initargs=(deck,)) as pool:
            null_jobs = [pool.submit(run_hood_no_edit, s) for s in HOOD_SIZES_MM]
            for done, (rows, design, note) in enumerate(pool.map(run_hood_design, [(d, changes_dir) for d in range(1, 73)]), 1):
                kind, size = kinds[design]
                for r in rows:
                    condition = HOOD_TESTS.get((r["test"], float(r["noise_mm"])))
                    if condition is None:
                        continue
                    records.append({**{k: v for k, v in r.items() if k not in ("test", "noise_mm", "side")},
                                    "part": "Hood", "design": f"N{design}", "kind": kind, "condition": condition,
                                    "side": SIDES[r["side"]], "max_change_mm": size})
                infos.append({"part": "Hood", "design": f"N{design}", "kind": kind, "max_change_mm": size})
                if note:
                    notes.append(f"Hood N{design}: {note}")
                if done % 12 == 0:
                    print(f"  hood {done}/72, {time.time() - start:.0f} s", flush=True)
            for job in null_jobs:
                no_edit += job.result()

    bench_parts = [p for p in parts if p in PARTS]
    if bench_parts:
        jobs = []
        for part in bench_parts:
            for design, kind, params in SAMPLERS[part](rng, args.random):
                jobs.append((part, design, kind, params, int(rng.integers(1 << 31))))
        # Heavy B2 jobs first so the pool drains evenly.
        jobs.sort(key=lambda j: j[0] != "B2")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            null_jobs = [pool.submit(run_bench_no_edit, (part, int(rng.integers(1 << 31)))) for part in bench_parts]
            for done, (rows, info, composition) in enumerate(pool.map(run_bench_design, jobs), 1):
                records += rows
                info["params"] = next(j[3] for j in jobs if j[0] == info["part"] and j[1] == info["design"])
                infos.append(info)
                if composition:
                    compositions.append(composition)
                if info.get("skipped"):
                    notes.append(f"{info['part']} {info['design']}: skipped, {info['skipped'].splitlines()[-1]}")
                if done % 25 == 0 or done == len(jobs):
                    print(f"  benchmarks {done}/{len(jobs)}, {time.time() - start:.0f} s", flush=True)
            for job in null_jobs:
                no_edit += job.result()

    frame = pd.DataFrame(records)
    frame.to_csv(output / "per_design.csv", index=False)
    order = {c: i for i, c in enumerate(CONDITIONS + ["remesh 2x", "remesh 0.73x"])}
    summary = summarize(frame, ["part", "condition", "side"])
    summary = summary.sort_values(["part", "side", "condition"], key=lambda s: s.map(order) if s.name == "condition"
                                  else s).reset_index(drop=True)
    summary.to_csv(output / "summary.csv", index=False)
    summarize(frame, ["part", "condition", "side", "kind"]).to_csv(output / "by_kind.csv", index=False)
    pd.DataFrame(no_edit).to_csv(output / "no_edit.csv", index=False)
    pd.DataFrame(compositions).to_csv(output / "composition.csv", index=False)
    (output / "designs.json").write_text(json.dumps({"seed": args.seed, "random_per_benchmark": args.random,
                                                     "designs": infos, "notes": notes}, indent=1, default=float))
    pd.set_option("display.width", 250)
    cols = ["part", "condition", "side", "designs", "true_change_nodes", "flagged", "correct", "wrong", "wrong_far",
            "missed", "precision", "recall", "f1", "recall_design_worst", "share_designs_f1_ge_0.9"]
    print(summary[summary["side"] == "base"][cols].round(3).to_string(index=False))
    print(pd.DataFrame(no_edit).to_string(index=False))
    for note in notes:
        print(note)
    print(f"Wrote {output} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
