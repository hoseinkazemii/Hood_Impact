"""Accuracy of the ID-free change-node detector on the hood and every B1/B3/B4 campaign design.

Datasets:
  hood   the 72 local edits of design 6 (Data/HoodImpact_LocalEdits): design 6's inner panel
         with the generator's dz added (design_changes/N<n>_changed_nodes.csv)
  B1-B4  every design of the campaign plan (benchmarks/local_edit/campaign_plan), rebuilt with
         the generator and checksum Delta used
Each design is compared with its base by detect_change_nodes.detect_edit, which sees only the
two boundaries (node order shuffled). Node IDs are used here only to build the designs and to
score the result.

Truth is geometric, with the detector's own floor (1e-3 x the base's median boundary edge:
hood 0.01 mm, B1 0.69 um, B3 0.75 um, B4 0.5 um):
  reference side  base boundary nodes off the edited boundary by >= floor: geometry removed or moved
  edited side     edited boundary nodes off the base boundary: geometry added or moved
It is also scored against the generator's own change nodes ("tokens": the boundary nodes the
generator moved, which the node-ID pipeline used as edit tokens). Some of those only slide
along a boundary that did not change; without node IDs they are invisible, so token recall
counts them as misses while geometric recall does not.

Conditions:
  morph                   the design as in the dataset (same mesh as the base, nodes shuffled)
  remesh_cad              the edited boundary re-discretized at ~1.4x the base cell size on a
                          smooth stand-in for the CAD shape (B1-B4: spline resample at 1.37x;
                          hood: gmsh remesh at 14 mm projected onto a butterfly subdivision)
  remesh_cad + 1% noise   plus Gaussian noise along the normal, sigma = 1% of the base cell size
No-edit pairs (base vs its own remesh_cad, with 0/1/3% noise) count false flags.

Detectors: "new" (relative floor + support across the sides, the default since 2026-12-06) and
"previous" (floor 0.01 mm, no support), on the same designs and truth.

  python evaluate_change_node_detection_campaign.py [--parts hood,B1,B3,B4] [--splits ...] [--limit N] [--workers 16]
Writes runs/change_node_detection_campaign/<stamp>/: per_design.csv, summary.csv (by split),
overall.csv (splits pooled), no_edit.csv, failures.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "benchmarks" / "local_edit"))
import campaign as C  # noqa: E402
from common import CHANGE_TOL_MM  # noqa: E402
import verify_change_node_detection as hood  # noqa: E402
import verify_change_node_detection_benchmarks as bench  # noqa: E402
from detect_change_nodes import Surface, detect_edit, deviation_floor, mesh_boundary  # noqa: E402

PARTS = ("hood", "B1", "B3", "B4")
DETECTORS = {"new": {}, "previous": {"floor_mm": 0.01, "support_cells": 0.0}}
TESTS = (("morph", 0.0), ("remesh_cad", 0.0), ("remesh_cad", 0.01))
NO_EDIT_NOISE = (0.0, 0.01, 0.03)
SPLIT_ORDER = ("all", "train", "val", "test", "ood_combo", "ood_extent", "siblings")
HOOD_DATA = ROOT / "Data" / "HoodImpact_LocalEdits"
HOOD_REMESH_RATIO = 1.4  # x the hood's 10 mm cells: 14 mm
_STATE = {}


def state(key):
    """Base boundary and helpers of one dataset, built once per process."""
    if key in _STATE:
        return _STATE[key]
    if key == "hood":
        _, row, points, faces = hood.load_reference(HOOD_DATA / "inp_files" / "HoodImpact_1.inp")
        reference = Surface(points, faces)
        cad_points, cad_triangles, flat = hood.butterfly(points, faces)
        s = {"points": points, "faces": faces, "row": row, "cad_flat": flat,
             "cad": Surface(cad_points, cad_triangles), "on_boundary": np.ones(len(points), bool)}
    else:
        fam = C.family(key)
        base = np.asarray(fam.base_xyz, np.float64)
        reference, reference_nodes = mesh_boundary(base, fam.elements)
        on_boundary = np.zeros(len(base), bool)
        on_boundary[np.asarray(fam.boundary, int)] = True
        s = {"fam": fam, "base": base, "reference_nodes": reference_nodes, "on_boundary": on_boundary}
    cell = float(np.median(reference.element_size()[0]))
    s.update(reference=reference, edges=reference.edges(), cell=cell, floor=deviation_floor(reference),
             remesh=cell * (HOOD_REMESH_RATIO if key == "hood" else bench.RESAMPLE))
    _STATE[key] = s
    return s


def noisy(surface, fraction, cell, rng):
    """Gaussian noise along the node normals, sigma = fraction x the base cell size."""
    if not fraction:
        return surface
    normals = bench.normals_at_nodes(surface)
    return Surface(surface.points + fraction * cell * rng.standard_normal(len(surface.points))[:, None] * normals,
                   surface.faces)


def remesh_cad(key, s, edited_points):
    """The edited design re-discretized on a smooth stand-in for its CAD shape."""
    if key == "hood":
        new_points, new_faces, _ = hood.remesh(edited_points, s["faces"], s["remesh"])
        cad_points, cad_triangles, _ = hood.butterfly(edited_points, s["faces"], s["cad_flat"])
        return Surface(Surface(cad_points, cad_triangles).closest(new_points)[0], new_faces)
    edited, _ = mesh_boundary(edited_points, s["fam"].elements)
    return bench.resample_curve(edited, s["remesh"], True)


def score_design(key, s, common, edited_points, tokens, move, rng):
    """Rows of one edited design: every condition x detector x side.

    edited_points: the edited mesh (same nodes as the base); tokens: (Nb,) generator change
    nodes per reference boundary node; move: (Nb, 3) their true displacement.
    """
    reference, floor = s["reference"], s["floor"]
    if key == "hood":
        edited = Surface(edited_points, s["faces"])
    else:
        edited, edited_nodes = mesh_boundary(edited_points, s["fam"].elements)
        if not np.array_equal(edited_nodes, s["reference_nodes"]):
            raise RuntimeError("boundary nodes differ from the base")
    deviation_reference = bench.gap(reference, edited)   # base node -> edited boundary
    deviation_edited = bench.gap(edited, reference)      # edited node -> base boundary
    truth_reference = deviation_reference >= floor
    common = {**common, "floor_mm": floor, "boundary_nodes": len(tokens), "tokens": int(tokens.sum()),
              "tokens_slid": int((tokens & (deviation_edited < floor)).sum()),
              "max_move_mm": float(np.linalg.norm(move, axis=1).max()),
              "max_deviation_mm": float(max(deviation_reference.max(), deviation_edited.max()))}
    moved = tokens & (np.linalg.norm(move, axis=1) >= floor)
    rows, cad = [], None
    for test, noise in TESTS:
        if test == "morph":
            candidate, dev_edited = edited, deviation_edited
        else:
            if cad is None:
                cad = remesh_cad(key, s, edited_points)
            candidate = noisy(cad, noise, s["cell"], rng)
            dev_edited = bench.carry(edited, deviation_edited, cad.points)
        truth_edited = dev_edited >= floor
        shuffled, perm = bench.shuffle_surface(candidate, rng)
        candidate_edges = perm[shuffled.edges()]
        name = test if not noise else f"{test} + {noise:.0%} noise"
        for detector, options in DETECTORS.items():
            on_reference, on_edited = detect_edit(reference, shuffled, **options)
            pred_edited, distance_edited, supported_edited = (np.zeros(len(perm), bool), np.zeros(len(perm)),
                                                              np.zeros(len(perm), bool))
            pred_edited[perm], distance_edited[perm] = on_edited.changed, on_edited.distance
            supported_edited[perm] = on_edited.supported
            head = {**common, "test": name, "detector": detector}
            ref_row = {**head, "side": "reference",
                       **bench.score(on_reference.changed, truth_reference, deviation_reference, s["edges"],
                                     on_reference.distance),
                       "supported": int(on_reference.supported.sum()),
                       "supported_true": int((on_reference.supported & truth_reference).sum()),
                       "token_found": int((on_reference.changed & tokens).sum())}
            ed_row = {**head, "side": "edited",
                      **bench.score(pred_edited, truth_edited, dev_edited, candidate_edges, distance_edited),
                      "supported": int(supported_edited.sum()),
                      "supported_true": int((supported_edited & truth_edited).sum())}
            if test == "morph":  # same nodes as the base: the generator's tokens can be scored directly
                ed_row["token_found"] = int((pred_edited & tokens).sum())
                ed_row["pred_not_token"] = int((pred_edited & ~tokens).sum())
                # Token vectors: the detector's offset vs the generator's displacement, base side.
                hit = on_reference.changed & moved
                if hit.any():
                    offset = on_reference.closest[hit] - reference.points[hit]
                    true = move[hit]
                    size = np.linalg.norm(offset, axis=1) * np.linalg.norm(true, axis=1)
                    ref_row["offset_ratio_median"] = float(np.median(np.linalg.norm(offset, axis=1)
                                                                     / np.linalg.norm(true, axis=1)))
                    ref_row["offset_cos_median"] = float(np.median(np.einsum("ij,ij->i", offset, true)
                                                                   / np.maximum(size, 1e-30)))
            rows += [ref_row, ed_row]
    return rows


def evaluate_benchmark_design(job):
    key, record = job
    s = state(key)
    rng = np.random.default_rng(zlib.crc32(f"{key}/{record['design']}".encode()))
    xyz = np.asarray(s["fam"].geometry(record["params"]), np.float64)
    checksum = C.checksum(key, xyz)
    if abs(checksum - record["checksum"]) > 1e-6 * max(1.0, record["checksum"]):
        raise RuntimeError(f"{key} {record['design']}: mesh differs from the plan")
    move = (xyz - s["base"])
    tokens_mesh = (np.linalg.norm(move, axis=1) > CHANGE_TOL_MM) & s["on_boundary"]
    common = {"benchmark": key, "split": record["split"], "design": record["design"], "edit": record["edit"],
              "n_features": record.get("n_features", 0),
              "tokens_off_boundary": int(tokens_mesh.sum() - tokens_mesh[s["reference_nodes"]].sum())}
    if "sibling" in record:
        common["sibling_level"] = record["sibling"]["level"]
    move3 = np.zeros((len(s["reference_nodes"]), 3))
    move3[:, :2] = move[s["reference_nodes"]]
    return score_design(key, s, common, xyz, tokens_mesh[s["reference_nodes"]], move3, rng)


def evaluate_hood_design(job):
    _, record = job
    s = state("hood")
    number = int(record["design"].lstrip("N"))
    rng = np.random.default_rng(zlib.crc32(f"hood/{record['design']}".encode()))
    rows, dz = hood.ground_truth(HOOD_DATA / "design_changes", number, s["row"], s["points"])
    move = np.zeros((len(s["points"]), 3))
    move[rows, 2] = dz
    common = {"benchmark": "hood", "split": "all", "design": record["design"], "edit": record["edit"],
              "n_features": 1, "tokens_off_boundary": 0}
    return score_design("hood", s, common, s["points"] + move, move[:, 2] != 0, move, rng)


def evaluate(job):
    return evaluate_hood_design(job) if job[0] == "hood" else evaluate_benchmark_design(job)


def no_edit(key):
    """Base vs its own remesh_cad: every flag is false."""
    s = state(key)
    rng = np.random.default_rng(zlib.crc32(f"{key}/no-edit".encode()))
    base_points = s["points"] if key == "hood" else s["base"]
    cad = remesh_cad(key, s, base_points)
    out = []
    for noise in NO_EDIT_NOISE:
        candidate = noisy(cad, noise, s["cell"], rng)
        shuffled, _ = bench.shuffle_surface(candidate, rng)
        for detector, options in DETECTORS.items():
            on_reference, on_edited = detect_edit(s["reference"], shuffled, **options)
            out.append({"benchmark": key, "test": f"base vs its own remesh_cad + {noise:.0%} noise",
                        "detector": detector, "reference_nodes": len(s["reference"].points),
                        "flagged_reference": int(on_reference.changed.sum()), "edited_nodes": len(shuffled.points),
                        "flagged_edited": int(on_edited.changed.sum()),
                        "supported": int(on_reference.supported.sum() + on_edited.supported.sum())})
    return out


def summarize(frame, keys):
    rows = []
    for key, g in frame.groupby(keys, sort=False):
        tp, fp, fn = g["tp"].sum(), g["fp"].sum(), g["fn"].sum()
        row = dict(zip(keys, key))
        row.update({"designs": len(g), "true_nodes_median": float(g["n_true"].median()),
                    "true_nodes_total": int(g["n_true"].sum()), "found_nodes_total": int(g["n_pred"].sum()),
                    "recall": tp / (tp + fn) if tp + fn else np.nan, "precision": tp / (tp + fp) if tp + fp else np.nan,
                    "precision_near": 1 - g["fp_far"].sum() / (tp + fp) if tp + fp else np.nan,
                    "designs_all_found_pct": 100 * float((g["fn"] == 0).mean()),
                    "designs_nothing_found_pct": 100 * float(((g["tp"] == 0) & (g["n_true"] > 0)).mean()),
                    "designs_no_false_flag_pct": 100 * float((g["fp"] == 0).mean()),
                    "design_recall_min": float((g["tp"] / g["n_true"].where(g["n_true"] > 0)).min()),
                    "missed_deviation_max_mm": float(g["fn_deviation_max_mm"].max()),
                    "far_false_flags": int(g["fp_far"].sum()), "energy_recall_min": float(g["energy_recall"].min()),
                    "supported_nodes": int(g["supported"].sum()), "supported_true": int(g["supported_true"].sum())})
        if g["token_found"].notna().any():
            row["tokens_total"] = int(g["tokens"].sum())
            row["token_recall"] = g["token_found"].sum() / g["tokens"].sum()
            row["tokens_slid_pct"] = 100 * g["tokens_slid"].sum() / g["tokens"].sum()
            if "pred_not_token" in g and g["pred_not_token"].notna().any():
                row["flagged_not_token"] = int(g["pred_not_token"].sum())
        if "offset_ratio_median" in g and g["offset_ratio_median"].notna().any():
            row["offset_ratio_median"] = float(g["offset_ratio_median"].median())
            row["offset_cos_median"] = float(g["offset_cos_median"].median())
        rows.append(row)
    out = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate((*PARTS, *SPLIT_ORDER, "new", "previous", "reference", "edited"))}
    return out.sort_values([k for k in ("benchmark", "detector", "test", "side", "split") if k in keys],
                           key=lambda c: c.map(order).fillna(len(order)) if c.name != "test" else c, kind="stable")


def hood_records(limit):
    table = pd.read_csv(HOOD_DATA / "local_edit_designs.csv")
    records = [{"design": str(r["design"]), "split": "all", "edit": f"{r['variant_name']}: {r['description']}"}
               for _, r in table.iterrows()]
    return records[:limit] if limit else records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, default=C.PLAN)
    parser.add_argument("--parts", default=",".join(PARTS))
    parser.add_argument("--splits", default=",".join(SPLIT_ORDER[1:]))
    parser.add_argument("--limit", type=int, default=0, help="at most N designs per dataset and split (0 = all)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    out = args.output_dir or ROOT / "runs" / "change_node_detection_campaign" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    keys, splits = args.parts.split(","), set(args.splits.split(","))
    jobs = [("hood", r) for r in hood_records(args.limit)] if "hood" in keys else []
    for key in (k for k in keys if k != "hood"):
        records = [json.loads(line) for line in open(args.plan / f"designs_{key}.jsonl")]
        for split in SPLIT_ORDER[1:]:
            chosen = [r for r in records if r["split"] == split and split in splits]
            jobs += [(key, r) for r in (chosen[:args.limit] if args.limit else chosen)]
    jobs.sort(key=lambda j: {"hood": 0, "B1": 1}.get(j[0], 2))  # the slow remeshes and morphs first
    print(f"{len(jobs)} designs, {args.workers} workers -> {out}", flush=True)
    rows, failures, start = [], [], time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        nulls = [pool.submit(no_edit, key) for key in keys]
        futures = {pool.submit(evaluate, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                rows += future.result()
            except Exception:  # reported, the rest go on
                job = futures[future]
                failures.append(f"{job[0]} {job[1]['design']}: {traceback.format_exc(limit=3)}")
            if done % 500 == 0 or done == len(jobs) or (done <= 72 and done % 24 == 0):
                print(f"  {done}/{len(jobs)} designs, {time.time() - start:.0f} s, {len(failures)} failed", flush=True)
        null = pd.DataFrame([r for f in nulls for r in f.result()])
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "per_design.csv", index=False)
    null.to_csv(out / "no_edit.csv", index=False)
    summarize(frame, ["benchmark", "split", "test", "side", "detector"]).to_csv(out / "summary.csv", index=False)
    overall = summarize(frame, ["benchmark", "detector", "test", "side"])
    overall.to_csv(out / "overall.csv", index=False)
    (out / "failures.txt").write_text("\n".join(failures) + "\n")
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 500):
        print(null.to_string(index=False))
        print(overall.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"{len(failures)} failures; wrote {out}")
    return out


if __name__ == "__main__":
    main()
