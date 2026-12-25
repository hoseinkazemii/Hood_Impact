"""Data-quality report and curve table of the local-edit benchmark campaign.

    python report.py --root <data dir> [--no-curves]

Reads <root>/manifest.csv and every finished run (<stem>_run.json, and its results npz for the
curves) and writes
  <root>/qa/report.txt         progress per benchmark and split, solve times, solver release, failures,
                               and the data checks of the pilot study, on the whole dataset: each run's
                               effect = its headline over the base's at the same load position - 1;
                               median |effect| and share >= 3 % per split (B3/B4 at the load nearest
                               the edit); sibling sweeps monotone; locality (near / far effect)
  <root>/qa/failed_runs.csv    every finished run that did not complete, with its last log lines
  <root>/qa/curves_<B>.npz     every finished run's main curve on a fixed grid of 101 points, with
                               headline, status, split, design and load position (a compact table for
                               training checks; the full histories and fields stay in the results npz)
bundle.py reads the curve table (curves) to pack each benchmark for training.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign as C  # noqa: E402

GRID = 101
SPLIT_ORDER = ("base", "train", "val", "test", "ood_combo", "ood_extent", "siblings")


def feature_x(key, params):
    if key == "B3":
        import b3_heatsink as H
        return [((g["first_fin"] - 1) + (g["fins"] - 1) / 2 + 0.5) * H.PITCH for g in params.get("groups", [])]
    if key == "B4":
        return [f["x"] for f in params.get("features", [])]
    return []


def load_runs(root, rows):
    """{(folder, stem): run.json record} of the finished runs (one listing per design folder)."""
    by_design = collections.defaultdict(list)
    for r in rows:
        by_design[(r["folder"], r["design"])].append(r)
    out = {}
    for (folder, design), runs in by_design.items():
        d = root / folder / design
        try:
            names = set(os.listdir(d))
        except FileNotFoundError:
            continue
        for r in runs:
            if f"{r['stem']}_run.json" in names:
                path = d / f"{r['stem']}_run.json"
                record = json.loads(path.read_text())
                record["_mtime"] = path.stat().st_mtime
                out[(folder, r["stem"])] = record
    return out


def curves(root, key, rows, records, out_dir):
    """Main curve + headline of every finished run of one benchmark; cached in qa/curves_<key>.npz."""
    cache_path = out_dir / f"curves_{key}.npz"
    cache = {}
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as c:
            # Read each array once: indexing the npz itself re-reads the whole array for every run.
            mtime, y, headline, valid = c["mtime"], c["y"], c["headline"], c["valid"]
            for i, stem in enumerate(c["stem"]):
                cache[str(stem)] = (float(mtime[i]), y[i], float(headline[i]), bool(valid[i]))
    grid = np.linspace(0.0, C.END[key], GRID)
    table = collections.OrderedDict()
    for r in rows:
        record = records.get((r["folder"], r["stem"]))
        if record is None:
            continue
        hit = cache.get(r["stem"])
        if hit and abs(hit[0] - record["_mtime"]) < 1e-3:
            table[r["stem"]] = (r, record, *hit[1:])
            continue
        y, value, ok = np.full(GRID, np.nan, np.float32), np.nan, False
        res = root / r["folder"] / r["design"] / f"{r['stem']}_results.npz"
        if record.get("results") and res.exists():
            try:
                with np.load(res) as d:
                    x, yy = C.curve(key, d)
                order = np.argsort(x, kind="stable")
                x, yy = x[order], yy[order]
                y = np.interp(grid, x, yy, right=np.nan).astype(np.float32)
                value, ok = C.headline(key, x, yy), C.valid(key, x, yy, record["status"])
            except Exception as error:  # an unreadable results file is reported as invalid
                print(f"  unreadable {res}: {error}")
        table[r["stem"]] = (r, record, y, value, ok)
    if table:
        items = list(table.items())
        np.savez_compressed(
            cache_path, stem=np.array([s for s, _ in items]), mtime=np.array([t[1]["_mtime"] for _, t in items]),
            design=np.array([t[0]["design"] for _, t in items]), split=np.array([t[0]["split"] for _, t in items]),
            position=np.array([float(t[0]["position"]) if t[0]["position"] else np.nan for _, t in items]),
            status=np.array([t[1]["status"] for _, t in items]), y=np.stack([t[2] for _, t in items]),
            x=grid, headline=np.array([t[3] for _, t in items]), valid=np.array([t[4] for _, t in items]),
            x_label=np.array({"B1": "elongation (mm)", "B3": "time (s)", "B4": "pad deflection (mm)"}[key]),
            y_label=np.array({"B1": "grip force (kN)", "B3": "source temperature rise (K)",
                              "B4": "pad force (kN)"}[key]))
    return table


def quality(key, root, folder, table):
    """Effect statistics of one benchmark (the pilot study's checks on the dataset)."""
    params = {}
    designs_file = root / folder / "designs.jsonl"
    if designs_file.exists():
        for line in designs_file.read_text().splitlines():
            d = json.loads(line)
            params[d["design"]] = d
    base = {t[0]["position"]: t[3] for t in table.values() if t[0]["design"] == "base" and t[4]}
    effects = collections.defaultdict(dict)  # design -> {position: effect %}
    for r, record, y, value, ok in table.values():
        if ok and r["design"] != "base" and r["position"] in base:
            effects[r["design"]][r["position"]] = 100 * (value / base[r["position"]] - 1)
    lines = []

    def nearest(design):
        e = effects[design]
        xs = feature_x(key, params.get(design, {}).get("params", {}))
        if not e:
            return None
        if not xs:
            return next(iter(e.values()))
        pos = min(e, key=lambda p: min(abs(float(p) - x) for x in xs))
        return e[pos]

    by_split = collections.defaultdict(list)
    for design in effects:
        value = nearest(design)
        if value is not None:
            by_split[params.get(design, {}).get("split", "?")].append(value)
    for split in SPLIT_ORDER[1:]:
        v = np.abs(np.array(by_split.get(split, [])))
        if len(v):
            lines.append(f"  {split:<11} {len(v):>6} designs: median |effect| {np.median(v):5.1f} %, "
                         f">= 3 %: {np.mean(v >= 3) * 100:5.1f} %, >= 1 %: {np.mean(v >= 1) * 100:5.1f} %")
    sets = collections.defaultdict(dict)
    for design, d in params.items():
        if d.get("sibling") and design in effects:
            sets[d["sibling"]["anchor"]][d["sibling"]["member"]] = design
    monotone, checked = 0, 0
    for members in sets.values():
        if len(members) < len(C.SIBLING_LEVELS):
            continue
        names = [members[k] for k in sorted(members)]
        values = [nearest(n) for n in names]
        if any(v is None for v in values):
            continue
        steps = np.diff(values)
        checked += 1
        monotone += bool(np.all(steps >= -0.05) or np.all(steps <= 0.05))
    if checked:
        lines.append(f"  sibling sweeps monotone (load nearest the edit): {monotone}/{checked}")
    if key in ("B3", "B4"):
        ratios = []
        for design, e in effects.items():
            d = params.get(design, {})
            if d.get("split") in ("train", "val", "test") and d.get("n_features") == 1 and len(e) >= 3:
                xs = feature_x(key, d["params"])
                near = min(e, key=lambda p: abs(float(p) - xs[0]))
                far = max(e, key=lambda p: abs(float(p) - xs[0]))
                ratios.append(abs(e[near]) / max(abs(e[far]), 0.05))
        if ratios:
            lines.append(f"  locality, one-feature designs: median near / far effect {np.median(ratios):.1f} "
                         f"({len(ratios)} designs)")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--no-curves", action="store_true", help="progress only (no results files read)")
    args = parser.parse_args()
    root, out_dir = args.root, args.root / "qa"
    out_dir.mkdir(exist_ok=True)
    rows = sorted(csv.DictReader(open(root / "manifest.csv", newline="")), key=lambda r: int(r["order"]))
    records = load_runs(root, rows)
    report, failed = [], []
    total_hours = sum(r["solve_seconds"] for r in records.values()) / 3600
    report.append(f"{len(records)}/{len(rows)} runs finished; {total_hours:.0f} solver hours so far "
                  f"(~{total_hours * C.TOKENS_PER_RUN / C.TOKENS / 24:.2f} license days)")
    releases = collections.Counter(r.get("solver_release", "?") for r in records.values())
    report.append(f"solver release(s): {dict(releases)}")
    for key in C.BENCHMARKS:
        mine = [r for r in rows if r["benchmark"] == key]
        report.append(f"\n{key} ({C.BENCHMARKS[key]['folder']}):")
        for split in SPLIT_ORDER:
            runs = [r for r in mine if r["split"] == split]
            got = [records[(r["folder"], r["stem"])] for r in runs if (r["folder"], r["stem"]) in records]
            status = collections.Counter(g["status"] for g in got)
            retried = sum(len(g["attempts"]) > 1 for g in got)
            report.append(f"  {split:<11} {len(got):>6}/{len(runs):<6} runs finished  {dict(status)}"
                          + (f", {retried} after a retry" if retried else ""))
        seconds = [g["solve_seconds"] for (f, _), g in records.items() if g.get("benchmark") == key]
        if seconds:
            report.append(f"  solve time per run: median {np.median(seconds):.0f} s, 95th pct "
                          f"{np.percentile(seconds, 95):.0f} s, max {max(seconds):.0f} s")
        for r in mine:
            g = records.get((r["folder"], r["stem"]))
            if g and (g["status"] != "completed" or not g["results"]):
                failed.append({"benchmark": key, "split": r["split"], "design": r["design"], "stem": r["stem"],
                               "status": g["status"], "results": g["results"], "attempts": len(g["attempts"]),
                               "log_tail": " | ".join(g.get("log_tail", [])[-3:])})
    tables = {}
    if not args.no_curves:
        report.append("\nData quality (effects vs the base at the same load position):")
        for key, cfg in C.BENCHMARKS.items():
            mine = [r for r in rows if r["benchmark"] == key]
            tables[key] = curves(root, key, mine, records, out_dir)
            invalid = sum(1 for t in tables[key].values() if not t[4])
            report.append(f"{key}: {len(tables[key])} curves, {invalid} invalid (not completed to "
                          f"{C.END[key]:g}); headline = {C.HEADLINE[key]}")
            report += quality(key, root, cfg["folder"], tables[key])
    with open(out_dir / "failed_runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ["benchmark", "split", "design", "stem", "status", "results", "attempts",
                                    "log_tail"])
        writer.writeheader()
        writer.writerows(failed)
    report.append(f"\n{len(failed)} finished runs did not complete (qa/failed_runs.csv)")
    text = "\n".join(report)
    (out_dir / "report.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
