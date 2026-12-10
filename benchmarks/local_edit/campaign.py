"""The local-edit benchmark dataset: B1 plate, B3 heat sink, B4 beam (B2 was dropped after Gate A).

    python campaign.py plan    [--out campaign_plan] [--workers 16]                     local, once
    python campaign.py prepare --root <data dir> [--plan campaign_plan] [--workers 32]  on Delta, before solving

plan draws the designs of every split from the split's own scrambled Sobol stream
(doe.SEEDS), keeps the first N that pass the geometric rules and the mesh-quality
floor and are not already in the plan (sizes are rounded, so a draw can repeat a design:
no design is in two splits, and no two sibling sets are the same), and writes
  campaign_plan/designs_<B>.jsonl      one design per line: name, split, params, load positions, checksum
  campaign_plan/manifest.csv           one run per line, in solve order
  campaign_plan/summary.json           counts, rejection statistics, license-time estimate
  campaign_plan/reference_gateA.json   base headlines solved in Gate A (checks the Delta setup)
  campaign_plan/preview_<B>.png        a few designs of every split with their edit tokens
prepare rebuilds every design's mesh from its params on the frozen base mesh,
checks it against the plan's checksum and quality, and writes
<root>/<benchmark folder>/<design>/<design>_mesh.npz and <design>.json (common.save_design).
run_campaign.py writes each deck just before its solve and does not keep it.

Splits (B3 and B4 solve every design at each of their load positions):
  base         the family base, at every position including the unseen test positions
  train        1-2 features, training ranges                    (B1 8192, B3 4096, B4 4096 designs)
  val, test    the same distribution from their own streams     (B1 512 each, B3/B4 256 each);
               test designs are also solved at the unseen load positions
  ood_combo    3 features, training ranges                      (B1 256, B3/B4 128)
  ood_extent   1-2 features, sizes up to 25 % past the ranges   (B1 256, B3/B4 128)
  siblings     64 anchors x 5 designs: the first feature's size stepped through its range at
               u = 0.1/0.3/0.5/0.7/0.9, everything else fixed (how deep, not only where; pair
               differences); a sibling set shares its load positions
Gate A (2026-12-05) checked these settings: solver noise <= 0.06 %, a 1.5x finer mesh within
7.5 %, median |effect| 9-22 % with >= 90 % of designs >= 3 %, smooth sweeps, local effects.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doe import MIN_QUALITY, SEEDS, job_name, sobol  # noqa: E402

HERE = Path(__file__).resolve().parent
PLAN = HERE / "campaign_plan"
TOKENS, TOKENS_PER_RUN = 65, 5  # FlexNet: floor(5 * cpus**0.422) per single-core solve
SIBLING_LEVELS = (0.1, 0.3, 0.5, 0.7, 0.9)
SPLITS = ("train", "val", "test", "ood_combo", "ood_extent")
BENCHMARKS = {  # minutes = Gate A median solve time per run (laptop, 12 jobs at once)
    "B1": {"module": "doe_b1_plate", "folder": "B1_plate", "fields": "float16", "minutes": 1.13,
           "train": 8192, "val": 512, "test": 512, "ood_combo": 256, "ood_extent": 256, "siblings": 64},
    "B3": {"module": "doe_b3_heatsink", "folder": "B3_heatsink", "fields": "float32", "minutes": 0.36,
           "train": 4096, "val": 256, "test": 256, "ood_combo": 128, "ood_extent": 128, "siblings": 64},
    "B4": {"module": "doe_b4_beam", "folder": "B4_beam", "fields": "float16", "minutes": 1.19,
           "train": 4096, "val": 256, "test": 256, "ood_combo": 128, "ood_extent": 128, "siblings": 64},
}
MANIFEST_FIELDS = ["order", "benchmark", "folder", "split", "design", "position", "stem", "fields", "nodes"]

# ---- the curve each run is judged by (also campaign_report.py) -------------------------------------
END = {"B1": 1.5, "B3": 600.0, "B4": 2.0}
HEADLINE = {"B1": "grip force at 1.5 mm (kN)", "B3": "source temperature rise at 600 s (K)",
            "B4": "pad force at 2 mm (kN)"}


def curve(key, d):
    """(x, y) of a run's main curve from its results npz."""
    if key == "B1":
        return d["hist_U1"].mean(1), d["hist_RF1"].sum(1) / 1e3
    if key == "B3":
        import b3_heatsink as H
        return d["hist_NT11_time"], d["hist_NT11"].mean(1) - H.AMBIENT
    return -d["hist_U2"][:, 0], -d["hist_RF2"][:, 0] / 1e3


def headline(key, x, y):
    return float(np.interp(END[key], x, y))


def valid(key, x, y, status):
    return status == "completed" and len(x) > 1 and float(np.max(x)) >= END[key] * 0.999


# ---- families --------------------------------------------------------------------------------------
_FAMILIES = {}


def family(key):
    if key not in _FAMILIES:
        _FAMILIES[key] = importlib.import_module(BENCHMARKS[key]["module"]).Family()
    return _FAMILIES[key]


def base_params(key):
    module = importlib.import_module(BENCHMARKS[key]["module"])
    if key == "B1":
        return {"holes": [dict(h) for h in module.P.BASE], "edited_holes": [], "n_features": 0}
    if key == "B3":
        return {"fin_heights_mm": list(module.H.BASE), "groups": [], "n_features": 0}
    return {"features": [], "n_features": 0}


def checksum(key, xyz):
    """Total node movement from the base mesh (mm): the plan's fingerprint of a design's mesh."""
    return float(np.abs(xyz - family(key).base_xyz).sum())


def evaluate(job):
    """(quality, checksum) of one candidate; runs in a worker process."""
    key, params = job
    xyz = family(key).geometry(params)
    return family(key).quality(xyz), checksum(key, xyz)


# ---- plan ------------------------------------------------------------------------------------------
def signature(params):
    """A design's identity: its parameters (sizes are rounded in sample(), so equal designs compare equal)."""
    return json.dumps(params, sort_keys=True)


def draw(key, n, seed, pool, seen, *, n_features=None, extent=False, chunk=192):
    """The first n designs of a Sobol stream that pass the rules and the quality floor, in stream order.
    A design already in `seen` (any split drawn before, or earlier in this one) is skipped: the rounded
    sizes make exact repeats possible (one hole resized by the same 0.1 mm), and no design may be in two
    splits. Accepted designs are added to `seen`."""
    fam, stream = family(key), sobol(family(key).DIM, seed)
    out, stats = [], {"tried": 0, "rule": 0, "duplicate": 0, "quality": 0}
    while len(out) < n:
        batch = []
        while len(batch) < chunk:
            u = next(stream)
            batch.append((u, fam.sample(u, n_features=n_features, extent=extent)))
        todo = [(key, p) for _, p in batch if p is not None]
        scores = iter(pool.map(evaluate, todo) if pool else map(evaluate, todo))
        for u, params in batch:
            stats["tried"] += 1
            if params is None:
                stats["rule"] += 1
                continue
            quality, cs = next(scores)
            if signature(params) in seen:
                stats["duplicate"] += 1
                continue
            if quality < MIN_QUALITY:
                stats["quality"] += 1
                continue
            seen.add(signature(params))
            out.append({"params": params, "quality": round(float(quality), 4), "checksum": cs})
            if len(out) == n:
                break
    return out, stats


def draw_siblings(key, n_anchors, seed, pool, seen):
    """n_anchors sets of len(SIBLING_LEVELS) designs that differ only in the first feature's size.
    A set with a member in `seen` (another split's design or another set's member) is skipped, so no two
    sets are the same: single-feature anchors have few free choices and would otherwise repeat."""
    fam, stream = family(key), sobol(family(key).DIM, seed)
    sets, stats = [], {"tried": 0, "rule": 0, "duplicate": 0, "quality": 0}
    while len(sets) < n_anchors:
        candidates = []
        while len(candidates) < 16:
            u = next(stream)
            stats["tried"] += 1
            if fam.sample(u) is None:
                stats["rule"] += 1
                continue
            index, members = fam.size_coordinate(u), []
            for level in SIBLING_LEVELS:
                v = u.copy()
                v[index] = level
                members.append(fam.sample(v))
            if any(m is None for m in members):
                stats["rule"] += 1
                continue
            candidates.append((index, members))
        flat = [(key, m) for _, members in candidates for m in members]
        scores = pool.map(evaluate, flat) if pool else list(map(evaluate, flat))
        for i, (index, members) in enumerate(candidates):
            got = scores[i * len(SIBLING_LEVELS):(i + 1) * len(SIBLING_LEVELS)]
            sigs = {signature(m) for m in members}
            if len(sigs) < len(members) or sigs & seen:
                stats["duplicate"] += 1
                continue
            if min(q for q, _ in got) < MIN_QUALITY:
                stats["quality"] += 1
                continue
            seen.update(sigs)
            sets.append([{"params": m, "quality": round(float(q), 4), "checksum": cs, "size_coordinate": index,
                          "level": level} for m, (q, cs), level in zip(members, got, SIBLING_LEVELS)])
            if len(sets) == n_anchors:
                break
    return sets, stats


def plan(out, workers, gate_a_root, scale=1.0):
    """scale < 1 shrinks every count (a smoke-test plan); the designs drawn are the first ones of the full plan."""
    out.mkdir(parents=True, exist_ok=True)
    if scale != 1.0:
        for cfg in BENCHMARKS.values():
            for split in SPLITS + ("siblings",):
                cfg[split] = max(1, int(round(cfg[split] * scale)))
    summary, per_benchmark = {"benchmarks": {}}, {}
    with mp.Pool(workers) as pool:
        for key, cfg in BENCHMARKS.items():
            fam = family(key)
            designs = [{"design": "base", "split": "base", "index": 0, "params": base_params(key),
                        "positions": fam.positions_for(base_params(key), test=True), "edit": "family base",
                        "quality": round(float(fam.quality(fam.base_xyz)), 4), "checksum": 0.0}]
            stats_of, seen = {}, {signature(base_params(key))}
            for split in SPLITS:
                drawn, stats = draw(key, cfg[split], SEEDS[split], pool if key == "B1" else None, seen,
                                    n_features=3 if split == "ood_combo" else None, extent=split == "ood_extent")
                stats_of[split] = stats
                for i, d in enumerate(drawn):
                    d.update(design=f"{split}_{i:05d}", split=split, index=i, edit=fam.describe(d["params"]),
                             positions=fam.positions_for(d["params"], test=split == "test"))
                    designs.append(d)
                print(f"{key} {split}: {len(drawn)} designs ({stats})", flush=True)
            sets, stats = draw_siblings(key, cfg["siblings"], SEEDS["siblings"], pool if key == "B1" else None, seen)
            stats_of["siblings"] = stats
            for a, members in enumerate(sets):
                common = [p for p in fam.positions_for(members[0]["params"])
                          if all(p in fam.positions_for(m["params"]) for m in members)]
                for k, m in enumerate(members, 1):
                    m.update(design=f"sib_{a:03d}_{k}", split="siblings", index=a * len(members) + k - 1,
                             edit=fam.describe(m["params"]), positions=common,
                             sibling={"anchor": a, "member": k, "level": m.pop("level"),
                                      "size_coordinate": int(m.pop("size_coordinate"))})
                    designs.append(m)
            print(f"{key} siblings: {len(sets)} sets ({stats})", flush=True)
            if len({signature(d["params"]) for d in designs}) != len(designs):
                raise SystemExit(f"{key}: a design is in the plan twice")
            with open(out / f"designs_{key}.jsonl", "w", newline="\n") as f:
                for d in designs:
                    d["n_features"] = d["params"].get("n_features", 0)
                    f.write(json.dumps(d) + "\n")
            per_benchmark[key] = designs
            runs = sum(len(d["positions"]) for d in designs)
            summary["benchmarks"][key] = {
                "designs": {s: sum(d["split"] == s for d in designs) for s in ("base",) + SPLITS + ("siblings",)},
                "runs": {s: sum(len(d["positions"]) for d in designs if d["split"] == s)
                         for s in ("base",) + SPLITS + ("siblings",)},
                "runs_total": runs, "draws": stats_of, "nodes": int(len(fam.base_xyz)),
                "positions": fam.POSITIONS, "test_positions": getattr(fam, "TEST_POSITIONS", []),
                "worst_quality": min(d["quality"] for d in designs),
                "token_hours": round(runs * cfg["minutes"] / 60 * TOKENS_PER_RUN, 1)}
    rows = manifest_rows(per_benchmark)
    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    token_hours = sum(b["token_hours"] for b in summary["benchmarks"].values())
    summary.update(runs=len(rows), designs=sum(len(v) for v in per_benchmark.values()), token_hours=round(token_hours),
                   license_days_at_gate_a_speed=round(token_hours / TOKENS / 24, 2),
                   note="license days = token-hours / 65 tokens at the Gate A laptop solve times; Delta may differ")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    reference(out, gate_a_root)
    for key, designs in per_benchmark.items():
        preview(key, designs, out / f"preview_{key}.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "benchmarks"}, indent=2))


def manifest_rows(per_benchmark):
    """Solve order: the bases, then the evaluation splits, then train; benchmarks interleaved so each
    advances at the same pace (a run stopped early still leaves a Sobol prefix of every split)."""
    phases = [lambda d: d["split"] == "base",
              lambda d: d["split"] in ("test", "val", "ood_combo", "ood_extent", "siblings"),
              lambda d: d["split"] == "train"]
    rank = {"test": 0, "val": 1, "ood_combo": 2, "ood_extent": 3, "siblings": 4}
    rows = []
    for phase, chosen in enumerate(phases):
        keyed = []
        for b, (key, designs) in enumerate(per_benchmark.items()):
            mine = sorted((d for d in designs if chosen(d)), key=lambda d: (rank.get(d["split"], 0), d["index"]))
            keyed += [((i + 0.5) / len(mine), b, d, key) for i, d in enumerate(mine)]
        for _, _, d, key in sorted(keyed, key=lambda t: (t[0], t[1])):
            cfg = BENCHMARKS[key]
            for position in d["positions"]:
                rows.append({"order": len(rows), "benchmark": key, "folder": cfg["folder"], "split": d["split"],
                             "design": d["design"], "position": "" if position is None else f"{position:g}",
                             "stem": job_name(d["design"], position), "fields": cfg["fields"],
                             "nodes": len(family(key).base_xyz)})
    return rows


def reference(out, gate_a_root):
    """Gate A's base headlines (laptop, Abaqus 2025): Delta's base runs must agree before the campaign goes on."""
    where = {"B1": (gate_a_root / "gateA_b1_v2" / "B1_plate", [None]),
             "B3": (gate_a_root / "gateA" / "B3_heatsink", family("B3").GATE_A_POSITIONS),
             "B4": (gate_a_root / "gateA_b4_v2" / "B4_beam", family("B4").GATE_A_POSITIONS)}
    ref = {}
    for key, (folder, positions) in where.items():
        solved = family(key).positions_for(base_params(key), test=True)
        for position in [p for p in positions if p in solved]:
            path = folder / "base" / f"{job_name('base', position)}_results.npz"
            if not path.exists():
                print(f"  reference: {path} missing")
                continue
            with np.load(path) as d:
                x, y = curve(key, d)
            ref.setdefault(key, {})["" if position is None else f"{position:g}"] = headline(key, x, y)
    (out / "reference_gateA.json").write_text(json.dumps(ref, indent=2))


def preview(key, designs, path, per_split=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    from common import boundary_faces
    fam = family(key)
    picks = [d for s in SPLITS + ("siblings",) for d in [x for x in designs if x["split"] == s][:per_split]]
    window = {"B1": ((55, 145), (0, 60)), "B3": ((0, 100), (0, 56)), "B4": ((0, 200), (-7, 21))}[key]
    (x0, x1), (y0, y1) = window
    cols = 2 if key == "B4" else 4
    width = 7.5 if key == "B4" else 3.6
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, rows * (width * (y1 - y0) / (x1 - x0) + 0.5)),
                             squeeze=False)
    edges = np.array([f[2] for f in boundary_faces(fam.elements)])
    for ax, d in zip(axes.flat, picks):
        xyz = fam.geometry(d["params"])
        moved = np.linalg.norm(xyz - fam.base_xyz, axis=1) > 1e-4
        tokens = np.zeros(len(xyz), bool)
        tokens[fam.boundary] = True
        tokens &= moved
        ax.add_collection(LineCollection(xyz[edges], colors="0.2", linewidths=0.5))
        ax.scatter(xyz[tokens, 0], xyz[tokens, 1], s=2, c="#d81f12", lw=0)
        if key in ("B3", "B4"):
            for p in d["positions"]:
                ax.plot([p], [y0 + 1 if key == "B3" else 21.5], marker="v" if key == "B4" else "^", ms=3, c="#1f5fd8")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1 + (1 if key == "B4" else 0))
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{d['design']}: {d['edit']}  ({int(tokens.sum())} tokens)", fontsize=6.5, loc="left")
    for ax in axes.flat[len(picks):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---- prepare ---------------------------------------------------------------------------------------
def build_design(job):
    """Write one design's mesh npz + json; returns (key, design, error or '')."""
    from common import save_design
    key, folder, record = job
    try:
        fam = family(key)
        xyz = fam.base_xyz.copy() if record["split"] == "base" else fam.geometry(record["params"])
        quality, cs = fam.quality(xyz), checksum(key, xyz)
        if abs(cs - record["checksum"]) > 1e-6 * max(1.0, record["checksum"]):
            return key, record["design"], f"mesh differs from the plan (checksum {cs:.6f} vs {record['checksum']:.6f})"
        if quality < MIN_QUALITY - 1e-6:
            return key, record["design"], f"quality {quality:.4f} below {MIN_QUALITY}"
        extra = {k: record[k] for k in ("split", "index", "positions", "sibling") if k in record}
        save_design(folder / record["design"], record["design"], benchmark=BENCHMARKS[key]["folder"], family="A",
                    base="base", edit=record["edit"], params=record["params"], xyz=xyz, base_xyz=fam.base_xyz,
                    elements=fam.elements, etype=fam.ETYPE, boundary=fam.boundary,
                    extra={**extra, "refine": 1.0, "min_scaled_jacobian": round(float(quality), 4), "checksum": cs})
        return key, record["design"], ""
    except Exception as error:  # reported, the rest go on
        return key, record["design"], f"{type(error).__name__}: {error}"


def prepare(root, plan_dir, workers):
    root.mkdir(parents=True, exist_ok=True)
    manifest = (plan_dir / "manifest.csv").read_text()
    target = root / "manifest.csv"
    if target.exists() and target.read_text() != manifest:
        raise SystemExit(f"{target} differs from {plan_dir / 'manifest.csv'}: this data folder belongs to another plan")
    target.write_text(manifest)
    for name in ("summary.json", "reference_gateA.json"):
        (root / name).write_text((plan_dir / name).read_text())
    todo = []
    for key, cfg in BENCHMARKS.items():
        folder = root / cfg["folder"]
        lines = (plan_dir / f"designs_{key}.jsonl").read_text().splitlines()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "designs.jsonl").write_text("\n".join(lines) + "\n")
        for line in lines:
            record = json.loads(line)
            name = record["design"]
            if not ((folder / name / f"{name}.json").exists() and (folder / name / f"{name}_mesh.npz").exists()):
                todo.append((key, folder, record))
        print(f"{key}: {len(lines)} designs, {sum(t[0] == key for t in todo)} to build", flush=True)
    failures = []
    if todo:
        with mp.Pool(workers) as pool:
            for i, (key, name, error) in enumerate(pool.imap_unordered(build_design, todo, chunksize=4), 1):
                if error:
                    failures.append((key, name, error))
                    print(f"  FAILED {key} {name}: {error}", flush=True)
                if i % 1000 == 0:
                    print(f"  {i}/{len(todo)} designs built", flush=True)
    print(f"prepare: {len(todo) - len(failures)} built, {len(failures)} failed", flush=True)
    if failures:
        (root / "prepare_failures.json").write_text(json.dumps(failures, indent=2))
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", type=Path, default=PLAN)
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    p.add_argument("--gate-a-root", type=Path, default=Path(r"D:\Papers\Hood_Impact\LocalEditBenchmarks"))
    p.add_argument("--scale", type=float, default=1.0, help="shrink every count (smoke test)")
    q = sub.add_parser("prepare")
    q.add_argument("--root", type=Path, required=True)
    q.add_argument("--plan", type=Path, default=PLAN)
    q.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = parser.parse_args()
    if args.command == "plan":
        plan(args.out, args.workers, args.gate_a_root, args.scale)
    else:
        prepare(args.root, args.plan, args.workers)


if __name__ == "__main__":
    main()
