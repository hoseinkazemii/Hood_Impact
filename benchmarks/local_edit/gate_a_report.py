"""Gate A report: read the solved calibration set and score the pass rules.

    python gate_a_report.py B1 B2 B3 B4 [--root D:\\Papers\\Hood_Impact\\LocalEditBenchmarks\\gateA]

Effect of a design = its headline number over the base's at the same load
position (and on the same mesh) - 1:
  B1 grip force at 1.5 mm, B2 burst (peak) pressure, B3 source temperature rise
  at 600 s, B4 pad force at 4 mm.
Gates (from the plan):
  A1 every run valid (B2: passed its peak and dropped >= 2 %)
  A2 noise (null morphs, reruns) <= 1/10 of the median |effect|
  A3 1.5x finer mesh: each design's effect within 15 % of the standard mesh's
  A4 median |effect| >= 8 % and >= 85 % of designs >= 3 % (B3/B4: at the load
     position nearest the edit)
  A5 sweeps behave physically: a size sweep is monotone, a position sweep has at most one
     turn (one bump or dip as the edit passes the load). The quadratic-fit residual is
     reported as "roughness" but does not gate: it fails smooth bumps (B3 position sweeps)
  A6 B3/B4: effect at the nearest load position >= 3x the farthest (median,
     one-feature designs)
Writes <root>/<benchmark>/effects.csv and gate_a.png, and <root>/gate_a_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b2_elbow as E  # noqa: E402
import b3_heatsink as H  # noqa: E402
import doe_b4_beam as BEAM  # noqa: E402
from common import DATA_ROOT  # noqa: E402
from doe import job_name  # noqa: E402

FOLDERS = {"B1": "B1_plate", "B2": "B2_elbow", "B3": "B3_heatsink", "B4": "B4_beam"}
HEADLINE = {"B1": "grip force at 1.5 mm (kN)", "B2": "burst pressure (MPa)", "B3": "source rise at 600 s (K)",
            "B4": f"pad force at {BEAM.DEFLECTION:g} mm (kN)"}
Y_LABEL = {"B1": "grip force (kN)", "B2": "cavity pressure (MPa)", "B3": "source temperature rise (K)",
           "B4": "pad force (kN)"}
X_LABEL = {"B1": "elongation (mm)", "B2": "water pumped in (10^6 mm^3)", "B3": "time (s)", "B4": "pad deflection (mm)"}
GATES = {"noise_ratio": 0.1, "fine_tol": 0.15, "median": 8.0, "share": 0.85, "small": 3.0, "smooth": 0.10, "local": 3.0}


def curve(key, d):
    if key == "B1":
        return d["hist_U1"].mean(1), d["hist_RF1"].sum(1) / 1e3
    if key == "B2":
        return d["hist_PCAV_time"] * E.INJECTED_VOLUME / 1e6, d["hist_PCAV"][:, 0]
    if key == "B3":
        return d["hist_NT11_time"], d["hist_NT11"].mean(1) - H.AMBIENT
    return -d["hist_U2"][:, 0], -d["hist_RF2"][:, 0] / 1e3


def headline(key, x, y):
    if key == "B2":
        return float(y.max())
    end = {"B1": 1.5, "B3": H.END_TIME, "B4": BEAM.DEFLECTION}[key]
    return float(np.interp(end, x, y))


def valid(key, x, y, status):
    if key == "B2":
        i = int(np.argmax(y))
        return status in ("completed", "aborted") and i < len(y) - 1 and y[i:].min() <= 0.98 * y[i]
    end = {"B1": 1.5, "B3": H.END_TIME, "B4": BEAM.DEFLECTION}[key]
    return status == "completed" and x.max() >= end * 0.999


def feature_x(key, params):
    """x of each edited feature (B3: fin-group centre, B4: feature centre)."""
    if key == "B3":
        return [((g["first_fin"] - 1) + (g["fins"] - 1) / 2 + 0.5) * H.PITCH for g in params.get("groups", [])]
    if key == "B4":
        return [f["x"] for f in params.get("features", [])]
    return []


def load(key, root):
    folder = root / FOLDERS[key]
    records = json.loads((folder / "designs.json").read_text())
    rows = []
    for r in records:
        for pos in r["positions"]:
            stem = job_name(r["design"], pos)
            res = folder / r["design"] / f"{stem}_results.npz"
            run = folder / r["design"] / f"{stem}_run.json"
            # a run is finished once its _run.json is written (after the extraction); results without
            # one are still being written by a running job
            finished = run.exists() and res.exists() and run.stat().st_mtime >= res.stat().st_mtime
            row = {"design": r["design"], "group": r["group"], "position": pos, "refine": r["refine"],
                   "edit": r["edit"], "solved": finished}
            if run.exists():
                info = json.loads(run.read_text())
                row.update(status=info["status"], seconds=info["seconds"], cpus=info.get("cpus", 1))
            if finished:
                with np.load(res) as d:
                    x, y = curve(key, d)
                row.update(headline=headline(key, x, y), valid=valid(key, x, y, row.get("status", "unknown")),
                           x=x, y=y)
            rows.append(row)
    return records, rows


def score(key, root):
    records, rows = load(key, root)
    by = {(r["design"], r["position"]): r for r in rows}
    params = {r["design"]: r["params"] for r in records}
    for r in rows:
        base = by.get(("fine_base" if r["refine"] > 1 else "base", r["position"]))
        if r.get("valid") and base and base.get("valid"):  # an invalid run (e.g. stopped before its peak) has no effect
            r["effect"] = 100 * (r["headline"] / base["headline"] - 1)
    solved = [r for r in rows if "headline" in r]
    out = {"benchmark": FOLDERS[key], "runs": len(rows), "solved": len(solved),
           "invalid": [f"{r['design']}@{r['position']}" for r in solved if not r["valid"]]}
    out["minutes_per_run"] = {}
    for cpus in sorted({r.get("cpus", 1) for r in rows if "seconds" in r}):
        for fine in (False, True):
            times = [r["seconds"] for r in rows if "seconds" in r and r.get("cpus", 1) == cpus
                     and (r["refine"] > 1) == fine]
            if times:
                out["minutes_per_run"][f"{cpus} cpu{'s' if cpus > 1 else ''}{', fine' if fine else ''}"] = {
                    "runs": len(times), "median": round(float(np.median(times)) / 60, 2),
                    "max": round(max(times) / 60, 2)}
    if key == "B2" and "headline" in by.get(("cpu4_base", None), {}):
        out["cpu4_speedup"] = round(by[("base", None)]["seconds"] / by[("cpu4_base", None)]["seconds"], 2)

    def nearest(design):
        xs = feature_x(key, params[design])
        positions = [p for (d, p) in by if d == design]
        if not xs or positions == [None]:
            return None, None
        dist = {p: min(abs(p - x) for x in xs) for p in positions}
        return min(dist, key=dist.get), max(dist, key=dist.get)

    random = sorted({r["design"] for r in rows if r["group"] == "random"})
    eff = []
    for d in random:
        near, _ = nearest(d)
        r = by.get((d, near))
        if r and "effect" in r:
            eff.append(r["effect"])
    eff = np.abs(np.array(eff))
    noise = [abs(r["effect"]) for r in rows if r["group"] in ("null", "rerun") and "effect" in r]
    out["A4_effect"] = {"designs": len(eff), "median_abs_percent": round(float(np.median(eff)), 2) if len(eff) else None,
                        "share_ge_3_percent": round(float((eff >= GATES["small"]).mean()), 3) if len(eff) else None}
    out["A4_effect"]["pass"] = bool(len(eff) and out["A4_effect"]["median_abs_percent"] >= GATES["median"]
                                    and out["A4_effect"]["share_ge_3_percent"] >= GATES["share"])
    out["A2_noise"] = {"max_abs_percent": round(max(noise), 3) if noise else None,
                       "limit_percent": round(GATES["noise_ratio"] * float(np.median(eff)), 3) if len(eff) else None}
    out["A2_noise"]["pass"] = bool(noise and len(eff) and max(noise) <= GATES["noise_ratio"] * np.median(eff))
    out["A1_valid"] = {"pass": not out["invalid"] and len(solved) == len(rows), "invalid": out["invalid"],
                       "unsolved": len(rows) - len(solved)}
    fine = []
    for r in rows:
        if r["group"] == "fine" and r["design"] != "fine_base" and "effect" in r:
            twin = by.get((r["design"][len("fine_"):], r["position"]))
            if twin and "effect" in twin and abs(twin["effect"]) >= 1.0:
                fine.append((r["design"], r["position"], twin["effect"], r["effect"]))
    worst = max((abs(f - c) / abs(c) for _, _, c, f in fine), default=None)
    out["A3_fine"] = {"pairs": [[d, p, round(c, 2), round(f, 2)] for d, p, c, f in fine],
                      "worst_relative_difference": round(worst, 3) if worst is not None else None,
                      "pass": worst is not None and worst <= GATES["fine_tol"]}
    sweeps = {}
    for sweep, prefix in (("size", "sw_size_"), ("position", "sw_pos_")):
        names = sorted({r["design"] for r in rows if r["design"].startswith(prefix)}, key=lambda s: int(s.split("_")[-1]))
        values = [json.loads((root / FOLDERS[key] / n / f"{n}.json").read_text())["sweep_value"] for n in names]
        positions = sorted({r["position"] for r in rows if r["design"] in names}, key=lambda p: -1 if p is None else p)
        for pos in positions:
            e = [by.get((n, pos), {}).get("effect") for n in names]
            if any(v is None for v in e):
                continue
            v, e = np.array(values, float), np.array(e)
            fit = np.polyval(np.polyfit(v, e, 2), v)
            span = np.ptp(e)
            rough = float(np.sqrt(np.mean((e - fit) ** 2)) / span) if span > 0 else 0.0
            mono = bool(np.all(np.diff(e) <= 1e-9) or np.all(np.diff(e) >= -1e-9))
            steps = np.diff(e)
            steps = steps[np.abs(steps) > 0.02 * max(span, 1e-9)]  # ignore flat steps
            turns = int(np.sum(np.diff(np.sign(steps)) != 0))
            sweeps[f"{sweep}@{pos}"] = {"values": v.tolist(), "effects": np.round(e, 2).tolist(),
                                        "roughness": round(rough, 3), "monotone": mono, "turns": turns}
    size_ok = all(s["monotone"] for k, s in sweeps.items() if k.startswith("size") and np.ptp(s["effects"]) >= 2.0)
    pos_ok = all(s["turns"] <= 1 for k, s in sweeps.items() if k.startswith("position") and np.ptp(s["effects"]) >= 2.0)
    out["A5_sweeps"] = {"sweeps": sweeps, "pass": bool(sweeps) and size_ok and pos_ok}
    if key in ("B3", "B4"):
        ratios = []
        for d in random:
            if params[d]["n_features"] != 1:
                continue
            near, far = nearest(d)
            a, b = by.get((d, near), {}).get("effect"), by.get((d, far), {}).get("effect")
            if a is not None and b is not None:
                ratios.append(abs(a) / max(abs(b), 0.05))
        out["A6_locality"] = {"designs": len(ratios), "median_near_over_far": round(float(np.median(ratios)), 2)
                              if ratios else None, "pass": bool(ratios) and float(np.median(ratios)) >= GATES["local"]}
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("x", "y")} for r in rows])
    table.to_csv(root / FOLDERS[key] / "effects.csv", index=False)
    figure(key, root, rows, by, params, out, nearest)
    return out


SWEEP_LABEL = {"B1": ("centre hole diameter (mm)", "centre hole moved across (mm)"),
               "B2": ("wall loss depth (fraction of wall)", "patch angle from intrados (deg)"),
               "B3": ("height of fins 6-7 (mm)", "centre of the 2 short fins (fin number)"),
               "B4": ("depth of notch at x = 100 mm (mm)", "x of 6 mm notch (mm)")}


def figure(key, root, rows, by, params, out, nearest):
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    base_pos = [p for (d, p) in by if d == "base"]
    middle = base_pos[len(base_pos) // 2] if base_pos else None
    a = ax[0, 0]
    for r in rows:
        if r["group"] == "random" and "x" in r and r["position"] == middle:
            a.plot(r["x"], r["y"], color="0.65", lw=0.6)
    for pos in base_pos:
        b = by[("base", pos)]
        if "x" in b:
            a.plot(b["x"], b["y"], color="k", lw=1.6)
    a.set_xlabel(X_LABEL[key])
    a.set_ylabel(Y_LABEL[key])
    where = "" if middle is None else f", load at {middle:g} mm"
    a.set_title(f"{FOLDERS[key]}: base (black, every load position), random designs (grey{where})",
                fontsize=9, loc="left")
    a = ax[0, 1]
    eff = []
    for d in sorted({r["design"] for r in rows if r["group"] == "random"}):
        near, _ = nearest(d)
        if "effect" in by.get((d, near), {}):
            eff.append(by[(d, near)]["effect"])
    noise = [r["effect"] for r in rows if r["group"] in ("null", "rerun") and "effect" in r]
    a.axvspan(-GATES["small"], GATES["small"], color="0.9", zorder=0)
    a.hist(eff, bins=20, color="#d81f12", alpha=0.85)
    for v in noise:
        a.axvline(v, color="k", lw=0.8)
    a.set_xlabel(f"effect on {HEADLINE[key]}, %")
    a.set_ylabel("designs")
    near = "" if key in ("B1", "B2") else " (load nearest the edit)"
    a.set_title(f"random designs{near} (red), noise runs (black), |effect| < 3 % (grey)", fontsize=9, loc="left")
    a = ax[0, 2]
    pairs = out["A3_fine"]["pairs"]
    if pairs:
        c, f = [p[2] for p in pairs], [p[3] for p in pairs]
        lim = max(map(abs, c + f)) * 1.15
        a.fill_between([-lim, lim], [-lim * (1 - GATES["fine_tol"]), lim * (1 - GATES["fine_tol"])],
                       [-lim * (1 + GATES["fine_tol"]), lim * (1 + GATES["fine_tol"])], color="0.9", lw=0)
        a.plot([-lim, lim], [-lim, lim], color="k", lw=0.8)
        a.scatter(c, f, color="#d81f12", s=14, zorder=3)
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
    a.set_xlabel("effect, standard mesh (%)")
    a.set_ylabel("effect, 1.5x finer mesh (%)")
    a.set_title("discretisation: fine vs standard mesh (grey band = 15 %)", fontsize=9, loc="left")
    cmap = plt.get_cmap("viridis")
    for col, sweep in ((0, "size"), (1, "position")):
        a = ax[1, col]
        items = [(k, s) for k, s in out["A5_sweeps"]["sweeps"].items() if k.startswith(sweep)]
        for i, (k, s) in enumerate(items):
            pos = k.split("@")[1]
            label = None if pos == "None" else f"load at {float(pos):g} mm"
            a.plot(s["values"], s["effects"], "o-", ms=4, lw=1.2, label=label,
                   color="#d81f12" if len(items) == 1 else cmap(0.9 * i / max(len(items) - 1, 1)))
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xlabel(SWEEP_LABEL[key][col])
        a.set_ylabel("effect, %")
        a.set_title(f"{sweep} sweep (one parameter varied)", fontsize=9, loc="left")
        if len(items) > 1:
            a.legend(fontsize=7)
    a = ax[1, 2]
    if key in ("B3", "B4"):
        for d in sorted({r["design"] for r in rows if r["group"] == "random"}):
            xs = feature_x(key, params[d])
            for (dd, p), r in by.items():
                if dd == d and "effect" in r and xs:
                    a.scatter(min(abs(p - x) for x in xs), abs(r["effect"]), s=9,
                              color="#d81f12" if params[d]["n_features"] == 1 else "0.6")
        a.set_xlabel("distance from load to nearest edit (mm)")
        a.set_ylabel("|effect|, %")
        a.set_title("locality: one-feature designs (red), two-feature (grey)", fontsize=9, loc="left")
    else:
        names = [r for r in rows if r["group"] in ("null", "rerun", "extra", "speed") and "effect" in r]
        a.barh([r["design"] for r in names], [r["effect"] for r in names], color="0.4")
        a.axvline(0, color="k", lw=0.6)
        a.set_xlabel("effect, %")
        a.set_title("noise runs and extra designs", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(root / FOLDERS[key] / "gate_a.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmarks", nargs="+", choices=sorted(FOLDERS))
    parser.add_argument("--root", type=Path, default=DATA_ROOT / "gateA")
    args = parser.parse_args()
    report = {}
    for key in args.benchmarks:
        report[key] = score(key, args.root)
        r = report[key]
        print(f"\n{r['benchmark']}: {r['solved']}/{r['runs']} solved, minutes/run {r['minutes_per_run']}")
        for gate in ("A1_valid", "A2_noise", "A3_fine", "A4_effect", "A5_sweeps", "A6_locality"):
            if gate in r:
                g = {k: v for k, v in r[gate].items() if k not in ("sweeps", "pairs", "invalid")}
                print(f"  {gate}: {'PASS' if r[gate]['pass'] else 'FAIL'}  {g}")
    path = args.root / "gate_a_report.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(report)
    path.write_text(json.dumps(old, indent=2, default=float))


if __name__ == "__main__":
    main()
