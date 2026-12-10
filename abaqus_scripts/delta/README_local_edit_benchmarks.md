# Local-edit benchmark dataset on Delta (B1 plate, B3 heat sink, B4 beam)

The dataset for learning how a local geometry edit changes a structure's response
(Deviator). Three Abaqus/Standard families: every design is the family's one
base mesh with some nodes moved (no re-meshing), so node IDs match across a family and the
edit tokens are exactly the moved boundary nodes. B2 (elbow burst) was dropped after Gate A.

| | B1 plate | B3 heat sink | B4 beam |
|---|---|---|---|
| physics | S355 plate, 5 bolt holes, pulled 1.5 mm (plane stress, plasticity) | aluminium sink, 12 fins, one 15 W source, 600 s transient | S355 beam, simply supported, pad pushed 2 mm (plane stress, plasticity) |
| edit | 1-2 holes resized (5-8 / 14-17 mm) or slotted, half also moved | 1-2 groups of 1-5 fins to 3-22 or 38-45 mm (flat or ramped) | 1-2 V-notches (2-9 mm, top/bottom) or haunches (3-6 x 20-50 mm), x = 30-170 mm |
| load input | none (one load case) | source x = 10, 20, ..., 90 mm (test also 35, 65) | pad x = 40, 60, ..., 160 mm (test also 50, 150) |
| main curve | grip force vs elongation | mean source temperature rise vs time | pad force vs pad deflection |
| nodes | 12,954 | 3,921 | 16,441 |

Designs (from `benchmarks/local_edit/campaign_plan/summary.json`, the exact counts are there):

| split | B1 | B3 | B4 | what |
|---|---|---|---|---|
| base | 1 | 1 | 1 | the family base, at every load position incl. the unseen ones |
| train | 8192 | 4096 | 4096 | 1-2 features, training ranges, scrambled Sobol |
| val | 512 | 256 | 256 | same distribution, own Sobol stream |
| test | 512 | 256 | 256 | same; B3/B4 also at the two unseen load positions |
| ood_combo | 256 | 128 | 128 | 3 features |
| ood_extent | 256 | 128 | 128 | sizes up to 25 % past the training ranges |
| siblings | 64 x 5 | 64 x 5 | 64 x 5 | the first feature's size stepped through its range, all else fixed (how deep, not only where) |

B3 solves every design at all 9 source positions, B4 at all 7 pad positions except those a
top notch would sit under (the pad never presses on a notch). 90,775 runs in all: B1 10,049,
B3 47,179, B4 33,547 (20,419 designs). No design is in two splits and no two sibling sets
are the same (sizes are rounded, so the plan skips exact repeats).

**Why these settings** (Gate A, 5 Dec 2026, laptop): solver noise <= 0.06 % of the headline;
a 1.5x finer mesh moves effects by <= 7.5 %; median |effect| 9 % (B1), 9 % (B3), 22 % (B4)
with >= 90 % of designs changing the headline by >= 3 %; size sweeps monotone; B3/B4 effects
are local (near / far 8x and 100x). B4 uses CPS4 (CPS4I aborted on deep notches) and a 2 mm
stroke (past 2 mm deep notches soften mesh-dependently). After Gate A the load positions were
made denser (every 10 / 20 mm), so no load position is more than 5 / 10 mm from a trained one.

## 1. Copy to Delta and unpack

The tarball is made on the laptop with `python benchmarks/local_edit/make_delta_package.py`
(after `python benchmarks/local_edit/campaign.py plan`). It holds the code, the plan (every
design's parameters and the run list), the frozen B1 mesh and the job scripts.

```bash
scp local_edit_benchmarks_delta.tar.gz hkazemi@dt-login04.delta.ncsa.illinois.edu:<Code dir on Delta>/
# on Delta:
cd <Code dir on Delta>
tar -xzf local_edit_benchmarks_delta.tar.gz
```

## 2. Check and submit (login node)

```bash
CHECK_ONLY=1 bash abaqus_scripts/delta/submit_local_edit_benchmarks.sh   # checks only
bash abaqus_scripts/delta/submit_local_edit_benchmarks.sh                # checks, then submits
```

It checks the conda env (`hood_impact`: numpy, scipy), the Abaqus command
(`/scratch/bbqg/hkazemi/software/DassaultSystemes/SIMULIA/Commands`), the license server
(27000@130.126.241.64, CEE-MEIDANI-03 must be up), ~130 GB free in the data folder
(default `/projects/bbqg/$USER/LocalEditBenchmarks`), and that no campaign job is queued.
Then it submits `local_edit_benchmarks.sbatch` as an array of 6 tasks of 48 h that run one
at a time (Delta's cpu maximum is 48 h; queued tasks age while the one before runs).
Override with `LEB_DATA=... LEB_ABAQUS_DIR=... LEB_CONDA_ENV=... TASKS=...`.

What each task does:
1. builds the missing design meshes from the plan (`campaign.py prepare`, ~30-60 min the first
   time) and checks every mesh against the plan's checksum;
2. first task only: **setup check**: solves the 21 base runs and compares them with the
   laptop's Gate A results; more than 1 % off stops everything (`setup_check_failed`);
3. solves the remaining runs in the manifest's order: bases, then the evaluation splits, then
   train, the three benchmarks interleaved so each advances at the same pace. 13 single-core
   solves at once (65 tokens); the ODB extraction needs no license and overlaps the solves;
4. writes `qa/report.txt`.

Finished runs are never solved again, so every task continues where the last one stopped, and
resubmitting after a stop is always safe. The task that finishes the last run cancels the
remaining tasks; so does a task that finishes no run, stops on a license outage (60 min
without one success), or whose first 20 runs all fail.

Expected time: ~5,700 token-hours = ~3.7 days of the 65 tokens at the laptop's solve times
(B1 1.1 min, B3 0.4 min, B4 1.2 min per run); Delta's cores may be slower. Progress and the
projected finish are in `job_logs/progress.txt` (every 10 min).

## 3. Monitor

```bash
squeue -u $USER -n local_edit_bench
tail -f local_edit_bench_<jobid>.out                 # in the directory you submitted from
cat $DATA/job_logs/status.txt                        # one line per stage of every task
cat $DATA/job_logs/progress.txt                      # runs done, rate, days left
python benchmarks/local_edit/campaign_report.py --root $DATA   # report now (login node is fine)
cat $DATA/qa/report.txt
```

Stop: `scancel -u $USER -n local_edit_bench`; continue later by resubmitting.

## 4. If something stops

| status.txt says | do |
|---|---|
| setup check FAILED | read `job_logs/setup_check.txt`. A different Abaqus release can move results slightly; if every base is off by the same small amount and the release differs, delete `$DATA/setup_check_failed` and `touch $DATA/setup_check_passed`, then resubmit. Larger or scattered differences mean the setup differs: do not continue. |
| license unavailable | check CEE-MEIDANI-03 (the FlexNet server) is up, then resubmit |
| every run failed / finished no run | read the `log_tail` and `dat_errors` in a `_run.json` under `$DATA/<benchmark>/<design>/`, fix, resubmit |
| building the designs failed | `$DATA/prepare_failures.json`; a checksum mismatch means the numpy/scipy on Delta morphs differently: report it, do not solve |

A run that fails is solved again at once (smaller increments if it did not converge, the same
settings if it crashed), and once more by the next task on another node; after that it counts
as finished and is listed in `qa/failed_runs.csv`. Expect none or very few (Gate A: 0 of 693).

## 5. The data

```
$DATA/
  manifest.csv                 every run: order, benchmark, folder, split, design, position, stem, fields, nodes
  summary.json                 plan counts and draw statistics
  reference_gateA.json         Gate A base headlines (setup check)
  qa/report.txt                progress + data quality; qa/failed_runs.csv
  qa/curves_B1.npz ...         every finished run's main curve on 101 points (small: bring these home first)
  job_logs/                    status.txt, progress.txt, setup_check.txt, task logs
  B1_plate/  B3_heatsink/  B4_beam/
    designs.jsonl              one design per line: params, split, positions, sibling set, checksum
    <design>/
      <design>.json            the design record (edit text, params, split, token counts, mesh quality)
      <design>_mesh.npz        node_ids, xyz (this design), elements (1-based), element_type,
                               change_node_ids / change_base_xyz / change_displacement  (edit tokens:
                               moved boundary nodes, base position + displacement), morph_* (every moved node)
      <stem>_results.npz       one run (stem = design, or design_pXXX for load position XXX mm):
                               hist_<VAR>, hist_<VAR>_time   every increment, float64 (the curves)
                               field_<VAR> (frames, nodes, comps), field_time; B1/B4 U, S, LE, PEEQ in
                               float16, B3 NT11 (temperature) in float32; rows = the design mesh's nodes
      <stem>_run.json          status ("completed" = usable), attempts, solve time, solver release
```

Main curves (what `campaign.py curve()` computes):
- B1: x = `hist_U1.mean(1)` (elongation, mm), y = `hist_RF1.sum(1) / 1e3` (grip force, kN)
- B3: x = `hist_NT11_time` (s), y = `hist_NT11.mean(1) - 25` (mean source temperature rise, K)
- B4: x = `-hist_U2[:, 0]` (pad deflection, mm), y = `-hist_RF2[:, 0] / 1e3` (pad force, kN)

Units: mm, N, MPa, tonne, s (thermal: mJ). Only geometry (the mesh / edit tokens) and the load
position are meant as model inputs.

```python
import json, numpy as np
root = "/projects/bbqg/<user>/LocalEditBenchmarks"
c = np.load(f"{root}/qa/curves_B4.npz")          # quick look: all runs' curves on one grid
ok = c["valid"]; print(c["design"][ok][:3], c["position"][ok][:3], c["y"][ok].shape)
d = f"{root}/B4_beam/train_00012"
mesh = np.load(f"{d}/train_00012_mesh.npz")      # geometry + edit tokens
res = np.load(f"{d}/train_00012_p080_results.npz")
x, y = -res["hist_U2"][:, 0], -res["hist_RF2"][:, 0] / 1e3
```

Bring home: the `qa/` folder (curves, report) is small; the whole dataset is ~130 GB:
`tar -cf - -C $DATA . | ...` or `rsync -a` from a data-transfer node (dt-login).
