# Data generation

Two Abaqus datasets of local geometry edits, generated on NCSA Delta (FlexNet license with 65
`abaqus` tokens; a solve on N cores holds `floor(5 * N**0.422)` tokens). Every design is a base
mesh with some nodes moved (no re-meshing). The models never read node IDs: Deviator finds the
changed nodes from the two meshes (`deviator/models/change_detection.py`).

```
data_generation/
  hood/          hood local edits: 72 designs x 20 impact locations + the base at 142 (Abaqus/Explicit)
  benchmarks/    B1 plate, B3 heat sink, B4 beam: 20,419 designs, 90,775 runs (Abaqus/Standard)
```

## Hood local edits (`hood/`)

1582 solves: 72 beam edits of hood design 6 (N1-N72) at 20 impact locations each (1440 runs),
and design 6 itself (D6, the base) at all 142 Euro NCAP locations (142 runs).

| family | designs | edit |
|---|---|---|
| single-beam notches | N1-N49 without N4 (48) | one beam (a diagonal pair, the centre beam or the cross beam) made shallower or deeper over ±60 mm: standard, half, deeper and length variants at 12 sites |
| cut lines | N4, N50-N68 (20) | the centre beam and both diagonals edited at the same x (-125, -50, 30, 100, 460 mm): standard (±60 mm), crease (20 mm raise over ±30 mm), half crease, deeper |
| single-beam creases | N69-N72 (4) | the crease on one beam only, at x = 30 and 100 mm |

Every edit is mirror-symmetric about the hood's centreline. Each design is run at its 16
nearest locations ("near", on the +y half and the centreline), at 2 mirror twins of the nearest
off-centre ones ("twin": checks symmetry and noise), and at 2 controls 300-450 mm away ("far";
not used for training).

Every deck is design 6's deck (`HoodImpact_31.inp`) with three changes: the design's
inner-panel node z values; the headform moved rigidly to the location, starting 1.0 mm clear of
the outer skin (no initial overclosure); and a fixed 4.5e-7 s explicit increment for every run,
so no two designs differ by time step. Edited elements keep edges >= 3.0 mm, so mass scaling adds
no mass to any edit.

| script | role |
|---|---|
| `doe.py` | the plan: notch sites, designs and run manifest (`Data/HoodImpact_LocalEdits/local_edit_doe.csv`, `local_edit_designs.csv`, `manifest_local_edits.csv`) |
| `apply_node_edits.py` | patches edited node coordinates into a deck, refusing edits that move headform, set or fastener nodes or reduce the skin clearance |
| `make_decks.py` | writes every run's deck and `design_changes/<design>_changed_nodes.csv` |
| `geometry.py` | the outer skin's height z(x, y) and outline; re-exports the deck parser of `deviator/data/abaqus.py` |
| `solve.py` | solves one deck, extracts the headform acceleration and post-processes it |
| `batch_solve.py` | runs many solves in parallel lanes within a token budget and a deadline |
| `extract_odb.py` | (Abaqus Python) raw headform acceleration from the .odb |
| `postprocess.py` | SAE-1000 filter, 1000 points over 0-25 ms: `output_history_acc/HoodImpact_<run>_SAE1000_interp1000.csv` |
| `qa.py` | pilot gate and dataset QA by role and distance (`qa_local_edits.csv`) |
| `delta.sbatch` | the Delta job: writes missing decks, solves the pilot, checks the pilot gate, then solves the rest |

```bash
python data_generation/hood/doe.py                         # plan (writes the csvs), once
python data_generation/hood/make_decks.py --verify 25      # all decks, re-reading every 25th
sbatch --array=1-4%1 data_generation/hood/delta.sbatch      # on Delta, from the repository root
python data_generation/hood/qa.py                          # after the campaign
```

The job solves in the manifest's `solve_order` (pilot, D6, cut-line creases, ...) on 5 lanes of
8-core solves (60 of the 65 tokens; ~15 runs/h, ~100-110 h in all). That layout was chosen by a
cores test (`Data/HoodImpact_LocalEdits/cpus_test/report.txt`): on 8 cores the pilot runs keep
their HIC to 0.03 %, every design - D6 difference curve keeps R2 >= 0.998, and a repeated deck
is bit-identical. Never mix core counts in one dataset. Finished runs are never solved again,
so tasks continue where the last one stopped; only one campaign job may run at a time.

The pilot gate (runs 1-11) passes only if all pilot runs finished with the same number of
increments, the far control differs from D6 by <= 5 g RMS, and the near difference is at least
twice the far one. Compute HIC with `deviator.metrics.hic.batched_hic`, not the `hic15` column
of `generation_metrics.csv`, which only searches the longest windows and under-reports HIC.

## Benchmarks B1, B3, B4 (`benchmarks/`)

| | B1 plate | B3 heat sink | B4 beam |
|---|---|---|---|
| physics | S355 plate, 5 bolt holes, pulled 1.5 mm (plane stress, plasticity) | aluminium sink, 12 fins, one 15 W source, 600 s transient | S355 beam, simply supported, pad pushed 2 mm (plane stress, plasticity) |
| edit | 1-2 holes resized (5-8 / 14-17 mm) or slotted, half also moved | 1-2 groups of 1-5 fins to 3-22 or 38-45 mm (flat or ramped) | 1-2 V-notches (2-9 mm, top/bottom) or haunches (3-6 x 20-50 mm), x = 30-170 mm |
| load input | none (one load case) | source x = 10, 20, ..., 90 mm (test also 35, 65) | pad x = 40, 60, ..., 160 mm (test also 50, 150) |
| main curve | grip force vs elongation | mean source temperature rise vs time | pad force vs pad deflection |
| nodes | 12,954 | 3,921 | 16,441 |

| split | B1 | B3 | B4 | what |
|---|---|---|---|---|
| base | 1 | 1 | 1 | the family base, at every load position incl. the unseen ones |
| train | 8192 | 4096 | 4096 | 1-2 features, training ranges, scrambled Sobol |
| val, test | 512 each | 256 each | 256 each | same distribution, own Sobol streams; B3/B4 test also at the unseen load positions |
| ood_combo | 256 | 128 | 128 | 3 features |
| ood_extent | 256 | 128 | 128 | sizes up to 25 % past the training ranges |
| siblings | 64 x 5 | 64 x 5 | 64 x 5 | the first feature's size stepped through its range, all else fixed |

B3 solves every design at all 9 source positions, B4 at all 7 pad positions except those above a
top notch. No design is in two splits. A pilot study set these choices: solver noise <= 0.06 % of
the headline; a 1.5x finer mesh moves effects by <= 7.5 %; median |effect| 9 % (B1, B3) and
22 % (B4), with >= 90 % of designs changing the headline by >= 3 %; B4 uses CPS4 and a 2 mm
stroke (deep notches soften mesh-dependently past 2 mm).

| script | role |
|---|---|
| `common.py`, `doe.py` | mesh writing, quality, design records; Sobol streams, split seeds, job names |
| `b1_plate.py`, `b3_heatsink.py`, `b4_beam.py` | each family's base geometry, material and deck |
| `doe_b1_plate.py`, `doe_b3_heatsink.py`, `doe_b4_beam.py` | each family's edits (`Family`: sample, geometry, quality, write_inp) |
| `campaign.py` | `plan` (designs of every split, run manifest) and `prepare` (design meshes, checked against the plan's checksum) |
| `plan/` | the committed plan: `designs_<B>.jsonl`, `manifest.csv`, `summary.json` |
| `meshes/B1_plate_base_mesh.npz` | B1's frozen base mesh |
| `solve.py` | solves the manifest in order: writes each deck, solves on one core, extracts with `extract_odb.py` (Abaqus Python) |
| `report.py` | data-quality report and the table of every run's main curve (`qa/curves_<B>.npz`) |
| `bundle.py` | packs a benchmark for training: `<root>/training/<B>_bundle.npz` (read by `deviator/data/benchmarks.py`) |
| `delta.sbatch`, `submit_delta.sh` | the Delta job array and its pre-submission checks |

```bash
python data_generation/benchmarks/campaign.py plan                      # once (reproduces plan/)
bash data_generation/benchmarks/submit_delta.sh                         # on Delta: checks, then submits
python data_generation/benchmarks/report.py --root $DATA                # quality report, curve tables
python data_generation/benchmarks/bundle.py --root $DATA --benchmark B1 B3 B4
```

Each Delta task builds the missing design meshes (`campaign.py prepare`), solves the remaining
runs in the manifest's order (bases, then the evaluation splits, then train, the benchmarks
interleaved) with 13 single-core solves at once, and writes `qa/report.txt`. A run that fails is
solved once more at once (smaller increments if it did not converge) and once more by the next
task; after that it counts as finished and failed (`qa/failed_runs.csv`).

Data layout under the campaign root:

```
manifest.csv, summary.json        the plan
qa/report.txt, qa/curves_<B>.npz  quality report; every finished run's main curve on 101 points
training/<B>_bundle.npz           bundle.py output (what train_benchmark.py reads)
B1_plate/ B3_heatsink/ B4_beam/
  designs.jsonl                   one design per line: params, split, positions, sibling set, checksum
  <design>/<design>_mesh.npz      node_ids, xyz, elements (1-based), element_type
  <design>/<stem>_results.npz     hist_<VAR>[_time] every increment (float64); field_<VAR> per node
  <design>/<stem>_run.json        status ("completed" = usable), attempts, solve time, solver release
```

Main curves (`campaign.curve`): B1 x = `hist_U1.mean(1)` (mm), y = `hist_RF1.sum(1) / 1e3` (kN);
B3 x = `hist_NT11_time` (s), y = `hist_NT11.mean(1) - 25` (K); B4 x = `-hist_U2[:, 0]` (mm),
y = `-hist_RF2[:, 0] / 1e3` (kN). Units: mm, N, MPa, tonne, s (thermal: mJ).
