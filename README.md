# Hood Impact: Deviator

Deviator is a surrogate for pedestrian head impact on a car hood (and the B1/B3/B4
local-edit benchmarks). Given the hood geometry (the inner panel as an unordered set
of mesh nodes) and the impact location, it predicts the headform acceleration history.
It is trained to learn how **local design edits** change the response: every hood in
the dataset is design 6 with a local edit (notches, deepenings, creases). Its change
path detects the edited nodes and gives them to the network directly; the literature
baselines it is compared with (Transolver, GeoTransolver, MeshGraphNet) have no such path.

## Layout

| Path | What |
|---|---|
| `mesh_impact_history.py` | The shared network `MeshImpactHistoryNet`, the same for every model: a node encoder, FiLM impact-conditioned pooling into 256 latent tokens (the only place the impact location enters), latent self-attention, and a decoder of Fourier time queries with temporal self-attention. |
| `deviator.py` | `Deviator` (this work): the shared network with its own node encoder (neighborhood attention over each node's nearest neighbours) and its change path. Step 1, `DesignChangeDetector`: finds a design's change nodes against the reference design from geometry alone. Step 2: a cross-attention readout of those nodes after every decoder block. Also the change-node table. `change_path=False` is the ablation without the change path. |
| `baseline_models.py` | The literature baselines (`--model transolver\|geotransolver\|meshgraphnet`): Transolver, GeoTransolver and MeshGraphNet as the shared network's node encoder, ported from NVIDIA PhysicsNeMo 2.3.0 with its module names (parity-tested against it in `tests/test_baseline_models.py`). No change path. |
| `sweep.py`, `sweep_delta.sbatch` | Equal-budget hyperparameter sweep of Deviator and the baselines: seeded random search, one cut of successive halving, selection on validation loss only, final seeds and the Deviator ablation, summary table. |
| `mesh_neighborhood.py` | Neighborhood attention block (Deviator's node encoder) and the persistent kNN graph cache (or exact kNN on the GPU per mesh, `device_knn`, for datasets with thousands of geometries). |
| `local_edits_data.py` | The local-edit dataset: manifest, meshes (design-6 inner panel + each edit's dz) and the panel's elements, sample numbering, design-6 reference curves. |
| `local_edit_metrics.py` | Edit-effect metrics against design 6 (`local_edit_metrics.json`), baselines, plots, time-window RMSE. |
| `train_mesh_impact_history.py` | Training, evaluation, resume, and `HistoryPredictor` for inference from a saved run. |
| `preflight_local_edits.py` | Checks a training job (files, change tables, meshes vs. decks, split, CUDA probe) before the long data load. |
| `utils/utils.py` | Config, preprocessing/scalers, dataset and batching, `Trainer`, `Evaluator`. |
| `run_mesh_change_local_edits_delta.sbatch` | The training launcher on NCSA Delta (A40). `setup_mesh_impact_history_env_delta.sh` builds its venv. |
| `evaluate_local_edits_hic.py`, `analyze_local_edits_run.py`, `compare_local_edit_runs.py` | Post-training analysis of a run: HIC15, edit-effect diagnostics and figures, run-vs-run comparison. |
| `detect_change_nodes.py` (+ `evaluate_change_node_detection_campaign.py`, `verify_*`, `plot_change_node_detection*`) | The algorithm behind the model's step 1: finds the changed nodes of an edited design without node IDs (remeshed designs) and turns them into change tokens. The other scripts check it on the hood and on every B1/B3/B4 campaign design. |
| `abaqus_scripts/` | Local-edit dataset generation: DOE (`local_edit_doe.py`), decks (`make_local_edit_decks.py`), batch solve/extract/postprocess on Delta (`delta/hood_local_edits.sbatch`), QA. See `abaqus_scripts/delta/README_local_edits.md`. |
| `benchmarks/local_edit/` | Local-edit benchmark dataset B1 plate, B3 heat sink, B4 beam (B2 elbow dropped after Gate A): `campaign.py` (plan, designs), `run_campaign.py` (solver), `campaign_report.py` (QA); Delta: `abaqus_scripts/delta/README_local_edit_benchmarks.md`. |
| `benchmark_data.py`, `benchmark_metrics.py`, `train_benchmark_history.py` | Deviator and the baselines on the B1/B3/B4 benchmark data: one training bundle per benchmark (`python benchmark_data.py bundle --root <campaign data>`), the loader (2D mesh with z = 0, load point, edit tokens, main curve on 101 points vs progress 0-1, plan splits), curve / edit-effect / sibling-sweep scores with copy-base and nearest-design baselines, and the training entry point. |
| `hic15.py` | HIC15 of acceleration histories. |
| `tests/` | `python -m pytest tests` (the toy local-edit campaign is in `tests/toy_local_edits.py`). |

## Data

`Data/HoodImpact_LocalEdits/` (not in git): `manifest_local_edits.csv`,
`output_history_acc/` (SAE1000 curves), `design_changes/<design>_changed_nodes.csv`,
`inp_files/` (one design-6 deck is enough for training), `local_edit_designs.csv`,
`local_edit_doe.csv`. Each of the 72 edits has 20 simulated impacts. The loader
excludes the two rows labeled `far` for each edit. The 16 near locations and
two mirror twins give 1,296 runs across the three splits. Design 6 supplies
reference curves at all 142 locations.

A run of design Nn at location L has sample number `142 * n + L`; `--test-designs 54`
means N54. Design 6 is never an input: its curves are the reference the edit effects
are measured from. By default it is not trained on either; `--train-on-base-design true`
adds its 142 runs as ordinary training samples (design ID 0, no change nodes). It is
never held out, and the edit metrics and baselines still score edited designs only.

Change tokens never use node IDs, on the hood or on B1/B3/B4 (since 2026-12-06).
They are Deviator's own first step, `DesignChangeDetector` in `deviator.py`
(since 2026-12-07; the baselines detect nothing):

- It holds the base design (the hood: design 6's inner panel; a benchmark: its base mesh)
  and compares each design's inner panel (2D benchmarks: its boundary) with the base's,
  using `detect_change_nodes`.
- Every changed node of either design becomes a token: an anchor on the base and the
  offset from there to the design.
- Training registers every design this way. The detector is saved with the run as
  `design_change_detector.npz`, with its settings fixed.
- `HistoryPredictor.predict(mesh, impact, cells=...)` detects a design the run has never
  seen, including a remeshed one, the first time it is used.
- Benchmark bundles (version 3) cache the tokens with the detector's signature. The trainer
  uses the cache only when its signature matches its own detector; otherwise it detects
  the tokens again.
- The `design_changes` tables only build each design's mesh.

Runs trained before 2026-12-06 used the generator's node-ID lists. Runs trained before
2026-12-07 have no saved detector, so they read only their training designs.

## Train

On Delta, from the repository root:

```bash
bash -l setup_mesh_impact_history_env_delta.sh       # once
sbatch run_mesh_change_local_edits_delta.sbatch      # test N54, validation N55
sbatch --export=ALL,HOOD_LOCAL_EDITS_CHANGE_FEATURES=xyz run_mesh_change_local_edits_delta.sbatch
sbatch --export=ALL,HOOD_MESH_RESUME_FROM=runs/mesh_impact_history/<run> run_mesh_change_local_edits_delta.sbatch
# Options of 2026-11-28, off by default. Tested 2026-11-28 with seeds 42-44 (9 runs): no gain
# over run 24537698 on held-out or in-sample edit effects, so the default stays run 24537698:
sbatch --export=ALL,HOOD_LOCAL_EDITS_TRAIN_ON_BASE=true run_mesh_change_local_edits_delta.sbatch
sbatch --export=ALL,HOOD_LOCAL_EDITS_CHANGE_LOCALITY=true run_mesh_change_local_edits_delta.sbatch
sbatch --export=ALL,HOOD_LOCAL_EDITS_TRAIN_ON_BASE=true,HOOD_LOCAL_EDITS_CHANGE_LOCALITY=true,HOOD_LOCAL_EDITS_SEED=43 run_mesh_change_local_edits_delta.sbatch
```

`HOOD_LOCAL_EDITS_CHANGE_LOCALITY=true` (`--change-locality true`): each change-readout
head lowers its attention to a moved node by `w * r^2`, `r` = the node's distance from
the impact point in normalized mesh units, `w` learned per head; an edit far from the
impact then adds nothing. It needs a load location input, so problems with one fixed
load (the B1-B4 benchmarks) keep it off, which is the plain readout. Training on the
base design carries over to B1-B4 unchanged: each family's `base` design is stored
with zero change nodes (see `tests/test_base_design_and_locality.py`).

Locally (the trainer's defaults are the launcher's model):

```bash
python preflight_local_edits.py --device cuda
python train_mesh_impact_history.py --device cuda --test-designs 54 --val-designs 55
```

### Baselines and the sweep

`--model deviator` (the default) trains Deviator. `--model transolver|geotransolver|meshgraphnet`
trains a literature baseline: the shared network with the baseline's node encoder in place of
Deviator's, and no change path (no change-node detection, no change readout, no change
information). Its options go in `--model-options '{"n_layers": 4}'` (JSON, PhysicsNeMo's names;
omitted keys take PhysicsNeMo's defaults, and config.json stores them all); Deviator's own
options (`--neighborhood-*`, `--design-change-features`, `--change-locality`, `--change-path`)
are refused for a baseline. Every model receives the impact location the same way, through the
shared FiLM pooling only; `--change-locality` would give Deviator a second path, so the
comparison keeps it off. `--change-path false` trains the ablation, Deviator without its change
path. The benchmark trainer takes the same options. The sweep (protocol in `sweep.py`'s docstring):

```bash
python sweep.py plan --sweep runs/sweeps/hood_v1 --trainer hood --trials 12 --keep 3 \
    --epochs 100 --screen-epochs 30 --seeds 42 43 44 -- --device cuda --time-subsample-stride 16
sbatch --array=0-47 --export=ALL,SWEEP_DIR=runs/sweeps/hood_v1,SWEEP_STAGE=screen sweep_delta.sbatch
python sweep.py promote --sweep runs/sweeps/hood_v1     # then submit the printed line (full)
python sweep.py finalize --sweep runs/sweeps/hood_v1    # then submit the printed line (seeds + ablation)
python sweep.py report --sweep runs/sweeps/hood_v1      # results.csv, summary.csv, summary.md
```

A run directory holds `config.json`, `splits.json`, `scalers.joblib`,
`prediction_times.npy`, `design_change_nodes.npz` and `design_change_detector.npz`
(Deviator), `mesh_graph_edges.npz` (MeshGraphNet), the best and last checkpoints,
train/validation/test histories, `metrics.json`, `local_edit_metrics.json` (+ plots,
`local_edit_runs.csv`), `time_windows.json`, and the same for the last epoch in
`last_checkpoint/`.

## Analyze

```bash
python evaluate_local_edits_hic.py runs/mesh_impact_history/<run>
python analyze_local_edits_run.py runs/mesh_impact_history/<run>
python compare_local_edit_runs.py <run_a> <run_b>
```

Earlier models (Temporal DeepONet, PointNet++, the 1704-run Euro-NCAP set, design
difference oracles, ...) and their scripts were removed on 2026-11-27; they are in git
history at commit `65a938f`.
