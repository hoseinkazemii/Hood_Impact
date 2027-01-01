# Deviator

Deviator is a neural surrogate that learns how a **local geometry edit** changes a simulated
response. It reads a design as an unordered set of mesh nodes and a load location, and predicts
the response curve. Its change path compares the design with a reference design and finds the
changed nodes from geometry alone (no node IDs). It then reads those nodes after every decoder
block. The literature baselines it is compared with (Transolver, GeoTransolver, MeshGraphNet) use
the same network with their own node encoder and no change path.

Problems:

- **Hood**: pedestrian head impact on a car hood (Abaqus/Explicit). 72 local edits of one hood
  (notches, deepenings, creases on the inner panel's beams). Input: the inner panel's nodes and
  the impact point. Output: the headform acceleration history (63 points over 25 ms).
- **B1 / B3 / B4**: a plate with bolt holes in tension, a heat sink with a heat source, and a
  beam under a pad load (Abaqus/Standard). 20,419 designs, 90,775 runs. Output: the main curve
  on 101 points.

## Installation

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # a CUDA build of PyTorch >= 2.8
pip install -r requirements.txt
```

On NCSA Delta, `bash -l scripts/setup_env_delta.sh` builds the environment once; on DeltaAI
(GH200, aarch64), `bash -l scripts/setup_env_deltaai.sh`. The launchers pick the right one.

## Repository layout

```
deviator/
  models/
    network.py            SharedNetwork: node encoder -> FiLM load-conditioned pooling into latent
                          tokens (the only place the load enters) -> latent self-attention ->
                          decoder of Fourier time queries with temporal self-attention
    deviator.py           Deviator: neighborhood-attention node encoder + the change path
                          (change tokens: anchor on the reference, offset to the design)
    change_detection.py   DesignChangeDetector: changed nodes of a design against the reference
    neighborhood.py       neighborhood attention and the kNN graph cache
    transolver.py, geotransolver.py, meshgraphnet.py, layers.py
                          baselines ported from NVIDIA PhysicsNeMo 2.3.0
    baselines.py          baseline options and the node-encoder wrapper
  data/
    dataset.py            scalers, the curve dataset and batching (shared by all problems)
    hood.py               the hood local-edit dataset
    benchmarks.py         the B1/B3/B4 training bundles
    abaqus.py             Abaqus deck parser (numpy only)
  metrics/
    scores.py             the score formulas and names, shared by the hood and the benchmarks
    hic.py                HIC15
    hood.py               the hood's scores against design 6, with baselines
    benchmarks.py         the benchmarks' scores against the base design, with baselines and sibling sweeps
  training.py             Trainer, Evaluator, checkpoints
  inference.py            Predictor: load a run, predict a new design
  utils.py                JSON, logging, W&B
train_hood.py             train / evaluate on the hood (also --preflight)
train_benchmark.py        train / evaluate on one benchmark
sweep.py                  equal-budget hyperparameter sweep of every model
evaluate_hic.py           HIC15 results of a hood run
evaluate_change_detection.py   accuracy of the change-node detector (hood, B1, B3, B4)
scripts/                  Delta/DeltaAI launchers (train_hood, sweep, time_steps), environment setup
data_generation/          how both datasets were generated (see data_generation/README.md)
tests/                    python -m pytest tests
```

## Data

**Hood** (`Data/HoodImpact_LocalEdits/`): `manifest_local_edits.csv`, `output_history_acc/`
(SAE-1000 filtered acceleration curves), `design_changes/<design>_changed_nodes.csv` (each edit as
dz of design 6's nodes; used only to build the meshes) and one design-6 deck in `inp_files/`.

- Each edited design is simulated at its 16 nearest impact locations and 2 mirror twins,
  1,296 runs in total.
- Design 6, the unedited base, is simulated at all 142 locations. Its curves are the reference
  the edit effects are measured from. They are never a network input, and design 6 is not
  trained on by default (`--train-on-base-design true` adds it).
- Designs are held out whole: test N54, validation N55, training the other 70 (1,260 runs).
- A run of design Nn at location L has sample number `142 n + L`.

**Benchmarks**: one bundle per benchmark, `<root>/training/<B>_bundle.npz`, built by
`data_generation/benchmarks/bundle.py`. The splits come from the campaign plan:
- train, validation and test;
- `ood_combo` (3 features), `ood_extent` (sizes past the training ranges) and `siblings`
  (size sweeps), which are evaluation sets only.

## Training

```bash
python train_hood.py --preflight --device cuda          # check data, split and one GPU step
python train_hood.py --device cuda                      # Deviator, test N54, validation N55
python train_hood.py --device cuda --change-path false  # ablation: Deviator without its change path
python train_hood.py --device cuda --model transolver --model-options '{"n_layers": 4}'
python train_hood.py --resume-from runs/hood/<run> --output-dir runs/hood/<run>_resumed

python train_benchmark.py --bundle <root>/training/B4_bundle.npz --device cuda
python train_benchmark.py --resume-from runs/benchmarks/<run> --output-dir runs/benchmarks/<run>_resumed
```

The benchmarks train on the hood's budget: an epoch is 1,260 training runs (the hood's
training runs per epoch) read from a seeded stream of shuffles, so every problem gets the same
optimizer steps and cosine schedule and still sees every training run (B1 about 15 times, B3
3.4, B4 4.8 in 100 epochs). The per-epoch validation loss uses 512 fixed validation runs (the
same for every seed); the final scores use every run. `--train-runs-per-epoch 0 --val-runs 0`
trains full passes instead.

On Delta: `sbatch scripts/train_hood.sbatch` (variables in the script's header). The default
model is Deviator with width 128, 256 latent tokens, 2 neighborhood-attention layers
(k = 256), Fourier time features (6 frequencies, 20-640 Hz), 100 epochs, batch 8, AdamW
(lr 3e-4, weight decay 1e-5) with a cosine schedule, and plain MSE on the standardized
response. The best checkpoint is chosen by validation loss.

Every model gets the load location the same way, through the shared pooling FiLM only.
A baseline's options go in `--model-options` (JSON, PhysicsNeMo's names); Deviator's own
options are refused for a baseline.

The baselines read the design's mesh only; the main comparison gives them no change information.
A side experiment (`--base-geometry true`, baselines only) also gives them each node's
displacement from the base design, as three more node features.

A run directory (`runs/hood/<timestamp>` by default) holds `config.json`, `splits.json`,
`scalers.joblib`, `prediction_times.npy`, `best_model.pt`, `last_model.pt`,
`training_history.json`, the change-node table and detector (Deviator), and per checkpoint
(the best one in the run directory, the last one in `last_checkpoint/`): `metrics.json`, every
run's true and predicted curve (`{train,validation,test}_acceleration_histories.csv`), and the
edit-effect scores (`local_edit_metrics.json`, `local_edit_runs.csv`). The benchmark trainer
writes `benchmark_metrics.json` and `predictions.npz` instead.

Prediction for a new design (detected against the reference on first use):

```python
from deviator.inference import Predictor
predictor = Predictor.from_run("runs/hood/<run>", device="cuda")
curve = predictor.predict(mesh_xyz, load_xy, cells=cells)   # mesh in mm, (N, 3); cells as node rows
```

## Hyperparameter sweep

Each model is tuned with the same budget: seeded random search, one round of successive
halving on validation loss, then the selected configuration on 3 seeds, plus the Deviator
ablation. The test split is read only by `report`.

```bash
SWEEP=/projects/bbqg/$USER/sweeps/hood_v1                # on /projects: homes are near quota
python sweep.py plan --sweep $SWEEP --trainer hood --trials 12 --keep 3 \
    --epochs 100 --screen-epochs 30 --seeds 42 43 44 -- --device cuda
sbatch --array=0-47 --export=ALL,SWEEP_DIR=$SWEEP,SWEEP_STAGE=screen scripts/sweep.sbatch
python sweep.py lower-lr --sweep $SWEEP     # optional: submit the printed line (lowlr stage)
python sweep.py rescreen --sweep $SWEEP     # optional, after lowlr: submit the line if it prints one
python sweep.py promote  --sweep $SWEEP     # submit the printed line (full stage)
python sweep.py finalize --sweep $SWEEP     # submit the printed line (seeds + ablation)
python sweep.py base-geometry --sweep $SWEEP  # optional: submit the printed line (basegeo stage)
python sweep.py report   --sweep $SWEEP     # results.csv, summary.csv, summary.md
```

- `lower-lr` repeats every model's best screen configuration at learning rates below the sampled
  range; these trials then compete in `promote`.
- `rescreen` applies one rule to every model: if its best trial is a `lower-lr` one, its other screen
  configurations are run again at that learning rate and compete in `promote` too.
- `base-geometry` is the side experiment: each baseline's selected configuration, not tuned again,
  on every seed with `--base-geometry true`. It never changes the selection or `summary.*`;
  `report` writes it to `base_geometry.md` / `.csv`.

Run `plan`, `promote`, `finalize` and `status` on the cluster that trains: on DeltaAI the
printed sbatch lines carry `--account=bbqg-dtai-gh --partition=ghx4`. A trial stopped by the
time limit continues from its last checkpoint when its line is resubmitted (`status` prints it).
`scripts/time_steps.sbatch` times every planned model on the cluster's GPU and prints the
sweep's GPU-hours and a `--time` per stage.

## Evaluation

```bash
python evaluate_hic.py runs/hood/<run>                  # HIC15: model vs simulation and baselines
python evaluate_change_detection.py --workers 16        # change-node detector on hood, B1, B3, B4
```

The hood and the benchmarks are scored with the same formulas, names and layout
(`deviator/metrics/scores.py`): per split `curve` (RMSE, MAE, R2, relative L2), `headline`
(HIC15 for the hood, the curve's last value for the benchmarks), `effect` (effect R2 =
1 - Σ(p - d)² / Σd² of the predicted against the true effect, both against the base design's
true curve; the headline's change from the base: R2, MAE in percentage points, slope), and
`baselines` scored the same way: copy the base (effect 0), the sibling copy and location mean
(hood), the nearest training design (benchmarks), each beside the model on its runs.

## Tests

```bash
python -m pytest tests
```
