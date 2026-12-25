#!/bin/bash -l
#SBATCH --job-name=train_hood
#SBATCH --account=bbqg-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=verbose,closest
#SBATCH --cpus-per-task=16
#SBATCH --mem=32g
#SBATCH --time=24:00:00
#SBATCH --output=train_hood_%j.out
#SBATCH --error=train_hood_%j.err

# Train one model on the hood local-edit dataset (train_hood.py) on NCSA Delta or DeltaAI. Submit
# from the repository root on a login node (DeltaAI: add --account=bbqg-dtai-gh --partition=ghx4):
#   sbatch scripts/train_hood.sbatch                                         # Deviator, the defaults
#   sbatch --export=ALL,MODEL=transolver scripts/train_hood.sbatch           # a baseline
#   sbatch --export=ALL,SEED=43,TRAIN_ON_BASE=true scripts/train_hood.sbatch
#   sbatch --export=ALL,RESUME_FROM=runs/hood/<run> scripts/train_hood.sbatch  # continue a timed-out run
#
# Variables (all optional):
#   HOOD_DATA_ROOT  the dataset (default Data/HoodImpact_LocalEdits: manifest, output_history_acc/,
#                   design_changes/ and one design-6 deck in inp_files/)
#   MODEL           deviator (default), transolver, geotransolver or meshgraphnet
#   MODEL_OPTIONS   a baseline's options as JSON, e.g. '{"n_layers": 4}'
#   CHANGE_PATH     false trains Deviator without its change path (the ablation)
#   TEST_DESIGN, VAL_DESIGN   held-out designs (default 54 and 55)
#   TRAIN_ON_BASE   true also trains on design 6's 142 runs (default false)
#   SEED            default 42
#   RESUME_FROM     a run directory; its split and settings are kept
#   RUNS_ROOT       where runs/hood/<run> goes (default the repository's runs/; homes are near
#                   quota, so e.g. /projects/bbqg/$USER/runs)
#   NEIGHBOR_CACHE_DIR  Deviator's kNN graphs (default neighbor_graphs beside inp_files)
#   WANDB_PROJECT   W&B project (default deviator, set in deviator/utils.py)
# Every other setting is train_hood.py's default (the model of run 24537698).
#
# The job first runs train_hood.py --preflight with the same arguments (files, split, change
# nodes and one CUDA forward/backward), then trains. Results: runs/hood/<stamp>_<job>_<model>/
# (train_hood.py lists the files). A first Deviator job builds the 72 kNN graphs (~1 s each,
# Data/HoodImpact_LocalEdits/neighbor_graphs); later jobs load them. ~11 h on an A40 (estimate).
#
# One-time setup: bash -l scripts/setup_env_delta.sh (Delta) or scripts/setup_env_deltaai.sh
# (DeltaAI), then `wandb login` in that venv.
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
PROJECT_DIR=$PWD
if [[ ! -f "${PROJECT_DIR}/train_hood.py" ]]; then
    echo "ERROR: submit from the repository root (no train_hood.py in ${PROJECT_DIR})" >&2
    exit 2
fi
# shellcheck source=cluster_env.sh
source scripts/cluster_env.sh  # Delta or DeltaAI: module, venv, threads, WANDB_MODE (online)

DATA_ROOT=${HOOD_DATA_ROOT:-${PROJECT_DIR}/Data/HoodImpact_LocalEdits}
MODEL=${MODEL:-deviator}
TEST_DESIGN=${TEST_DESIGN:-54}
VAL_DESIGN=${VAL_DESIGN:-55}
TRAIN_ON_BASE=${TRAIN_ON_BASE:-false}
SEED=${SEED:-42}
JOB_ID=${SLURM_JOB_ID:-local}
VARIANT=${MODEL}
[[ "${CHANGE_PATH:-true}" == false ]] && VARIANT+=_ablation
[[ "${TRAIN_ON_BASE}" == true ]] && VARIANT+=_base
[[ "${SEED}" != 42 ]] && VARIANT+=_s${SEED}
[[ -n "${RESUME_FROM:-}" ]] && VARIANT=resumed  # a resume keeps the saved run's settings
OUTPUT_DIR=${RUNS_ROOT:-${PROJECT_DIR}/runs}/hood/$(date +%Y%m%d_%H%M%S)_${JOB_ID}_${VARIANT}

ARGS=(--device cuda --output-dir "${OUTPUT_DIR}" --run-name "hood_${VARIANT}_${JOB_ID}"
      --wandb-mode "${WANDB_MODE}")
[[ -n "${WANDB_ENTITY:-}" ]] && ARGS+=(--wandb-entity "${WANDB_ENTITY}")
[[ -n "${NEIGHBOR_CACHE_DIR:-}" ]] && ARGS+=(--neighbor-cache-dir "${NEIGHBOR_CACHE_DIR}")
if [[ -n "${RESUME_FROM:-}" ]]; then
    ARGS+=(--resume-from "${RESUME_FROM}")
else
    ARGS+=(--inp-dir "${DATA_ROOT}/inp_files" --manifest "${DATA_ROOT}/manifest_local_edits.csv"
           --acceleration-dir "${DATA_ROOT}/output_history_acc"
           --test-designs "${TEST_DESIGN}" --val-designs "${VAL_DESIGN}"
           --train-on-base-design "${TRAIN_ON_BASE}" --seed "${SEED}" --model "${MODEL}")
    [[ -n "${MODEL_OPTIONS:-}" ]] && ARGS+=(--model-options "${MODEL_OPTIONS}")
    [[ -n "${CHANGE_PATH:-}" ]] && ARGS+=(--change-path "${CHANGE_PATH}")
fi

printf 'Node: %s | Python: %s\nCommit: %s\nDataset: %s\nOutput: %s\n' "$(hostname)" "$(command -v python)" \
    "$(git rev-parse HEAD)" "${DATA_ROOT}" "${OUTPUT_DIR}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
# One Python process at a time in Slurm's batch step (an extra srun step failed in job 3139891).
python -u train_hood.py --preflight "${ARGS[@]}"
printf 'Training command:'
printf ' %q' python -u train_hood.py "${ARGS[@]}"
printf '\n'
python -u train_hood.py "${ARGS[@]}"
printf 'Finished: %s\n' "${OUTPUT_DIR}"
