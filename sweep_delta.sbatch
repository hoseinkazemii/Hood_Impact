#!/bin/bash -l
#SBATCH --job-name=model_sweep
#SBATCH --account=bbqg-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=verbose,closest
#SBATCH --cpus-per-task=16
#SBATCH --mem=48g
#SBATCH --time=24:00:00
#SBATCH --output=model_sweep_%A_%a.out
#SBATCH --error=model_sweep_%A_%a.err

# One trial of the model sweep (sweep.py: Deviator and the baselines) per Slurm array task, on NCSA Delta.
# Plan the sweep on a login node first; it prints the exact submit line of each stage:
#   python sweep.py plan --sweep runs/sweeps/hood_v1 --trainer hood --trials 12 --keep 3 \
#       --epochs 100 --screen-epochs 30 --seeds 42 43 44 -- --device cuda --time-subsample-stride 16 \
#       --inp-dir Data/HoodImpact_LocalEdits/inp_files \
#       --impact-coords-path Data/HoodImpact_LocalEdits/manifest_local_edits.csv \
#       --acceleration-dir Data/HoodImpact_LocalEdits/output_history_acc
#   sbatch --array=0-47 --export=ALL,SWEEP_DIR=runs/sweeps/hood_v1,SWEEP_STAGE=screen sweep_delta.sbatch
# Then promote (screen -> full), finalize (full -> seeds, + the Deviator ablation) and report with sweep.py, submitting
# each printed line. A finished trial is skipped on resubmission; a failed one is retried and its
# folder kept as <trial>_attempt_<time>. `python sweep.py status --sweep DIR` lists what is left.
#
# Time: screen trials run --screen-epochs, so a shorter --time fits them (and backfills sooner):
#   sbatch --time=08:00:00 --array=... sweep_delta.sbatch
# Deviator took ~11 h for 100 epochs on the hood on an A40 (estimate); MeshGraphNet with 15
# steps and GeoTransolver with 6 layers are slower per epoch. A trial that times out is failed
# and ranked last; rerun it with a longer --time before promoting.
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
PROJECT_DIR=$PWD
: "${SWEEP_DIR:?Set SWEEP_DIR (the sweep directory) with --export=ALL,SWEEP_DIR=...,SWEEP_STAGE=...}"
: "${SWEEP_STAGE:?Set SWEEP_STAGE to screen, full or seeds}"
: "${SLURM_ARRAY_TASK_ID:?Submit as an array job: sbatch --array=...}"
module load "${HOOD_MESH_PYTORCH_MODULE:-python}"
MESH_VENV=${HOOD_MESH_VENV:-${PROJECT_DIR}/.venv-mesh-history-delta}
if [[ ! -r "${MESH_VENV}/bin/activate" ]]; then
    echo "ERROR: Delta environment not found: ${MESH_VENV}; run bash -l setup_mesh_impact_history_env_delta.sh" >&2
    exit 2
fi
# shellcheck disable=SC1090
source "${MESH_VENV}/bin/activate"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export WANDB_MODE=${WANDB_MODE:-online}

printf 'Node: %s | Commit: %s | Sweep: %s | Stage: %s | Task: %s\n' "$(hostname)" "$(git rev-parse HEAD)" \
    "${SWEEP_DIR}" "${SWEEP_STAGE}" "${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -u sweep.py run --sweep "${SWEEP_DIR}" --stage "${SWEEP_STAGE}" --index "${SLURM_ARRAY_TASK_ID}"
