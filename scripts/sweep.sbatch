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

# One trial of the model sweep (sweep.py: Deviator and the baselines) per Slurm array task, on
# NCSA Delta (A40, the defaults above) or DeltaAI (GH200: add --account=bbqg-dtai-gh
# --partition=ghx4; scripts/cluster_env.sh picks the module and venv by architecture).
# Plan the sweep on a login node of the cluster that runs it, with the sweep directory on
# /projects (homes are near quota); plan, promote, finalize and status print the exact submit
# line, with DeltaAI's account and partition when run on DeltaAI:
#   python sweep.py plan --sweep /projects/bbqg/$USER/sweeps/b3_v1 --trainer benchmark -- \
#       --device cuda --bundle /projects/bbqg/$USER/LocalEditBenchmarks/training_20261225/B3_bundle.npz
#   python sweep.py plan --sweep /projects/bbqg/$USER/sweeps/hood_v1 --trainer hood -- --device cuda \
#       --time-subsample-stride 16 --inp-dir Data/HoodImpact_LocalEdits/inp_files \
#       --manifest Data/HoodImpact_LocalEdits/manifest_local_edits.csv \
#       --acceleration-dir Data/HoodImpact_LocalEdits/output_history_acc \
#       --neighbor-cache-dir /projects/bbqg/$USER/neighbor_graphs_hood
#   sbatch --array=0-47 --export=ALL,SWEEP_DIR=/projects/...,SWEEP_STAGE=screen scripts/sweep.sbatch
# Then promote (screen -> full), finalize (full -> seeds, + the Deviator ablation) and report with
# sweep.py, submitting each printed line; optional: lower-lr, then rescreen, before promote and
# base-geometry after finalize (stage basegeo, the baselines given the base geometry).
# A finished trial is skipped on resubmission. A stopped one (time limit, node failure) is
# continued from its checkpoint when resubmitted: its folder is kept as <trial>_attempt_<time> and
# the new attempt resumes from it (or restarts, if it saved no epoch). `python sweep.py status
# --sweep DIR` lists what is left and prints the resubmit line.
#
# Time: scripts/time_steps.sbatch measures each model's step time on this cluster and prints a
# --time per stage. A shorter --time backfills sooner; a trial that runs out simply resumes.
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
: "${SWEEP_DIR:?Set SWEEP_DIR (the sweep directory) with --export=ALL,SWEEP_DIR=...,SWEEP_STAGE=...}"
: "${SWEEP_STAGE:?Set SWEEP_STAGE to screen, lowlr, rescreen, full, seeds or basegeo}"
: "${SLURM_ARRAY_TASK_ID:?Submit as an array job: sbatch --array=...}"
# shellcheck source=cluster_env.sh
source scripts/cluster_env.sh  # Delta or DeltaAI: module, venv, threads, WANDB_MODE (online)

printf 'Node: %s | Commit: %s | Sweep: %s | Stage: %s | Task: %s\n' "$(hostname)" "$(git rev-parse HEAD)" \
    "${SWEEP_DIR}" "${SWEEP_STAGE}" "${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -u sweep.py run --sweep "${SWEEP_DIR}" --stage "${SWEEP_STAGE}" --index "${SLURM_ARRAY_TASK_ID}"
