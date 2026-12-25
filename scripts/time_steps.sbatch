#!/bin/bash -l
#SBATCH --job-name=time_steps
#SBATCH --account=bbqg-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=verbose,closest
#SBATCH --cpus-per-task=16
#SBATCH --mem=64g
#SBATCH --time=02:00:00
#SBATCH --output=time_steps_%j.out
#SBATCH --error=time_steps_%j.err

# Time the sweep's models on one GPU of this cluster (scripts/time_steps.py) and print the sweep's
# GPU-hours and a --time per stage. Submit from the repository root on a login node:
#   Delta (A40):     sbatch --export=ALL,TRAINER=benchmark,BUNDLE=/projects/.../B3_bundle.npz scripts/time_steps.sbatch
#                    sbatch --export=ALL,TRAINER=hood,NEIGHBOR_CACHE_DIR=/projects/bbqg/$USER/neighbor_graphs_hood \
#                        scripts/time_steps.sbatch
#   DeltaAI (GH200): sbatch --account=bbqg-dtai-gh --partition=ghx4 \
#                        --export=ALL,TRAINER=benchmark,BUNDLE=/projects/.../B1_bundle.npz scripts/time_steps.sbatch
#
# Variables:
#   TRAINER    benchmark or hood (required)
#   BUNDLE     the benchmark's bundle (TRAINER=benchmark)
#   CONFIGS    planned (default: every distinct architecture the sweep's plan draws) or defaults
#              (one per model, a few minutes)
#   SWEEP      time this planned sweep's screen trials instead (its epochs and trial counts)
#   NEIGHBOR_CACHE_DIR  the hood's kNN graphs (built once, then the sweep reuses them)
#   CHARGE     allocation units per GPU-hour (default: 0.5 on Delta, i.e. an A40; 1 on DeltaAI)
#   OUT        the measurements (default runs/timing/<host>_<trainer>_<stamp>.jsonl)
# The hood is timed with train_hood.py's defaults (Data/HoodImpact_LocalEdits). Every
# configuration runs the trainer's own setup and is written to OUT as soon as it is measured,
# so a job cut short still leaves its measurements.
set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
: "${TRAINER:?Set TRAINER to benchmark or hood with --export=ALL,TRAINER=...}"
# shellcheck source=cluster_env.sh
source scripts/cluster_env.sh  # Delta or DeltaAI: module, venv, threads

ARGS=(--trainer "${TRAINER}" --configs "${CONFIGS:-planned}")
[[ -n "${SWEEP:-}" ]] && ARGS+=(--sweep "${SWEEP}")
if [[ -n "${CHARGE:-}" ]]; then
    ARGS+=(--charge "${CHARGE}")
elif [[ "${CLUSTER}" == delta ]]; then
    ARGS+=(--charge 0.5)
fi
[[ -n "${OUT:-}" ]] && ARGS+=(--out "${OUT}")
TRAINER_ARGS=(--device cuda)
if [[ "${TRAINER}" == benchmark ]]; then
    : "${BUNDLE:?Set BUNDLE to the benchmark bundle, <B>_bundle.npz}"
    TRAINER_ARGS+=(--bundle "${BUNDLE}")
fi
if [[ "${TRAINER}" == hood && -n "${NEIGHBOR_CACHE_DIR:-}" ]]; then
    TRAINER_ARGS+=(--neighbor-cache-dir "${NEIGHBOR_CACHE_DIR}")
fi

printf 'Node: %s | Cluster: %s | Commit: %s\n' "$(hostname)" "${CLUSTER}" "$(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -u scripts/time_steps.py "${ARGS[@]}" -- "${TRAINER_ARGS[@]}"
