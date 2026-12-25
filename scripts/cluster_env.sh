# Sourced by the Slurm launchers (sweep.sbatch, time_steps.sbatch, train_hood.sbatch) from the
# repository root: loads this cluster's PyTorch module and activates its venv.
#   Delta   (x86_64,  A40/A100/H200): module python + .venv-mesh-history-delta (scripts/setup_env_delta.sh)
#   DeltaAI (aarch64, GH200):         module python/miniforge3_pytorch/2.10.0 + .venv-mesh-history
#                                     (scripts/setup_env_deltaai.sh)
# HOOD_MESH_PYTORCH_MODULE and HOOD_MESH_VENV override either.
case "$(uname -m)" in
    x86_64)
        CLUSTER=delta
        DEFAULT_MODULE=python
        DEFAULT_VENV=.venv-mesh-history-delta
        SETUP_SCRIPT=scripts/setup_env_delta.sh ;;
    aarch64)
        CLUSTER=deltaai
        DEFAULT_MODULE=python/miniforge3_pytorch/2.10.0
        DEFAULT_VENV=.venv-mesh-history
        SETUP_SCRIPT=scripts/setup_env_deltaai.sh ;;
    *)
        echo "ERROR: unknown architecture $(uname -m); expected Delta (x86_64) or DeltaAI (aarch64)" >&2
        exit 2 ;;
esac
module load "${HOOD_MESH_PYTORCH_MODULE:-${DEFAULT_MODULE}}"
MESH_VENV=${HOOD_MESH_VENV:-${PWD}/${DEFAULT_VENV}}
if [[ ! -r "${MESH_VENV}/bin/activate" ]]; then
    echo "ERROR: ${CLUSTER} environment not found: ${MESH_VENV}; run bash -l ${SETUP_SCRIPT}" >&2
    exit 2
fi
# shellcheck disable=SC1090
source "${MESH_VENV}/bin/activate"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${HOOD_MESH_THREADS:-8} MKL_NUM_THREADS=${HOOD_MESH_THREADS:-8}
export WANDB_MODE=${WANDB_MODE:-online}
