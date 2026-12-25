#!/bin/bash -l
# Run once on an NCSA DeltaAI login node (aarch64, Grace Hopper GH200):
#   bash -l scripts/setup_env_deltaai.sh
#
# DeltaAI's CUDA PyTorch comes from its module python/miniforge3_pytorch/2.10.0 (the same
# torch version as Delta's venv, scripts/setup_env_delta.sh). The venv sees the module's
# packages (--system-site-packages) and adds requirements.txt on top, so it stays small
# (no second torch). The default venv is the one the November DeltaAI runs used; this
# refreshes it. scripts/sweep.sbatch, scripts/time_steps.sbatch and scripts/train_hood.sbatch
# pick this module and venv on aarch64 by themselves.
#
# W&B: the November DeltaAI runs logged online from this home, so `wandb login` is usually
# done already; check with: source <venv>/bin/activate && wandb status
set -eo pipefail

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTORCH_MODULE=${HOOD_MESH_PYTORCH_MODULE:-python/miniforge3_pytorch/2.10.0}
MESH_VENV=${HOOD_MESH_VENV:-${PROJECT_DIR}/.venv-mesh-history}

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "ERROR: This is the DeltaAI (aarch64) setup; on Delta (x86_64) run scripts/setup_env_delta.sh." >&2
    exit 2
fi
if ! type module >/dev/null 2>&1; then
    echo "ERROR: Run this setup in a DeltaAI login shell (bash -l) with the module command available." >&2
    exit 2
fi
module load "${PYTORCH_MODULE}"
python3 - <<'PY'
import sys
import torch
if sys.version_info < (3, 10):
    raise SystemExit(f"Python >= 3.10 is required; the module gives {sys.version.split()[0]}")
if torch.version.cuda is None:
    raise SystemExit("The module's PyTorch is a CPU build; pick another with HOOD_MESH_PYTORCH_MODULE")
print("Module PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, "| Python:", sys.version.split()[0])
PY

python3 -m venv --system-site-packages "${MESH_VENV}"
# shellcheck disable=SC1090
source "${MESH_VENV}/bin/activate"
python -m pip install --upgrade pip
# torch is already satisfied by the module, so pip keeps it and installs only what is missing.
python -m pip install -r "${PROJECT_DIR}/requirements.txt"

cd "${PROJECT_DIR}"
python - <<'PY'
import platform
import sys
import torch
import wandb
import google.protobuf
import pyvista
import train_benchmark
import train_hood

if torch.version.cuda is None:
    raise SystemExit("The venv resolves a CPU PyTorch; the module's CUDA build must come first")
print("Environment:", sys.executable)
print("Architecture:", platform.machine())
print("PyTorch:", torch.__version__, "| CUDA build:", torch.version.cuda, "| W&B:", wandb.__version__,
      "| Protobuf:", google.protobuf.__version__, "| PyVista:", pyvista.__version__)
PY

printf 'Environment ready: %s\n' "${MESH_VENV}"
printf 'If W&B is not logged in yet (once): source %q && wandb login\n' "${MESH_VENV}/bin/activate"
