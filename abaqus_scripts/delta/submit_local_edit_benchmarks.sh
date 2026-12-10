#!/bin/bash
# Check the Delta setup, then submit the local-edit benchmark campaign as a job array.
# Run on a login node, from anywhere:
#     bash abaqus_scripts/delta/submit_local_edit_benchmarks.sh            # 6 tasks of 48 h, one at a time
#     TASKS=8 bash abaqus_scripts/delta/submit_local_edit_benchmarks.sh    # more slack
#     CHECK_ONLY=1 bash abaqus_scripts/delta/submit_local_edit_benchmarks.sh
# Same settings as the job (LEB_DATA, LEB_ABAQUS_DIR, LEB_CONDA_ENV, LEB_LICENSE); they are
# passed on to the job. The campaign needs ~3.7 days of license time at the laptop's speed
# (Delta may be slower), so 6 tasks leave room; the task that finishes the last run cancels
# the rest. Resubmitting later is safe: finished runs are never solved again.
set -u
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$CODE_DIR" || exit 1
TASKS="${TASKS:-6}"
DATA="${LEB_DATA:-/projects/bbqg/$USER/LocalEditBenchmarks}"
ABAQUS_DIR="${LEB_ABAQUS_DIR:-/scratch/bbqg/hkazemi/software/DassaultSystemes/SIMULIA/Commands}"
ENV_NAME="${LEB_CONDA_ENV:-hood_impact}"
LICENSE="${LEB_LICENSE:-27000@130.126.241.64}"
NEED_GB=150
fail=0
ok()   { echo "  ok    $*"; }
bad()  { echo "  FAIL  $*"; fail=1; }
warn() { echo "  warn  $*"; }

echo "Code directory: $CODE_DIR"
echo "Data folder:    $DATA"
echo "Checks:"
for f in benchmarks/local_edit/campaign.py benchmarks/local_edit/run_campaign.py \
         benchmarks/local_edit/campaign_report.py benchmarks/local_edit/extract_odb.py \
         benchmarks/local_edit/meshes/B1_plate_base_mesh.npz benchmarks/local_edit/campaign_plan/manifest.csv \
         benchmarks/local_edit/campaign_plan/designs_B1.jsonl benchmarks/local_edit/campaign_plan/designs_B3.jsonl \
         benchmarks/local_edit/campaign_plan/designs_B4.jsonl benchmarks/local_edit/campaign_plan/reference_gateA.json \
         abaqus_scripts/delta/local_edit_benchmarks.sbatch; do
    [ -f "$f" ] || bad "missing $f (unpack local_edit_benchmarks_delta.tar.gz here)"
done
[ "$fail" = 0 ] && ok "campaign files present ($(($(wc -l < benchmarks/local_edit/campaign_plan/manifest.csv) - 1)) runs in the manifest)"
if grep -q $'\r' abaqus_scripts/delta/local_edit_benchmarks.sbatch; then
    bad "the job script has Windows line endings (fix: sed -i 's/\r$//' abaqus_scripts/delta/*.sbatch abaqus_scripts/delta/*.sh)"
fi

source /sw/external/python/anaconda3_cpu/etc/profile.d/conda.sh 2>/dev/null
if conda activate "$ENV_NAME" 2>/dev/null; then
    if out=$(python - <<'EOF' 2>&1
import sys
assert sys.version_info >= (3, 8), f"python {sys.version.split()[0]} < 3.8"
import numpy, scipy, scipy.sparse.linalg  # noqa: F401
sys.path.insert(0, "benchmarks/local_edit")
import campaign
for key in campaign.BENCHMARKS:
    campaign.family(key)
print(f"python {sys.version.split()[0]}, numpy {numpy.__version__}, scipy {scipy.__version__}; families load")
EOF
    ); then ok "conda env $ENV_NAME: $out"; else bad "conda env $ENV_NAME: $out"; fi
else
    bad "conda activate $ENV_NAME failed (or set LEB_CONDA_ENV)"
fi

if [ -x "$ABAQUS_DIR/abaqus" ]; then
    ok "abaqus at $ABAQUS_DIR"
else
    bad "no abaqus command in $ABAQUS_DIR (set LEB_ABAQUS_DIR)"
fi

PORT="${LICENSE%@*}"; HOST="${LICENSE#*@}"
if timeout 10 bash -c "</dev/tcp/$HOST/$PORT" 2>/dev/null; then
    ok "license server $LICENSE answers"
else
    bad "license server $LICENSE does not answer from this node (is CEE-MEIDANI-03 up?)"
fi

if mkdir -p "$DATA" 2>/dev/null && [ -w "$DATA" ]; then
    FREE_GB=$(df -BG --output=avail "$DATA" 2>/dev/null | tail -n 1 | tr -dc '0-9')
    if [ -n "$FREE_GB" ] && [ "$FREE_GB" -lt "$NEED_GB" ]; then
        bad "$DATA has ${FREE_GB} GB free; the dataset needs ~130 GB (set LEB_DATA to a bigger space)"
    else
        ok "$DATA writable, ${FREE_GB:-?} GB free (needs ~130 GB; check your project quota: quota -s)"
    fi
else
    bad "cannot write $DATA (set LEB_DATA)"
fi

QUEUED=$(squeue -h -u "$USER" -n local_edit_bench -o "%A %T" 2>/dev/null)
if [ -n "$QUEUED" ]; then
    bad "local_edit_bench jobs already queued or running: $(echo "$QUEUED" | tr '\n' ';') (scancel -u $USER -n local_edit_bench first)"
fi

if [ "$fail" != 0 ]; then
    echo "Not submitted: fix the FAIL lines above."
    exit 1
fi
if [ "${CHECK_ONLY:-0}" = "1" ]; then
    echo "All checks passed (CHECK_ONLY=1: not submitted)."
    exit 0
fi
JOB=$(sbatch --parsable --array=1-"$TASKS"%1 \
      --export=ALL,LEB_DATA="$DATA",LEB_ABAQUS_DIR="$ABAQUS_DIR",LEB_CONDA_ENV="$ENV_NAME",LEB_LICENSE="$LICENSE" \
      abaqus_scripts/delta/local_edit_benchmarks.sbatch) || { echo "sbatch failed"; exit 1; }
echo "Submitted job array $JOB ($TASKS tasks of 48 h, one at a time)."
echo "Monitor:"
echo "  squeue -u $USER -n local_edit_bench"
echo "  tail -f local_edit_bench_<jobid>.out           (in $(pwd))"
echo "  cat $DATA/job_logs/status.txt $DATA/job_logs/progress.txt"
echo "  cat $DATA/qa/report.txt                       (after each task; or run campaign_report.py yourself)"
echo "Stop:  scancel $JOB    (resubmit this script later to continue)"
