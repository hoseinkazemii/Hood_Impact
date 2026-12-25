#!/bin/bash
# Local-edit benchmark dataset: B1 plate (holes), B3 heat sink (fins), B4 beam (notches,
# haunches). 20,419 designs, 90,775 Abaqus/Standard single-core
# solves. Plan: data_generation/benchmarks/plan (campaign.py); everything about it:
# data_generation/README.md.
#
# Submit with the checks first (login node, from the Code directory):
#     bash data_generation/benchmarks/submit_delta.sh
# which runs:  sbatch --array=1-6%1 data_generation/benchmarks/delta.sbatch
#
# What every task does:
#   1. builds the design meshes that are missing (campaign.py prepare; the first task builds
#      all 20,419, ~30-60 min) and checks each against the plan's checksum
#   2. solves what is left in the manifest's order (solve.py; the 21 base runs first): 13 single-core solves
#      at once = 65 FlexNet tokens, 24 lanes so the ODB extraction (no license) overlaps the
#      solves; no run starts in the last 20 min before the walltime, so none is cut half-way
#   3. writes the quality report: $DATA/qa/report.txt
# Finished runs are never solved again, so every task continues where the last one stopped.
# The task that finishes the last run cancels the array's pending tasks; a task that finishes
# no run, or that stops on a license outage or 20 failed runs in a row, cancels them too.
#
# Settings (environment, e.g. sbatch --export=ALL,LEB_DATA=/path ...):
#   LEB_DATA        data folder (default /projects/bbqg/$USER/LocalEditBenchmarks, ~130 GB)
#   LEB_LANES       runs in progress at once (24)        LEB_TOKENS  FlexNet tokens to use (65)
#   LEB_ABAQUS_DIR  folder of the abaqus command         LEB_CONDA_ENV  conda env (hood_impact)
#
# Monitor:  squeue -u $USER -n local_edit_bench ; tail -f local_edit_bench_<jobid>.out
#           cat $DATA/job_logs/status.txt $DATA/job_logs/progress.txt ; cat $DATA/qa/report.txt
# Stop:     scancel -u $USER -n local_edit_bench      (resubmit later: it continues)
#
#SBATCH -A bbqg-delta-cpu
#SBATCH -p cpu
#SBATCH -J local_edit_bench
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64g
#SBATCH -t 48:00:00
#SBATCH -o local_edit_bench_%j.out
set -u

SELF="data_generation/benchmarks/delta.sbatch"
# Slurm runs a spooled copy of this script, so read its submitted path from Slurm.
SCRIPT_PATH=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p' | head -n 1)
case "$SCRIPT_PATH" in /*) ;; ?*) SCRIPT_PATH="$SLURM_SUBMIT_DIR/$SCRIPT_PATH" ;; esac
case "$SCRIPT_PATH" in
    */"$SELF") ROOT="${SCRIPT_PATH%/"$SELF"}" ;;
    *) ROOT="$SLURM_SUBMIT_DIR" ;;
esac
CODE="$ROOT/data_generation/benchmarks"
DATA="${LEB_DATA:-/projects/bbqg/$USER/LocalEditBenchmarks}"
LANES="${LEB_LANES:-24}"
TOKENS="${LEB_TOKENS:-65}"
ABAQUS_DIR="${LEB_ABAQUS_DIR:-/scratch/bbqg/hkazemi/software/DassaultSystemes/SIMULIA/Commands}"
ARRAY_ID="${SLURM_ARRAY_JOB_ID:-}"
WORKERS="${SLURM_CPUS_PER_TASK:-32}"
[ "$WORKERS" -gt 24 ] && WORKERS=24   # B1 morphs take ~0.5 GB each
SCRATCH="${TMPDIR:-/tmp}/local_edit_bench_$SLURM_JOB_ID"
LOGDIR="$DATA/job_logs"
OUTFILE="$SLURM_SUBMIT_DIR/local_edit_bench_${SLURM_JOB_ID}.out"
umask 002
mkdir -p "$LOGDIR" "$SCRATCH" || { echo "ERROR: cannot create $LOGDIR or $SCRATCH"; exit 1; }

status() { echo "$(date '+%F %T') job $SLURM_JOB_ID${ARRAY_ID:+ (array $ARRAY_ID task ${SLURM_ARRAY_TASK_ID:-?})}: $*" | tee -a "$LOGDIR/status.txt"; }
stop_chain() {   # cancel the array's pending tasks
    [ -n "$ARRAY_ID" ] && scancel --state=PENDING "$ARRAY_ID" && status "cancelled the pending tasks of job array $ARRAY_ID"
    return 0
}
sync_logs() { cp -f "$OUTFILE" "$LOGDIR/" 2>/dev/null; return 0; }
SYNC_PID=""
trap 'kill $SYNC_PID 2>/dev/null; sync_logs; rm -rf "$SCRATCH"' EXIT
( while sleep 600; do sync_logs; done ) &
SYNC_PID=$!

echo "=== node $(hostname), $(date), job $SLURM_JOB_ID; Code $ROOT; data $DATA ==="
status "started on $(hostname); Code $ROOT; data $DATA; log $OUTFILE"
for f in "$CODE/campaign.py" "$CODE/solve.py" "$CODE/plan/manifest.csv" "$CODE/meshes/B1_plate_base_mesh.npz"; do
    [ -f "$f" ] || { status "ERROR: missing $f (unpack local_edit_benchmarks_delta.tar.gz in the Code dir)"; stop_chain; exit 1; }
done
# two of these jobs at once would need 2 x 65 license tokens
OTHERS=$(squeue -h -u "$USER" -n local_edit_bench -t RUNNING -o %A 2>/dev/null | grep -vx "$SLURM_JOB_ID" | tr '\n' ' ')
if [ -n "${OTHERS// /}" ]; then
    status "STOP: another local_edit_bench job is running ($OTHERS); only one may run at a time (license)"
    exit 1
fi

export ABAQUSLM_LICENSE_FILE="${LEB_LICENSE:-27000@130.126.241.64}"
export PATH="$ABAQUS_DIR:$PATH"
source /sw/external/python/anaconda3_cpu/etc/profile.d/conda.sh
conda activate "${LEB_CONDA_ENV:-hood_impact}" || { status "ERROR: conda activate ${LEB_CONDA_ENV:-hood_impact} failed"; stop_chain; exit 1; }
command -v abaqus >/dev/null || { status "ERROR: no abaqus command in $ABAQUS_DIR"; stop_chain; exit 1; }
cd "$CODE" || exit 1

# this job's end: lanes start no run that could not finish by then
DEADLINE="${SLURM_JOB_END_TIME:-}"
if [ -z "$DEADLINE" ]; then
    END_STR=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null)
    case "$END_STR" in 20[0-9][0-9]-*) DEADLINE=$(date -d "$END_STR" +%s 2>/dev/null) || DEADLINE="" ;; esac
fi
case "$DEADLINE" in *[!0-9]*|"") DEADLINE=0 ;; esac

count_finished() { python -u solve.py --root "$DATA" --count 2>/dev/null | tail -n 1; }

echo "=== storage ==="
df -h "$DATA" "$SCRATCH" 2>/dev/null || true
quota -s 2>/dev/null | head -n 8 || true

status "building the design meshes that are missing ($WORKERS workers)"
if ! python -u campaign.py prepare --root "$DATA" --plan "$CODE/plan" --workers "$WORKERS"; then
    status "ERROR: building the designs failed ($DATA/prepare_failures.json)"; stop_chain; exit 1
fi
read -r DONE_START TOTAL <<< "$(count_finished)"
status "designs ready; $DONE_START of $TOTAL runs finished before this job"
if [ "${DONE_START:-0}" -ge "${TOTAL:-1}" ]; then
    status "ALL DONE already"; stop_chain; exit 0
fi

solve() {   # solve [solve.py options]
    python -u solve.py --root "$DATA" --lanes "$LANES" --tokens "$TOKENS" --deadline "$DEADLINE" \
        --scratch "$SCRATCH" --abaqus abaqus "$@"
}

status "solving ($LANES lanes, $((TOKENS / 5)) solves at once, deadline $( [ "$DEADLINE" -gt 0 ] && date -d "@$DEADLINE" '+%F %T' || echo none))"
solve
RC=$?
read -r DONE_END TOTAL <<< "$(count_finished)"
status "this job finished $((DONE_END - DONE_START)) runs; $DONE_END of $TOTAL done (solve.py exit $RC)"
python -u report.py --root "$DATA" > "$LOGDIR/report_job_$SLURM_JOB_ID.txt" 2>&1 || true
tail -n 40 "$DATA/qa/report.txt" 2>/dev/null

if [ "$DONE_END" -ge "$TOTAL" ]; then
    status "ALL DONE: $TOTAL runs. Report: $DATA/qa/report.txt"
    stop_chain
elif [ "$RC" -eq 2 ] || [ "$RC" -eq 3 ]; then
    status "STOP: solve.py exit $RC ($([ "$RC" -eq 3 ] && echo 'license unavailable' || echo 'every run failed')); fix, then resubmit"
    stop_chain
elif [ "$DONE_END" -le "$DONE_START" ]; then
    status "STOP: this job finished no run; check its log, then resubmit"
    stop_chain
fi
