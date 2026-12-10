"""Solve the local-edit benchmark campaign: the runs of <root>/manifest.csv, in its order.

    python run_campaign.py --root <data dir> [--lanes 24] [--tokens 65] [--deadline <epoch s>]
                           [--stop-margin 1200] [--scratch <node-local dir>] [--abaqus abaqus]
                           [--abaqus-env none] [--splits base ...] [--benchmarks B1 B3 B4] [--max-runs N]
    python run_campaign.py --root <data dir> --count        prints "<finished runs> <total runs>"

A run is finished once <root>/<folder>/<design>/<stem>_run.json exists (written last, after
the results); finished runs are skipped, so the command can be repeated and a later job picks
up where an earlier one stopped. Designs must exist first (campaign.py prepare).

Per run, in its own folder under --scratch (node-local disk; nothing big touches the data folder):
  1. the deck is written from the design's mesh npz (Family.write_inp) and is not kept
  2. Abaqus/Standard solves it on one core; the lane holds the 5 FlexNet tokens only while
     the solver runs, so with more lanes than token slots the extraction of one run overlaps
     the solves of others
  3. extract_odb.py (abaqus python, needs no license) writes <stem>_results.npz: every history
     output in float64, fields float16 (B1, B4) or float32 (B3 temperatures), one row per
     design-mesh node (B4's coupling reference points dropped)
  4. results then <stem>_run.json are moved into the data folder; the scratch folder is deleted
Outcomes: a solve that does not complete is solved once more: with the first increment / 4 and
the largest / 2 if it did not converge or ran past --timeout minutes (Gate A: such reruns move the
headline by <= 0.02 %), with the same settings if it crashed or the input processor failed (a
full node, a file-system hiccup). The record keeps both attempts and the .dat error lines. A run
still failing gets <stem>_failed.json and is tried again by the next job (on another node); after
JOB_TRIES jobs it counts as finished, failed (qa/failed_runs.csv lists it). A
license failure (no tokens checked out) puts the run back in the queue after a pause; the job
stops (exit 3) if the license fails for --license-patience minutes without one success.
Fail-fast: if the first 20 runs this job finishes all fail, it stops (exit 2).
Deadline: no run starts after <deadline> - <stop margin>, so the walltime kills no solve
half-way (a run that is cut anyway leaves no run.json and is solved again next time).
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign as C  # noqa: E402

EXTRACTOR = Path(__file__).resolve().with_name("extract_odb.py")
SCRATCH_SUFFIXES = (".com", ".prt", ".sim", ".mdl", ".stt", ".res", ".abq", ".pac", ".sel", ".023", ".lck", ".odb",
                    ".msg", ".dat", ".sta", ".inp", ".log", ".ipm")
RETRY_SOLVER = {"initial": 0.25, "maximum": 0.5}
TIMEOUT_MINUTES = {"B1": 30, "B3": 15, "B4": 30}
JOB_TRIES = 2  # a run that fails in one job is tried once more by a later job
TOKENS_PER_SOLVE = 5  # floor(5 * 1**0.422): every campaign run is a single-core solve
LICENSE_ERROR = re.compile(r"licens\w*\s+(error|for\s.*not available|server)|flex\w*\s+licensing error|"
                           r"unable to (check\s?out|connect)|not enough (licen|token)|cannot connect|"
                           r"no such feature|license.*(denied|expired|unavailable)", re.I)


def solver_status(sta):
    text = sta.read_text(errors="ignore") if sta.exists() else ""
    if "THE ANALYSIS HAS COMPLETED SUCCESSFULLY" in text:
        return "completed"
    if "THE ANALYSIS HAS NOT BEEN COMPLETED" in text:
        return "aborted"
    return "unknown"


def increments(sta):
    count, last = 0, 0.0
    if sta.exists():
        for line in sta.read_text(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 8 and parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit():
                count += 1
                try:
                    last = float(parts[6])
                except ValueError:
                    pass
    return count, last


def tail(path, n):
    if not path.exists():
        return []
    return [line.rstrip() for line in path.read_text(errors="ignore").splitlines() if line.strip()][-n:]


def call(args, cwd, log_path, timeout_s, mode="w"):
    """Run a command (stdout+stderr to log_path); kill its whole process tree after timeout_s. True if killed."""
    with open(log_path, mode) as log:
        if os.name == "nt":
            proc = subprocess.Popen(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            proc = subprocess.Popen(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=timeout_s)
            return False
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            proc.wait()
            return True


class Queue:
    """The runs left, in manifest order; empty once the deadline (minus the margin) has passed."""

    def __init__(self, runs, deadline, margin):
        self.items, self.deadline, self.margin = collections.deque(runs), deadline, margin
        self.lock = threading.Lock()

    def get(self):
        with self.lock:
            if self.deadline and time.time() > self.deadline - self.margin:
                return None
            return self.items.popleft() if self.items else None

    def put_back(self, run):
        with self.lock:
            self.items.appendleft(run)

    def __len__(self):
        return len(self.items)


class Campaign:
    def __init__(self, args, runs, total, done_before):
        self.args, self.root = args, args.root
        self.queue = Queue(runs, args.deadline, args.stop_margin)
        self.tokens = threading.BoundedSemaphore(max(1, args.tokens // TOKENS_PER_SOLVE))
        self.lock, self.stop, self.exit_code = threading.Lock(), threading.Event(), 0
        self.meshes, self.families = collections.OrderedDict(), {}
        self.total, self.done_before = total, done_before
        self.finished, self.ok, self.failed_in_row, self.license_since = 0, 0, 0, None
        self.started, self.history = time.time(), collections.deque()
        self.env_file = None if args.abaqus_env.lower() == "none" else Path(args.abaqus_env)
        self.host, self.job = socket.gethostname(), os.environ.get("SLURM_JOB_ID", "")

    # -- shared, cached state ---------------------------------------------------------------------
    def family(self, key):
        with self.lock:
            if key not in self.families:
                self.families[key] = C.family(key)
            return self.families[key]

    def mesh(self, run):
        name = (run["folder"], run["design"])
        with self.lock:
            if name in self.meshes:
                self.meshes.move_to_end(name)
                return self.meshes[name]
        path = self.root / run["folder"] / run["design"] / f"{run['design']}_mesh.npz"
        with np.load(path) as m:
            xyz = m["xyz"].copy()
        with self.lock:
            self.meshes[name] = xyz
            while len(self.meshes) > 256:
                self.meshes.popitem(last=False)
        return xyz

    # -- one run -----------------------------------------------------------------------------------
    def solve(self, run):
        """Solve, extract and file one run. Returns its record, or None after a license failure."""
        key, stem = run["benchmark"], run["stem"]
        position = float(run["position"]) if run["position"] else None
        work = Path(self.args.scratch) / f"{run['folder']}__{stem}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        sta, odb, log = work / f"{stem}.sta", work / f"{stem}.odb", work / f"{stem}_abaqus.log"
        fam, xyz = self.family(key), self.mesh(run)
        attempts, status, release, errors = [], "unknown", "", []
        try:
            solver = None
            for attempt in range(2):
                for suffix in SCRATCH_SUFFIXES:
                    (work / f"{stem}{suffix}").unlink(missing_ok=True)
                fam.write_inp(work / f"{stem}.inp", xyz, f"{run['folder']} {stem}", position=position, solver=solver)
                if self.env_file:
                    shutil.copyfile(self.env_file, work / "abaqus_v6.env")
                with self.tokens:
                    start = time.time()
                    killed = call([self.args.abaqus, f"job={stem}", f"input={stem}.inp", "cpus=1", "ask_delete=OFF",
                                   "interactive"], work, log, TIMEOUT_MINUTES[key] * 60 * self.args.timeout_scale)
                    seconds = time.time() - start
                text = log.read_text(errors="ignore") if log.exists() else ""
                status = "timeout" if killed else solver_status(sta)
                if status == "unknown" and "checked out" not in text and LICENSE_ERROR.search(text):
                    return None
                if status == "unknown" and not sta.exists():
                    status = "input_error"
                n_inc, last = increments(sta)
                head = tail(sta, 999)[:1]
                release = head[0].split("DATE")[0].strip() if head else release
                attempts.append({"solver": solver or {}, "status": status, "seconds": round(seconds, 1),
                                 "increments": n_inc, "last_step_time": last})
                errors = [line.strip() for line in tail(work / f"{stem}.dat", 4000) if "ERROR" in line][:6]
                if status == "completed":
                    break
                # did not converge -> smaller increments; crashed / input processor failed -> same settings again
                solver = RETRY_SOLVER if status in ("aborted", "timeout") else None
            results = work / f"{stem}_results.npz"
            extract_seconds = 0.0
            if odb.exists() and sta.exists():
                start = time.time()
                call([self.args.abaqus, "python", str(EXTRACTOR), "--", str(odb), str(results), status, run["fields"],
                      str(run["nodes"])], work, log, 1800, mode="a")
                extract_seconds = time.time() - start
            target = self.root / run["folder"] / run["design"]
            if results.exists():
                part = target / f"{stem}_results.npz.part"
                shutil.copyfile(results, part)
                os.replace(part, target / f"{stem}_results.npz")
            record = {"status": status, "results": results.exists(), "attempts": attempts,
                      "solve_seconds": round(sum(a["seconds"] for a in attempts), 1),
                      "extract_seconds": round(extract_seconds, 1), "cpus": 1, "solver_release": release,
                      "benchmark": key, "split": run["split"], "design": run["design"], "position": position,
                      "host": self.host, "slurm_job": self.job,
                      "finished": datetime.datetime.now().isoformat(timespec="seconds"),
                      "sta_tail": tail(sta, 2)}
            failed_marker = target / f"{stem}_failed.json"
            if status != "completed" or not results.exists():
                record["log_tail"] = tail(log, 8)
                record["dat_errors"] = errors
                jobs = json.loads(failed_marker.read_text())["jobs"] + 1 if failed_marker.exists() else 1
                record["jobs_tried"] = jobs
                failed_marker.write_text(json.dumps({"jobs": jobs, "status": status}))
            part = target / f"{stem}_run.json.part"
            part.write_text(json.dumps(record, indent=1))
            os.replace(part, target / f"{stem}_run.json")
            if status == "completed" and results.exists():
                failed_marker.unlink(missing_ok=True)
            return record
        finally:
            if not self.args.keep_scratch:
                shutil.rmtree(work, ignore_errors=True)

    # -- lanes ---------------------------------------------------------------------------------------
    def lane(self):
        while not self.stop.is_set():
            run = self.queue.get()
            if run is None:
                return
            try:
                record = self.solve(run)
            except Exception as error:  # a broken run must not take the lane down; it is retried next job
                print(f"ERROR {run['folder']}/{run['stem']}: {type(error).__name__}: {error}", flush=True)
                time.sleep(5)
                continue
            if record is None:
                self.license_failure(run)
                continue
            self.account(run, record)

    def license_failure(self, run):
        self.queue.put_back(run)
        with self.lock:
            self.license_since = self.license_since or time.time()
            waited = (time.time() - self.license_since) / 60
        print(f"license failure ({run['stem']}); license down for {waited:.0f} min", flush=True)
        if waited > self.args.license_patience:
            print(f"STOP: no license for {waited:.0f} min", flush=True)
            self.exit_code = 3
            self.stop.set()
        time.sleep(min(600, 60 + 30 * waited))

    def account(self, run, record):
        good = record["status"] == "completed" and record["results"]
        with self.lock:
            self.license_since = None
            self.finished += 1
            self.ok += good
            self.failed_in_row = 0 if good else self.failed_in_row + 1
            self.history.append(time.time())
            n = self.finished
            if self.ok == 0 and self.failed_in_row >= 20:
                self.exit_code = 2
                self.stop.set()
        retry = " (retried)" if len(record["attempts"]) > 1 else ""
        print(f"[{self.done_before + n}/{self.total}] {run['folder']}/{run['stem']}: {record['status']}{retry} "
              f"solve {record['solve_seconds']:.0f} s, extract {record['extract_seconds']:.0f} s", flush=True)

    def progress(self):
        """Every 10 minutes: runs done, rate over the last hour, time to finish at that rate."""
        log_dir = self.root / "job_logs"
        log_dir.mkdir(exist_ok=True)
        while not self.stop.wait(600):
            with self.lock:
                now = time.time()
                while self.history and self.history[0] < now - 3600:
                    self.history.popleft()
                rate = len(self.history) / min(1.0, (now - self.started) / 3600) if now > self.started else 0
                done = self.done_before + self.finished
            left = self.total - done
            eta = f"{left / rate / 24:.1f} days at {rate:.0f} runs/h" if rate else "?"
            line = (f"{datetime.datetime.now():%F %T} job {self.job or '-'}: {done}/{self.total} runs finished "
                    f"({self.finished} this job, {self.ok} ok); {left} left, ~{eta}")
            print(line, flush=True)
            (log_dir / "progress.txt").write_text(line + "\n")


def finished_runs(root, rows):
    """Stems whose _run.json exists (one directory listing per design), except a failed run (it has a
    _failed.json) that has been tried by fewer than JOB_TRIES jobs: a later job, on another node, tries it again."""
    by_design = collections.defaultdict(list)
    for r in rows:
        by_design[(r["folder"], r["design"])].append(r)
    done = set()
    for (folder, design), runs in by_design.items():
        try:
            names = set(os.listdir(root / folder / design))
        except FileNotFoundError:
            continue
        for part in [n for n in names if n.endswith(".part")]:
            (root / folder / design / part).unlink(missing_ok=True)
        for r in runs:
            if f"{r['stem']}_run.json" not in names:
                continue
            if f"{r['stem']}_failed.json" in names:
                marker = json.loads((root / folder / design / f"{r['stem']}_failed.json").read_text())
                if marker.get("jobs", 1) < JOB_TRIES:
                    continue
            done.add((folder, r["stem"]))
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lanes", type=int, default=24, help="runs in progress at once (solving or extracting)")
    parser.add_argument("--tokens", type=int, default=65, help="FlexNet tokens; solves at once = tokens // 5")
    parser.add_argument("--deadline", type=float, default=0, help="epoch seconds the job ends (0 = none)")
    parser.add_argument("--stop-margin", type=float, default=1200, help="no run starts this many s before the deadline")
    parser.add_argument("--scratch", default=os.environ.get("TMPDIR", "/tmp"), help="node-local work folder")
    parser.add_argument("--abaqus", default="abaqus")
    parser.add_argument("--abaqus-env", default="none", help="abaqus_v6.env copied into every run folder, or none")
    parser.add_argument("--splits", nargs="*", help="only these splits (e.g. base)")
    parser.add_argument("--benchmarks", nargs="*", help="only these benchmarks (B1 B3 B4)")
    parser.add_argument("--max-runs", type=int, default=0, help="stop after queueing this many (smoke test)")
    parser.add_argument("--timeout-scale", type=float, default=1.0, help="multiplies the per-benchmark solve timeouts")
    parser.add_argument("--license-patience", type=float, default=60, help="minutes of license failures before stopping")
    parser.add_argument("--keep-scratch", action="store_true")
    parser.add_argument("--count", action="store_true", help="print '<finished> <total>' runs and exit")
    args = parser.parse_args()
    rows = list(csv.DictReader(open(args.root / "manifest.csv", newline="")))
    rows.sort(key=lambda r: int(r["order"]))
    done = finished_runs(args.root, rows)
    total = len(rows)
    if args.count:
        print(f"{len(done)} {total}")
        return 0
    chosen = [r for r in rows if (not args.splits or r["split"] in args.splits)
              and (not args.benchmarks or r["benchmark"] in args.benchmarks)]
    todo = [r for r in chosen if (r["folder"], r["stem"]) not in done]
    missing = [r for r in todo[:50] if not (args.root / r["folder"] / r["design"] / f"{r['design']}_mesh.npz").exists()]
    if missing:
        raise SystemExit(f"design meshes missing (run campaign.py prepare first), e.g. {missing[0]['folder']}/"
                         f"{missing[0]['design']}")
    if args.max_runs:
        todo = todo[:args.max_runs]
    Path(args.scratch).mkdir(parents=True, exist_ok=True)
    deadline = (f", no run starts after {datetime.datetime.fromtimestamp(args.deadline - args.stop_margin):%F %T}"
                if args.deadline else "")
    print(f"{total} runs in the campaign, {len(done)} finished, {len(todo)} to solve now "
          f"({len(chosen)} selected); {args.lanes} lanes, {args.tokens // TOKENS_PER_SOLVE} solves at once "
          f"({args.tokens} tokens){deadline}; scratch {args.scratch}", flush=True)
    if not todo:
        return 0
    campaign = Campaign(args, todo, total, len(done))
    threads = [threading.Thread(target=campaign.lane, daemon=True) for _ in range(args.lanes)]
    reporter = threading.Thread(target=campaign.progress, daemon=True)
    reporter.start()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    campaign.stop.set()
    hours = (time.time() - campaign.started) / 3600
    print(f"this job: {campaign.finished} runs finished ({campaign.ok} completed) in {hours:.1f} h; "
          f"{len(campaign.queue)} left in its queue", flush=True)
    if campaign.exit_code == 2:
        print("STOP: the first 20 runs of this job all failed; see their _run.json log_tail", flush=True)
    return campaign.exit_code


if __name__ == "__main__":
    sys.exit(main())
