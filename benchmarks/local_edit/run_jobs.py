"""Solve every deck under the given benchmark folders with Abaqus and extract the results.

    python run_jobs.py <folder> [<folder> ...] [--lanes 12] [--tokens 65] [--memory-gb 6] [--drop-odb]
                       [--float16] [--first fine_ cpu4_] [--only r00 base]

One job per <design>/<stem>.inp, run in the deck's folder; the job name is the
.inp stem and the results go to <stem>_results.npz (extract_odb.py). Finished
jobs (results present) are skipped, so the command can be re-run. A
<stem>.job.json next to a deck may ask for {"cpus": 4} and/or {"memory_mb": 1500}
(Abaqus's memory cap for that job; below its in-core need it solves out of core,
same answer, more disk I/O).

Memory: each job's peak is estimated from its mesh (memory_gb) and the running
jobs together stay under --memory-gb (default: memory available at start minus
1.5 GB). A free lane takes the first queued job that fits, so small jobs fill in
around large ones.

abq2025.bat always exits 0, so the status comes from the .sta file:
"completed", "aborted" (normal for B2, which stops past the burst peak) or
"unknown"; a license failure is reported as "license" and leaves no results,
so the next call retries it. <stem>_run.json records status, wall time,
increments and cpus.

Licensing: FlexNet tokens per job are floor(5 * cpus^0.422) (5 for one core,
8 for four); --tokens caps the tokens of the jobs running at once. The license
server named in --abaqus-env must be reachable (UIUC VPN off campus).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from run_pilot import ABAQUS, DEFAULT_ENV, EXTRACTOR, SCRATCH, license_reachable, solver_status


def tokens_for(cpus):
    return int(math.floor(5 * cpus ** 0.422))


def memory_gb(inp):
    """Rough peak memory of one job (GB), from the design's mesh: Abaqus/Standard's
    'memory to minimize I/O' grows ~ nodes^1.28 (fit to its own estimates: 556 MB for the
    33.7k-node elbow, 2646 MB for the 114k-node one, 142 MB for the 37k-node 2D beam),
    plus ~0.35 GB of process overhead."""
    spec = inp.parent / f"{inp.stem}.job.json"
    if spec.exists() and "memory_mb" in json.loads(spec.read_text()):
        return 0.35 + json.loads(spec.read_text())["memory_mb"] / 1000
    meshes = list(inp.parent.glob("*_mesh.npz"))
    if not meshes:
        return 1.0
    import numpy as np
    with np.load(meshes[0]) as m:
        nodes, per_element = len(m["xyz"]), m["elements"].shape[1]
    c = 8.9e-4 if per_element == 8 else 2.0e-4
    return 0.35 + c * nodes ** 1.28 / 1000


def memory_status_gb():
    """(total, available) physical memory in GB."""
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                   [(k, ctypes.c_ulonglong) for k in ("total", "avail", "total_page", "avail_page", "total_virtual",
                                                      "avail_virtual", "avail_extended")]
    s = Status()
    s.dwLength = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.total / 2 ** 30, s.avail / 2 ** 30


class Pool:
    """FlexNet tokens and memory shared by the running jobs. A free lane takes the first
    queued job that fits (so small jobs fill in around large ones); it waits if none does."""

    def __init__(self, tokens, memory, decks):
        self.tokens, self.memory, self.cond = tokens, memory, threading.Condition()
        self.cap = memory  # a job larger than the whole budget runs alone
        self.queue = list(decks)

    def next(self):
        with self.cond:
            while self.queue:
                for i, (inp, need_tokens, need_memory) in enumerate(self.queue):
                    if need_tokens <= self.tokens and min(need_memory, self.cap) <= self.memory:
                        self.queue.pop(i)
                        self.tokens -= need_tokens
                        self.memory -= min(need_memory, self.cap)
                        return inp, need_tokens, min(need_memory, self.cap)
                self.cond.wait()
            return None

    def give(self, tokens, memory):
        with self.cond:
            self.tokens += tokens
            self.memory += memory
            self.cond.notify_all()


def increments(sta):
    """Number of completed increments and the last step time in the .sta file."""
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


def cpus_of(inp):
    spec = inp.parent / f"{inp.stem}.job.json"
    return json.loads(spec.read_text()).get("cpus", 1) if spec.exists() else 1


def run(inp, abaqus, env_file, drop_odb, float16, pool, need):
    folder, stem = inp.parent, inp.stem
    results = folder / f"{stem}_results.npz"
    cpus = cpus_of(inp)
    try:
        if env_file:
            shutil.copyfile(env_file, folder / "abaqus_v6.env")
            spec = folder / f"{stem}.job.json"
            limit = json.loads(spec.read_text()).get("memory_mb") if spec.exists() else None
            if limit:
                with open(folder / "abaqus_v6.env", "a") as env:
                    env.write(f'\nmemory = "{int(limit)} mb"\n')
        for suffix in (".sta", ".msg", ".dat", ".odb", ".lck"):
            stale = folder / f"{stem}{suffix}"
            if stale.exists():
                stale.unlink()
        start = time.time()
        log_path = folder / f"{stem}_abaqus.log"
        with open(log_path, "w") as log:
            subprocess.run([abaqus, f"job={stem}", f"input={stem}.inp", f"cpus={cpus}", "ask_delete=OFF",
                            "interactive"], cwd=folder, stdout=log, stderr=subprocess.STDOUT)
        seconds = time.time() - start
        sta = folder / f"{stem}.sta"
        status = solver_status(sta)
        log_text = log_path.read_text(errors="ignore")
        if status == "unknown" and "checked out" not in log_text and re.search(r"licens", log_text, re.I) and not sta.exists():
            status = "license"
        odb = folder / f"{stem}.odb"
        if status != "license" and odb.exists() and sta.exists():
            args = [abaqus, "python", str(EXTRACTOR), "--", str(odb), str(results), status]
            with open(log_path, "a") as log:
                subprocess.run(args + (["float16"] if float16 else []), cwd=folder, stdout=log,
                               stderr=subprocess.STDOUT)
        n_inc, last = increments(sta)
    finally:
        pool.give(*need)
    for suffix in SCRATCH + ((".odb",) if drop_odb and results.exists() else ()):
        path = folder / f"{stem}{suffix}"
        if path.exists():
            path.unlink()
    record = {"status": status, "seconds": round(seconds, 1), "cpus": cpus, "increments": n_inc,
              "last_step_time": last, "results": results.exists()}
    (folder / f"{stem}_run.json").write_text(json.dumps(record, indent=2))
    return stem, status, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="benchmark folders, in solving order")
    parser.add_argument("--lanes", type=int, default=12, help="jobs running at once")
    parser.add_argument("--tokens", type=int, default=65, help="FlexNet tokens available")
    parser.add_argument("--memory-gb", type=float, default=None,
                        help="memory the running jobs may use together (default: available at start - 1.5 GB)")
    parser.add_argument("--first", nargs="*", default=["fine_", "cpu4_"], help="design-name prefixes solved first")
    parser.add_argument("--only", nargs="*", help="only these design names")
    parser.add_argument("--drop-odb", action="store_true")
    parser.add_argument("--float16", action="store_true", help="store fields as float16")
    parser.add_argument("--abaqus", default=ABAQUS)
    parser.add_argument("--abaqus-env", default=str(DEFAULT_ENV))
    args = parser.parse_args()
    env_file = None if args.abaqus_env.lower() == "none" else Path(args.abaqus_env)
    if env_file and not license_reachable(env_file):
        raise SystemExit(f"license server in {env_file} is not reachable (UIUC VPN connected?)")
    decks = []
    for rank, folder in enumerate(args.folders):
        for inp in sorted(folder.glob("*/*.inp")):
            if args.only and inp.parent.name not in args.only:
                continue
            first = any(inp.parent.name.startswith(p) for p in args.first)
            decks.append((0 if first else 1, rank, inp))
    decks = [inp for *_, inp in sorted(decks, key=lambda d: (d[0], d[1], str(d[2])))]
    todo = [inp for inp in decks if not (inp.parent / f"{inp.stem}_results.npz").exists()]
    memory = args.memory_gb or round(memory_status_gb()[1] - 1.5, 1)
    needs = {inp: memory_gb(inp) for inp in todo}
    print(f"{len(decks)} decks, {len(decks) - len(todo)} already solved, {len(todo)} to run; {args.lanes} lanes, "
          f"{args.tokens} tokens, {memory} GB; largest job ~{max(needs.values(), default=0):.1f} GB", flush=True)
    pool = Pool(args.tokens, memory, [(inp, tokens_for(cpus_of(inp)), needs[inp]) for inp in todo])
    lock, done = threading.Lock(), [0]
    started = time.time()

    def worker():
        while True:
            job = pool.next()
            if job is None:
                return
            inp, *need = job
            stem, status, seconds = run(inp, args.abaqus, env_file, args.drop_odb, args.float16, pool, need)
            with lock:
                done[0] += 1
                print(f"[{done[0]}/{len(todo)} {(time.time() - started) / 60:.0f} min] "
                      f"{inp.parent.parent.name}/{stem}: {status} ({seconds / 60:.1f} min)", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(args.lanes)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
