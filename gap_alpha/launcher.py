"""Local job launcher: runs the self-learning loop's rehearsal jobs as background processes on this machine.

A job is one command (an episode script, or jobs/batch.sh for several episodes on one GPU). Each job gets one
GPU through CUDA_VISIBLE_DEVICES, chosen among GAP_ALPHA_GPUS as the one with the fewest jobs of this process
running; at most GAP_ALPHA_JOBS_PER_GPU jobs share a GPU by default (selflearn --max-jobs 0 = capacity()).

    GAP_ALPHA_GPUS            GPU ids for rehearsal jobs, comma separated (default: CUDA_VISIBLE_DEVICES if set,
                              else every GPU `nvidia-smi -L` lists, else "0")
    GAP_ALPHA_JOBS_PER_GPU    jobs per GPU counted by capacity() (default 1). To run several episodes per GPU
                              with one shared sam3 + grounding-dino server, keep this at 1 and use batch jobs
                              instead (GAP_ALPHA_BATCH / GAP_ALPHA_SLOTS / GAP_SHARED_TOOLS, README §0)

Job ids are "local:<pid>:<start ticks>:<gpu>". The start time (field 22 of /proc/<pid>/stat) identifies the process
beyond its pid, so a resumed loop adopts the jobs a previous loop process left running and never mistakes a
recycled pid for one of them. A job runs in its own session (process group), so cancel() reaches everything it
started. Jobs outlive the loop process: stopping the loop (Ctrl-C) leaves running episodes to finish; a rerun of
the same selflearn command adopts them.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

PREFIX = "local:"

_procs: dict[int, subprocess.Popen] = {}   # children of this process, so finished ones are reaped
_running: dict[str, str] = {}              # live job id -> its GPU (this process's view)


def gpus() -> list[str]:
    env = os.environ.get("GAP_ALPHA_GPUS", "").strip()
    if env:
        return [g.strip() for g in env.split(",") if g.strip()]
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        return [g.strip() for g in cvd.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        n = sum(1 for line in out.splitlines() if line.startswith("GPU "))
        if n:
            return [str(i) for i in range(n)]
    except (OSError, subprocess.SubprocessError):
        pass
    return ["0"]


def jobs_per_gpu() -> int:
    return max(1, int(os.environ.get("GAP_ALPHA_JOBS_PER_GPU", "1") or 1))


def capacity() -> int:
    """Jobs this machine runs at once: GPUs x jobs per GPU."""
    return len(gpus()) * jobs_per_gpu()


def _start_ticks(pid: int) -> str | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # the command name (field 2) may contain spaces and parentheses: split after its closing ')'
    fields = stat[stat.rindex(")") + 2:].split()
    return fields[19] if len(fields) > 19 else None  # field 22 overall = index 19 after the first two


def _parse(job: str) -> tuple[int, str, str] | None:
    if not job.startswith(PREFIX):
        return None
    parts = job[len(PREFIX):].split(":")
    if len(parts) < 3 or not parts[0].isdigit():
        return None
    return int(parts[0]), parts[1], parts[2]


def _pick_gpu() -> str:
    load = {g: 0 for g in gpus()}
    for job in list(_running):
        if alive(job):
            g = _running.get(job)
            if g in load:
                load[g] += 1
    return min(load, key=lambda g: (load[g], list(load).index(g)))


def submit(argv: list[str], *, env: dict | None = None, cwd: str | Path | None = None,
           log: str | Path | None = None, gpu: str | None = None) -> str:
    """Start `argv` in the background on one GPU and return its job id. stdout and stderr go to `log` (appended)."""
    gpu = gpu if gpu is not None else _pick_gpu()
    env = dict(os.environ if env is None else env)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    out = open(log, "ab") if log is not None else subprocess.DEVNULL  # noqa: SIM115 (the child keeps it)
    try:
        p = subprocess.Popen(argv, cwd=str(cwd) if cwd is not None else None, env=env, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        if log is not None:
            out.close()
    ticks = _start_ticks(p.pid) or "0"
    job = f"{PREFIX}{p.pid}:{ticks}:{gpu}"
    _procs[p.pid] = p
    _running[job] = gpu
    return job


def alive(job: str) -> bool:
    """Is the job's process still running? Unknown job ids (not "local:...") count as finished."""
    parsed = _parse(job)
    if parsed is None:
        return False
    pid, ticks, gpu = parsed
    p = _procs.get(pid)
    if p is not None and p.poll() is not None:  # our child, finished: reaped here
        _procs.pop(pid, None)
        _running.pop(job, None)
        return False
    now = _start_ticks(pid)
    ok = now is not None and (ticks == "0" or now == ticks) and not _zombie(pid)
    if ok:
        _running.setdefault(job, gpu)  # a job adopted from an earlier loop process counts toward its GPU
    else:
        _running.pop(job, None)
    return ok


def _zombie(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return True
    return stat[stat.rindex(")") + 2:].split()[0] == "Z"


def cancel(job: str, grace_s: float = 10.0) -> None:
    """TERM the job's process group, KILL it after `grace_s` if it is still there."""
    parsed = _parse(job)
    if parsed is None or not alive(job):
        return
    pid = parsed[0]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            break
        t0 = time.time()
        while time.time() - t0 < grace_s and alive(job):
            time.sleep(0.2)
        if not alive(job):
            break
    _running.pop(job, None)
