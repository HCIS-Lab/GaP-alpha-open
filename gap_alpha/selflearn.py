"""GaP-alpha: rehearsal-based graph optimization (paper Alg. 1 / App. E.1, §4.2).

    python gap_alpha/selflearn.py --run RUN_DIR --adapter robodojo_tubes|libero \
        --g0 G0_GRAPH --task TASK.txt [--iters 10] [--n 30] [--accept-n 100] [--pool SPEC] ...

    G_0 <- Graph Init(L)                         given: a graph from GaP's own multi-agent `gap generate`
    for j in 1..M:
        {s_i}_{i=1..N} ~ B                       Step 1: N fresh instances from the belief space
        tau_i <- Rehearsal(s_i, G_{j-1})         Step 2: local jobs on this machine's GPUs, in parallel (launcher.py)
        F_i   <- Analyze Failure(tau_i)          per-node pre/post state + contacts, App. E.2 report
        G_j   <- Graph Update({F_i})             Step 3: LLM agent, typed action set, verify (static + sim)
        reject G_j if it degrades success rate or cycle time on `accept-n` (100) fresh instances,
            paired: incumbent and candidate on the same instances (protocol.compare)
        stop when updates keep failing (`--fail-patience` invalid updates in a row) or J plateaus:
            no accepted update with paired gain dJ > eps in the last `--patience` measured iterations
    return G* <- G_M

J = w_s * SR + w_t * Phi. `--tiebreak score` (NOT in the paper, default off) also rejects a drop in the
mean partial score when the success rate is tied, and counts a score gain as progress for the plateau.

Run directory (resumable: rerun the same command):
  config.json                the protocol arguments of the first start (a resume must match)
  G0/, best/, G_star/        initial graph, incumbent, result; replaced atomically via <name>.new / <name>.old
  iter_KK/instances.json     the sampled rehearsal and acceptance instances
  iter_KK/rehearsal/ep<i>    G_{j-1} on the N rehearsal instances -> REPORT.md (the feedback F)
  iter_KK/candidate_graph/   the Graph Update agent's output (+ UPDATE.md, .agent_*.json); on resume it is
  iter_KK/CANDIDATE.json       the source of truth while CANDIDATE.json's content hash matches it
  iter_KK/accept/{incumbent,candidate}/ep<i>   both graphs on the same fresh acceptance instances
  iter_KK/DECISION.json      the iteration's history entry, written before `best` is touched
  history.json, HISTORY.md, loop.log, graph_after_iter_KK/

Exit codes: 0 done or stopped by the protocol; 2 an account limit (agent or VLM) persists; 3 too few
valid episodes or job launches keep failing (infrastructure; launches the disk refuses: after MAX_NAS_HOLD_S).
Nothing is recorded for an interrupted iteration: rerun the same command to retry it.

Protocol choices the paper does not pin down are flags (README §3 lists them).
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapters  # noqa: E402
import launcher  # noqa: E402
import protocol as P  # noqa: E402
import update as U  # noqa: E402

WS_ROOT = Path(os.environ.get("GAP_ALPHA_TMP") or tempfile.gettempdir()) / "alpha_ws"
# arguments that define the experiment; a resumed run must use the same values
PROTOCOL_KEYS = ("adapter", "g0", "task", "iters", "n", "accept_n", "pool", "seed", "w_s", "w_t", "patience", "eps",
                 "cycle_tol", "fail_patience", "history", "evidence", "model", "effort", "agent_verify", "tiebreak",
                 "cycle_rule", "belief", "cycle_time", "author_checkpoints", "accept_rule", "accept_on",
                 "stop_after_rejects")
# the value of a protocol key in a config.json written before the key existed
PROTOCOL_DEFAULTS = {"tiebreak": None, "cycle_rule": "mean", "belief": "baked", "cycle_time": "control",
                     "author_checkpoints": False, "accept_rule": "paper", "accept_on": "fresh",
                     "stop_after_rejects": 0}
# protocol keys a resumed run may change with --amend KEY: the change applies from the first
# iteration without a recorded decision and is logged in config.json "amendments" (a protocol
# deviation inside one run, to be reported as such); decided iterations are never re-judged.
# iters (the maximum M) judges nothing: it may change while an iteration is in flight, which then still
# runs to its decision (e.g. "iteration K is the last": --iters K+1 --amend iters)
AMENDABLE = ("cycle_rule", "iters")

MIN_VALID_FRAC = 0.5      # fewer valid episodes than this fraction of the requested ones is an outage, not data
POLL_S = float(os.environ.get("GAP_ALPHA_POLL_S", "10"))  # job poll interval (s)
MAX_LIMIT_HOLDS = 8       # consecutive account-limit hold windows before exiting with code 2
SUBMIT_RETRY_S = 60       # hold after a failed job launch
MAX_SUBMIT_FAILS = 20     # consecutive failed launches before exiting with code 3
# Write outages of the run's disk (ENOSPC / EDQUOT: a full disk or a quota, e.g. on a network file system). Files a
# job writes then may be created but stay empty, so a job running then loses its log lines (the reward line too)
# and leaves an empty DONE / result.json, or no DONE at all. Neither says anything about the graph.
NAS_FULL_WINDOW_S = 1200  # the disk counts as refusing writes this long after this process last saw it refuse one
DISK_FULL_HOLD_S = 600    # the hold of such a death, as classify()'s disk-full hold (adapters/libero.py)
SUBMIT_NAS_HOLD_S = 600   # hold after a launch the disk refused; such failures do not count toward MAX_SUBMIT_FAILS
MAX_NAS_HOLD_S = 6 * 3600  # ... they are bounded by time instead: this long without a successful launch -> exit 3
NO_RESULT = "no result"   # classify()'s reason for a job that died without a result (adapters/*.py)
_NAS_ERRNOS = (errno.ENOSPC, errno.EDQUOT)
_NAS_TEXTS = ("No space left on device", "Disk quota exceeded")
_nas_full_at: float | None = None  # time.time() of the last refused write this process saw (_note_nas_full)


def log(run: Path, msg: str) -> None:
    """Best effort: loop.log and stdout may live on a disk whose space or quota runs out (an ENOSPC from this
    function must not kill the loop before the disk-full hold can run). A failed write goes to a local
    fallback file instead, and the loop keeps going."""
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except OSError as e:
        _probe_if_nas(run, e)
    try:
        with open(run / "loop.log", "a") as f:
            f.write(line + "\n")
    except OSError as e:
        _probe_if_nas(run, e)
        try:
            d = Path(os.environ.get("GAP_ALPHA_TMP") or "/tmp")
            d.mkdir(parents=True, exist_ok=True)
            with open(d / f"loop_log_fallback_{run.parent.name}_{run.name}.log", "a") as f:
                f.write(f"{line}  [loop.log write failed: {e}]\n")
        except OSError:
            pass


# ---------------------------------------------------------------- disk write outages
def _nas_error(exc: BaseException) -> str | None:
    """The message of an ENOSPC/EDQUOT in `exc` (its errno, its text, or a failed command's stderr/stdout), else
    None."""
    if getattr(exc, "errno", None) in _NAS_ERRNOS:
        return str(exc)
    texts = [str(exc)]
    for attr in ("stderr", "stdout"):
        v = getattr(exc, attr, None)
        if isinstance(v, bytes):
            v = v.decode(errors="replace")
        if v:
            texts.append(str(v))
    for t in texts:
        for ln in reversed(t.splitlines()):
            if any(m in ln for m in _NAS_TEXTS):
                return ln.strip()
    return None


def _note_nas_full(exc: BaseException) -> bool:
    """Record now (time.time()) if `exc` is the disk refusing a write (ENOSPC/EDQUOT); True if it was."""
    global _nas_full_at
    if _nas_error(exc) is None:
        return False
    _nas_full_at = time.time()
    return True


def _nas_full(run: Path) -> bool:
    """Is the disk refusing writes? True if this process saw it refuse one (ENOSPC/EDQUOT from a launch or a probe)
    in the last NAS_FULL_WINDOW_S; else a write probe in `run` decides (_probe)."""
    if _nas_full_at is not None and 0 <= time.time() - _nas_full_at < NAS_FULL_WINDOW_S:
        return True
    return _probe(run)


def _probe_if_nas(run: Path, exc: BaseException) -> None:
    """log(): its stdout or loop.log write failed with `exc`. An ENOSPC/EDQUOT there is checked with a probe, not
    recorded as is: after an outage a network file system client may report a failed write's error once more on
    that file's next write, after the disk takes writes again, which must not mark the disk full."""
    if _nas_error(exc) is not None:
        _probe(run)


def _probe(run: Path) -> bool:
    """A 64 KiB write + fsync of a new file in `run` (a unique name, always removed): True, and recorded
    (_note_nas_full), if the disk refuses it with ENOSPC/EDQUOT."""
    probe = run / f".nas_probe_{os.getpid()}_{secrets.token_hex(6)}"
    err, fd = None, None
    try:
        fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        # 64 KiB: more than a file system may keep inline in its metadata (outages can create files, refuse data)
        os.write(fd, b"selflearn disk write probe\n".ljust(65536, b"."))
        os.fsync(fd)
    except OSError as e:
        err = e
    finally:
        if fd is not None:
            try:
                os.close(fd)  # NFS may report a failed write only here
            except OSError as e:
                err = err or e
        try:
            os.unlink(probe)
        except OSError:
            pass
    return err is not None and _note_nas_full(err)


def _outage_footprint(ep: Path) -> bool:
    """Did the job leave a disk write outage's footprint in `ep`: no DONE, or an end-of-job file (DONE, and
    jobs/episode_libero.sh's result.json when there is one) that was created but is empty? A job that died while the
    disk took writes wrote DONE "rc=N" and its result.json with content: its death is not the outage's, so it keeps
    classify()'s verdict. The files are opened, not stat()ed: an NFS open revalidates the size."""
    for name, required in (("DONE", True), ("result.json", False)):
        try:
            with open(ep / name, "rb") as f:
                if not f.read(1):
                    return True
        except FileNotFoundError:
            if required:
                return True
        except OSError:
            return True
    return False


# ---------------------------------------------------------------- files
def _write_json(path: Path, obj) -> None:
    """Write JSON atomically (a crash leaves the old file or the new one, never half of it)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def _rmtree(d: Path) -> None:
    shutil.rmtree(d, ignore_errors=True)


def graph_sha(g: Path) -> str:
    """sha256 of workflow.json and every file under scripts/ (sorted, with names): the parts of a
    graph the Graph Update agent may edit. Identifies a candidate and the incumbent."""
    h = hashlib.sha256()
    files = [g / "workflow.json"]
    if (g / "scripts").is_dir():
        files += sorted(p for p in (g / "scripts").rglob("*")
                        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    for f in files:
        h.update(str(f.relative_to(g)).encode() + b"\0")
        h.update(f.read_bytes() if f.exists() else b"<missing>")
        h.update(b"\0")
    return h.hexdigest()


def _recover(dst: Path) -> None:
    """Finish or roll back an interrupted _replace_dir(dst)."""
    new, old = dst.with_name(dst.name + ".new"), dst.with_name(dst.name + ".old")
    if not dst.exists() and old.exists():
        # died between the two renames: dst.new is complete (it is renamed only after it was filled)
        os.rename(new if new.exists() else old, dst)
    _rmtree(old)
    _rmtree(new)  # without dst.old, a leftover dst.new may be partial


def _replace_dir(dst: Path, fill) -> None:
    """Build dst.new with fill(path), then swap it in: dst -> dst.old, dst.new -> dst."""
    _recover(dst)
    new, old = dst.with_name(dst.name + ".new"), dst.with_name(dst.name + ".old")
    fill(new)
    if dst.exists():
        os.rename(dst, old)
    os.rename(new, dst)
    _rmtree(old)


def _install_graph(src: Path, dst: Path) -> None:
    def fill(d: Path) -> None:
        U._copy_graph(src, d)
        if (src / "UPDATE.md").exists():
            shutil.copy2(src / "UPDATE.md", d / "UPDATE.md")
    _replace_dir(dst, fill)


# ---------------------------------------------------------------- rehearsal jobs (Step 2)
def _alive(job: str) -> bool:
    """Is the job still running? (launcher.alive: a local process, recognised by its pid and start time, so a
    resumed loop never mistakes a recycled pid for its job.)"""
    return launcher.alive(job)


def _cancel(job: str) -> None:
    launcher.cancel(job)


def _cancel_recorded(ep: Path) -> None:
    """Cancel the job recorded in ep/JOB unless it finished (DONE), before ep is reused."""
    try:
        jid = (ep / "JOB").read_text().strip()
    except OSError:
        return
    if jid and not (ep / "DONE").exists():
        _cancel(jid)


# per-episode settings that must never leak from the orchestrator's shell into a rehearsal job; the
# GAP_SHARED_TOOLS_DIR/BUNDLES pair names one batch job's broker sockets (jobs/batch.sh exports it)
_JOB_PRIVATE = ("GAP_REHEARSAL_TIMELINE", "GAP_REHEARSAL_TASK", "GAP_SIM_SEED", "GAP_ROBODOJO_TIMELINE",
                "GAP_SHARED_TOOLS_DIR", "GAP_SHARED_TOOLS_BUNDLES", "CUDA_VISIBLE_DEVICES")


def _job_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _JOB_PRIVATE}
    env.update(GAP_ALPHA_WORKSPACE=str(U.GAPTEST), GAP_ALPHA_REPO=str(U.GAP_REPO), GAP_SKILLS_PATH=str(U.SKILLS))
    return env


def _submit(ad, graph: Path, inst, ep: Path) -> str:
    """Start one episode as a local job (adapter.episode_argv) on a free GPU; its stdout goes to ep/job.log."""
    ep.mkdir(parents=True, exist_ok=True)
    jid = launcher.submit(ad.episode_argv(graph, inst, ep), env=_job_env(), cwd=U.GAPTEST, log=ep / "job.log")
    try:
        (ep / "JOB").write_text(jid + "\n")
    except OSError:  # unrecorded, the job could not be cancelled before the retry reuses ep
        launcher.cancel(jid)
        raise
    return jid


def _submit_batch(ad, items: list[tuple[Path, object, Path]], manifest: Path) -> str:
    """One local job that runs several episodes on one GPU (adapter.batch_argv, jobs/batch.sh): of one graph,
    except in a held-out evaluation's mixed jobs (_take_fifo)."""
    for _, _, ep in items:
        ep.mkdir(parents=True, exist_ok=True)
    jid = launcher.submit(ad.batch_argv(items, manifest), env=_job_env(), cwd=U.GAPTEST,
                          log=manifest.with_suffix(".log"))
    try:
        for _, _, ep in items:
            (ep / "JOB").write_text(jid + "\n")
    except OSError:  # unrecorded, the job could not be cancelled before the retry reuses these ep dirs
        launcher.cancel(jid)
        raise
    return jid


def _take_batch(queue: list, size: int) -> list:
    """Pop up to `size` queued episodes of the same graph as the first one (a batch never mixes
    graphs, so cancelling a replaced candidate's jobs cannot kill the incumbent's episodes)."""
    graph = queue[0][0]
    out = [q for q in queue if q[0] == graph][:size]
    for q in out:
        queue.remove(q)
    return out


def _take_fifo(queue: list, size: int, rank: dict | None = None) -> list:
    """Pop `size` queued episodes, whatever their graphs, keeping the arms of an instance in one job
    (rehearse(take=...)). For a held-out evaluation of two graphs only (paired arms per instance): it queues
    both arms of an instance next to each other so they share a job, and it never cancels an arm. The
    queue does not stay pair-aligned by itself: a resume queues an arm whose partner already finished ok
    alone at its spec position, and retries are appended in poll order, some of them alone (a lost shared
    server marks only the episodes attached at that moment; rehearse holds back an arm to rerun only while
    its partner still runs, and appends it alone once the partner's result stands), so slicing it as it
    stands splits the pairs behind such an arm. Hence: instances with both arms queued first, each pair
    together, in the order of their first queued arm; arms whose partner is not queued last. With an
    even `size` no queued pair is split. `rank` (rehearse's: episode dir -> its position in the spec)
    puts the two arms of a pair in the spec's order (e.g. random per instance), not
    in the order they were requeued, which after a lost shared server depends on the graphs. The loop
    keeps _take_batch, because replacing a candidate cancels its jobs (_discard_episodes), which would
    kill the incumbent's episodes in a mixed job."""
    first: dict = {}
    for k, (_, inst, _) in enumerate(queue):
        first.setdefault(inst, k)
    queued = Counter(inst for _, inst, _ in queue)
    rank = rank or {}
    queue.sort(key=lambda q: (queued[q[1]] < 2, first[q[1]], rank.get(q[2], 0)))  # stable without rank
    out = queue[:size]
    del queue[:size]
    return out


# classify()'s reason for an episode killed before its graph started (adapters/libero.py)
STARTUP_HANG = "before the graph started"
# ... and for one whose VLM backend was down (snapshots.vlm_unavailable): same separate cap
VLM_DOWN = "VLM backend unavailable"
# ... and for one that ran out of GPU memory (several episodes or other users share a card; snapshots.cuda_oom)
CUDA_OOM = "CUDA out of memory"
# ... and for one attached to a job's shared perception server when it was lost (snapshots.shared_lost)
SHARED_LOST = "shared tool server lost"
INFRA = (STARTUP_HANG, VLM_DOWN, CUDA_OOM, SHARED_LOST)
# ... and for one that hit ENOSPC (snapshots.disk_full): classify() asks for a 10 min hold, so it takes the
# hold path (no try used); the same separate cap applies so a recurring one cannot loop forever
DISK_FULL = "disk full"


def rehearse(run: Path, ad, jobs_spec: list[tuple[Path, object, Path]], max_jobs: int, max_tries: int,
             max_startup_tries: int = 6, take=None) -> None:
    """Run every (graph, instance, ep_dir) until it has a valid result or max_tries is spent.

    At most `max_jobs` jobs are in flight (launcher.py: local processes on this machine's GPUs); the rest wait in
    this loop. A result that
    asks to wait (classify() -> wait > 0: an account or session limit) is not the episode's
    fault and uses no try; if such holds keep recurring the process exits with code 2. A
    failed launch is retried after SUBMIT_RETRY_S; persistent failure exits with code 3.
    A startup hang (the episode was killed before the graph's first node ran: a tool server stuck
    loading models, see jobs/episode_libero.sh's startup watchdog) says nothing about the graph
    either, so it uses no regular try; it has its own cap, max_startup_tries. So does an episode
    whose VLM backend was down (the same counter: both are the machine's infrastructure).
    A disk write outage (ENOSPC/EDQUOT, _nas_full) is infrastructure too: an episode that died without a result
    and left the outage's footprint (no DONE, or an empty DONE or result.json: _outage_footprint) while the disk
    refuses writes (NAS_FULL_WINDOW_S after this process last saw it refuse one, else a write probe in `run`) takes
    the disk-full hold (DISK_FULL_HOLD_S, no try, the same per-episode cap; with `take` it is rerun like the other
    infrastructure reruns, with its partner), and a launch the disk refused holds SUBMIT_NAS_HOLD_S without
    counting toward MAX_SUBMIT_FAILS; MAX_NAS_HOLD_S of those without a successful launch exits with code 3.
    Both exits are resumable: a rerun adopts the jobs still in flight.
    `take(queue, size, rank)` picks a batch job's episodes (default _take_batch(queue, size): one graph
    per job); rank maps each episode dir to its position in jobs_spec. With `take` (the held-out's pairs,
    _take_fifo), an episode to rerun whose partner (the other episode of its instance) still runs, in the
    same job or another one, waits for the partner to end, so a pair rerun after one lost shared server is
    queued, and taken into a job, as a pair; it goes alone once the partner ended ok or was excluded. That
    wait is in memory only: a restart holds an episode to rerun again while its partner runs on in an
    adopted job, and else queues it at its spec position. A restart reruns every finished, not ok episode,
    also one excluded before it: it waits for a partner still running too (e.g. one rerun alone after the
    exclusion), and runs alone once the partner's result stands."""
    queue = []
    redo = []  # finished but not ok at (re)start: their dirs are deleted on resubmission, so say why now
    for g, i, ep in jobs_spec:
        if (ep / "DONE").exists():
            st, why, _ = ad.classify(ep)
            if st == "ok":
                continue
            redo.append(f"{ep.parent.name}/{ep.name}: {why}")
        queue.append((g, i, ep))
    if not queue:
        return
    log(run, f"  rehearsal: {len(queue)} episode(s) to run")
    for r in redo:
        log(run, f"    rerun (finished, not ok): {r}")
    tries: dict[Path, int] = {ep: 0 for _, _, ep in queue}
    hangs: dict[Path, int] = {ep: 0 for _, _, ep in queue}  # startup hangs (pre-graph), capped separately
    live: dict[Path, tuple[str, Path, object]] = {}
    for graph, inst, ep in list(queue):  # a resumed loop adopts jobs that are still queued or running
        if (ep / "JOB").exists() and not (ep / "DONE").exists():
            jid = (ep / "JOB").read_text().strip()
            if jid and _alive(jid):
                live[ep] = (jid, graph, inst)
                tries[ep] = 1
                queue.remove((graph, inst, ep))
    rank = {ep: k for k, (_, _, ep) in enumerate(jobs_spec)}
    parked: dict[Path, tuple[Path, object, Path]] = {}  # take only: a live episode -> its partner, held for it

    def requeue(item: tuple[Path, object, Path]) -> None:
        """Queue an episode to rerun (`take`: hold it while its partner still runs, in any job; see above)."""
        _, inst, ep = item
        if take is not None:
            mate = parked.pop(ep, None)
            if mate is not None:  # both arms to rerun: queued together, in the spec's order
                queue.extend(sorted((mate, item), key=lambda q: rank.get(q[2], 0)))
                return
            partner = next((e for e, (_, _, i) in live.items() if i == inst and e != ep), None)
            if partner is not None:
                parked[partner] = item
                log(run, f"    {ep.parent.name}/{ep.name} waits for {partner.parent.name}/{partner.name}, "
                         f"still running in job {live[partner][0]}, to be queued with it")
                return
        queue.append(item)

    if take is not None:  # a restart: an arm to rerun whose partner runs on in an adopted job waits for it too
        for item in [q for q in queue if any(i == q[1] for _, _, i in live.values())]:
            queue.remove(item)
            requeue(item)
    hold_until = 0.0     # no submissions before this time
    limit_until = 0.0    # end of the current account-limit hold window
    limit_holds = 0      # account-limit hold windows since the last valid result
    submit_fails = 0     # consecutive failed launches (not counting those the disk refused)
    nas_since = None     # first launch the disk refused (ENOSPC) since the last successful one
    # Batch mode (adapter.batch_size() > 1): one job runs several episodes on one GPU (of one graph unless `take`
    # mixes), some of them concurrently; max_jobs then counts jobs, not episodes.
    batch = getattr(ad, "batch_size", lambda: 1)()
    nbatch = 0
    while queue or live:
        while queue and len({j for j, _, _ in live.values()}) < max_jobs and time.time() >= hold_until:
            if batch == 1:
                items = [queue.pop(0)]
            else:
                items = take(queue, batch, rank) if take is not None else _take_batch(queue, batch)
            for _, _, ep in items:
                _cancel_recorded(ep)  # a job we lost track of must not keep writing into ep
                _rmtree(ep)
            try:
                if batch > 1:
                    nbatch += 1
                    manifest = run / "batches" / f"{time.strftime('%Y%m%d_%H%M%S')}_{nbatch:04d}.tsv"
                    jid = _submit_batch(ad, items, manifest)
                else:
                    jid = _submit(ad, *items[0])
            except (subprocess.CalledProcessError, OSError) as e:
                nas = _nas_error(e)
                if nas is not None:  # a disk write outage, not the launch: hold longer, bounded by time, not by count
                    _note_nas_full(e)
                    now = time.time()
                    nas_since = now if nas_since is None else nas_since
                    if now - nas_since >= MAX_NAS_HOLD_S:
                        log(run, f"stop: the disk has refused job launches for {(now - nas_since) / 3600:.1f} h "
                                 f"without a successful launch ({nas[:300]}); rerun to resume")
                        sys.exit(3)
                    log(run, f"    launch failed: the disk refused a write ({nas[:300]}); {DISK_FULL} (infrastructure): "
                             f"holding new submissions {SUBMIT_NAS_HOLD_S // 60} min (not counted toward the "
                             f"{MAX_SUBMIT_FAILS} launch failures; {(now - nas_since) / 60:.0f} of "
                             f"{MAX_NAS_HOLD_S // 60} min without a successful launch)")
                    queue[0:0] = items
                    hold_until = max(hold_until, now + SUBMIT_NAS_HOLD_S)
                    break
                submit_fails += 1
                err = str(getattr(e, "stderr", None) or e).strip()[:300]
                if submit_fails > MAX_SUBMIT_FAILS:
                    log(run, f"stop: job launch failed {submit_fails} times in a row ({err}); rerun to resume")
                    sys.exit(3)
                log(run, f"    job launch failed ({err}); retrying in {SUBMIT_RETRY_S} s")
                queue[0:0] = items
                hold_until = max(hold_until, time.time() + SUBMIT_RETRY_S)
                break
            submit_fails = 0
            nas_since = None
            for graph, inst, ep in items:
                live[ep] = (jid, graph, inst)
                tries[ep] += 1
        time.sleep(POLL_S)
        alive_cache: dict[str, bool] = {}  # one liveness check per job per poll, however many episodes it runs
        for ep, (jid, graph, inst) in list(live.items()):
            if not (ep / "DONE").exists():
                if jid not in alive_cache:
                    alive_cache[jid] = _alive(jid)
                if alive_cache[jid]:
                    continue
            del live[ep]
            status, why, wait = ad.classify(ep)
            if status == "ok":
                limit_holds = 0
                continue
            if not wait and why.startswith(NO_RESULT) and _outage_footprint(ep) and _nas_full(run):
                # died without a result, with no DONE or an empty DONE / result.json (the disk created them and
                # refused their data), while the disk refuses writes: it says nothing about the graph -> the
                # disk-full hold below (no try used, capped per episode by max_startup_tries). A job that wrote
                # DONE "rc=N" and its result.json uses a try, as before, also during an outage.
                why, wait = f"{DISK_FULL} (infrastructure): {why} during a disk write outage", DISK_FULL_HOLD_S
            name = f"{ep.parent.name}/{ep.name}"
            if wait:
                tries[ep] -= 1  # an account limit says nothing about the episode
                if DISK_FULL in why:  # a hold, but capped per episode like the other infrastructure retries
                    hangs[ep] += 1
                    if hangs[ep] >= max_startup_tries:
                        log(run, f"    {name} {why}; giving up after {hangs[ep]} infrastructure retries (episode excluded)")
                        continue
                if time.time() >= limit_until:  # a new hold window, not one already being waited out
                    limit_holds += 1
                    if limit_holds > MAX_LIMIT_HOLDS:
                        log(run, f"stop: {why} persists after {MAX_LIMIT_HOLDS} holds; rerun to resume")
                        sys.exit(2)
                    log(run, f"    {name} {why}; holding new submissions {wait // 60} min")
                limit_until = max(limit_until, time.time() + wait)
                hold_until = max(hold_until, limit_until)
            elif any(m in why for m in INFRA):
                tries[ep] -= 1
                hangs[ep] += 1
                if hangs[ep] >= max_startup_tries:
                    log(run, f"    {name} {why}; giving up after {hangs[ep]} startup hangs / VLM outages (episode excluded)")
                    continue
                log(run, f"    {name} {why}; requeued (startup hang / VLM outage {hangs[ep]}/{max_startup_tries})")
                requeue((graph, inst, ep))
                continue
            elif tries[ep] >= max_tries:
                log(run, f"    {name} {why}; giving up after {tries[ep]} tries (episode excluded)")
                continue
            log(run, f"    {name} {why}; requeued (try {tries[ep] + 1})")
            requeue((graph, inst, ep))
        for ep in [e for e in parked if e not in live]:  # its partner ended ok or was excluded: it goes alone
            queue.append(parked.pop(ep))


def _discard_episodes(d: Path) -> None:
    """Cancel the unfinished jobs under d and delete it (episodes of a graph that was replaced)."""
    if d.exists():
        for ep in d.glob("ep*"):
            _cancel_recorded(ep)
        _rmtree(d)


def _require_valid(run: Path, n_valid: int, n_requested: int, what: str) -> None:
    """An outage is not a measurement: stop without recording anything, so a rerun retries."""
    if n_valid == 0 or n_valid < MIN_VALID_FRAC * n_requested:
        log(run, f"stop: only {n_valid}/{n_requested} {what} episodes are valid (< {MIN_VALID_FRAC:.0%}); "
                 f"nothing was recorded for this iteration; rerun the same command to retry it")
        sys.exit(3)


# ---------------------------------------------------------------- history
def history_md(hist: list[dict]) -> str:
    L = ["# History of this self-learning run", ""]
    for h in hist:
        L.append(f"## Iteration {h['iter'] + 1}: rehearsal success rate {h['rehearsal']['success_rate']} "
                 f"over {h['rehearsal']['n']} instances")
        c = h.get("candidate") or {}
        if c.get("audit"):
            L.append(f"- typed actions: {c['audit']['counts']}")
        L.append(f"- {'ACCEPTED' if h['accepted'] else 'REJECTED'}: {h['verdict']}")
        if c.get("update_md"):
            L.append("- the agent's UPDATE.md:")
            L.append("  " + c["update_md"][:2500].replace("\n", "\n  "))
        L.append("")
    return "\n".join(L)


def _invalid(h: dict) -> bool:
    return h["verdict"].startswith("INVALID")


def _step(h: dict) -> dict:
    """The plateau input of a measured history entry: accepted flag and paired gains."""
    if "dJ" in h:
        return {"accepted": h["accepted"], "dJ": h["dJ"], "dscore": h.get("dscore")}
    # an entry written before paired gains were recorded: approximate from its acceptance metrics
    ic, cc = h.get("accept_incumbent") or {}, h.get("accept_candidate") or {}
    dJ = cc["J"] - ic["J"] if cc.get("J") is not None and ic.get("J") is not None else None
    ds = (cc["mean_score"] - ic["mean_score"]
          if cc.get("mean_score") is not None and ic.get("mean_score") is not None else None)
    return {"accepted": h["accepted"], "dJ": dJ, "dscore": ds}


# ---------------------------------------------------------------- the loop
def parse(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--adapter", required=True, help="task adapter: robodojo_tubes | libero")
    ap.add_argument("--g0", required=True, help="initial graph dir (from gap generate)")
    ap.add_argument("--task", required=True, help="the task text L the graph was generated from")
    ap.add_argument("--iters", type=int, default=10, help="M, the maximum number of iterations")
    ap.add_argument("--n", type=int, default=30, help="N, rehearsal instances per iteration (App. E.2 uses 30)")
    ap.add_argument("--accept-n", type=int, default=100, help="fresh instances for the accept/reject decision (paper: 100)")
    ap.add_argument("--pool", default=None, help="belief-space instances to sample from (adapter default excludes test)")
    ap.add_argument("--allow-shortfall", action="store_true",
                    help="run even if the pool holds fewer than N + accept-n instances (accept on what is left)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w-s", type=float, default=1.0, help="J weight of success")
    ap.add_argument("--w-t", type=float, default=0.0, help="J weight of throughput (paper §5.6 turns this on)")
    ap.add_argument("--patience", type=int, default=3,
                    help="stop when no update accepted in this many measured iterations raised the paired J by > eps")
    ap.add_argument("--eps", type=float, default=0.0, help="minimum paired J gain that counts as progress")
    ap.add_argument("--fail-patience", type=int, default=3, help="stop after this many consecutive invalid updates")
    ap.add_argument("--cycle-tol", type=float, default=0.0, help="relative cycle-time tolerance (paper: 0)")
    ap.add_argument("--cycle-rule", choices=P.CYCLE_RULES, default="paired",
                    help="what 'degrade cycle time' means (paper §4.2 does not say): paired = a significant paired "
                         "slowdown on instances both graphs solved and completed (default); mean = any higher mean "
                         "on instances both solved (runs started before this option)")
    ap.add_argument("--amend", action="append", default=[], choices=AMENDABLE, metavar="KEY",
                    help=f"let a resumed run change protocol key KEY ({', '.join(AMENDABLE)}) from the next undecided "
                         "iteration on; recorded in config.json 'amendments'")
    ap.add_argument("--tiebreak", choices=P.TIEBREAKS, default=None,
                    help="NOT in the paper: with the success rate tied, reject a lower mean score and count a "
                         "higher one as progress (for tasks where full success is rare)")
    ap.add_argument("--accept-rule", choices=P.ACCEPT_RULES, default="paper",
                    help="paper = §4.2 (success rate, cycle-time veto); total = NOT in the paper: accept only a higher "
                         "total score on the common instances, or an equal total with a lower total time "
                         "(protocol.compare_total; the RoboDojo insert_tubes runs)")
    ap.add_argument("--accept-on", choices=("fresh", "rehearsal"), default="fresh",
                    help="fresh = incumbent and candidate on --accept-n fresh instances disjoint from the rehearsal "
                         "(paper); rehearsal = NOT in the paper: the candidate runs on this iteration's rehearsal "
                         "instances and the incumbent's rehearsal episodes are its baseline (--accept-n unused)")
    ap.add_argument("--stop-after-rejects", type=int, default=0,
                    help="NOT in the paper: stop when the last K iterations (measured or invalid) accepted no "
                         "update (0 = off); with --accept-rule total use it with --patience 0")
    ap.add_argument("--history", action="store_true", help="give the agent HISTORY.md (not in the paper)")
    ap.add_argument("--evidence", choices=("report", "full"), default="report",
                    help="report = only the App. E.2 feedback (paper); full = also per-node traces, node I/O, run logs")
    ap.add_argument("--model", default=U.MODEL, help="Graph Update agent model")
    ap.add_argument("--effort", default=None, help="Graph Update agent effort (low|medium|high|xhigh|max)")
    ap.add_argument("--belief", choices=("baked", "fresh"), default="baked",
                    help="baked = the adapter's pool (VAB: 40 baked scenes per suite, reused across iterations); "
                         "fresh = adapter.draw(): newly sampled scenes never used before in the run (paper §2 "
                         "x ~ Uniform(V), §4.2 '100 fresh task instances')")
    ap.add_argument("--cycle-time", choices=("control", "exec"), default="control",
                    help="cycle time for Phi and the cycle veto: control = simulated control time; exec = execution "
                         "time incl. perception/VLM/planning compute after a warm-up (paper §5.2, §5.6)")
    ap.add_argument("--no-author-checkpoints", dest="author_checkpoints", action="store_false",
                    help="do not have GaP's checkpoint agent write checkpoints for subgraphs an update adds "
                         "(paper App. F); a subgraph without checkpoints is then a static-check error")
    ap.add_argument("--no-agent-verify", dest="agent_verify", action="store_false",
                    help="do not give the agent the ./verify static type check (the harness still runs it)")
    ap.add_argument("--max-jobs", type=int, default=0,
                    help="jobs in flight (default 0 = launcher capacity: GPUs in GAP_ALPHA_GPUS x GAP_ALPHA_JOBS_PER_GPU)")
    ap.add_argument("--max-tries", type=int, default=3)
    ap.add_argument("--max-startup-tries", type=int, default=6,
                    help="startup hangs (killed before the graph started: infrastructure) per episode before it is "
                         "excluded; they use none of --max-tries")
    ap.add_argument("--shared-tools", action="store_true",
                    help="allow GAP_SHARED_TOOLS=1 (one sam3 + grounding-dino server per batch job, shared by its "
                         "episodes; README §0); without this flag the loop refuses to start with it set")
    return ap.parse_args(argv)


def _check_pool(a: argparse.Namespace, pool: list) -> None:
    if a.n < 1 or a.accept_n < 1:
        raise SystemExit("--n and --accept-n must be at least 1")
    if getattr(a, "accept_on", "fresh") == "rehearsal":  # the acceptance reuses the rehearsal instances
        if a.n > len(pool) and not a.allow_shortfall:
            raise SystemExit(f"the pool holds {len(pool)} instances, fewer than --n {a.n}; lower it, or pass "
                             f"--allow-shortfall")
        return
    if len(pool) - a.n < 1:
        raise SystemExit(f"the pool holds {len(pool)} instances: none is left for acceptance after --n {a.n}")
    if a.n + a.accept_n > len(pool) and not a.allow_shortfall:
        raise SystemExit(f"the pool holds {len(pool)} instances, fewer than --n {a.n} + --accept-n {a.accept_n}; "
                         f"lower them, or pass --allow-shortfall to accept on {len(pool) - a.n} instances")


def _instances(a: argparse.Namespace, run: Path, itd: Path, it: int, pool: list, ad=None) -> dict:
    """Step 1: Scene Variational Sampling (fresh every iteration; rehearsal and acceptance sets disjoint)."""
    ipath = itd / "instances.json"
    if ipath.exists():
        inst = json.loads(ipath.read_text())
    elif getattr(a, "accept_on", "fresh") == "rehearsal":
        # off-paper (--accept-on rehearsal): the candidate is judged on the instances the incumbent was just
        # rehearsed on, against those rehearsal episodes
        if a.belief == "fresh":
            reh, short_r = ad.draw(a.seed, it, "rehearsal", a.n), 0
        else:
            reh, short_r = P.sample_instances(pool, a.n, random.Random(f"{a.seed}:{it}"))
        inst = {"rehearsal": reh, "accept": list(reh), "accept_on": "rehearsal",
                "shortfall": {"rehearsal": short_r, "accept": short_r}}
        _write_json(ipath, inst)
    else:
        if a.belief == "fresh":
            # newly sampled scenes; ids are disjoint across iterations and roles by construction, and
            # checked against every earlier iteration so no instance the agent saw feedback on returns
            reh, acc = ad.draw(a.seed, it, "rehearsal", a.n), ad.draw(a.seed, it, "accept", a.accept_n)
            earlier = {i for p in run.glob("iter_*/instances.json") if p != ipath
                       for k in ("rehearsal", "accept") for i in json.loads(p.read_text()).get(k, [])}
            if earlier & set(reh + acc) or set(reh) & set(acc):
                raise SystemExit(f"fresh instances repeat earlier ones: {sorted(earlier & set(reh + acc))[:5]}")
            inst = {"rehearsal": reh, "accept": acc, "shortfall": {"rehearsal": 0, "accept": 0}}
        else:
            rng = random.Random(f"{a.seed}:{it}")
            reh, short_r = P.sample_instances(pool, a.n, rng)
            acc, short_a = P.sample_instances(pool, a.accept_n, rng, exclude=set(reh))
            inst = {"rehearsal": reh, "accept": acc, "shortfall": {"rehearsal": short_r, "accept": short_a}}
        _write_json(ipath, inst)
    if not inst["rehearsal"] or not inst["accept"]:
        raise SystemExit(f"{ipath}: the rehearsal or acceptance set is empty; refusing to judge candidates on nothing")
    if inst["shortfall"]["rehearsal"] or inst["shortfall"]["accept"]:
        log(run, f"  the pool holds too few instances: rehearsal {len(inst['rehearsal'])}/{a.n}, "
                 f"acceptance {len(inst['accept'])}/{a.accept_n}")
    return inst


def _candidate(a, run: Path, ad, it: int, itd: Path, best: Path, g0: Path, hist: list[dict], md: str,
               rdir: Path, diags, n_reh: int) -> dict:
    """Step 3: Graph Update (typed actions) + static verify. Returns the candidate record.

    iter_KK/candidate_graph is the source of truth: while CANDIDATE.json holds its content hash,
    a resume neither calls the agent again nor re-copies the graph (acceptance jobs adopted from
    the previous process may be reading it)."""
    cgraph, mpath = itd / "candidate_graph", itd / "CANDIDATE.json"
    if mpath.exists() and cgraph.exists():
        rec = json.loads(mpath.read_text())
        # a verdict of an unavailable type checker is infrastructure, not the candidate's: re-check it
        if rec.get("sha256") == graph_sha(cgraph) and not U.unavailable(rec.get("invalid") or []):
            log(run, f"  resuming: candidate {rec['sha256'][:12]} already produced in {cgraph}")
            return rec
    # keyed by the full run path: two runs with the same basename must not share agent output
    ws = WS_ROOT / f"{run.name}-{hashlib.sha1(str(run).encode()).hexdigest()[:8]}" / f"iter_{it:02d}"
    stamp = {"run": str(run), "iter": it, "report_sha256": hashlib.sha256(md.encode()).hexdigest(),
             "incumbent_sha256": graph_sha(best)}
    if U.done_before(ws, stamp=stamp):
        log(run, f"  resuming: the graph update agent already finished in {ws}")
    else:
        U.prepare(ws, best, g0, Path(a.task), md, history_md(hist) if a.history else None,
                  (lambda w: ad.evidence(w, rdir, diags)) if a.evidence == "full" else None, stamp=stamp)
        log(run, f"  graph update agent in {ws}")
    res = U.run(ws, n_reh, best, model=a.model, effort=a.effort, agent_verify=a.agent_verify, stamp=stamp,
                author_checkpoints=a.author_checkpoints)
    for c in res["calls"]:
        log(run, f"    agent {c['role']}: exit {c['exit']} {c['wall_s']}s turns {c.get('turns')} cost ${c.get('cost_usd')}"
                 + (" LIMITED" if c.get("limited") else ""))
    if res["calls"][-1].get("limited"):
        log(run, "  agent hit the account limit; stopping (rerun to resume this iteration)")
        sys.exit(2)
    if U.unavailable(res["invalid"]):
        # the static checker itself could not run (server or validate.py failed to start): not an
        # invalid update, so record nothing (it must not count toward --fail-patience). A rerun
        # finds the agent's finished workspace (done_before) and only re-checks it, without billing.
        log(run, f"stop: {res['invalid'][-1][:300]}; nothing was recorded for this iteration; "
                 f"rerun the same command to re-check the candidate")
        sys.exit(3)
    rec = {"invalid": res["invalid"], "audit": res["audit"], "calls": res["calls"],
           "update_md": (ws / "graph" / "UPDATE.md").read_text() if (ws / "graph" / "UPDATE.md").exists() else ""}
    # a new candidate: acceptance episodes of an earlier candidate of this iteration measured another graph
    _discard_episodes(itd / "accept" / "candidate")
    mpath.unlink(missing_ok=True)
    _replace_dir(cgraph, lambda d: shutil.copytree(ws / "graph", d, ignore=shutil.ignore_patterns("__pycache__")))
    for f in [*ws.glob(".agent_*.json"), *ws.glob(".harness_*.json")]:  # agent outputs + harness actions (audit re-check)
        shutil.copy2(f, itd / f.name)
    rec["harness_scripts"] = res.get("harness_scripts")
    rec["harness_checkpoints"] = res.get("harness_checkpoints")
    rec["sha256"] = graph_sha(cgraph)
    rec["report_sha256"] = stamp["report_sha256"]   # the feedback this candidate was made from
    _write_json(mpath, rec)  # written last: it vouches for a complete candidate_graph
    return rec


def _iteration(a, run: Path, ad, it: int, itd: Path, best: Path, g0: Path, hist: list[dict], pool: list) -> dict:
    """One iteration up to the decision; returns the history entry (nothing is installed yet)."""
    inst = _instances(a, run, itd, it, pool, ad)
    # ---- Step 2: Parallel Rehearsal of G_{j-1} + Analyze Failure
    rdir = itd / "rehearsal"
    rpath, cpath = itd / "REPORT.md", itd / "CANDIDATE.json"
    if rpath.exists() and cpath.exists():
        # the agent already read REPORT.md and made the candidate: episodes excluded then (or retried
        # under a newer classify()) would change neither, and rerunning them would hold up the acceptance
        log(run, f"  rehearsal: the candidate was made from {rpath}; its episodes are not rerun")
    else:
        rehearse(run, ad, [(best, i, rdir / f"ep{i}") for i in inst["rehearsal"]], a.max_jobs, a.max_tries, a.max_startup_tries)
    stats, diags, md = ad.analyze(rdir, f"Rehearsal feedback (iteration {it + 1})", it + 1, best, **_cyc(a))
    if rpath.exists() and cpath.exists() and rpath.read_text() != md:
        # the candidate was made from the REPORT.md on disk (e.g. by a process running older analysis
        # code): keep it as the record of what the agent read, and the candidate consistent with it
        (itd / "REPORT.regen.md").write_text(md)
        log(run, f"  {rpath} differs from the regenerated report and a candidate already exists: kept it as the agent's "
                 f"input; the regenerated one is REPORT.regen.md")
        md = rpath.read_text()
    else:
        rpath.write_text(md)
    reh_m = P.metrics(stats["results"], a.w_s, a.w_t, ad.per, _robust(a))
    log(run, f"iter {it}: G_{it} on {reh_m.n} rehearsal instances: success rate {reh_m.success_rate}, "
             f"cycle time ({a.cycle_time}) {reh_m.cycle_time} {ad.unit}")
    _require_valid(run, reh_m.n, len(inst["rehearsal"]), "rehearsal")
    return _decide(a, run, ad, it, itd, best, g0, hist, inst, rdir, diags, md, reh_m)


def _decide(a, run: Path, ad, it: int, itd: Path, best: Path, g0: Path, hist: list[dict], inst: dict, rdir: Path,
            diags, md: str, reh_m) -> dict:
    """Steps 3-4 of an iteration (Graph Update, acceptance) after the rehearsal metrics are known."""
    # ---- Step 3: Graph Update
    cand = _candidate(a, run, ad, it, itd, best, g0, hist, md, rdir, diags, reh_m.n)
    entry = {"iter": it, "instances": inst, "rehearsal": reh_m.as_dict(), "candidate": cand, "accepted": False,
             "J": None, "dJ": None, "dscore": None}
    if cand["invalid"]:
        entry["verdict"] = "INVALID: does not type-check"
    elif not cand["audit"]["within_action_set"]:
        entry["verdict"] = f"INVALID: edits outside the typed action set: {cand['audit']['actions']['OUTSIDE_ACTION_SET']}"
    elif not cand["audit"]["changed"]:
        entry["verdict"] = "INVALID: the agent made no change"
    if "verdict" in entry:  # nothing was measured: J stays unrecorded
        log(run, f"  candidate rejected before rehearsal: {entry['verdict'][:300]}")
        return entry
    log(run, f"  typed actions {cand['audit']['counts']}")
    # ---- acceptance: incumbent and candidate on the same fresh instances (verify by simulation)
    adir, cgraph = itd / "accept", itd / "candidate_graph"
    if getattr(a, "accept_on", "fresh") == "rehearsal":
        # off-paper: only the candidate runs; the incumbent's arm is this iteration's rehearsal (same instances)
        if diags is None:
            raise SystemExit(f"{itd}: --accept-on rehearsal needs this iteration's rehearsal episodes in {rdir}")
        rehearse(run, ad, [(cgraph, i, adir / "candidate" / f"ep{i}") for i in inst["accept"]], a.max_jobs,
                 a.max_tries, a.max_startup_tries)
        ist, _, imd = ad.analyze(rdir, f"Acceptance (iteration {it + 1}): incumbent = rehearsal", it + 1, best, **_cyc(a))
    else:
        rehearse(run, ad, _paired_spec(best, cgraph, adir, inst["accept"], _batch(ad), it), a.max_jobs, a.max_tries,
                 a.max_startup_tries)
        ist, _, imd = ad.analyze(adir / "incumbent", f"Acceptance (iteration {it + 1}): incumbent", it + 1, best, **_cyc(a))
    cst, _, cmd = ad.analyze(adir / "candidate", f"Acceptance (iteration {it + 1}): candidate", it + 1, cgraph, **_cyc(a))
    (itd / "ACCEPT_INCUMBENT.md").write_text(imd)
    (itd / "ACCEPT_CANDIDATE.md").write_text(cmd)
    if getattr(a, "accept_rule", "paper") == "total":
        c = P.compare_total(cst["results"], ist["results"], a.w_s, a.w_t, ad.per)
    else:
        c = P.compare(cst["results"], ist["results"], a.cycle_tol, a.w_s, a.w_t, ad.per, a.tiebreak,
                      cycle_rule=a.cycle_rule,
                      quantum=getattr(ad, "cycle_quantum_exec" if a.cycle_time == "exec" else "cycle_quantum", 0.0),
                      robust=_robust(a))
    _require_valid(run, c.n_common, len(inst["accept"]), "acceptance (valid for both graphs)")
    entry.update(verdict=c.why, accepted=not c.bad, dJ=c.dJ, dscore=c.dscore, cycle_rule=a.cycle_rule, cycle=c.cycle,
                 accept_rule=getattr(a, "accept_rule", "paper"), accept_on=getattr(a, "accept_on", "fresh"),
                 accept_scores={"incumbent": {str(r["instance"]): r.get("score") for r in ist["results"]},
                                "candidate": {str(r["instance"]): r.get("score") for r in cst["results"]}},
                 accept_actions={"incumbent": {str(r["instance"]): r.get("cycle_time") for r in ist["results"]},
                                 "candidate": {str(r["instance"]): r.get("cycle_time") for r in cst["results"]}},
                 # J of the incumbent after this iteration, on this iteration's common acceptance instances
                 J=c.candidate.J if not c.bad else c.incumbent.J,
                 accept_incumbent=c.incumbent.as_dict(), accept_candidate=c.candidate.as_dict(),
                 accept_incumbent_all=P.metrics(ist["results"], a.w_s, a.w_t, ad.per, _robust(a)).as_dict(),
                 accept_candidate_all=P.metrics(cst["results"], a.w_s, a.w_t, ad.per, _robust(a)).as_dict())
    log(run, f"  candidate {'ACCEPTED' if entry['accepted'] else 'REJECTED'}: {c.why}; "
             f"paired J {c.incumbent.J} -> {c.candidate.J} (dJ {c.dJ})")
    return entry


def _commit(run: Path, itd: Path, entry: dict, best: Path, hist: list[dict]) -> None:
    """Apply a decision already saved in DECISION.json; idempotent, so a rerun finishes it."""
    if entry["accepted"] and graph_sha(best) != entry["candidate"]["sha256"]:
        _install_graph(itd / "candidate_graph", best)
    hist.append(entry)
    _write_json(run / "history.json", hist)
    (run / "HISTORY.md").write_text(history_md(hist))
    _install_graph(best, run / f"graph_after_iter_{entry['iter']:02d}")


def _restore_best(run: Path, hist: list[dict]) -> Path:
    """The incumbent before iteration len(hist). Seeded from G0 only on a fresh run."""
    best = run / "best"
    _recover(best)
    if not best.exists():
        if not hist:
            _install_graph(run / "G0", best)
            return best
        src = run / f"graph_after_iter_{hist[-1]['iter']:02d}"
        _recover(src)
        if not src.exists():
            raise SystemExit(f"{best} is missing and history.json has {len(hist)} entries, but {src} is gone too; "
                             f"restore best/ by hand (it is never re-seeded from G0 once history exists)")
        log(run, f"  {best} was missing; restored from {src}")
        _install_graph(src, best)
    if hist:  # finish a commit that died after history.json was written
        after = run / f"graph_after_iter_{hist[-1]['iter']:02d}"
        _recover(after)
        if not after.exists():
            _install_graph(best, after)
    return best


def _robust(a) -> bool:
    """Execution time (wall clock) has stalls of minutes in a ~100 s cycle: use trimmed statistics."""
    return getattr(a, "cycle_time", "control") == "exec"


def _batch(ad) -> int:
    try:
        return max(1, int(ad.batch_size())) if hasattr(ad, "batch_size") else 1
    except Exception:  # noqa: BLE001
        return 1


def _paired_spec(best: Path, cgraph: Path, adir: Path, instances: list, size: int, it: int) -> list:
    """Acceptance episodes queued in matched chunks: incumbent batch then candidate batch of the SAME
    instances (order flipped every other chunk), so both graphs of a pair run in the same time window
    instead of all incumbents first. Wall-clock cycle time drifts with time of day (VLM API latency)
    and host load; queueing all incumbents first made every candidate run later (iter_00: 100 %)."""
    out = []
    rng = random.Random(f"pair:{it}")
    for k in range(0, len(instances), size):
        chunk = instances[k:k + size]
        inc = [(best, i, adir / "incumbent" / f"ep{i}") for i in chunk]
        cand = [(cgraph, i, adir / "candidate" / f"ep{i}") for i in chunk]
        out += (cand + inc) if rng.random() < 0.5 else (inc + cand)
    return out


def _cyc(a) -> dict:
    """analyze() kwargs for the cycle-time metric (omitted for control, so adapters without it still work)."""
    return {"cycle": a.cycle_time} if a.cycle_time != "control" else {}


def _amend(run: Path, cfg0: dict, amend: dict) -> None:
    """Record a mid-run protocol change (--amend) in config.json; it applies from the first iteration
    that has no DECISION.json yet."""
    hist_path = run / "history.json"
    first = len(json.loads(hist_path.read_text())) if hist_path.exists() else 0
    while (run / f"iter_{first:02d}" / "DECISION.json").exists():
        first += 1
    in_flight = (run / f"iter_{first:02d}" / "CANDIDATE.json").exists()
    if "iters" in amend:
        new = amend["iters"][1]
        if new < first or (new == first and in_flight):
            # fewer than the decided iterations would undo nothing and mislabel them; the in-flight one
            # would be abandoned with its acceptance under way
            raise SystemExit(f"--amend iters: {new} is below the {first} decided iteration(s)"
                             + (f" plus iteration {first}, which has a candidate in flight; use --iters {first + 1} to "
                                f"let it finish as the last one" if in_flight else ""))
    if in_flight and set(amend) - {"iters"}:
        # the agent already updated the graph from that iteration's feedback, and its acceptance
        # may be under way: changing the rule now would re-judge an iteration in flight
        raise SystemExit(f"--amend: iteration {first} already has a candidate ({run / f'iter_{first:02d}' / 'CANDIDATE.json'}); "
                         f"wait until its DECISION.json is written, or move the candidate aside if it should be redone")
    rec = cfg0.setdefault("amendments", [])
    for k, (old, new) in amend.items():
        rec.append({"key": k, "old": old, "new": new, "from_iter": first, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        cfg0[k] = new
        log(run, f"protocol amendment: {k} {old!r} -> {new!r} from iteration {first} on "
                 f"(iterations before it keep their recorded decisions)")
    _write_json(run / "config.json", cfg0)


def main() -> None:
    a = parse()
    # The jobs inherit GAP_SHARED_TOOLS through the submitter's environment, so a variable left in a shell
    # would silently switch a loop's episodes to shared perception servers mid-run (other exec timings, other
    # infrastructure retries): only an explicit flag may, at an iteration boundary.
    if os.environ.get("GAP_SHARED_TOOLS") == "1" and not a.shared_tools:
        raise SystemExit("GAP_SHARED_TOOLS=1 is set but --shared-tools was not passed: the loop's jobs would share "
                         "one sam3 + grounding-dino server per job. Unset GAP_SHARED_TOOLS, or pass --shared-tools "
                         "(switch a running loop only at an iteration boundary; README §0)")
    if a.max_jobs <= 0:
        a.max_jobs = launcher.capacity()
    run = Path(a.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    ad = adapters.get(a.adapter)
    U.configure(getattr(ad, "env_script", None), getattr(ad, "skills", None), getattr(ad, "python", None),
                evidence_dirname=getattr(ad, "evidence_dirname", None))
    a.g0, a.task = str(Path(a.g0).resolve()), str(Path(a.task).resolve())
    cfg_now = {k: getattr(a, k) for k in PROTOCOL_KEYS}
    cfg_path = run / "config.json"
    if cfg_path.exists():
        cfg0 = json.loads(cfg_path.read_text())
        old = {k: cfg0.get(k, PROTOCOL_DEFAULTS.get(k)) for k in PROTOCOL_KEYS}
        diff = {k: (old[k], v) for k, v in cfg_now.items() if old[k] != v}
        amend = {k: d for k, d in diff.items() if k in a.amend}
        if set(diff) - set(amend):
            raise SystemExit(f"{run} was started with other protocol arguments: "
                             f"{ {k: d for k, d in diff.items() if k not in amend} }"
                             + (f" (only {', '.join(AMENDABLE)} can be changed, with --amend)" if diff else ""))
        if amend:
            _amend(run, cfg0, amend)
    else:
        _write_json(cfg_path, cfg_now)
    if a.belief == "fresh":
        if a.pool:
            raise SystemExit("--pool selects baked scenes; it does not apply with --belief fresh")
        if not hasattr(ad, "draw"):
            raise SystemExit(f"adapter {ad.name} has no fresh belief space (draw)")
        bad = ad.fresh_unsupported() if hasattr(ad, "fresh_unsupported") else []
        if bad:  # a fresh seed there would silently fall back to a baked init
            raise SystemExit(f"--belief fresh: no fresh-scene sampler for {bad}")
        if a.n < 1 or a.accept_n < 1:
            raise SystemExit("--n and --accept-n must be at least 1")
        pool = []
    else:
        pool = ad.pool(a.pool)
        _check_pool(a, pool)
    g0 = Path(a.g0)
    _recover(run / "G0")
    if not (run / "G0").exists():
        _install_graph(g0, run / "G0")
    hist_path = run / "history.json"
    hist = json.loads(hist_path.read_text()) if hist_path.exists() else []
    best = _restore_best(run, hist)
    log(run, f"GaP-alpha ({ad.name}): {len(hist)}/{a.iters} iterations done; "
             + ("fresh instances (belief=fresh); " if a.belief == "fresh" else f"pool {len(pool)} instances; ")
             + f"cycle time {a.cycle_time}, rule {a.cycle_rule}; "
             + (f"N={a.n}, accept on the rehearsal instances (not in the paper); " if a.accept_on == "rehearsal"
                else f"N={a.n}, accept on {a.accept_n} fresh instances; ")
             + f"agent {a.model} effort {a.effort}"
             + (f"; tiebreak {a.tiebreak} (not in the paper)" if a.tiebreak else "")
             + (f"; accept rule {a.accept_rule} (not in the paper)" if a.accept_rule != "paper" else "")
             + (f"; stop after {a.stop_after_rejects} iterations without an accepted update" if a.stop_after_rejects else ""))
    for it in range(len(hist), a.iters):
        # failure reasons first: invalid updates measure nothing, so they never feed the plateau rule
        if P.failing([h["verdict"] for h in hist], a.fail_patience):
            log(run, f"stop: the last {a.fail_patience} updates failed before rehearsal: "
                     f"{[h['verdict'][:200] for h in hist[-a.fail_patience:]]}")
            break
        if P.rejected_streak([h["accepted"] for h in hist], a.stop_after_rejects):
            log(run, f"stop: no update was accepted in the last {a.stop_after_rejects} iterations "
                     f"(--stop-after-rejects, not in the paper)")
            break
        steps = [_step(h) for h in hist if not _invalid(h)]
        if P.plateau(steps, a.patience, a.eps, a.tiebreak):
            log(run, f"stop: no accepted update raised the paired J by more than {a.eps} in the last {a.patience} "
                     f"measured iterations: {[(s['accepted'], s['dJ'], s['dscore']) for s in steps[-a.patience:]]}")
            break
        itd = run / f"iter_{it:02d}"
        itd.mkdir(exist_ok=True)
        dpath = itd / "DECISION.json"
        if dpath.exists():
            entry = json.loads(dpath.read_text())
            log(run, f"iter {it}: resuming the recorded decision ({'ACCEPTED' if entry['accepted'] else 'REJECTED'})")
        else:
            entry = _iteration(a, run, ad, it, itd, best, g0, hist, pool)
            _write_json(dpath, entry)  # the decision is durable before `best` is touched
        _commit(run, itd, entry, best, hist)
    else:
        if len(hist) >= a.iters:
            log(run, f"stop: the maximum of {a.iters} iterations (--iters) is reached")
    if hist:
        _recover(run / "G_star")
        if not (run / "G_star").exists():
            _install_graph(best, run / "G_star")
            log(run, f"done after {len(hist)} iterations: G* = {run / 'G_star'}")


if __name__ == "__main__":
    main()
