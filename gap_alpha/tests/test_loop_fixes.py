"""Simulator-free tests of the loop fixes: paired cycle time, tiebreak, paired-gain plateau,
failure-before-plateau, outage handling, crash-safe install and resume, candidate marker,
workspace key + stamp, job robustness (the local launcher, holds, launch failure), pool checks, disk write
outages (a job death or a launch the full disk refused is infrastructure).

    python3 gap_alpha/tests/test_loop_fixes.py
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time as _time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapters  # noqa: E402
import protocol as P  # noqa: E402
import selflearn as S  # noqa: E402
import update as U  # noqa: E402
from test_loop import make_graph, q_of  # noqa: E402

REAL_ALIVE = S._alive  # the loop tests below replace it with a fake


def R(i, ok=True, succ=False, ct=None, score=None):
    return {"instance": i, "valid": ok, "success": succ, "cycle_time": ct, "score": score}


class Clock:
    """Fake time for selflearn: sleep advances the clock instead of waiting."""
    def __init__(self):
        self.t = 1.0e9

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s

    strftime = staticmethod(_time.strftime)


# ---------------------------------------------------------------- fake task + agent
class World:
    """An instance succeeds iff instance % 10 < q (q from the graph). `outage(graph, inst)`
    True = the job dies without a result. The agent raises q by the scripted delta; delta None
    returns the incumbent unchanged (an INVALID 'no change' update)."""

    def __init__(self, tmp: Path, deltas, pool=1000):
        self.tmp, self.deltas, self.pool_n = tmp, list(deltas), pool
        self.agent_calls, self.submits, self.stamps, self.ws = 0, [], [], []
        self.outage = lambda graph, inst: False
        self.k = 0

    # adapter
    name, unit, per = "fake", "s", 3600.0

    def pool(self, spec):
        return list(range(self.pool_n))

    def classify(self, ep):
        return ("ok", "", 0) if (ep / "result.json").exists() else ("retry", "no result", 0)

    def analyze(self, rdir, title, iteration, graph=None, cycle="control"):
        res = [json.loads((d / "result.json").read_text()) for d in sorted(rdir.glob("ep*")) if (d / "result.json").exists()]
        return {"results": res}, [], f"# {title}\n{len(res)} episodes\n"

    def evidence(self, ws, rdir, diags):
        pass

    # jobs
    def submit(self, ad, graph, inst, ep):
        ep.mkdir(parents=True, exist_ok=True)
        self.submits.append((graph.name, inst))
        if not self.outage(graph, inst):
            (ep / "result.json").write_text(json.dumps({"instance": inst, "valid": True, "success": inst % 10 < q_of(graph),
                                                        "cycle_time": 100.0, "score": None}))
        (ep / "DONE").write_text("1")
        return "0"

    # agent
    def run(self, ws, n, incumbent, model=None, effort=None, agent_verify=True, stamp=None, **kw):
        self.agent_calls += 1
        self.stamps.append(stamp)
        g = ws / "graph"
        d = self.deltas.pop(0)
        self.k += 1
        if d is None:
            shutil.rmtree(g, ignore_errors=True)
            U._copy_graph(incumbent, g)
        else:
            make_graph(g, q_of(incumbent) + d, 1000 + self.k)
        (g / "UPDATE.md").write_text("fake")
        return {"calls": [{"role": "update", "exit": 0, "wall_s": 0, "limited": False}], "invalid": [],
                "audit": U.audit_dirs(incumbent, g)}

    def prepare(self, ws, *a, stamp=None, **k):
        self.ws.append(ws)
        ws.mkdir(parents=True, exist_ok=True)


def install(w: World) -> None:
    S._submit, S._alive, S._cancel = w.submit, (lambda j: False), (lambda j: None)
    S.time = Clock()
    U.run, U.prepare, U.done_before = w.run, w.prepare, (lambda ws, stamp=None: False)
    adapters.get = lambda name: w


def loop(w: World, extra: list[str]) -> list[dict]:
    install(w)
    tmp = w.tmp
    g0 = tmp / "g0"
    if not g0.exists():
        make_graph(g0, 2)
        (tmp / "task.txt").write_text("fake task")
    sys.argv = ["selflearn", "--run", str(tmp / "run"), "--adapter", "fake", "--g0", str(g0),
                "--task", str(tmp / "task.txt")] + extra
    S.main()
    hp = tmp / "run" / "history.json"
    return json.loads(hp.read_text()) if hp.exists() else []


def exit_code(fn) -> int | str | None:
    try:
        fn()
    except SystemExit as e:
        return e.code
    return None


# ---------------------------------------------------------------- protocol (findings 0, 1, 7, 13, 25)
def test_cycle_time_compared_on_instances_both_solved():
    inc = [R(1, succ=True, ct=100), R(2, succ=False)]
    cand = [R(1, succ=True, ct=100), R(2, succ=True, ct=300)]  # newly solves a slower instance
    bad, why = P.degrades(cand, inc)
    assert not bad, why
    slower = [R(1, succ=True, ct=120), R(2, succ=True, ct=300)]
    bad, why = P.degrades(slower, inc)
    assert bad and "cycle time 120.00 > 100.00" in why, why
    # no instance solved by both: the cycle-time check is skipped
    c = P.compare([R(1, succ=True, ct=500), R(2)], [R(1), R(2, succ=True, ct=10)])
    assert not c.bad and "cycle time" not in c.why, c.why


def test_tiebreak_score_is_opt_in():
    inc = [R(i, score=40) for i in range(30)]
    worse = [R(i, score=0) for i in range(30)]
    assert not P.degrades(worse, inc)[0]                           # the paper's rule cannot tell
    bad, why = P.degrades(worse, inc, tiebreak="score")
    assert bad and "tiebreak=score" in why, why
    better = [R(i, score=50) for i in range(30)]
    c = P.compare(better, inc, tiebreak="score")
    assert not c.bad and c.dJ == 0 and c.dscore == 10
    step = {"accepted": True, "dJ": c.dJ, "dscore": c.dscore}
    assert P.progressed(step, 0.0, "score") and not P.progressed(step, 0.0, None)
    # a success-rate gain is never blocked by the score
    up = [R(i, succ=i == 0, score=0) for i in range(30)]
    assert not P.degrades(up, inc, tiebreak="score")[0]
    assert "tiebreak" in S.PROTOCOL_KEYS


def test_plateau_on_paired_gains():
    acc = lambda dJ: {"accepted": True, "dJ": dJ, "dscore": None}  # noqa: E731
    rej = {"accepted": False, "dJ": 0.06, "dscore": None}           # a rejected update's noise never counts
    assert not P.plateau([acc(0.3), rej, rej], 3, 0.0)
    assert P.plateau([acc(0.3), rej, rej, rej], 3, 0.0)
    assert not P.plateau([rej, rej, acc(0.01)], 3, 0.0)
    assert P.plateau([rej, rej, acc(0.01)], 3, 0.02)


def test_loop_records_paired_gains_and_no_J_for_invalid():
    w = World(Path(tempfile.mkdtemp()), [3, None, -1, 0, 0])
    h = loop(w, ["--n", "20", "--accept-n", "100", "--patience", "3", "--iters", "5"])
    assert [x["accepted"] for x in h[:3]] == [True, False, False], [x["verdict"] for x in h]
    assert h[0]["dJ"] > 0 and h[1]["J"] is None and h[1]["dJ"] is None  # invalid: nothing measured, nothing seeded
    assert h[0]["accept_incumbent"]["n"] == 100 and h[0]["J"] == h[0]["accept_candidate"]["J"]


def test_failing_checked_before_plateau_and_invalid_not_in_plateau():
    w = World(Path(tempfile.mkdtemp()), [3, None, None, None, None, None, 0])
    h = loop(w, ["--n", "10", "--accept-n", "20", "--patience", "3", "--fail-patience", "5", "--iters", "10"])
    assert len(h) == 6 and all(x["verdict"].startswith("INVALID") for x in h[1:]), [x["verdict"] for x in h]
    assert "failed before rehearsal" in (w.tmp / "run" / "loop.log").read_text()
    w = World(Path(tempfile.mkdtemp()), [3, None, None, None, 0])
    h = loop(w, ["--n", "10", "--accept-n", "20", "--patience", "3", "--fail-patience", "3", "--iters", "10"])
    assert len(h) == 4 and "failed before rehearsal" in (w.tmp / "run" / "loop.log").read_text()


# ---------------------------------------------------------------- outages (finding 6) + candidate marker (5, 10)
def test_rehearsal_outage_exits_without_history():
    w = World(Path(tempfile.mkdtemp()), [3])
    w.outage = lambda g, i: True
    assert exit_code(lambda: loop(w, ["--n", "10", "--accept-n", "20", "--iters", "1"])) == 3
    assert not (w.tmp / "run" / "history.json").exists() and w.agent_calls == 0
    w.outage = lambda g, i: False
    h = loop(w, ["--n", "10", "--accept-n", "20", "--iters", "1"])
    assert len(h) == 1 and h[0]["accepted"] and h[0]["rehearsal"]["n"] == 10


def test_acceptance_outage_then_resume_reuses_candidate():
    w = World(Path(tempfile.mkdtemp()), [3, 99])
    w.outage = lambda g, i: g.name == "candidate_graph"
    args = ["--n", "10", "--accept-n", "20", "--iters", "1"]
    assert exit_code(lambda: loop(w, args)) == 3
    itd = w.tmp / "run" / "iter_00"
    assert not (itd / "DECISION.json").exists() and not (w.tmp / "run" / "history.json").exists()
    assert (itd / "CANDIDATE.json").exists()
    ino = os.stat(itd / "candidate_graph").st_ino
    w.outage = lambda g, i: False
    h = loop(w, args)
    assert w.agent_calls == 1, "the agent must not run again while the candidate marker matches"
    assert os.stat(itd / "candidate_graph").st_ino == ino, "candidate_graph must not be re-copied on resume"
    assert h[0]["accepted"] and q_of(w.tmp / "run" / "best") == 5


def test_stale_candidate_is_replaced_and_its_episodes_discarded():
    w = World(Path(tempfile.mkdtemp()), [3, 4])
    w.outage = lambda g, i: g.name == "candidate_graph" and i % 10 < 6  # most candidate episodes die
    args = ["--n", "10", "--accept-n", "20", "--iters", "1", "--max-tries", "1"]
    assert exit_code(lambda: loop(w, args)) == 3
    itd = w.tmp / "run" / "iter_00"
    make_graph(itd / "candidate_graph", 7)  # the marker no longer matches the graph
    before = sum(1 for g, _ in w.submits if g == "candidate_graph")
    w.outage = lambda g, i: False
    h = loop(w, args)
    assert w.agent_calls == 2
    cand_runs = sum(1 for g, _ in w.submits if g == "candidate_graph") - before
    assert cand_runs == 20, f"every candidate episode is re-run for the new candidate, got {cand_runs}"
    assert q_of(w.tmp / "run" / "best") == 6 and h[0]["accepted"]


def test_acceptance_needs_half_the_instances_valid_for_both():
    w = World(Path(tempfile.mkdtemp()), [3])
    w.outage = lambda g, i: g.name == "candidate_graph" and i % 10 < 6  # 60% of the candidate's episodes die
    assert exit_code(lambda: loop(w, ["--n", "10", "--accept-n", "50", "--iters", "1", "--max-tries", "1"])) == 3
    assert not (w.tmp / "run" / "iter_00" / "DECISION.json").exists()


# ---------------------------------------------------------------- crash-safe install (findings 2, 4)
def test_crash_while_installing_best_resumes_from_decision():
    w = World(Path(tempfile.mkdtemp()), [3])
    real, n = S._install_graph, [0]

    def crashing(src, dst):
        if dst.name == "best":
            n[0] += 1
            if n[0] == 2:  # the 1st install of best is the G0 seed; the 2nd installs the accepted candidate
                raise KeyboardInterrupt("killed while installing best")
        real(src, dst)

    install(w)
    S._install_graph = crashing
    args = ["--n", "10", "--accept-n", "20", "--iters", "1"]
    try:
        loop(w, args)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("the simulated crash did not happen")
    finally:
        S._install_graph = real
    run = w.tmp / "run"
    assert (run / "iter_00" / "DECISION.json").exists() and not (run / "history.json").exists()
    h = loop(w, args)
    assert w.agent_calls == 1 and len(h) == 1 and h[0]["accepted"] and not h[0]["verdict"].startswith("INVALID")
    assert q_of(run / "best") == 5 and q_of(run / "G_star") == 5 and q_of(run / "graph_after_iter_00") == 5


def test_recover_interrupted_swap():
    d = Path(tempfile.mkdtemp())
    dst = d / "best"
    make_graph(d / "best.old", 1)
    make_graph(d / "best.new", 9)        # died between the renames: .new is complete
    S._recover(dst)
    assert q_of(dst) == 9 and not (d / "best.old").exists() and not (d / "best.new").exists()
    make_graph(d / "best.new", 4)        # died while filling .new: it is dropped, dst kept
    S._recover(dst)
    assert q_of(dst) == 9 and not (d / "best.new").exists()


def test_best_is_never_reseeded_from_g0():
    w = World(Path(tempfile.mkdtemp()), [3, 1])
    args = ["--n", "10", "--accept-n", "20", "--iters", "2"]
    h = loop(w, args)
    assert len(h) == 2 and q_of(w.tmp / "run" / "best") == 6
    shutil.rmtree(w.tmp / "run" / "best")
    loop(w, args)
    assert q_of(w.tmp / "run" / "best") == 6
    shutil.rmtree(w.tmp / "run" / "best")
    shutil.rmtree(w.tmp / "run" / "graph_after_iter_01")
    assert "never re-seeded" in str(exit_code(lambda: loop(w, args)))


# ---------------------------------------------------------------- workspace key + stamp (findings 8, 20)
def test_workspace_key_and_stamp():
    w = World(Path(tempfile.mkdtemp()), [3])
    loop(w, ["--n", "10", "--accept-n", "20", "--iters", "1"])
    run = (w.tmp / "run").resolve()
    ws, st = w.ws[0], w.stamps[0]
    assert ws.parent.name == f"run-{hashlib.sha1(str(run).encode()).hexdigest()[:8]}" and ws.name == "iter_00"
    assert st["run"] == str(run) and st["iter"] == 0
    assert st["report_sha256"] == hashlib.sha256((run / "iter_00" / "REPORT.md").read_text().encode()).hexdigest()
    assert st["incumbent_sha256"] == S.graph_sha(run / "G0") and json.loads(json.dumps(st)) == st


# ---------------------------------------------------------------- pool checks (finding 12)
def test_pool_shortfall_fails_fast():
    w = World(Path(tempfile.mkdtemp()), [3], pool=35)
    assert "allow-shortfall" in str(exit_code(lambda: loop(w, ["--n", "30", "--accept-n", "100", "--iters", "1"])))
    w = World(Path(tempfile.mkdtemp()), [3], pool=35)
    assert "none is left" in str(exit_code(lambda: loop(w, ["--n", "35", "--accept-n", "10", "--iters", "1",
                                                            "--allow-shortfall"])))
    w = World(Path(tempfile.mkdtemp()), [3], pool=35)
    h = loop(w, ["--n", "20", "--accept-n", "100", "--iters", "1", "--allow-shortfall"])
    assert len(h[0]["instances"]["accept"]) == 15


def test_old_config_without_tiebreak_resumes():
    w = World(Path(tempfile.mkdtemp()), [3])
    args = ["--n", "10", "--accept-n", "20", "--iters", "1"]
    loop(w, args)
    cfg = w.tmp / "run" / "config.json"
    c = json.loads(cfg.read_text())
    c.pop("tiebreak")
    cfg.write_text(json.dumps(c))
    assert len(loop(w, args)) == 1  # a config.json from before --tiebreak existed must not refuse the resume


# ---------------------------------------------------------------- job robustness (findings 9, 14, 15)
def test_launcher_alive_and_cancel():
    """launcher.py: a local job is alive while its process runs, dead after it exits (reaped), cancelled with its
    whole process group; a job id whose pid was recycled (other start time) or that is not local counts as dead."""
    import launcher
    with tempfile.TemporaryDirectory() as t:
        log = Path(t) / "job.log"
        job = launcher.submit(["bash", "-c", "echo gpu=$CUDA_VISIBLE_DEVICES; sleep 30 & wait"], log=log, gpu="7")
        assert job.startswith("local:") and job.endswith(":7"), job
        assert REAL_ALIVE(job)
        deadline = _time.time() + 10
        while not log.read_text() and _time.time() < deadline:  # the job's first line, before it is cancelled
            _time.sleep(0.05)
        pid, ticks, gpu = launcher._parse(job)
        assert not REAL_ALIVE(f"local:{pid}:{int(ticks) + 1}:{gpu}")  # same pid, another process
        assert not REAL_ALIVE("12345") and not REAL_ALIVE("local:x")  # not a local job id
        launcher.cancel(job, grace_s=5)
        assert not REAL_ALIVE(job)
        assert log.read_text().startswith("gpu=7"), log.read_text()
        done = launcher.submit(["true"], gpu="0")
        deadline = _time.time() + 10
        while REAL_ALIVE(done) and _time.time() < deadline:
            _time.sleep(0.05)
        assert not REAL_ALIVE(done)
    old = {k: os.environ.get(k) for k in ("GAP_ALPHA_GPUS", "GAP_ALPHA_JOBS_PER_GPU")}
    try:
        os.environ.update(GAP_ALPHA_GPUS="1,3", GAP_ALPHA_JOBS_PER_GPU="2")
        assert launcher.gpus() == ["1", "3"] and launcher.capacity() == 4
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


class _Ad:
    """classify() from the marker files the fake submit writes."""
    def classify(self, ep):
        if (ep / "OK").exists():
            return ("ok", "", 0)
        if (ep / "HANG").exists():
            return ("retry", "timed out before the graph started (infrastructure)", 0)
        if (ep / "VLMDOWN").exists():
            return ("retry", "VLM backend unavailable (infrastructure)", 0)
        return ("retry", "VLM session limit", 1800) if (ep / "LIMIT").exists() else ("retry", "no result", 0)


# shaped like a launcher's stderr when the full disk refused its job dir: a traceback ending in an OSError naming ENOSPC
NAS_TRACEBACK = ('Traceback (most recent call last):\n  File "/opt/launch/submit", line 363, in <module>\n'
                 '    main()\n  File "/opt/launch/submit", line 358, in main\n'
                 'OSError: [Errno 28] No space left on device\n')


# the end-of-job files (DONE, result.json) of a job that died without a result (no reward line), by how it ended
_END_FILES = {
    "crash": {"DONE": "rc=139\n", "result.json": '{"rc": 139, "reward": null}\n'},  # it wrote them: disk fine
    "dojo": {"DONE": "rc=1\n"},  # the same, from jobs/episode_robodojo.sh, which writes no result.json
    "empty": {"DONE": "", "result.json": ""},  # created, data refused: a disk write outage's footprint
    "half": {"DONE": "rc=1\n", "result.json": ""},  # result.json refused, DONE written a moment later
}


def _rehearse(tmp, script, max_tries=3, alive=lambda j: False, cancels=None, max_startup_tries=6):
    """script(ep, k) -> 'ok' | 'limit' | 'hang' | 'dead' (no DONE) | a key of _END_FILES (no result, with those
    files) | 'launch' (the launch raises) | 'nas' (a launch the full disk refused: its traceback) | 'nas_os' (ENOSPC
    in the submitter) for the k-th submission of ep."""
    count = {}

    def submit(ad, graph, inst, ep):
        k = count[ep] = count.get(ep, 0) + 1
        what = script(ep, k)
        if what == "launch":
            raise subprocess.CalledProcessError(1, "launch", stderr="Socket timed out")
        if what == "nas":
            raise subprocess.CalledProcessError(1, "launch", stderr=NAS_TRACEBACK)
        if what == "nas_os":
            raise OSError(errno.ENOSPC, "No space left on device")
        ep.mkdir(parents=True, exist_ok=True)
        (ep / "JOB").write_text(f"{k}\n")
        if what in _END_FILES:
            for name, text in _END_FILES[what].items():
                (ep / name).write_text(text)
        elif what != "dead":
            (ep / {"ok": "OK", "limit": "LIMIT", "hang": "HANG", "vlm": "VLMDOWN"}[what]).write_text("1")
            (ep / "DONE").write_text("1")
        return str(k)

    S._submit, S._alive = submit, alive
    S._cancel = (lambda j: cancels.append(j)) if cancels is not None else (lambda j: None)
    S.time = Clock()
    run = tmp / "run"
    run.mkdir(parents=True, exist_ok=True)
    S.rehearse(run, _Ad(), [(tmp, 0, tmp / "r" / "ep0")], 4, max_tries, max_startup_tries)
    return count


def test_startup_hangs_use_no_tries_and_have_their_own_cap():
    ep = lambda t: t / "r" / "ep0"
    # 2 deaths + 4 startup hangs + ok: the hangs use none of the 3 regular tries
    tmp = Path(tempfile.mkdtemp())
    seq = ["dead", "hang", "hang", "dead", "hang", "hang", "ok"]
    c = _rehearse(tmp, lambda e, k: seq[k - 1], max_tries=3)
    assert (ep(tmp) / "OK").exists() and c[ep(tmp)] == 7
    # endless startup hangs: excluded after max_startup_tries
    tmp = Path(tempfile.mkdtemp())
    c = _rehearse(tmp, lambda e, k: "hang", max_startup_tries=4)
    assert c[ep(tmp)] == 4 and not (ep(tmp) / "OK").exists()
    assert "giving up after 4 startup hangs" in (tmp / "run" / "loop.log").read_text()


def test_vlm_outages_share_the_startup_cap():
    ep = lambda t: t / "r" / "ep0"
    tmp = Path(tempfile.mkdtemp())
    seq = ["dead", "vlm", "hang", "dead", "vlm", "ok"]  # 2 deaths < 3 tries; 3 infra retries < 6
    c = _rehearse(tmp, lambda e, k: seq[k - 1], max_tries=3)
    assert (ep(tmp) / "OK").exists() and c[ep(tmp)] == 6
    tmp = Path(tempfile.mkdtemp())
    seq = ["vlm", "hang", "vlm", "ok"]
    c = _rehearse(tmp, lambda e, k: seq[k - 1], max_startup_tries=3)
    assert c[ep(tmp)] == 3 and not (ep(tmp) / "OK").exists()


def test_limit_holds_use_no_tries():
    tmp = Path(tempfile.mkdtemp())
    c = _rehearse(tmp, lambda ep, k: "limit" if k <= 5 else "ok", max_tries=3)
    assert (tmp / "r" / "ep0" / "OK").exists() and c[tmp / "r" / "ep0"] == 6
    tmp = Path(tempfile.mkdtemp())
    assert exit_code(lambda: _rehearse(tmp, lambda ep, k: "limit")) == 2


def test_launch_failure_is_retried_then_bounded():
    tmp = Path(tempfile.mkdtemp())
    _rehearse(tmp, lambda ep, k: "launch" if k <= 3 else "ok")
    assert (tmp / "r" / "ep0" / "OK").exists()
    tmp = Path(tempfile.mkdtemp())
    assert exit_code(lambda: _rehearse(tmp, lambda ep, k: "launch")) == 3


def test_lost_job_is_cancelled_before_resubmission():
    tmp = Path(tempfile.mkdtemp())
    cancels = []
    _rehearse(tmp, lambda ep, k: "dead" if k == 1 else "ok", cancels=cancels)
    assert cancels == ["1"], cancels


# ---------------------------------------------------------------- disk write outages
class _Os:
    """selflearn's `os` with some calls replaced (how the disk write probe sees a full disk)."""
    def __init__(self, **over):
        self.__dict__.update(over)

    def __getattr__(self, name):
        return getattr(os, name)


def _fail(err):
    def f(*a, **k):
        raise OSError(err, os.strerror(err))
    return f


def _probes(run: Path) -> list:
    return sorted(p.name for p in run.glob(".nas_probe_*"))


def _no_exit(fn):
    """fn() where an exit (SystemExit: rehearse gave up) is a test failure, not the end of the test run."""
    try:
        return fn()
    except SystemExit as e:
        raise AssertionError(f"rehearse exited with code {e.code}") from None


def _clean_nas(fn):
    """Run fn with selflearn's disk state reset before and after (module state) and its real `os` restored."""
    S._nas_full_at = None
    real_os = S.os
    try:
        return fn()
    finally:
        S._nas_full_at = None
        S.os = real_os


def test_nas_error_detection():
    assert S._nas_error(OSError(errno.ENOSPC, "No space left on device")) == "[Errno 28] No space left on device"
    assert S._nas_error(OSError(errno.EDQUOT, "Disk quota exceeded"))
    assert S._nas_error(subprocess.CalledProcessError(1, "launch", stderr=NAS_TRACEBACK)) == \
        "OSError: [Errno 28] No space left on device"
    assert S._nas_error(subprocess.CalledProcessError(1, "launch", output=b"x\nwrite: Disk quota exceeded\n"))
    assert S._nas_error(RuntimeError("cannot save job.json: [Errno 28] No space left on device"))
    assert S._nas_error(subprocess.CalledProcessError(1, "launch", stderr="Socket timed out")) is None
    assert S._nas_error(OSError(errno.EACCES, "Permission denied")) is None


def test_nas_outage_death_uses_no_try():
    """A job that died without a result and left the outage's footprint (no DONE, or an empty DONE or result.json)
    while this process saw ENOSPC (here noted at each submission, as by a refused launch) takes the disk-full hold:
    no try used, 10 min hold, logged. Without an outage the same death uses a try, as before (the write probe
    decides, and leaves no file)."""
    def body():
        tmp = Path(tempfile.mkdtemp())
        seq, at = ["dead", "empty", "half", "dead", "empty", "ok"], []

        def script(e, k):
            at.append(S.time.time())
            S._note_nas_full(OSError(errno.ENOSPC, "No space left on device"))
            return seq[k - 1]
        c = _no_exit(lambda: _rehearse(tmp, script, max_tries=3))
        assert (tmp / "r" / "ep0" / "OK").exists() and c[tmp / "r" / "ep0"] == 6, c
        assert min(b - a for a, b in zip(at, at[1:])) >= S.DISK_FULL_HOLD_S, at
        text = (tmp / "run" / "loop.log").read_text()
        assert text.count("r/ep0 disk full (infrastructure): no result during a disk write outage; requeued (try 1)") == 5
        assert "holding new submissions 10 min" in text and "giving up" not in text, text
        S._nas_full_at = None
        tmp = Path(tempfile.mkdtemp())
        c = _no_exit(lambda: _rehearse(tmp, lambda e, k: "dead", max_tries=3))
        text = (tmp / "run" / "loop.log").read_text()
        assert c[tmp / "r" / "ep0"] == 3 and "r/ep0 no result; giving up after 3 tries" in text, text
        assert "disk full" not in text and S._nas_full_at is None and _probes(tmp / "run") == []
    _clean_nas(body)


def test_nas_outage_death_is_capped_per_episode():
    """With nothing seen by the process, the write probe in the run dir decides; while the disk refuses it, an
    episode that keeps dying is a disk-full hold each time, excluded after max_startup_tries (not max_tries)."""
    def body():
        S.os = _Os(fsync=_fail(errno.ENOSPC))
        tmp = Path(tempfile.mkdtemp())
        c = _no_exit(lambda: _rehearse(tmp, lambda e, k: "dead", max_tries=3, max_startup_tries=4))
        text = (tmp / "run" / "loop.log").read_text()
        assert c[tmp / "r" / "ep0"] == 4 and not (tmp / "r" / "ep0" / "OK").exists(), c
        assert "during a disk write outage; giving up after 4 infrastructure retries (episode excluded)" in text, text
        assert _probes(tmp / "run") == []
    _clean_nas(body)


def _open_spy(opened: list):
    def spy(path, *a):
        opened.append(Path(path))
        return os.open(path, *a)
    return spy


def test_nas_outage_crash_that_wrote_its_files_uses_a_try():
    """Review F1: a job that wrote DONE "rc=N" (and its result.json, when its episode script writes one) died while the disk
    took writes, so its death keeps classify()'s verdict even inside an outage window (here an ENOSPC noted at each
    submission): a try each time, excluded after max_tries. No probe is made for it, with or without an outage."""
    def body():
        for outage in (True, False):
            tmp, opened = Path(tempfile.mkdtemp()), []
            S.os = _Os(open=_open_spy(opened))
            seq = ["crash", "dojo", "crash"]

            def script(e, k):
                if outage:
                    S._note_nas_full(OSError(errno.ENOSPC, "No space left on device"))
                return seq[k - 1]
            c = _no_exit(lambda: _rehearse(tmp, script, max_tries=3))
            text = (tmp / "run" / "loop.log").read_text()
            assert c[tmp / "r" / "ep0"] == 3 and "r/ep0 no result; giving up after 3 tries (episode excluded)" in text, \
                (outage, text)
            assert "r/ep0 no result; requeued (try 2)" in text and "r/ep0 no result; requeued (try 3)" in text, text
            assert "disk full" not in text and opened == [], (outage, text, opened)
            S._nas_full_at = None
    _clean_nas(body)


def test_stale_log_enospc_leaves_a_death_a_try():
    """Review F1: after an outage the NFS client reports a failed write once more on that file's next write
    Such an ENOSPC in log() while a probe of a new file passes does not mark the disk full,
    so a death right after (no DONE) still uses a try and is excluded after max_tries."""
    import builtins
    real_open = builtins.open

    def body():
        tmp = Path(tempfile.mkdtemp())
        stale = [True]

        def once(f, *a, **k):
            if str(f).endswith("loop.log") and stale[0]:
                stale[0] = False
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_open(f, *a, **k)
        old = os.environ.get("GAP_ALPHA_TMP")
        os.environ["GAP_ALPHA_TMP"] = str(tmp / "local")
        builtins.open = once
        try:
            c = _no_exit(lambda: _rehearse(tmp, lambda e, k: "dead", max_tries=3))
        finally:
            builtins.open = real_open
            os.environ.pop("GAP_ALPHA_TMP") if old is None else os.environ.__setitem__("GAP_ALPHA_TMP", old)
        assert not stale[0], "the stale ENOSPC was never raised"
        text = (tmp / "run" / "loop.log").read_text()
        assert c[tmp / "r" / "ep0"] == 3 and "r/ep0 no result; giving up after 3 tries" in text, (c, text)
        assert "disk full" not in text and S._nas_full_at is None and _probes(tmp / "run") == []
        assert "rehearsal: 1 episode(s) to run" in next((tmp / "local").glob("loop_log_fallback_*")).read_text()
    _clean_nas(body)


def test_nas_probe_is_always_removed():
    """_nas_full(): a recent ENOSPC answers without a probe; else a write + fsync probe with a unique name in the
    run dir, removed whether it succeeds or the disk refuses it (fsync, or only close on NFS); only ENOSPC/EDQUOT
    count."""
    def body():
        run = Path(tempfile.mkdtemp())
        S.time = Clock()
        opened = []

        def spy(path, *a):
            opened.append(Path(path))
            return os.open(path, *a)
        sizes = []

        def wspy(fd, data):
            sizes.append(len(data))
            return os.write(fd, data)
        S.os = _Os(open=spy, write=wspy)
        assert not S._nas_full(run) and S._nas_full_at is None and _probes(run) == []
        assert len(opened) == 1 and opened[0].parent == run and opened[0].name.startswith(".nas_probe_")
        assert sizes == [65536], sizes  # data, not just metadata: more than a file system may keep inline
        assert not S._nas_full(run) and len(opened) == 2 and opened[0] != opened[1]  # a unique name each time
        S.os = _Os(open=spy, fsync=_fail(errno.ENOSPC))
        assert S._nas_full(run) and S._nas_full_at == S.time.time() and _probes(run) == []
        n = len(opened)
        S.time.sleep(S.NAS_FULL_WINDOW_S - 1)
        assert S._nas_full(run) and len(opened) == n  # within the window: no probe
        S.time.sleep(2)
        S.os = _Os(open=spy)
        assert not S._nas_full(run) and len(opened) == n + 1 and _probes(run) == []

        def close_full(fd):
            os.close(fd)
            raise OSError(errno.ENOSPC, "No space left on device")
        S._nas_full_at = None
        S.os = _Os(close=close_full)
        assert S._nas_full(run) and _probes(run) == []
        S._nas_full_at = None
        S.os = _Os(fsync=_fail(errno.EACCES))  # refused, but not for space: not an outage
        assert not S._nas_full(run) and S._nas_full_at is None and _probes(run) == []
        S.os = _Os(write=_fail(errno.EDQUOT))
        assert S._nas_full(run) and _probes(run) == []
    _clean_nas(body)


def test_log_enospc_is_checked_with_a_probe():
    """log(): a loop.log write the disk refuses (ENOSPC) starts a write probe of a new file in the run dir; only if
    the disk refuses that too is the disk marked full for _nas_full() (review F1: a stale ENOSPC after an outage, with
    the probe passing, marks nothing). Another error starts no probe. Each line reaches the local fallback."""
    import builtins
    real_open = builtins.open

    def body():
        tmp = Path(tempfile.mkdtemp())
        run = tmp / "run"
        run.mkdir()
        S.time = Clock()
        err, opened = [errno.EACCES], []

        def refused(f, *a, **k):
            if str(f).endswith("loop.log"):
                raise OSError(err[0], os.strerror(err[0]))
            return real_open(f, *a, **k)
        old = os.environ.get("GAP_ALPHA_TMP")
        os.environ["GAP_ALPHA_TMP"] = str(tmp / "local")
        builtins.open = refused
        try:
            S.os = _Os(open=_open_spy(opened))
            S.log(run, "a line")
            assert S._nas_full_at is None and opened == [], opened
            err[0] = errno.ENOSPC
            S.log(run, "a stale error")  # the probe passes
            assert S._nas_full_at is None and len(opened) == 1 and opened[0].parent == run and _probes(run) == []
            S.os = _Os(open=_open_spy(opened), fsync=_fail(errno.ENOSPC))
            S.log(run, "another line")  # the probe is refused too: an outage
            assert S._nas_full_at == S.time.time() and len(opened) == 2 and _probes(run) == []
        finally:
            builtins.open = real_open
            os.environ.pop("GAP_ALPHA_TMP") if old is None else os.environ.__setitem__("GAP_ALPHA_TMP", old)
        S.os = _Os(open=_fail(errno.EIO))  # a probe now would say "not full"
        assert S._nas_full(run)
        fb = next((tmp / "local").glob("loop_log_fallback_*")).read_text()
        assert all(m in fb for m in ("a line", "a stale error", "another line")), fb
    _clean_nas(body)


def test_nas_refused_launch_holds_and_is_bounded_by_time():
    """An launch the disk refused (a launcher's ENOSPC traceback, or ENOSPC in the submitter) holds 10 min and does
    not count toward MAX_SUBMIT_FAILS: 25 in a row (4 h) still end ok. MAX_NAS_HOLD_S without a successful launch
    exits with code 3; a successful launch restarts that clock. Other launch failures: as before."""
    def body():
        tmp = Path(tempfile.mkdtemp())
        at = []

        def script(e, k):
            at.append(S.time.time())
            if k > 200:
                raise AssertionError("disk-refused launch holds are not bounded")
            return ("nas" if k % 2 else "nas_os") if k <= 25 else "ok"
        c = _no_exit(lambda: _rehearse(tmp, script))
        text = (tmp / "run" / "loop.log").read_text()
        assert (tmp / "r" / "ep0" / "OK").exists() and c[tmp / "r" / "ep0"] == 26, c
        assert min(b - a for a, b in zip(at, at[1:])) >= S.SUBMIT_NAS_HOLD_S, at
        assert text.count("    launch failed: the disk refused a write (") == 25 and "stop:" not in text, text
        assert text.count("[Errno 28] No space left on device); disk full (infrastructure): holding new submissions "
                          "10 min (not counted toward the 20 launch failures;") == 25, text
        assert "retrying in 60 s" not in text

        tmp, at = Path(tempfile.mkdtemp()), []

        def always(e, k):
            at.append(S.time.time())
            if k > 200:
                raise AssertionError("disk-refused launch holds are not bounded")
            return "nas"
        assert exit_code(lambda: _rehearse(tmp, always)) == 3
        text = (tmp / "run" / "loop.log").read_text()
        assert len(at) == S.MAX_NAS_HOLD_S // S.SUBMIT_NAS_HOLD_S + 1 and at[-1] - at[0] >= S.MAX_NAS_HOLD_S, at
        assert "stop: the disk has refused job launches for 6.0 h without a successful launch" in text, text

        tmp = Path(tempfile.mkdtemp())
        seq = ["nas"] * 30 + ["hang"] + ["nas"] * 30 + ["ok"]  # 5 h, a successful launch, 5 h
        c = _no_exit(lambda: _rehearse(tmp, lambda e, k: seq[k - 1]))
        assert (tmp / "r" / "ep0" / "OK").exists() and c[tmp / "r" / "ep0"] == 62, c
        S._nas_full_at = None
        tmp = Path(tempfile.mkdtemp())
        assert exit_code(lambda: _rehearse(tmp, lambda ep, k: "launch")) == 3  # other failures: still 20
        assert "stop: job launch failed 21 times in a row (Socket timed out)" in (tmp / "run" / "loop.log").read_text()
    _clean_nas(body)


def test_candidate_crash_counts_as_failure():
    import protocol as P2
    inc = [{"instance": i, "valid": True, "success": True, "cycle_time": 100.0, "score": None} for i in range(10)]
    cand = [{"instance": i, "valid": i >= 3, "success": i >= 3, "cycle_time": 90.0, "score": None} for i in range(10)]
    c = P2.compare(cand, inc)
    assert c.bad and "counted as failures" in c.why and c.n_common == 10, c


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            fn()
            print("ok  ", name)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
