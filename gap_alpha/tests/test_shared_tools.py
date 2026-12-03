"""Shared perception servers (GAP_SHARED_TOOLS=1): the gap_alpha side.

S1 an episode marked "[shared-tools] INFRA:" is infrastructure (classify, diagnose, selflearn.INFRA)
S3 rehearse(take=_take_fifo) puts both arms of an instance in one job, in the spec's order, also after a resume
   or retries (an arm to rerun waits for its partner while that one still runs, in any job; also a pair whose
   job was lost in a disk write outage); the default never mixes graphs and is unchanged
S5 selflearn refuses GAP_SHARED_TOOLS=1 without --shared-tools
S6 jobs/batch.sh: flag off runs the episodes side by side; flag on starts the broker and exports its sockets;
   fallbacks
S7 jobs/batch.sh end to end: 6 episodes, 3 at a time, one shared fake server

    python3 gap_alpha/tests/test_shared_tools.py

S6/S7 run the broker and the episodes with GAP_TEST_PY (default: this interpreter, which needs msgpack/numpy);
they use only the CPU. Socket dirs go under GAP_SHARED_TOOLS_SOCKROOT (as in jobs/batch.sh and
gap-core/tests/test_rpc_shared.py), else the temp dir: AF_UNIX paths must stay under 108 bytes
(TMPDIR=/tmp/<short> if the default is long).
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent      # gap_alpha/
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import selflearn as SL  # noqa: E402
import snapshots as S  # noqa: E402
from adapters.libero import Libero  # noqa: E402

ATTACH = REPO / "gap-core" / "src" / "gap_core" / "rpc" / "attach.py"
BROKER = REPO / "gap-core" / "src" / "gap_core" / "rpc" / "broker.py"
PY = os.environ.get("GAP_TEST_PY") or sys.executable
REASON = "shared tool server lost (infrastructure)"
BOOT = ("host=node8 job=1 graph=g task=libero_object_all_variance/0 seed=1990000\n"
        "2026-11-17 13:02:01,000 [INFO] gap_core.rpc.client: [tool-bundle:sam3] spawning: /venv/bin/python -I -S "
        "/repo/gap-core/src/gap_core/rpc/attach.py --socket /tmp/gapsh-x/sam3.sock --bundle sam3 --bundle-dir /b\n")
STARTED = "2026-11-17 13:02:04,196 [INFO] gap.runtime.executor: --- Subgraph 'target_sg' ---\n"
WIN = "SUCCESS (exit=success, 99.0s)\nreward: 1.0000  success=True\n"
FRESH = "fresh VAB scene: libero_object_all_variance/0 seed 1990000\n"  # the scene of BOOT's seed was applied
MARK = ("[shared-tools] INFRA: shared sam3 server lost: server exited (signal SIGABRT) during sam3.segment_box "
        "(generation 1, job 42); this episode is retried as infrastructure\n")


try:  # a part that needs something this host or checkout does not have: reported, not failed
    import pytest
    Skip = pytest.skip.Exception
except ImportError:
    class Skip(Exception):
        pass


def _mixed_spec(graphs: dict, out: Path, ids: list) -> list:
    """Both arms of every instance next to each other, in a random order fixed by the instance id (the spec a
    paired held-out evaluation of two graphs hands rehearse(take=_take_fifo))."""
    spec = []
    for i in ids:
        pair = [(graphs["G0"], i, out / "G0" / f"ep{i}"), (graphs["Gstar"], i, out / "Gstar" / f"ep{i}")]
        if random.Random(f"heldout-arm:{i}").random() < 0.5:
            pair.reverse()
        spec += pair
    return spec


def _attach_module():
    if not ATTACH.is_file():
        raise Skip(f"{ATTACH} missing")
    spec = importlib.util.spec_from_file_location("gap_shared_attach_t", ATTACH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ep(root: Path, name: str, log: str) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "gap_run.log").write_text(log)
    (d / "DONE").write_text("rc=1\n")
    return d


class _Env:
    """Set environment variables for a block (None unsets), restore them after."""

    def __init__(self, **kv):
        self.kv, self.old = kv, {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.old[k] = os.environ.get(k)
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def __exit__(self, *exc):
        for k, v in self.old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


# ---------------------------------------------------------------- S1
def test_s1_marker_is_infrastructure():
    """The marker wins over the reward line (no regular try for a marked episode without one) and over the
    other infrastructure causes the loss itself produces (a startup hang, an OOM in the crash text)."""
    ad = Libero.__new__(Libero)
    oom = "gap_tool_server[sam3]: SAM3 inference failed: CUDA out of memory. Tried to allocate 20.00 MiB\n"
    tmo = "reward: 0.0000  success=False  (killed by episode timeout)\n"
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        cases = {"won": BOOT + STARTED + MARK + WIN, "died": BOOT + STARTED + MARK,
                 "hang": BOOT + MARK + tmo, "oom": BOOT + STARTED + oom + MARK + WIN}
        for i, (name, log) in enumerate(cases.items()):
            d = _ep(t, f"eplibero_object_all_variance:0:{1990000 + i}", log)
            assert ad.classify(d) == ("retry", REASON, 0), (name, ad.classify(d))
            ep = S.load_episode(d)
            assert ep["shared_lost"]
            dg = S.diagnose(ep)
            assert dg["invalid"] and dg["cause"] == f"INVALID: {REASON}", (name, dg["cause"])
        clean = _ep(t, "eplibero_object_all_variance:0:1990009", BOOT + FRESH + STARTED + WIN)
        assert ad.classify(clean)[0] == "ok"
        dc = S.diagnose(S.load_episode(clean))
        assert not dc["invalid"] and dc["success"]
    assert SL.SHARED_LOST in REASON and any(m in REASON for m in SL.INFRA)
    assert {"GAP_SHARED_TOOLS_DIR", "GAP_SHARED_TOOLS_BUNDLES"} <= set(SL._JOB_PRIVATE)
    a = _attach_module()
    assert S.SHARED_LOST_MARK == a.SHARED_LOST_MARK
    assert S.shared_lost(a.lost_line("sam3", "lost the job's shared tool broker"))


# ---------------------------------------------------------------- S3
ATTEMPTS: Counter = Counter()
MANIFESTS: list[list[tuple[str, object, Path]]] = []


def _fake_submit_batch(ad, items, manifest):
    MANIFESTS.append([(str(g), i, ep) for g, i, ep in items])
    for _, _, ep in items:
        ep.mkdir(parents=True, exist_ok=True)
        ATTEMPTS[ep] += 1
        (ep / "DONE").write_text("rc=0\n")
    return str(len(MANIFESTS))


class _FakeAd:
    name = "fake"

    def __init__(self, lost=(), stale=()):
        self.lost = set(lost)    # episodes whose first attempt was attached to a lost shared server
        self.stale = set(stale)  # episodes a resume finds finished but not ok (attempt 0, before this run)

    def batch_size(self):
        return 6

    def classify(self, ep):
        if (ep in self.lost and ATTEMPTS[ep] == 1) or (ep in self.stale and ATTEMPTS[ep] == 0):
            return "retry", REASON, 0
        return "ok", "", 0


def _rehearse(run: Path, spec, ad, max_jobs: int = 2, alive=lambda jid: False, **kw):
    ATTEMPTS.clear()
    MANIFESTS.clear()
    run.mkdir(parents=True, exist_ok=True)
    saved = SL._submit_batch, SL._alive, SL.time.sleep
    SL._submit_batch, SL._alive, SL.time.sleep = _fake_submit_batch, alive, (lambda s: None)
    try:
        SL.rehearse(run, ad, spec, max_jobs, 1, 6, **kw)  # max_tries 1: a retry that used a try would give up
    finally:
        SL._submit_batch, SL._alive, SL.time.sleep = saved


def _jobs_of(manifests) -> dict:
    """instance -> the indices of the jobs that ran one of its arms"""
    jobs: dict = {}
    for k, m in enumerate(manifests):
        for _, i, _ in m:
            jobs.setdefault(i, set()).add(k)
    return jobs


def test_s3_fifo_batches_hold_complete_pairs():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        graphs = {"G0": t / "graph_G0" / "graph", "Gstar": t / "graph_Gstar" / "graph"}
        ids = [f"libero_object_all_variance:0:{1990000 + j}" for j in range(9)]
        _rehearse(t / "a", _mixed_spec(graphs, t / "a", ids), _FakeAd())  # the loop's default: one graph per job
        assert sum(map(len, MANIFESTS)) == 18 and all(len({g for g, _, _ in m}) == 1 for m in MANIFESTS), MANIFESTS
        spec = _mixed_spec(graphs, t / "b", ids)
        lost = spec[1][2]  # an episode of the first job
        _rehearse(t / "b", spec, _FakeAd(lost=[lost]), take=SL._take_fifo)
        assert [len(m) for m in MANIFESTS] == [6, 6, 6, 1], [len(m) for m in MANIFESTS]
        for m in MANIFESTS[:3]:
            arms = Counter(i for _, i, _ in m)
            assert len(arms) == 3 and set(arms.values()) == {2}, m  # 3 complete pairs per job
            assert len({g for g, _, _ in m}) == 2
        assert MANIFESTS[3] == [(str(spec[1][0]), spec[1][1], lost)]  # requeued at the end, alone
        assert ATTEMPTS[lost] == 2 and all(n == 1 for ep, n in ATTEMPTS.items() if ep != lost)
        text = (t / "b" / "loop.log").read_text()
        assert f"{REASON}; requeued (startup hang / VLM outage 1/6)" in text and "giving up" not in text, text


def test_s3_fifo_keeps_pairs_after_a_resume():
    """A resume queues an arm whose partner finished ok alone at its spec position, and leaves out the arms
    of an adopted live job: the pairs behind it must not straddle the job boundaries."""
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        graphs = {"G0": t / "graph_G0" / "graph", "Gstar": t / "graph_Gstar" / "graph"}
        ids = [f"libero_object_all_variance:0:{1990000 + j}" for j in range(9)]
        spec = _mixed_spec(graphs, t / "c", ids)
        ok0, stale0 = spec[0][2], spec[1][2]  # instance 0: one arm finished ok, the other finished not ok
        for ep in (ok0, stale0):
            ep.mkdir(parents=True)
            (ep / "DONE").write_text("rc=0\n")
        adopted = [ep for _, _, ep in spec[2:4]]  # instance 1: both arms in a job that is still running
        for ep in adopted:
            ep.mkdir(parents=True)
            (ep / "JOB").write_text("live\n")

        def alive(jid: str) -> bool:  # the adopted job ends once the first new job is submitted
            if jid == "live" and MANIFESTS:
                for ep in adopted:
                    (ep / "DONE").write_text("rc=0\n")
                return False
            return jid == "live"
        _rehearse(t / "c", spec, _FakeAd(stale=[stale0]), alive=alive, take=SL._take_fifo)
        assert [len(m) for m in MANIFESTS] == [6, 6, 3], MANIFESTS
        assert all(len(js) == 1 for js in _jobs_of(MANIFESTS).values()), MANIFESTS  # no pair split
        assert MANIFESTS[-1][-1][2] == stale0  # the lone arm after the pairs
        assert ok0 not in ATTEMPTS and not any(ep in ATTEMPTS for ep in adopted)


def test_s3_fifo_keeps_retried_pairs_together():
    """A fresh run's retries are appended in poll order, some arms alone (a lost shared server marks only the
    episodes attached at that moment): a lone arm ahead of retried pairs must not shift them across a job
    boundary."""
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        graphs = {"G0": t / "graph_G0" / "graph", "Gstar": t / "graph_Gstar" / "graph"}
        ids = [f"libero_object_all_variance:0:{1990000 + j}" for j in range(12)]
        spec = _mixed_spec(graphs, t / "d", ids)
        arms = {i: [ep for _, j, ep in spec if j == i] for i in ids}
        lost = [arms[ids[0]][0], *arms[ids[3]], *arms[ids[4]], *arms[ids[6]]]
        _rehearse(t / "d", spec, _FakeAd(lost=lost), max_jobs=1, take=SL._take_fifo)
        assert [len(m) for m in MANIFESTS] == [6, 6, 6, 6, 6, 1], [len(m) for m in MANIFESTS]
        assert sorted(ep for _, _, ep in MANIFESTS[4]) == sorted(lost[1:])  # three whole pairs, one job
        assert MANIFESTS[5] == [next(q for q in MANIFESTS[0] if q[2] == lost[0])]  # the lone arm last


class _Killed(Exception):
    """The rehearse process killed (a Pause, exit 2/3): _virtual restarts it."""


def _virtual(t: Path, n: int, max_jobs: int, *, lost=(), fail=(), hold=None, dies=None, adopted=None,
             restart=None, max_tries=3, take=SL._take_fifo, module=SL, clock=None):
    """module.rehearse() over n instances (mixed_spec) on a virtual clock: its submit, alive, cancel and sleep
    are replaced. Each poll ends (DONE) every episode of a submitted job, except that `hold` (spec index ->
    poll) keeps an episode's first attempt running until that poll, and an episode in `dies` (spec index ->
    poll) never ends: its job dies at that poll. classify(): the first attempt of a `lost` spec index was
    attached to a lost shared server, the first attempt of a `fail` one failed (an ordinary failure: it
    uses a try); as a dict (spec index -> k), the first k attempts; an episode without DONE has no result.
    `adopted` (running, finished): a restart finds these spec indices in job "live", the running ones still
    running (until their `hold` poll), the finished ones ended (their first attempt); a dict job id ->
    (running, finished) for several such jobs. `restart` (poll): the process is killed in that poll's sleep,
    before anything ends, and rehearse() is run again (the jobs run on). `clock` (an object with time() and a
    settable t) replaces module.time and advances by each sleep, so holds end. Returns (spec, the jobs as [(arm,
    instance index)], the poll of each submission, loop.log without the times)."""
    hold, dies = hold or {}, dies or {}
    run = t / "run"
    run.mkdir(parents=True)
    graphs = {"G0": t / "graph_G0" / "graph", "Gstar": t / "graph_Gstar" / "graph"}
    ids = [f"libero_object_all_variance:0:{1990000 + j}" for j in range(n)]
    spec = _mixed_spec(graphs, run, ids)
    at = {s[2]: k for k, s in enumerate(spec)}
    jobs: dict[str, list] = {}
    attempts: Counter = Counter()
    manifests: list[list] = []
    when: list[int] = []
    polls = [0]
    for jid, (running, finished) in ({"live": adopted} if isinstance(adopted, tuple) else adopted or {}).items():
        jobs[jid] = [(spec[k][2], 1) for k in (*running, *finished)]
        for k in (*running, *finished):
            ep = spec[k][2]
            ep.mkdir(parents=True)
            (ep / "JOB").write_text(f"{jid}\n")
            attempts[ep] = 1
            if k in finished:
                (ep / "DONE").write_text("rc=0\n")

    def submit(ad, items, manifest):
        jid = f"j{len(manifests)}"
        manifests.append([(ep.parent.name, ids.index(i)) for _, i, ep in items])
        when.append(polls[0])
        for _, _, ep in items:
            ep.mkdir(parents=True, exist_ok=True)
            attempts[ep] += 1
            (ep / "JOB").write_text(f"{jid}\n")  # as selflearn._submit_batch: a restart adopts the job
        jobs[jid] = [(ep, attempts[ep]) for _, _, ep in items]
        return jid

    def sleep(s):
        polls[0] += 1
        if clock is not None:
            clock.t += s
        if polls[0] == restart:
            raise _Killed()
        for eps in jobs.values():
            for ep, k in eps:
                if k != attempts[ep] or (ep / "DONE").exists():
                    continue
                if k == 1 and (polls[0] < hold.get(at[ep], 0) or at[ep] in dies):
                    continue
                (ep / "DONE").write_text("rc=0\n")

    def alive(jid):
        eps = jobs.get(jid, [])
        if any(k == 1 and at[ep] in dies and polls[0] >= dies[at[ep]] for ep, k in eps):
            return False
        return any(k == attempts[ep] and not (ep / "DONE").exists() for ep, k in eps)

    def first(which, k: int) -> bool:  # the attempt now is one of the first ones of spec index k in `which`
        return k in which and attempts[spec[k][2]] <= (which[k] if isinstance(which, dict) else 1)

    class Ad:
        def batch_size(self):
            return 6

        def classify(self, ep):
            if not (ep / "DONE").exists():
                return "retry", "no result (job died)", 0
            if first(lost, at[ep]):
                return "retry", REASON, 0
            if first(fail, at[ep]):
                return "retry", "the graph failed", 0
            return "ok", "", 0
    real_time = module.time
    if clock is not None:
        module.time = clock
    saved = module._submit_batch, module._alive, module._cancel, module.time.sleep
    module._submit_batch, module._alive, module._cancel, module.time.sleep = submit, alive, (lambda j: None), sleep
    try:
        while True:
            try:
                module.rehearse(run, Ad(), spec, max_jobs, max_tries, 6, **({"take": take} if take else {}))
                break
            except _Killed:
                pass
    finally:
        module._submit_batch, module._alive, module._cancel, module.time.sleep = saved
        module.time = real_time
    log = [re.sub(r"^\[[^]]*\] ", "", ln) for ln in (run / "loop.log").read_text().splitlines()]
    return spec, manifests, when, log


def _arms(spec, k: int) -> list:
    """Both arms of the instance of spec[k] in the spec's order, as _virtual's jobs name them."""
    return [(spec[j][2].parent.name, k // 2) for j in (k - k % 2, k - k % 2 + 1)]


def _name(spec, k: int) -> str:
    return f"{spec[k][2].parent.name}/{spec[k][2].name}"


def test_s3_fifo_retried_pair_waits_for_its_partner():
    """F2: both arms of instance 0 lost their shared server in one job; the spec's second arm ends first, the
    first one two polls later. With fewer than 3 pairs left to queue and a job slot free, the arm that ended
    first must not leave alone: it waits for its partner, then both go in one job."""
    with tempfile.TemporaryDirectory() as t:
        spec, jobs, when, log = _virtual(Path(t), 3, 2, lost={0, 1}, hold={0: 3})
        assert jobs[1:] == [_arms(spec, 0)] and when == [0, 3], (jobs, when)  # one job, both arms, the spec's order
        assert sorted(jobs[0]) == sorted(a for k in (0, 2, 4) for a in _arms(spec, k)), jobs
        assert f"    {_name(spec, 1)} waits for {_name(spec, 0)}, still running in job j0, to be queued with it" in log, log
        assert sum("; requeued (startup hang / VLM outage 1/6)" in ln for ln in log) == 2, log


def test_s3_fifo_waiting_arm_goes_alone_after_its_partner():
    """F2: a held-back arm goes alone once its partner ended ok, and with it once its partner's job died (no
    result: requeued too); never before the partner left the job, and the run always ends."""
    with tempfile.TemporaryDirectory() as t:
        spec, jobs, when, log = _virtual(Path(t) / "ok", 3, 2, lost={1}, hold={0: 4})
        assert jobs[1:] == [_arms(spec, 0)[1:]] and when == [0, 4], (jobs, when)
        assert any(" waits for " in ln for ln in log), log
        spec, jobs, when, log = _virtual(Path(t) / "died", 3, 2, lost={1}, dies={0: 3})
        assert jobs[1:] == [_arms(spec, 0)] and when == [0, 3], (jobs, when)
        assert f"    {_name(spec, 0)} no result (job died); requeued (try 2)" in log, log


def test_s3_fifo_restart_holds_an_arm_for_its_adopted_partner():
    """F2 after a restart: an arm that ended (not ok) in a job its partner still runs in is not queued alone
    while the partner runs; with the partner rerun too, both go in one job."""
    with tempfile.TemporaryDirectory() as t:
        spec, jobs, when, log = _virtual(Path(t), 2, 2, lost={0, 1}, hold={0: 3}, adopted=((0,), (1,)))
        assert jobs == [_arms(spec, 2), _arms(spec, 0)] and when == [0, 3], (jobs, when)
        assert f"    {_name(spec, 1)} waits for {_name(spec, 0)}, still running in job live, to be queued with it" in log, log


def test_s3_fifo_waits_for_a_partner_in_another_job():
    """An arm to rerun also waits for its partner running in another job. After an exclusion the partner is
    rerun alone; a restart reruns the excluded arm (as every finished, not ok episode): it waits while the
    partner's lone rerun runs, and when that one fails too both go in one job. The same in the process for
    the two arms of an instance that a restart found running in two jobs."""
    with tempfile.TemporaryDirectory() as t:
        # instance 0: the spec's first arm ends lost while the second runs on, which then fails (max_tries 1:
        # excluded); the first is rerun alone in j1 (poll 2), the restart (poll 3) reruns the second
        spec, jobs, when, log = _virtual(Path(t) / "excluded", 3, 2, lost={0: 2}, fail={1}, hold={1: 2},
                                         restart=3, max_tries=1)
        assert jobs[1:] == [_arms(spec, 0)[:1], _arms(spec, 0)] and when == [0, 2, 4], (jobs, when)
        assert f"    {_name(spec, 1)} the graph failed; giving up after 1 tries (episode excluded)" in log, log
        assert f"    rerun (finished, not ok): {_name(spec, 1)}: the graph failed" in log, log
        assert f"    {_name(spec, 1)} waits for {_name(spec, 0)}, still running in job j1, to be queued with it" in log, log
        spec, jobs, when, log = _virtual(Path(t) / "split", 2, 3, lost={0, 1}, hold={0: 3},
                                         adopted={"live": ((0,), ()), "live2": ((1,), ())})
        assert jobs == [_arms(spec, 2), _arms(spec, 0)] and when == [0, 3], (jobs, when)
        assert f"    {_name(spec, 1)} waits for {_name(spec, 0)}, still running in job live, to be queued with it" in log, log


def test_s3_fifo_regrouped_pair_keeps_the_spec_order():
    """F3: a retried pair goes in the spec's arm order (mixed_spec: random per instance), whichever arm was
    requeued first."""
    with tempfile.TemporaryDirectory() as t:
        spec, jobs, _, _ = _virtual(Path(t), 12, 1, lost={0, 1}, hold={0: 3})
        pair = _arms(spec, 0)
        regrouped = next(j for j in jobs[1:] if pair[0] in j)
        assert [a for a in regrouped if a in pair] == pair, (regrouped, pair)
    a, b, c = Path("/o/G0/ep0"), Path("/o/Gstar/ep0"), Path("/o/G0/ep1")
    queue = [("g1", 0, b), ("g0", 1, c), ("g0", 0, a)]  # requeued in poll order: b before a
    assert SL._take_fifo(queue, 2, {a: 0, b: 1, c: 2}) == [("g0", 0, a), ("g1", 0, b)] and queue == [("g0", 1, c)]


class _Clock:
    """Virtual time for _virtual(clock=...): its sleep advances t (holds of 10 min end without waiting)."""
    strftime = staticmethod(time.strftime)  # before `def time` below, which shadows the module in this body

    def __init__(self):
        self.t = 1.0e9

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_s3_fifo_nas_outage_reruns_the_pair_together():
    """A job lost in a disk write outage (no DONE: no result, the outage's footprint) is a disk-full
    infrastructure rerun (selflearn._nas_full): no try used (max_tries 1 would exclude both arms), a 10 min hold,
    and with take= the two arms are queued again as a pair, in the spec's order, in one job. Without an outage
    the same deaths use a try, as before."""
    saved = SL._nas_full
    try:
        with tempfile.TemporaryDirectory() as t:
            seen = []
            SL._nas_full = lambda run: seen.append(run) or True
            spec, jobs, when, log = _virtual(Path(t) / "full", 3, 2, dies={0: 3, 1: 3}, max_tries=1, clock=_Clock())
            assert jobs[1:] == [_arms(spec, 0)], jobs  # the pair, alone in its own job, in the spec's order
            assert when[1] - when[0] >= SL.DISK_FULL_HOLD_S // SL.POLL_S, when  # after the 10 min hold
            why = "disk full (infrastructure): no result (job died) during a disk write outage"
            for k in (0, 1):
                assert f"    {_name(spec, k)} {why}; requeued (try 1)" in log, log
            assert sum("; holding new submissions 10 min" in ln for ln in log) == 1, log
            assert any(f"{_name(spec, 1)} waits for {_name(spec, 0)}" in ln or
                       f"{_name(spec, 0)} waits for {_name(spec, 1)}" in ln for ln in log), log
            assert "giving up" not in "\n".join(log) and len(seen) == 2, (log, seen)
            SL._nas_full = lambda run: False
            spec, jobs, when, log = _virtual(Path(t) / "writable", 3, 2, dies={0: 3, 1: 3}, max_tries=1,
                                             clock=_Clock())
            assert len(jobs) == 1, jobs
            for k in (0, 1):
                assert f"    {_name(spec, k)} no result (job died); giving up after 1 tries (episode excluded)" in log, log
    finally:
        SL._nas_full = saved


def test_s3_rehearse_without_take_is_unchanged():
    """The loops call rehearse() without take=: the same jobs, submission times and loop.log lines as at
    57f1ce8, also when shared-server reruns end in different polls, a job dies, after a restart (also one
    that reruns an excluded episode), or with an instance's episodes adopted from two jobs."""
    old = subprocess.run(["git", "-C", str(REPO), "show", "57f1ce8:gap_alpha/selflearn.py"], capture_output=True, text=True)
    if old.returncode:
        raise Skip(f"no 57f1ce8 in {REPO}: {old.stderr.strip()}")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "selflearn_57f1ce8.py").write_text(old.stdout)
        spec_ = importlib.util.spec_from_file_location("selflearn_57f1ce8", t / "selflearn_57f1ce8.py")
        mod = importlib.util.module_from_spec(spec_)
        try:
            spec_.loader.exec_module(mod)
        finally:
            sys.path[:] = [p for p in sys.path if p != str(t.resolve())]
        cases = (dict(n=3, max_jobs=2, lost={0, 1, 4}, hold={0: 3, 5: 2}),
                 dict(n=5, max_jobs=1, lost={1, 2, 3}, hold={2: 4}, dies={7: 2}),
                 dict(n=2, max_jobs=2, lost={0, 1}, hold={0: 3}, adopted=((0,), (1,))),
                 dict(n=3, max_jobs=2, lost={0: 2}, fail={1}, hold={1: 2}, restart=3, max_tries=1),
                 dict(n=2, max_jobs=3, lost={0, 1}, hold={0: 3}, adopted={"live": ((0,), ()), "live2": ((1,), ())}))
        for k, kw in enumerate(cases):
            new, base = (_virtual(t / f"{name}{k}", take=None, module=m, **kw)[1:]
                         for name, m in (("new", SL), ("old", mod)))
            assert new == base, (kw, new, base)


# ---------------------------------------------------------------- S5
def test_s5_selflearn_needs_the_flag():
    argv = ["--run", "/nonexistent/run", "--adapter", "libero", "--g0", "/nonexistent/g0", "--task", "/nonexistent/t"]
    old = sys.argv
    sys.argv = ["selflearn.py", *argv]
    try:
        with _Env(GAP_SHARED_TOOLS="1"):
            try:
                SL.main()
            except SystemExit as e:
                assert "--shared-tools" in str(e), e
            else:
                raise AssertionError("GAP_SHARED_TOOLS=1 without --shared-tools must be refused")
    finally:
        sys.argv = old
    assert SL.parse(argv + ["--shared-tools"]).shared_tools and not SL.parse(argv).shared_tools
    assert "shared_tools" not in SL.PROTOCOL_KEYS  # a regime switch, not a protocol argument


# ---------------------------------------------------------------- S6 / S7: jobs/batch.sh
FAKE_EPISODE_SH = r"""#!/bin/bash
# test_shared_tools: stands in for jobs/episode_libero.sh; records what jobs/batch.sh gave the episode
set -u
OUT=$4; mkdir -p "$OUT"; cd "$OUT"
socks=0; served=${GAP_SHARED_TOOLS_BUNDLES:-}
for b in ${served//,/ }; do [ -S "${GAP_SHARED_TOOLS_DIR:-}/$b.sock" ] && socks=$((socks + 1)); done
echo "start $(date +%s.%N) dir=${GAP_SHARED_TOOLS_DIR:-} bundles=${GAP_SHARED_TOOLS_BUNDLES:-} socks=$socks" > rec
if [ -n "${FAKE_EPISODE:-}" ]; then
  source "$(dirname "$0")/../env.sh"
  export GAP_SIM_SEED=$3 GAP_REHEARSAL_TASK=$2 GAP_REHEARSAL_TIMELINE=$OUT/rehearsal.jsonl
  GAP_EP_TAG="test-ep-$$-$RANDOM" "$GAP_PY" "$FAKE_EPISODE" "$1" "$OUT" >> gap_run.log 2>&1
  echo "rc $?" >> rec
else
  sleep "${FAKE_SLEEP:-1}"
fi
echo "end $(date +%s.%N)" >> rec
"""

# a `gap run` that boots the fake bundle through ToolBundleManager (attached to the job's shared server when
# jobs/batch.sh exported GAP_SHARED_TOOLS_DIR/BUNDLES) and logs like gap
FAKE_GAP_RUN = r'''
import json, logging, sys
from pathlib import Path
from types import SimpleNamespace
logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
from gap_core.tools import ToolRegistry
from gap.runtime.tool_bundle_manager import ToolBundleManager

bundle_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
serving = SimpleNamespace(protocol="stdio-msgpack", env={})
skills = SimpleNamespace(get=lambda name: SimpleNamespace(meta=SimpleNamespace(bundle_dir=bundle_dir, serving=serving)))
tools = ToolRegistry()
manager = ToolBundleManager(skill_registry=skills, tool_registry=tools)
manager.boot_all(["fake"])
try:
    said = [tools.invoke("fake.say", None, tag=f"{out.name}-{i}")["said"] for i in range(3)]
    pid = tools.invoke("fake.pid", None)["pid"]
finally:
    manager.shutdown_all()
print("reward: 1.0000  success=True")
print("RESULT " + json.dumps({"pid": pid, "said": said}))
'''

FAKE_TOOLS = '''
"""Fake tool bundle of test_shared_tools S7."""
import os
import sys
from gap_core.tools import tool


@tool(name="fake.say", summary="Write two tagged stderr lines, return the tag", tags=("test",))
def say(tag: str) -> dict:
    print(f"say-print {tag}", file=sys.stderr, flush=True)
    os.write(2, f"say-fd2 {tag}\\n".encode())
    return {"said": tag}


@tool(name="fake.pid", summary="The server's pid", tags=("test",))
def pid() -> dict:
    return {"pid": os.getpid()}
'''


class _Batch:
    """A scratch GAP_ALPHA_REPO: the real jobs/batch.sh, a recording episode script, an env.sh that points GAP_PY
    at a shim (FAKE_BROKER=die|hang fakes the broker, else the real python) and PYTHONPATH at this checkout, and a
    nvidia-smi that does nothing."""

    def __init__(self, root: Path):
        if not (os.access(PY, os.X_OK) and subprocess.run([PY, "-c", "import msgpack, numpy"]).returncode == 0):
            raise Skip(f"GAP_TEST_PY={PY} cannot import msgpack/numpy")
        self.root = root
        self.sockroot = Path(tempfile.mkdtemp(prefix="gs", dir=os.environ.get("GAP_SHARED_TOOLS_SOCKROOT") or None))
        if len(str(self.sockroot)) > 60:
            raise Skip(f"socket root {self.sockroot} is too long for AF_UNIX paths: set GAP_SHARED_TOOLS_SOCKROOT or "
                       "TMPDIR")
        jobs = root / "repo" / "gap_alpha" / "jobs"
        jobs.mkdir(parents=True)
        self.script = jobs / "batch.sh"
        shutil.copy(HERE / "jobs" / "batch.sh", self.script)
        self.episode = jobs / "episode_fake.sh"
        self.episode.write_text(FAKE_EPISODE_SH)
        shim = root / "bin" / "python"
        shim.parent.mkdir()
        shim.write_text(f'#!/bin/bash\nif [ "${{1:-}}" = -m ] && [ "${{2:-}}" = gap_core.rpc.broker ]; then\n'
                        f'  case ${{FAKE_BROKER:-}} in die) echo "fake broker: dying" >&2; exit 7 ;; hang) exec sleep 600 ;; esac\n'
                        f'fi\nexec "{PY}" "$@"\n')
        (root / "bin" / "nvidia-smi").write_text("#!/bin/sh\nexit 1\n")
        for f in (shim, root / "bin" / "nvidia-smi"):
            f.chmod(0o755)
        # GAP_TOOL_CALL_TIMEOUT_S as env.example.sh exports it: unset, the broker refuses (the client's 600 s)
        (jobs.parent / "env.sh").write_text(f"export GAP_PY={shim}\nexport PYTHONPATH={REPO}:{REPO / 'gap-core' / 'src'}\n"
                                            "export GAP_TOOL_CALL_TIMEOUT_S=3600\n")
        self.tag = f"gs-test-{os.getpid()}-{random.randrange(10 ** 9)}"

    def base_env(self) -> dict:
        return {"PATH": f"{self.root / 'bin'}:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"),
                "USER": os.environ.get("USER", "u"), "GAP_ALPHA_REPO": str(self.root / "repo"),
                "GAP_TEST_TAG": self.tag, "GAP_SHARED_TOOLS_SOCKROOT": str(self.sockroot), "CUDA_VISIBLE_DEVICES": "",
                "PYTHONDONTWRITEBYTECODE": "1"}

    def run(self, rows: list[list[str]], slots: int, name: str, **env) -> tuple[str, Path]:
        out = self.root / name
        man = out / "manifest.tsv"
        out.mkdir()
        man.write_text("".join("\t".join(r) + "\n" for r in rows))
        log = out / "batch.log"
        with open(log, "w") as f:  # a file, not a pipe: the VRAM sampler's last `sleep 15` outlives the job
            subprocess.run(["bash", str(self.script), str(self.episode), str(man), str(slots)], stdout=f,
                           stderr=subprocess.STDOUT, env={**self.base_env(), **env}, timeout=300)
        return log.read_text(), out

    def eps(self, out: Path, n: int, graph: str = "/g") -> list[list[str]]:
        return [[graph, "libero_object_all_variance/0", str(1990000 + k), str(out / f"ep_{chr(97 + k)}")] for k in range(n)]

    def leftovers(self) -> list[str]:
        """Our processes that carry this test's job tag (the job-end sweep's view), except the VRAM sampler's
        last `sleep 15`, which outlives its killed loop by design."""
        found = []
        for d in Path("/proc").glob("[0-9]*"):
            try:
                if self.tag.encode() in (d / "environ").read_bytes():
                    cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
                    if cmd != "sleep 15":
                        found.append(f"{d.name}: {cmd}")
            except OSError:
                continue
        return found


def _recs(out: Path) -> list[dict]:
    recs = []
    for f in sorted(out.glob("ep_*/rec")):
        r = {}
        for line in f.read_text().splitlines():
            k, _, v = line.partition(" ")
            if k == "start":
                t0, *kv = v.split(" ")
                r.update(start=float(t0), **dict(x.split("=", 1) for x in kv))
            elif k == "end":
                r["end"] = float(v)
            elif k == "rc":
                r["rc"] = int(v)
        recs.append(r)
    return recs


def _concurrent(recs: list[dict]) -> int:
    """The largest number of episodes that ran at the same time."""
    ev = sorted([(r["start"], 1) for r in recs] + [(r["end"], -1) for r in recs], key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def _norm(log: str) -> str:
    return re.sub(r"^batch done: .*$", "batch done: <date>", log, flags=re.M)


def test_s6_batch_flag_off_and_fallbacks():
    with tempfile.TemporaryDirectory() as t:
        b = _Batch(Path(t))
        try:
            # flag off: the episodes run side by side, privately, even with stale DIR/BUNDLES around
            stale = dict(GAP_SHARED_TOOLS_DIR="/stale", GAP_SHARED_TOOLS_BUNDLES="sam3")
            log, out = b.run(b.eps(Path(t) / "off", 3), 3, "off", FAKE_SLEEP="1.5", **stale)
            assert "shared tools" not in log and "batch done:" in log, log
            recs = _recs(out)
            assert len(recs) == 3 and _concurrent(recs) == 3 and all(r["dir"] == r["bundles"] == "" for r in recs), recs
            # the broker exits at once (or never says READY): the job runs unshared, one at a time
            for name, why, env in (("die", r"the broker exited, rc 7", dict(FAKE_BROKER="die")),
                                   ("hang", r"no READY within 2 s, rc \d+",
                                    dict(FAKE_BROKER="hang", GAP_SHARED_READY_TIMEOUT_S="2"))):
                log, out = b.run(b.eps(Path(t) / name, 3), 3, name, GAP_SHARED_TOOLS="1", FAKE_SLEEP="0.5", **env)
                assert re.search(rf"^shared tools: broker not ready \({why}\); running unshared with 1 slot$", log, re.M), log
                assert "1 slot(s))" in log.splitlines()[-2], log  # vram_peak_mib line
                recs = _recs(out)
                assert _concurrent(recs) == 1 and all(r["dir"] == "" for r in recs), recs
            assert not list(b.sockroot.iterdir()), list(b.sockroot.iterdir())
            assert not b.leftovers(), b.leftovers()
            # killed while waiting for READY: the EXIT trap stops the broker and removes the socket dir
            out = Path(t) / "trap"
            out.mkdir()
            (out / "m.tsv").write_text("\t".join(b.eps(out, 1)[0]) + "\n")
            env = {**b.base_env(), "GAP_SHARED_TOOLS": "1", "FAKE_BROKER": "hang"}
            with open(out / "batch.log", "w") as f:
                p = subprocess.Popen(["bash", str(b.script), str(b.episode), str(out / "m.tsv"), "1"], stdout=f,
                                     stderr=subprocess.STDOUT, env=env)
            def broker_up() -> bool:
                return any(x.endswith("sleep 600") for x in b.leftovers())
            deadline = time.time() + 10
            while time.time() < deadline and not (list(b.sockroot.iterdir()) and broker_up()):
                time.sleep(0.1)
            assert list(b.sockroot.iterdir()) and broker_up(), "the fake broker did not start"
            p.terminate()
            p.wait(timeout=10)
            deadline = time.time() + 5
            while time.time() < deadline and b.leftovers():
                time.sleep(0.1)
            assert not b.leftovers() and not list(b.sockroot.iterdir()), (b.leftovers(), list(b.sockroot.iterdir()))
            if not BROKER.is_file():
                raise Skip(f"{BROKER} missing: the flag-on parts with the real broker did not run")
            # flag on: READY before the first episode, the sockets exported, 3 at a time, all gone afterwards
            log, out = b.run(b.eps(Path(t) / "on", 3), 3, "on", GAP_SHARED_TOOLS="1", FAKE_SLEEP="1.5")
            m = re.search(r"^shared tools: ready \((\S+) in (\S+), broker pid (\d+), 3 slot\(s\)\)$", log, re.M)
            assert m, log
            recs = _recs(out)
            assert _concurrent(recs) == 3, recs
            assert all(r["dir"] == m.group(2) and set(r["bundles"].split(",")) == {"sam3", "grounding-dino"}
                       and r["socks"] == "2" for r in recs), recs
            assert "shared tools: broker exited rc 0" in log, log
            assert not Path(m.group(2)).exists() and not Path(f"/proc/{m.group(3)}").exists()
            # a bundle the broker must not serve: it exits 2 and the job falls back
            log, out = b.run(b.eps(Path(t) / "vlm", 2), 3, "vlm", GAP_SHARED_TOOLS="1", GAP_SHARED_TOOLS_SERVE="vlm",
                             FAKE_SLEEP="0.2")
            assert "shared tools: broker not ready (the broker exited, rc 2); running unshared with 1 slot" in log, log
            assert _concurrent(_recs(out)) == 1
            assert not list(b.sockroot.iterdir()) and not b.leftovers(), b.leftovers()
        finally:
            shutil.rmtree(b.sockroot, ignore_errors=True)


def test_s7_batch_end_to_end():
    if not BROKER.is_file():
        raise Skip(f"{BROKER} missing")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        b = _Batch(t)
        try:
            bundle = t / "bundles" / "fakebundle"
            bundle.mkdir(parents=True)
            (bundle / "tools.py").write_text(textwrap.dedent(FAKE_TOOLS))
            lv = t / "lv" / "tools" / bundle.name / "bin" / "python"  # the production local-venv spawn path
            lv.parent.mkdir(parents=True)
            lv.write_text(f'#!/bin/sh\nexec "{PY}" "$@"\n')
            lv.chmod(0o755)
            (t / "gap_run.py").write_text(FAKE_GAP_RUN)
            log, out = b.run(b.eps(t / "e2e", 6, graph=str(bundle)), 3, "e2e", GAP_SHARED_TOOLS="1",
                             GAP_SHARED_TOOLS_SERVE="fake", GAP_SHARED_TOOLS_TEST="1",
                             GAP_SHARED_TOOLS_TEST_ALLOW="fake=fake.say,fake.pid", GAP_LOCAL_VENV_ROOT=str(t / "lv"),
                             FAKE_EPISODE=str(t / "gap_run.py"))
            assert "shared tools: ready (fake in" in log, log
            recs = _recs(out)
            assert len(recs) == 6 and all(r.get("rc") == 0 for r in recs) and _concurrent(recs) >= 2, (recs, log)
            pids, names = set(), [f"ep_{chr(97 + k)}" for k in range(6)]
            for name in names:
                ep_log = (out / name / "gap_run.log").read_text()
                assert "attach.py --socket" in ep_log and "[shared-tools] INFRA" not in ep_log, ep_log
                assert all(f"say-{w} {name}-{i}" in ep_log for w in ("print", "fd2") for i in range(3)), ep_log
                assert not any(f"say-print {o}-" in ep_log for o in names if o != name), ep_log
                pids.add(json.loads(re.search(r"^RESULT (.*)$", ep_log, re.M).group(1))["pid"])
            assert len(pids) == 1, pids  # one server for all six episodes
            assert len(re.findall(r"generation 1 up", log)) == 1 and "generation 2" not in log, log
            assert not re.search(r"differs from generation|environment mismatch", log), log  # STRIP covers the episodes
            assert not b.leftovers(), b.leftovers()
            assert not list(b.sockroot.iterdir())
        finally:
            shutil.rmtree(b.sockroot, ignore_errors=True)


if __name__ == "__main__":
    fails = 0
    for name, fn in [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]:
        t0 = time.time()
        try:
            fn()
            print(f"ok   {name} ({time.time() - t0:.1f} s)")
        except Skip as e:
            print(f"SKIP {name}: {e}")
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL", name, type(e).__name__, str(e)[:3000])
    sys.exit(1 if fails else 0)
