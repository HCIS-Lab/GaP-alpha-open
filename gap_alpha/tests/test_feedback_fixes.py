"""Simulator-free tests of the rehearsal-feedback fixes (review findings 11/24, 26-30).

    python gap_alpha/tests/test_feedback_fixes.py      (or: python -m pytest gap_alpha/tests -q)

- jobs/episode_robodojo.sh: only the episode timeout gives a synthetic 0-reward line; any other
  exit without a reward line gets the "no result" marker (retried / invalid).
- snapshots / analyze: a validated subgraph entered and died inside counts as a failed
  validation (not "not reached"), and validated subgraphs come from the graph's sidecars.
- feedback.pick_cases orders failure modes by frequency; analyze.signal counts failed episodes.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402
import feedback as F  # noqa: E402
import snapshots as S  # noqa: E402
from test_snapshots import cp, snap  # noqa: E402  (synthetic rehearsal.jsonl rows)

SIDECAR = "add_checkpoint('in_basket', check=lambda w: True, rationale='can ends inside the basket', validate=True)\n"


# ---------------------------------------------------------------- helpers
def _meta():
    return [{"kind": "meta", "schema": "gap.rehearsal/1", "env": "x/0", "seed": "1", "frame": "robot0_base",
             "control_freq": 20.0, "bodies": ["basket", "can", "table"], "arms": ["robot0"]}, snap("start")]


def _grasp_ok():
    held = (("can", "robot0.finger"),)
    return [snap("node_start", node="grasp_sg.close", steps=10),
            snap("node_end", node="grasp_sg.close", ok=True, g=0.3, contacts=held, steps=40),
            snap("sg_exit", sg="grasp_sg", visit=0, exit="grasped", error_path=False, g=0.3, contacts=held, steps=40),
            cp("grasp_sg", 0, "held_after_grasp", True)]


def _write_ep(rdir: Path, inst: int, rows: list[dict], log: str, trace: dict | None = None) -> None:
    d = rdir / f"ep{inst}"
    d.mkdir(parents=True)
    (d / "gap_run.log").write_text(log)
    (d / "rehearsal.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    if trace is not None:
        (d / "dag_trace.json").write_text(json.dumps(trace))


FAIL_LOG = "FAILURE (exit=failure, 30.0s)\nreward: 0.0000  success=False\n"
OK_LOG = "SUCCESS (exit=success, 50.0s)\nreward: 1.0000  success=True\n"


# ---------------------------------------------------------------- finding 26
def test_snapshots_died_inside_is_failed_validation():
    """ep1 passes transport_sg; ep2 is still inside transport_sg.release at the timeout (open visit, the
    first run of it ok); ep3 raises in transport_sg.move_above with no on_error (no sg_exit row)."""
    tmp = Path(tempfile.mkdtemp())
    try:
        rdir = tmp / "r"
        held = (("can", "robot0.finger"),)
        ep1 = _meta() + _grasp_ok() + [
            snap("node_start", node="transport_sg.move_above", g=0.3, contacts=held, steps=40),
            snap("node_end", node="transport_sg.move_above", ok=True, g=0.3, contacts=held, steps=80),
            snap("sg_exit", sg="transport_sg", visit=0, exit="placed", error_path=False, g=1.0, steps=80),
            cp("transport_sg", 0, "in_basket", True), snap("final", exit_status="success", steps=80)]
        ep2 = _meta() + _grasp_ok() + [
            snap("node_start", node="transport_sg.move_above", g=0.3, contacts=held, steps=40),
            snap("node_end", node="transport_sg.move_above", ok=True, g=0.3, contacts=held, steps=80),
            snap("node_start", node="transport_sg.release", g=0.3, contacts=held, steps=80),
            snap("final", exit_status="failure", g=0.3, contacts=held, steps=90)]
        ep3 = _meta() + _grasp_ok() + [
            snap("node_start", node="transport_sg.move_above", g=0.3, contacts=held, steps=40),
            snap("node_end", node="transport_sg.move_above", ok=False, g=0.3, contacts=held, steps=45),
            snap("final", exit_status="failure", g=0.3, contacts=held, steps=45)]
        _write_ep(rdir, 1, ep1, OK_LOG)
        _write_ep(rdir, 2, ep2, "INFO gap.runtime.executor: Entering subgraph 'grasp_sg'\n"
                                "reward: 0.0000  success=False  (killed by episode timeout)\n")
        _write_ep(rdir, 3, ep3, FAIL_LOG)
        st, diags, md = S.analyze(rdir, title="T")
        d2 = next(d for d in diags if d["instance"] == 2)
        v2 = [v for v in d2["visits"] if v["sg"] == "transport_sg"]
        assert len(v2) == 1 and v2[0]["unfinished"], v2  # the merged later run updates the flag
        # E.2's k/N, and how N splits: 1 evaluated (passed), 2 died inside (never evaluated)
        assert "| transport_sg | 0.33 (1/3; evaluated 1, died inside before its exit 2) |" in md, md
        assert "not reached" not in md.split("| transport_sg |")[1].split("\n")[0], md
    finally:
        shutil.rmtree(tmp)


# ---------------------------------------------------------------- finding 27
def test_snapshots_validated_from_sidecar_when_never_exited_normally():
    tmp = Path(tempfile.mkdtemp())
    try:
        graph = tmp / "graph"
        (graph / "checkpoints").mkdir(parents=True)
        (graph / "checkpoints" / "transport_sg.py").write_text(SIDECAR)
        rdir = tmp / "r"
        held = (("can", "robot0.finger"),)
        for inst in (1, 2, 3):
            rows = _meta() + _grasp_ok() + [
                snap("node_start", node="transport_sg.move_above", g=0.3, contacts=held, steps=40),
                snap("node_end", node="transport_sg.move_above", ok=False, g=0.3, contacts=held, steps=45),
                snap("sg_exit", sg="transport_sg", visit=0, exit="failed", error_path=True, g=0.3, contacts=held, steps=45),
                snap("final", exit_status="failure", g=0.3, contacts=held, steps=45)]
            _write_ep(rdir, inst, rows, FAIL_LOG)
        _, _, md = S.analyze(rdir, title="T", graph=graph)
        assert "| transport_sg | 0.00 (0/3; evaluated 0, died inside before its exit 3) | `in_basket`: can ends inside the basket." in md, md
        assert "no validate=True checkpoint" not in md, md
        assert "`transport_sg` is where 3 of the 3 failing environments first go wrong" in md, md
        # without --graph, the graph path jobs/episode_libero.sh logs is used
        for inst in (1, 2, 3):
            log = rdir / f"ep{inst}" / "gap_run.log"
            log.write_text(f"host=n1 job=1 graph={graph} task=x/0 seed={inst}\n" + log.read_text())
        _, _, md2 = S.analyze(rdir, title="T")
        assert "| transport_sg | 0.00 (0/3; evaluated 0, died inside before its exit 3) |" in md2, md2
    finally:
        shutil.rmtree(tmp)


# ---------------------------------------------------------------- findings 28, 30 (RoboDojo analyze)
def _robodojo_ep(rdir: Path, layout: int, *, success: bool, die_in: str | None, recovered_error: bool = False,
                 log_extra: str = "", reward_line: bool = True) -> None:
    d = rdir / f"ep{layout}"
    d.mkdir(parents=True)
    ev, t = [], [0.0]

    def node(name, status="success", err=None, finish=True):
        t[0] += 1
        ev.append({"event_type": "node_started", "node_name": name, "timestamp": t[0]})
        if err:
            ev.append({"event_type": "error_recorded", "node_name": name, "detail": {"error": err}})
        if finish:
            t[0] += 1
            ev.append({"event_type": "node_finished", "node_name": name, "timestamp": t[0], "status": status})

    if recovered_error:
        node("perceive_sg.detect", "failed", "transient")
        node("perceive_sg.detect_retry")
    else:
        node("perceive_sg.detect")
    if die_in == "error":
        node("insert_tube_sg.ik", "failed", "IK failed")
    elif die_in == "unfinished":
        node("insert_tube_sg.descend", finish=False)
    else:
        node("insert_tube_sg.descend")
    (d / "dag_trace.json").write_text(json.dumps({"events": ev}))
    log = log_extra
    if die_in is None:
        log += "checkpoint: CheckpointResult(name='tube_in_rack', subgraph='insert_tube_sg', passed=True, eval_error=None, diagnostics=None, eval_time=0.1)\n"
    if reward_line:
        log += f"reward: {1.0 if success else 0.0:.4f}  success={success}\n"
    (d / "gap_run.log").write_text(log)


def test_analyze_died_inside_and_signal():
    tmp = Path(tempfile.mkdtemp())
    try:
        graph = tmp / "graph"
        (graph / "checkpoints").mkdir(parents=True)
        (graph / "checkpoints" / "insert_tube_sg.py").write_text(
            "sg.add_checkpoint('tube_in_rack', check=lambda w: True, rationale='tube upright in a hole', validate=True)\n")
        rdir = tmp / "r"
        # 3 successes, each with a recovered error in perceive_sg; 2 failures dying inside insert_tube_sg
        for k in (0, 1, 2):
            _robodojo_ep(rdir, k, success=True, die_in=None, recovered_error=True)
        _robodojo_ep(rdir, 3, success=False, die_in="error")
        _robodojo_ep(rdir, 4, success=False, die_in="unfinished")
        # an infra crash: gap run exited without a reward line (marker from jobs/episode_robodojo.sh)
        _robodojo_ep(rdir, 25, success=False, die_in="error", reward_line=False,
                     log_extra=f"{A.NO_RESULT_MARK} rc=139 after 40s\n")
        st, diags, md = A.analyze(rdir, title="T", graph=graph)
        assert st["episodes"] == 5 and st["invalid"] == 1, st
        d25 = next(d for d in diags if d["layout"] == 25)
        assert d25["invalid"] and d25["cause"].startswith("INVALID: no result"), d25["cause"]
        assert not next(r for r in st["results"] if r["instance"] == 25)["valid"]
        # finding 28: died inside a validated subgraph = failed validation, not "not reached"
        assert "| insert_tube_sg | 0.60 (3/5; evaluated 3, died inside before its exit 2) |" in md, md
        # finding 30: successful episodes with a recovered error are not "stop with an error"
        sig = A.signal(st, diags)
        assert any("2/5 environments fail" in x and "`insert_tube_sg`" in x for x in sig), sig
        assert not any("perceive_sg" in x for x in sig), sig
        # the sidecar rows are also found through the episode's config.txt when graph is not passed
        for k in (0, 1, 2, 3, 4, 25):
            (rdir / f"ep{k}" / "config.txt").write_text(f"graph={graph}\nlayout={k}\n")
        _, _, md2 = A.analyze(rdir, title="T")
        assert "| insert_tube_sg | 0.60 (3/5; evaluated 3, died inside before its exit 2) |" in md2, md2
    finally:
        shutil.rmtree(tmp)


# ---------------------------------------------------------------- finding 29
def test_pick_cases_dominant_mode_first():
    failed = [{"env": i, "node": f"s{i}", "kind": f"k{i}", "headline": "h", "lines": []} for i in range(6)]
    failed += [{"env": 100 + i, "node": "place_sg", "kind": "node place_sg.lower unfinished", "headline": "h", "lines": []}
               for i in range(20)]
    out = F.pick_cases(failed, k=6)
    assert len(out) == 6 and out[0]["node"] == "place_sg" and out[0]["env"] == 100, out
    assert [c["node"] for c in out[1:]] == ["s0", "s1", "s2", "s3", "s4"], out
    # fill-up: with few distinct modes, further cases come from the most frequent mode
    out = F.pick_cases(failed[:1] + failed[6:], k=3)
    assert [c["env"] for c in out] == [100, 0, 101], out
    assert F.pick_cases([], 6) == []


# ---------------------------------------------------------------- findings 11/24: episode script + classify
def _run_episode(tmp: Path, gap_body: str, timeout_s: int) -> tuple[Path, str]:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "env.sh").write_text("")
    bindir = tmp / "bin"
    bindir.mkdir()
    (bindir / "gap").write_text("#!/bin/bash\n" + gap_body)
    (bindir / "gap").chmod(0o755)
    out = tmp / "out"
    env = dict(os.environ, GAP_ALPHA_ENV=str(tmp / "env.sh"), GAP_ALPHA_REPO=str(tmp), GAP=str(bindir / "gap"),
               EP_TIMEOUT_S=str(timeout_s))
    subprocess.run(["bash", str(HERE / "jobs" / "episode_robodojo.sh"), str(tmp / "g"), "3", str(out)], env=env,
                   check=True, capture_output=True, timeout=60)
    return out, (out / "DONE").read_text()


def test_episode_robodojo_rc_and_classify():
    from adapters.robodojo_tubes import RoboDojoTubes
    ad = RoboDojoTubes()
    tmp = Path(tempfile.mkdtemp())
    try:
        out, done = _run_episode(tmp / "crash", "echo starting; exit 139\n", 30)  # segfault before any reward
        log = (out / "gap_run.log").read_text()
        assert "killed by episode timeout" not in log and "no result: gap run exited rc=139" in log, log
        assert done.strip() == "rc=139", done
        assert ad.classify(out)[0] == "retry", ad.classify(out)
        ep = A.load_episode(out)
        assert A.diagnose(ep)["invalid"], A.diagnose(ep)["cause"]

        out, done = _run_episode(tmp / "hang", "sleep 30\n", 1)  # the episode timeout fires
        log = (out / "gap_run.log").read_text()
        assert "reward: 0.0000  success=False  (killed by episode timeout)" in log, log
        assert done.strip() == "rc=124", done
        assert ad.classify(out) == ("ok", "", 0)
        dg = A.diagnose(A.load_episode(out))
        assert not dg["invalid"] and dg["score"] == 0 and not dg["success"], dg["cause"]

        out, done = _run_episode(tmp / "ok", "echo 'reward: 1.0000  success=True'; exit 1\n", 30)
        assert ad.classify(out) == ("ok", "", 0) and done.strip() == "rc=1"
        assert "no result" not in (out / "gap_run.log").read_text()
    finally:
        shutil.rmtree(tmp)


def test_libero_classify_and_evidence_dirname():
    from adapters.libero import Libero
    from adapters.robodojo_tubes import RoboDojoTubes
    saved = os.environ.get("GAP_ALPHA_LIBERO_INITS")
    os.environ["GAP_ALPHA_LIBERO_INITS"] = "50"  # no VAB checkout needed
    try:
        ad = Libero()
    finally:
        if saved is None:
            os.environ.pop("GAP_ALPHA_LIBERO_INITS", None)
        else:
            os.environ["GAP_ALPHA_LIBERO_INITS"] = saved
    assert ad.evidence_dirname == "env" and RoboDojoTubes.evidence_dirname == "layout"
    tmp = Path(tempfile.mkdtemp())
    try:
        ep = tmp / "ep1"
        ep.mkdir()
        (ep / "gap_run.log").write_text("host=n job=1\nINFO gap.runtime.executor: Entering subgraph 'grasp_sg'\n"
                                         "reward: 0.0000  success=False  (killed by episode timeout)\n")
        assert ad.classify(ep) == ("ok", "", 0)
        (ep / "gap_run.log").write_text("host=n job=1\nTraceback ...\nSegmentation fault\n")
        assert ad.classify(ep)[0] == "retry"
        (ep / "gap_run.log").unlink()
        assert ad.classify(ep)[0] == "retry"
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
