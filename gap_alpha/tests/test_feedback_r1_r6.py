"""Simulator-free tests of the paper-fidelity fixes R1-R3 and R6 (2026-11-11 audit).

    python gap_alpha/tests/test_feedback_r1_r6.py      (or: python -m pytest gap_alpha/tests -q)

R1  a task success reached only through a failure end node's recovery is reported as such (graph
    outcome next to the task predicate; the recovery gets a pre/post difference, from the recorder's
    "<end>.recovery" pseudo node or, for older episodes, from the log + the final snapshot).
R2  failure cases and the optimization signal are keyed on the earliest failure in execution order;
    a robot holding a body its subgraph's checkpoints do not name is reported.
R3  the Validation column splits N into evaluated / died inside / not reached; a failed or
    unevaluated checkpoint without diagnostics gets privileged numbers of the bodies it names.
R6  protocol.cycle_check: rule "paired" (one-sided paired t-test beyond one time quantum, completed
    cycles only) vs the literal rule "mean"; selflearn --amend records a mid-run protocol change.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import feedback as F  # noqa: E402
import protocol as P  # noqa: E402
import snapshots as S  # noqa: E402

HELD_T = (("robot0.finger", "target"),)
HELD_O = (("other", "robot0.finger"),)
SIDECAR_GRASP = ("sg = Subgraph(name='grasp_sg')\n"
                 "sg.add_checkpoint('target_held', predicate=lambda w: w.body('the target').in_contact_with_robot(), "
                 "rationale='the target is held', validate=True)\n")
SIDECAR_PLACE = ("sg = Subgraph(name='place_sg')\n"
                 "sg.add_checkpoint('target_in_bin', predicate=lambda w: w.body('target').is_in(w.body('bin')), "
                 "rationale='target inside the bin', validate=True)\n")


def _bodies(tz=0.03, tx=0.5, oz=0.03):
    return {"target": {"p": [tx, 0.0, tz], "q": [1, 0, 0, 0], "lo": [tx - .03, -.03, tz - .04], "hi": [tx + .03, .03, tz + .04]},
            "other": {"p": [0.4, 0.2, oz], "q": [1, 0, 0, 0]},
            "bin": {"p": [0.6, 0.0, 0.0], "q": [1, 0, 0, 0], "lo": [0.5, -0.1, -0.01], "hi": [0.7, 0.1, 0.15]}}


def snap(ev, steps, contacts=(), g=1.0, **kw):
    b = _bodies(**{k: kw.pop(k) for k in ("tz", "tx", "oz") if k in kw})
    return {"kind": "snap", "ev": ev, "w": steps / 10.0, "steps": steps, "t_sim": steps / 20.0, "bodies": b,
            "arms": {"robot0": {"ee": [0.5, 0.0, 0.2], "g": g}}, "contacts": [list(p) for p in contacts], **kw}


def cp(sg, visit, name, passed):
    return {"kind": "checkpoint", "sg": sg, "visit": visit, "name": name, "passed": passed, "validate": True,
            "eval_error": None, "diagnostics": None}


def grasp(ok_target: bool, s0=0):
    held = HELD_T if ok_target else HELD_O
    return [snap("node_start", s0, node="grasp_sg.close"),
            snap("node_end", s0 + 40, held, g=0.3, node="grasp_sg.close", ok=True),
            snap("sg_exit", s0 + 40, held, g=0.3, sg="grasp_sg", visit=0, exit="grasped", error_path=False),
            cp("grasp_sg", 0, "target_held", ok_target)]


def place_dies(s0=40, held=HELD_T, recorder_recovery=True):
    rows = [snap("node_start", s0, held, g=0.3, node="place_sg.move"),
            snap("node_end", s0 + 60, held, g=0.3, tz=0.30, tx=0.6, node="place_sg.move", ok=False),
            snap("sg_exit", s0 + 60, held, g=0.3, tz=0.30, tx=0.6, sg="place_sg", visit=0, exit="blocked", error_path=True)]
    if recorder_recovery:
        rows += [snap("node_start", s0 + 60, held, g=0.3, tz=0.30, tx=0.6, node="abort.recovery",
                      recovery=["robot.open_gripper"], end_status="failure"),
                 snap("node_end", s0 + 80, (("bin", "target"),), g=1.0, tz=0.05, tx=0.6, node="abort.recovery", ok=True,
                      recovery=["robot.open_gripper"])]
    rows.append(snap("final", s0 + 80, (("bin", "target"),), g=1.0, tz=0.05, tx=0.6, exit_status="failure"))
    return rows


def place_ok(s0=40):
    return [snap("node_start", s0, HELD_T, g=0.3, node="place_sg.release"),
            snap("node_end", s0 + 100, (("bin", "target"),), g=1.0, tz=0.05, tx=0.6, node="place_sg.release", ok=True),
            snap("sg_exit", s0 + 100, (("bin", "target"),), g=1.0, tz=0.05, tx=0.6, sg="place_sg", visit=0, exit="placed",
                 error_path=False),
            cp("place_sg", 0, "target_in_bin", True),
            snap("final", s0 + 100, (("bin", "target"),), g=1.0, tz=0.05, tx=0.6, exit_status="success")]


EXEC = "INFO gap.runtime.executor: Entering subgraph 'grasp_sg'\n"
ABORT_LOG = (EXEC + "INFO gap.runtime.executor: End node 'abort' (failure): running 1 recovery action(s)\n"
             "INFO gap.runtime.executor:   recovery[0] robot.open_gripper OK\n"
             "WARNING gap.runtime.execute: workflow execution failed: workflow terminated at end node 'abort' (failure)\n"
             "FAILURE (exit=failure, 30.0s)\n")
DONE_LOG = EXEC + "INFO gap.runtime.executor: Workflow terminated at end node 'done' (success)\nSUCCESS (exit=success, 30.0s)\n"


def _ep(rdir, i, rows, log):
    d = rdir / f"ep{i}"
    d.mkdir(parents=True)
    (d / "rehearsal.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "gap_run.log").write_text(log)
    (d / "dag_trace.json").write_text(json.dumps({"events": [
        {"event_type": "error_recorded", "node_name": "place_sg.move", "detail": {"error": "no reachable point"}}]}))


def _graph(tmp):
    g = tmp / "graph"
    (g / "checkpoints").mkdir(parents=True)
    (g / "workflow.json").write_text(json.dumps({"subgraphs": {
        "pick_sg": {"inputs": {}, "outputs": {"obb": {"$ref": "x.obb"}}},
        "grasp_sg": {"inputs": {"obb": "OrientedBoundingBox"}, "outputs": {}},
        "place_sg": {"inputs": {}, "outputs": {}}}}))
    (g / "checkpoints" / "grasp_sg.py").write_text(SIDECAR_GRASP)
    (g / "checkpoints" / "place_sg.py").write_text(SIDECAR_PLACE)
    return g


def _run():
    """ep1: correct grasp, place died, abort recovery dropped the target in the bin -> task success
    (recorded recovery); ep2: same but recorded before the recorder wrapped the recovery (log only);
    ep3: wrong object grasped, place died, recovery dropped 'other' -> failure; ep4: completed."""
    tmp = Path(tempfile.mkdtemp())
    rdir = tmp / "r"
    _ep(rdir, 1, grasp(True) + place_dies(), ABORT_LOG + "reward: 1.0000  success=True\n")
    _ep(rdir, 2, grasp(True) + place_dies(recorder_recovery=False), ABORT_LOG + "reward: 1.0000  success=True\n")
    _ep(rdir, 3, grasp(False) + place_dies(held=HELD_O), ABORT_LOG + "reward: 0.0000  success=False\n")
    _ep(rdir, 4, grasp(True) + place_ok(), DONE_LOG + "reward: 1.0000  success=True\n")
    return tmp, rdir


def test_r1_graph_outcome_and_recovery():
    tmp, rdir = _run()
    try:
        st, diags, md = S.analyze(rdir, title="T", graph=_graph(tmp))
        d = {x["instance"]: x for x in diags}
        assert d[1]["graph_ok"] is False and d[4]["graph_ok"] is True
        assert d[1]["cause"].startswith("success only through end node 'abort' recovery after node place_sg.move error"), d[1]["cause"]
        assert d[4]["cause"] == "success"
        assert st["successes"] == 3 and st["successes_completed"] == 1 and st["successes_via_recovery"] == 2, st
        # the recovery has a pre/post difference, recorded (ep1) or rebuilt from the log (ep2)
        for i in (1, 2):
            rv = [v for v in d[i]["visits"] if v.get("recovery") is not None]
            assert len(rv) == 1 and "contact gained bin-target" in S.diff_text(rv[0]["diff"]), rv
        res = {r["instance"]: r for r in st["results"]}
        assert res[1]["success"] is True and res[1]["graph_ok"] is False   # J keeps the task predicate
        assert "Task successes 3/4 (1 with the graph completing" in md, md
        assert "2 of the 3 task successes were reached only through the recovery of end node `abort`" in md, md
        assert "| abort.recovery | — (end-node recovery actions) |" in md, md
        # abort-successes are failure cases too (E.2 lists where the graph failed)
        assert "success only through end node 'abort' recovery" in md.split("## Representative Failure Cases")[1]
    finally:
        shutil.rmtree(tmp)


def test_r2_root_cause_and_wrong_object():
    tmp, rdir = _run()
    try:
        st, diags, md = S.analyze(rdir, title="T", graph=_graph(tmp))
        d = {x["instance"]: x for x in diags}
        assert d[3]["root"]["sg"] == "grasp_sg" and d[3]["root"]["checks"] == ["target_held"], d[3]["root"]
        assert d[1]["root"]["sg"] == "place_sg" and d[1]["root"]["kind"] == "died", d[1]["root"]
        assert d[4]["root"] is None
        sig = md.split("## Optimization signal")[1]
        lines = [x for x in sig.splitlines() if x.startswith("- ")]
        # execution order: grasp_sg first, its downstream place_sg failure marked as a consequence
        assert lines[1].startswith("- `place_sg` is where 2 of the 3 failing environments"), lines
        # ep3 grasped the wrong object: detected at grasp_sg but attributed upstream (no "revise grasp_sg first")
        assert not any(x.startswith("- `grasp_sg` is where") for x in lines), lines
        up = next(x for x in lines if "first detected at `grasp_sg`" in x)
        assert "held other (1x) there, not target" in up and "`pick_sg` (gives `grasp_sg` its `obb`)" in up, up
        assert "(the later failures in those environments, `place_sg` in 1, are consequences)" in up, up
        w = S.wrong_hold(d[3], S.checkpoint_bodies(tmp / "graph"))
        assert w == {"sg": "grasp_sg", "held": ["other"], "named": ["target"]}, w
        assert S.wrong_hold(d[1], S.checkpoint_bodies(tmp / "graph")) is None
        # the Summary no longer lists a node as failing where it was never reached
        rows = [{"node": "a", "passed": 2, "total": 3, "reached": 2, "died": 0, "evaluated": 2, "not_reached": 1}]
        s = F.summary(rows, "success rate", 0.5, None)
        assert "failures arise" not in s and "a passes wherever it was reached (not reached in 1)" in s, s
    finally:
        shutil.rmtree(tmp)


def test_r3_validation_split_and_body_numbers():
    tmp, rdir = _run()
    try:
        _, diags, md = S.analyze(rdir, title="T", graph=_graph(tmp))
        assert "| place_sg | 0.25 (1/4; evaluated 1, died inside before its exit 3) |" in md, md
        assert "| grasp_sg | 0.75 (3/4) |" in md, md
        # the unevaluated postcondition gets measured numbers of the bodies its predicate names
        assert ("`place_sg/target_in_bin` was not evaluated (the subgraph did not exit normally); at the end of the visit: "
                "target z=0.300, bin z=0.000, target center inside bin AABB: no") in md, md
        assert S.resolve_body("alphabet soup", {"alphabet_soup": 1, "basket": 2}) == "alphabet_soup"
        assert S.checkpoint_bodies(tmp / "graph") == {"grasp_sg": {"target_held": ["the target"]},
                                                      "place_sg": {"target_in_bin": ["target", "bin"]}}
        # no table/floor contact anywhere -> the notation note does not claim one
        assert "no support surface (table/floor) is registered" in md, md
    finally:
        shutil.rmtree(tmp)


def test_recovery_without_final_snapshot_has_no_difference():
    tmp, rdir = _run()
    try:
        f = rdir / "ep2" / "rehearsal.jsonl"   # log-only recovery; drop the final row (its snapshot failed)
        f.write_text("\n".join(x for x in f.read_text().splitlines() if '"ev": "final"' not in x) + "\n")
        _, diags, md = S.analyze(rdir, title="T", graph=_graph(tmp))
        d2 = next(d for d in diags if d["instance"] == 2)
        rv = [v for v in d2["visits"] if v.get("recovery") is not None]
        assert len(rv) == 1 and rv[0]["diff"] is None, rv      # ran, effect unknown: not a made-up difference
        assert d2["cause"].startswith("success only through end node 'abort' recovery"), d2["cause"]
    finally:
        shutil.rmtree(tmp)


def test_robodojo_analyze_marks_synthetic():
    import analyze as A
    src = Path(A.__file__).read_text()
    assert '"synthetic": True' in src.split("def validation_episodes")[1].split("\ndef ")[0]
    rows = F.node_validation([{"id": 1, "checks": [{"node": "g", "name": A.LEFT_UNVALIDATED, "passed": False,
                                                     "validate": True, "synthetic": True}]}])
    assert rows[0]["died"] == 1 and A.LEFT_UNVALIDATED not in rows[0]["checks"], rows


def R(i, succ=False, ct=None, ok=True):
    return {"instance": i, "valid": True, "success": succ, "cycle_time": ct, "score": None, "graph_ok": ok}


def test_r6_paired_cycle_rule():
    inc = [R(i, True, 36.0 + 0.1 * (i % 3)) for i in range(30)]
    noise = [R(i, True, 36.0 + 0.1 * ((i + 1) % 3)) for i in range(30)]   # same speed, shuffled noise
    # literal rule: any higher mean rejects; the paired rule does not reject noise
    c_mean = P.cycle_check(noise, inc, "mean")
    c_pair = P.cycle_check(noise, inc, "paired", quantum=0.05)
    assert c_mean["n"] == 30 and not c_pair["bad"], c_pair
    slower = [R(i, True, 36.0 + 0.1 * (i % 3) + 0.5) for i in range(30)]
    assert P.cycle_check(slower, inc, "paired", quantum=0.05)["bad"]
    tiny = [R(i, True, 36.0 + 0.1 * (i % 3) + 0.01) for i in range(30)]   # significant but below one control step
    assert not P.cycle_check(tiny, inc, "paired", quantum=0.05)["bad"]
    assert P.cycle_check(tiny, inc, "mean")["bad"]
    # rule "paired" leaves out MIXED pairs only: an incumbent abort-success (short, truncated) does
    # not make a candidate that completes the placement look slower
    inc2 = [R(i, True, 34.0, ok=False) for i in range(10)] + [R(i, True, 55.0) for i in range(10, 12)]
    cand2 = [R(i, True, 55.0) for i in range(12)]
    pc = P.cycle_check(cand2, inc2, "paired", quantum=0.05)
    assert pc["n"] == 2 and pc["excluded"] == 10 and not pc["bad"], pc
    assert P.cycle_check(cand2, inc2, "mean")["bad"]
    c = P.compare(cand2, inc2, cycle_rule="paired", quantum=0.05)
    assert not c.bad and c.cycle["excluded"] == 10 and "10 mixed pair(s)" in c.why, c.why
    assert P.compare(cand2, inc2).bad                      # the default stays the literal rule for old callers
    # pairs truncated by BOTH graphs are comparable and kept: a candidate 3 s slower on them is rejected
    inc3 = [R(i, True, 34.0 + 0.05 * (i % 3), ok=False) for i in range(30)] + [R(30, True, 54.0), R(31, True, 55.0)]
    cand3 = [R(i, True, 37.0 + 0.05 * (i % 3), ok=False) for i in range(30)] + [R(30, True, 54.0), R(31, True, 55.0)]
    p3 = P.cycle_check(cand3, inc3, "paired", quantum=0.05)
    assert p3["n"] == 32 and p3["n_truncated"] == 30 and p3["n_completed"] == 2 and p3["excluded"] == 0 and p3["bad"], p3
    # one pair: no test and no veto, whatever its difference
    one = P.cycle_check([R(1, True, 55.1)], [R(1, True, 55.0)], "paired", quantum=0.05)
    assert one["n"] == 1 and not one["bad"] and one["threshold"] is None and "no veto" in one["note"], one
    # exactly one control step slower (float noise 32.2-32.15 = 0.0500000004) is not "beyond one step"
    step = P.cycle_check([R(i, True, 32.2) for i in range(5)], [R(i, True, 32.15) for i in range(5)], "paired", quantum=0.05)
    assert step["mean_diff"] == 0.05 and not step["bad"], step
    # only mixed pairs: no comparison, but the exclusion is recorded and said in the verdict
    mixed = P.compare([R(i, True, 55.0) for i in range(5)], [R(i, True, 34.0, ok=False) for i in range(5)],
                      cycle_rule="paired", quantum=0.05)
    assert mixed.cycle["n"] == 0 and mixed.cycle["excluded"] == 5 and not mixed.bad, mixed.cycle
    assert "cycle time not compared: none of the 5 instances" in mixed.why, mixed.why
    json.dumps(mixed.cycle)                                # DECISION.json-serializable
    assert abs(P.t_crit(10) - 1.8125) < 0.01 and abs(P.t_crit(31) - 1.6955) < 0.01 and P.t_crit(1) > 6


def test_r6_selflearn_amend():
    import selflearn as SL
    tmp = Path(tempfile.mkdtemp())
    try:
        run = tmp / "run"
        (run / "iter_00").mkdir(parents=True)
        (run / "iter_00" / "DECISION.json").write_text("{}")
        cfg = {"cycle_rule": "mean", "n": 30}
        SL._amend(run, cfg, {"cycle_rule": ("mean", "paired")})
        got = json.loads((run / "config.json").read_text())
        assert got["cycle_rule"] == "paired" and got["amendments"][0]["from_iter"] == 1, got
        assert "protocol amendment: cycle_rule 'mean' -> 'paired' from iteration 1" in (run / "loop.log").read_text()
        # an iteration whose candidate already exists cannot be re-judged under an amended rule
        (run / "iter_01").mkdir()
        (run / "iter_01" / "CANDIDATE.json").write_text("{}")
        try:
            SL._amend(run, dict(cfg), {"cycle_rule": ("mean", "paired")})
            raise AssertionError("amend accepted with a candidate in flight")
        except SystemExit as e:
            assert "already has a candidate" in str(e), e
        a = SL.parse(["--run", str(run), "--adapter", "libero", "--g0", "g", "--task", "t"])
        assert a.cycle_rule == "paired" and a.amend == []
        assert SL.PROTOCOL_DEFAULTS["cycle_rule"] == "mean"   # a config.json from before the key: the old rule
    finally:
        shutil.rmtree(tmp)


def test_recorder_wraps_recovery():
    try:
        from gap.runtime.rehearsal import RehearsalRecorder
    except Exception:  # gap's runtime deps unavailable in this interpreter
        return
    tmp = Path(tempfile.mkdtemp())
    try:
        class Trace:
            on_node_start = on_node_end = None

        class Act:
            tool = "robot.open_gripper"

        class Node:
            recovery = [Act()]
            status = "failure"

        class Ex:
            trace = Trace()
            subgraph_exit_hook = None
            ran = []

            def _run_recovery(self, name, node):
                self.ran.append(name)

        ex = Ex()
        rec = RehearsalRecorder(tmp / "r.jsonl", connector=object())
        rec.attach(ex)
        ex._run_recovery("abort", Node())
        ex._run_recovery("done", type("N", (), {"recovery": [], "status": "success"})())
        fh = getattr(rec, "_fh", None)
        if fh is not None:
            fh.flush()
        rows = [json.loads(x) for x in (tmp / "r.jsonl").read_text().splitlines()]
        evs = [(r.get("ev"), r.get("node")) for r in rows if r["kind"] == "snap"]
        assert ex.ran == ["abort", "done"], ex.ran
        assert ("node_start", "abort.recovery") in evs and ("node_end", "abort.recovery") in evs, evs
        assert not any(n == "done.recovery" for _, n in evs), evs   # no recovery actions: no pseudo node
        start = next(r for r in rows if r.get("node") == "abort.recovery" and r["ev"] == "node_start")
        assert start["recovery"] == ["robot.open_gripper"] and start["end_status"] == "failure", start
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
                import traceback
                traceback.print_exc()
                print(f"FAIL {name}: {type(e).__name__}: {str(e)[:3000]}")
    sys.exit(1 if fails else 0)
