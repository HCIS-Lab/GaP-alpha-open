"""Simulator-free tests of R5 (subgraph outputs located against ground truth) and R8 (execution
time as a cycle metric) in the rehearsal snapshot analyzer.

    python gap_alpha/tests/test_snapshots_r5_r8.py      (or: python -m pytest gap_alpha/tests -q)

R5: a perception subgraph returns an OBB on the wrong (same-sized) can; the report locates it
(AABB centre, inside test), adds the upstream evidence where the grasp held the wrong can, a
per-subgraph output summary and a signal line; runs recorded before sg_exit carried outputs get
them rebuilt from trace/node_data (from_trace).
R8: exec_s = t_sim_final + (w_final - w_start) - (phys_final - phys_start), with the log-based
fallback (approx), cold first-call residuals from dag_trace dt_ms (or timestamp deltas), and
aggregate/results/analyze(cycle="control"|"exec").
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import snapshots as S  # noqa: E402

CAN = {"p": [0.60, 0.25, 0.04], "q": [1, 0, 0, 0], "lo": [0.57, 0.22, 0.0], "hi": [0.63, 0.28, 0.08]}
SAUCE = {"p": [0.60, 0.10, 0.04], "q": [1, 0, 0, 0], "lo": [0.57, 0.07, 0.0], "hi": [0.63, 0.13, 0.08]}   # 15 cm away
BASKET = {"p": [0.40, -0.10, -0.005], "q": [1, 0, 0, 0], "lo": [0.31, -0.19, -0.01], "hi": [0.49, -0.01, 0.15]}
OBB_SAUCE = {"t": "obb", "c": [0.601, 0.101, 0.041], "half": [0.03, 0.03, 0.037], "yaw": -90.0}
OBB_BASKET = {"t": "obb", "c": [0.40, -0.10, 0.07], "half": [0.09, 0.09, 0.07], "yaw": 0.0}


def _snap(ev, w, *, t=0.0, phys=None, held=None, **kw):
    s = {"kind": "snap", "ev": ev, **kw, "w": w, "steps": int(t * 20), "t_sim": t,
         "bodies": {"can": dict(CAN), "sauce": dict(SAUCE), "basket": dict(BASKET)},
         "arms": {"robot0": {"ee": [0.6, 0.1, 0.1], "g": 0.8 if held else 1.0}},
         "contacts": [sorted([held, "robot0.finger"])] if held else []}
    if phys is not None:
        s["phys"] = phys
    return s


def _graph(tmp: Path) -> Path:
    g = tmp / "graph"
    (g / "checkpoints").mkdir(parents=True)
    wf = {"subgraphs": {
        "target_sg": {"nodes": {"observe": {"type": "tool", "tool": "robot.get_observation"},
                                "perceive": {"type": "script", "inputs": {"cameras": {"$ref": "observe.cameras"},
                                                                          "object_name": "can", "camera_name": "agentview"}},
                                "filter_obb": {"type": "tool", "tool": "geometry.filter_and_compute_obb",
                                               "inputs": {"points": {"$ref": "perceive.cloud"}}}},
                      "outputs": {"target_obb": {"$ref": "filter_obb.obb"}, "target_cloud": {"$ref": "perceive.cloud"}}},
        "container_sg": {"nodes": {"perceive": {"type": "script", "inputs": {"object_name": "basket"}}},
                         "outputs": {"container_obb": {"$ref": "perceive.obb"}}},
        "grasp_sg": {"inputs": {"target_obb": "OrientedBoundingBox"},
                     "nodes": {"observe": {"type": "tool", "tool": "robot.get_observation"}},
                     "outputs": {"ee_pose_at_grasp": {"$ref": "observe.arms.0.ee_pose"}}}}}
    (g / "workflow.json").write_text(json.dumps(wf))
    (g / "checkpoints" / "grasp_sg.py").write_text(
        "b.add_checkpoint('target_held', lambda w: w.body('can').held, validate=True, rationale='the can is held')\n")
    (g / "checkpoints" / "target_sg.py").write_text(
        "b.add_checkpoint('obb_plausible', lambda o: o['target_obb'] is not None, validate=True, rationale='size only')\n")
    return g


def _wrong_can_rows(outputs: bool = True) -> list[dict]:
    """target_sg returns the OBB of `sauce`; grasp_sg then holds sauce; the task fails."""
    exit_t = _snap("sg_exit", 10.0, sg="target_sg", visit=0, exit="found", error_path=False, elapsed_s=9.0)
    exit_c = _snap("sg_exit", 20.0, sg="container_sg", visit=0, exit="found", error_path=False, elapsed_s=9.0)
    exit_g = _snap("sg_exit", 40.0, t=10.0, sg="grasp_sg", visit=0, exit="grasped", error_path=False, elapsed_s=20.0,
                   held="sauce")
    if outputs:
        exit_t["outputs"] = {"target_obb": OBB_SAUCE, "target_cloud": {"t": "cloud", "n": 13095, "mean": [0.6, 0.1, 0.04]}}
        exit_c["outputs"] = {"container_obb": OBB_BASKET}
        exit_g["outputs"] = {"ee_pose_at_grasp": {"t": "pose", "p": [0.6, 0.1, 0.15], "q": [0, 1, 0, 0]}}
    return [{"kind": "meta", "schema": "gap.rehearsal/1", "bodies": ["basket", "can", "sauce"], "arms": ["robot0"]},
            _snap("start", 0.0),
            _snap("node_start", 0.5, node="target_sg.perceive"), _snap("node_end", 9.5, node="target_sg.perceive", ok=True),
            exit_t,
            {"kind": "checkpoint", "sg": "target_sg", "visit": 0, "name": "obb_plausible", "passed": True, "validate": True},
            _snap("node_start", 10.5, node="container_sg.perceive"),
            _snap("node_end", 19.5, node="container_sg.perceive", ok=True), exit_c,
            _snap("node_start", 20.5, node="grasp_sg.close"),
            _snap("node_end", 39.5, t=10.0, node="grasp_sg.close", ok=True, held="sauce"), exit_g,
            {"kind": "checkpoint", "sg": "grasp_sg", "visit": 0, "name": "target_held", "passed": False, "validate": True},
            _snap("final", 41.0, t=10.0, held="sauce", exit_status="success")]


FAIL_LOG = ("host=node1.example job=1 graph=/g task=t/0 seed=1\nSUCCESS (exit=success, 50.0s)\n"
            "reward: 0.0000  success=False\n")


def _ep(rdir: Path, name: str, rows: list[dict], log: str) -> Path:
    d = rdir / name
    d.mkdir(parents=True)
    (d / "rehearsal.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (d / "gap_run.log").write_text(log)
    return d


# ---------------------------------------------------------------- R5
def test_r5_helpers():
    assert S.aabb_center(CAN) == [0.6, 0.25, 0.04]
    assert S.aabb_center({"p": [1, 2, 3]}) == [1, 2, 3]
    bodies = {"can": CAN, "sauce": SAUCE, "table": {"p": [0, 0, 0], "q": [1, 0, 0, 0]}}
    loc = S.locate(OBB_SAUCE["c"], bodies)
    assert [x[1] for x in loc] == ["sauce", "can"] and loc[0][2] is True and loc[1][2] is False, loc   # table skipped
    # poses by xy only: a TCP 10 cm above the can is still "on" it
    assert S.locate([0.6, 0.1, 0.3], bodies, xy_only=True)[0][1:] == ("sauce", True)
    tmp = Path(tempfile.mkdtemp())
    try:
        g = _graph(tmp)
        assert S.perceived_names(g) == {"target_sg": ["can"], "container_sg": ["basket"]}   # camera_name ignored
        named = S.output_named(g, S.checkpoint_bodies(g), S.input_producers(g))
        assert named[("target_sg", "target_obb")][0] == (["can"], "the body `target_sg`'s perception input names")
        assert named[("grasp_sg", "ee_pose_at_grasp")][0][0] == ["can"]           # its own checkpoint's body
    finally:
        shutil.rmtree(tmp)


def test_r5_report_locates_outputs():
    tmp = Path(tempfile.mkdtemp())
    try:
        g = _graph(tmp)
        _ep(tmp / "r", "ep1", _wrong_can_rows(), FAIL_LOG)
        st, diags, md = S.analyze(tmp / "r", title="T", graph=g)
        v = next(v for v in diags[0]["visits"] if v["sg"] == "target_sg")
        assert v["outputs"]["target_obb"] == OBB_SAUCE and v["from_trace"] is False
        named = S.output_named(g, S.checkpoint_bodies(g), S.input_producers(g))
        w = S.wrong_output(diags[0], named)
        assert (w["sg"], w["out"], w["nearest"], w["named"]) == ("target_sg", "target_obb", "sauce", ["can"]), w
        assert abs(w["d_named"] - 0.149) < 0.005, w
        cases = md.split("## Representative Failure Cases")[1].split("## Optimization signal")[0]
        # the root (grasp_sg held sauce) gets the producer's returned OBB as upstream evidence
        assert "detected at `grasp_sg`, but it acted on sauce, not can" in cases, cases
        ev = next(x for x in cases.splitlines() if "upstream evidence:" in x)
        assert "`target_sg` returned `target_obb` 0.2 cm from sauce (inside its AABB); 14.9 cm from can" in ev, ev
        # the root visit lists what it returned; a pose by xy only
        assert "returned `ee_pose_at_grasp` position (0.600,0.100,0.150): xy 0.0 cm from sauce (inside its xy footprint)" in cases
        # node table: per-subgraph output summary
        row = next(x for x in md.splitlines() if x.startswith("| target_sg |"))
        assert "`target_obb` nearest sauce 1; to can median 14.9 cm, inside its AABB 0/1" in row, row
        crow = next(x for x in md.splitlines() if x.startswith("| container_sg |"))
        assert "`container_obb` nearest basket 1; to basket median" in crow and "inside its AABB 1/1" in crow, crow
        # signal: producer counts in the upstream line, and the standalone wrong-output line
        sig = md.split("## Optimization signal")[1]
        assert "[`target_sg` returned `target_obb` nearest sauce in 1 of the 1 environments that recorded it]" in sig, sig
        line = next(x for x in sig.splitlines() if x.startswith("- in 1 of the 1 environments `target_sg` returned"))
        assert "on sauce (1x)" in line and "not on can" in line and "validate=True checkpoints passed in 1 of them" in line, line
    finally:
        shutil.rmtree(tmp)


def test_r5_outputs_rebuilt_from_trace():
    tmp = Path(tempfile.mkdtemp())
    try:
        g = _graph(tmp)
        d = _ep(tmp / "r", "ep1", _wrong_can_rows(outputs=False), FAIL_LOG)
        nd = d / "trace" / "node_data"
        (nd / "target_sg.filter_obb").mkdir(parents=True)
        (nd / "target_sg.filter_obb" / "output.json").write_text(json.dumps({"obb": {
            "center": {"x": 0.601, "y": 0.101, "z": 0.041}, "extent": {"x": 0.03, "y": 0.03, "z": 0.037},
            "orientation": {"w": 0.7071067811865475, "x": 0.0, "y": 0.0, "z": -0.7071067811865475}}}))
        (nd / "target_sg.perceive").mkdir(parents=True)
        (nd / "target_sg.perceive" / "output.json").write_text(json.dumps({
            "cloud": {"points": "<ndarray shape=(13095, 3) dtype=float32>"}, "mask": "<ndarray shape=(512, 800) dtype=uint8>"}))
        (nd / "grasp_sg.observe").mkdir(parents=True)
        (nd / "grasp_sg.observe" / "output.json").write_text(json.dumps({"arms": [{"ee_pose": {
            "position": {"x": 0.6, "y": 0.1, "z": 0.15}, "rotation": {"w": 0, "x": 1, "y": 0, "z": 0}}}]}))
        shutil.copy(g / "workflow.json", d / "trace" / "workflow.json")
        (d / "trace" / "dag_trace.json").write_text(json.dumps({"events": []}))
        ep = S.load_episode(d)
        ex = {s["sg"]: s for s in ep["snaps"] if s["ev"] == "sg_exit"}
        assert ex["target_sg"]["outputs"] == {"target_obb": OBB_SAUCE, "target_cloud": {"t": "cloud", "n": 13095}}, ex
        assert ex["target_sg"]["outputs_from_trace"] is True
        assert ex["grasp_sg"]["outputs"]["ee_pose_at_grasp"] == {"t": "pose", "p": [0.6, 0.1, 0.15], "q": [0, 1, 0, 0]}
        assert "outputs" not in ex["container_sg"]          # its node never wrote an output.json
        _, diags, md = S.analyze(tmp / "r", title="T", graph=g)
        assert "(rebuilt from the trace)" in md and "upstream evidence: `target_sg` returned `target_obb` 0.2 cm from sauce" in md
        assert S.compact_json("<ndarray shape=(512, 800) dtype=uint8>") == {"t": "array", "shape": [512, 800], "dtype": "uint8"}
    finally:
        shutil.rmtree(tmp)


# ---------------------------------------------------------------- R8
EXEC_LOG = ("host=node2.example job=2 graph=/g task=t/0 seed=1\nSUCCESS (exit=success, 56.0s)\n"
            "reward: 1.0000  success=True\nphysical execution: 62.00 s  (control: 10.00 s @ 20.0 Hz × 200 steps; "
            "compute: 52.00 s)\n")


def _exec_rows(phys: bool = True) -> list[dict]:
    p = (lambda x: x) if phys else (lambda x: None)
    return [{"kind": "meta", "schema": "gap.rehearsal/1", "bodies": ["basket", "can", "sauce"], "arms": ["robot0"]},
            _snap("start", 0.0, phys=p(0.0)),
            _snap("node_start", 0.0, phys=p(0.0), node="a_sg.perceive"), _snap("node_end", 50.0, phys=p(0.0), node="a_sg.perceive", ok=True),
            _snap("sg_exit", 50.0, phys=p(0.0), sg="a_sg", visit=0, exit="ok", error_path=False, elapsed_s=50.0),
            _snap("node_start", 50.0, phys=p(0.0), node="b_sg.move"),
            _snap("node_end", 55.0, t=10.0, phys=p(4.0), node="b_sg.move", ok=True),
            _snap("sg_exit", 55.0, t=10.0, phys=p(4.0), sg="b_sg", visit=0, exit="ok", error_path=False, elapsed_s=5.0),
            _snap("final", 55.2, t=10.0, phys=p(4.0), exit_status="success")]


def _trace(d: Path, dt_ms: bool = True) -> None:
    """a_sg.perceive calls det.detect three times: the first one 10 s (cold), then 1 s each."""
    ev = [{"event_type": "node_registered", "node_name": "a_sg.perceive", "timestamp": 0.0, "detail": {"node_type": "script"}},
          {"event_type": "node_started", "node_name": "a_sg.perceive", "timestamp": 100.0, "detail": {}}]
    t = 100.0
    for dt in (10.0, 1.0, 1.0, 3.0):
        t += dt
        tool = "vlm.query" if dt == 3.0 else "det.detect"
        ev.append({"event_type": "subcall_recorded", "node_name": "a_sg.perceive", "timestamp": t,
                   "detail": {"seq": 0, "tool": tool, **({"dt_ms": dt * 1000} if dt_ms else {})}})
    (d / "trace").mkdir(exist_ok=True)
    (d / "trace" / "dag_trace.json").write_text(json.dumps({"events": ev}))


def test_r8_exec_time_with_phys_and_fallback():
    tmp = Path(tempfile.mkdtemp())
    try:
        d1 = _ep(tmp / "r", "ep1", _exec_rows(), EXEC_LOG)
        _trace(d1)
        ep = S.load_episode(d1)
        assert ep["host"] == "node2" and ep["compute_s"] == 52.0 and ep["graph_duration_s"] == 56.0
        dg = S.diagnose(ep)
        assert dg["exec_s"] == 61.2 and dg["exec_approx"] is False, dg["exec_s"]          # 10 + 55.2 - 4
        b = next(v for v in dg["visits"] if v["sg"] == "b_sg")
        assert b["diff"]["exec"] == 11.0, b["diff"]                                       # 10 + 5 - 4
        res = S.results([dg], "exec")[0]
        assert res["cycle_time"] == dg["exec_warm_s"] == 52.2 and res["cold_s"] == 9.0, res   # 10 s first call - 1 s warm
        assert res["control_s"] == 10.0 and res["exec_s"] == 61.2 and res["host"] == "node2"
        assert S.results([dg])[0]["cycle_time"] == 10.0                                   # default: control time
        # no phys on the snaps: physics total = duration - compute from the log (approx)
        d2 = _ep(tmp / "old", "ep1", _exec_rows(phys=False), EXEC_LOG)
        _trace(d2, dt_ms=False)                                                           # timestamp deltas instead of dt_ms
        dg2 = S.diagnose(S.load_episode(d2))
        assert dg2["exec_s"] == 61.2 and dg2["exec_approx"] is True, dg2["exec_s"]
        a2 = next(v for v in dg2["visits"] if v["sg"] == "a_sg")
        assert a2["diff"]["exec"] == 50.0 and a2["diff"].get("exec_approx"), a2["diff"]    # no control: no physics share
        S.timing([dg2])
        assert dg2["cold_s"] == 9.0 and dg2["exec_warm_s"] == 52.2, (dg2["cold_s"], dg2["tool_calls"])
        # a printed warm-up line means compute excludes the warm-up: subtract it too
        assert S.exec_time({"sim_wall_s": 70.0, "compute_s": 52.0, "warmup_s": 14.0},
                           {"w": 0.0}, {"w": 55.2, "t_sim": 10.0})[0] == 61.2
        # a log total that does not fit the snapshots' window is not used
        assert S.exec_time({"graph_duration_s": 500.0, "compute_s": 1.0}, {"w": 0.0}, {"w": 55.2, "t_sim": 10.0})[0] is None
    finally:
        shutil.rmtree(tmp)


def test_r8_aggregate_report_and_cycle():
    tmp = Path(tempfile.mkdtemp())
    try:
        _trace(_ep(tmp / "r", "ep1", _exec_rows(), EXEC_LOG))
        st, diags, md = S.analyze(tmp / "r", title="T")
        assert st["cycle"] == "control" and st["mean_cycle_s"] == 10.0 and st["results"][0]["cycle_time"] == 10.0
        assert st["median_exec_s"] == 61.2 and st["median_cold_s"] == 9.0 and st["median_exec_warm_s"] == 52.2, st
        assert st["sg_exec_s"] == {"a_sg": 50.0, "b_sg": 11.0}, st["sg_exec_s"]
        assert st["sg_calls"]["a_sg"]["vlm_n"] == 1 and st["sg_calls"]["a_sg"]["cold_s"] == 9.0, st["sg_calls"]
        assert "Cycle time (control time of successful episodes) 10.0 s" in md
        assert "Cycle metric used for acceptance: control time." in md and "median 61.2 s" in md, md
        assert "Mean execution time 50.0 s per episode (VLM 1.0 calls × 3.0 s, perception tools 3.0 s" in md, md
        assert "the cycle time is the warm execution time" not in md
        st2, _, md2 = S.analyze(tmp / "r", title="T", cycle="exec")
        assert st2["cycle"] == "exec" and st2["mean_cycle_s"] == 52.2 and st2["results"][0]["cycle_time"] == 52.2
        assert st2["results"][0]["control_s"] == 10.0                    # the other metric is always there
        assert "Cycle time (warm execution time of successful episodes) 52.2 s" in md2, md2
        assert "Cycle metric used for acceptance: warm execution time (exec_warm_s)." in md2
        sig = md2.split("## Optimization signal")[1]
        assert "- the cycle time is the warm execution time (median 52.2 s per episode; warm mean per subgraph `a_sg` 41.0 s" in sig, sig
        assert "(paper §5.6)" in sig
        try:
            S.analyze(tmp / "r", cycle="wall")
            raise AssertionError("an unknown cycle metric was accepted")
        except ValueError:
            pass
    finally:
        shutil.rmtree(tmp)


def _calls(*pairs, sg="s"):
    return [{"tool": t, "dt": dt, "sg": sg} for t, dt in pairs]


def test_r8_motion_not_cold_with_warmup():
    """Finding 7: go_to_pose_cartesian's dt is the blocking motion; with a warm-up its first-call
    excess (the longest move first) is workload, not a load. Without one it stays a safety net."""
    gp = "robot.go_to_pose_cartesian"
    seq = [(gp, 1.74)] + [(gp, x) for x in (0.73, 0.2, 0.98, 1.63, 0.69)]
    warm = {"exec_s": 100.0, "warmup": {"grounding-dino.detect": 12.0}, "tool_calls": _calls(*seq)}
    cold = {"exec_s": 100.0, "tool_calls": _calls(*seq)}
    S.timing([warm])
    assert gp not in warm["cold_calls"] and warm["cold_s"] == 0.0 and warm["exec_warm_s"] == 100.0, warm
    S.timing([cold])
    assert cold["cold_calls"] == {gp: 1.01} and cold["exec_warm_s"] == 98.99, cold   # 1.74 - median 0.73
    # robot.solve_ik (IK compute, no motion) keeps its residual with a warm-up
    ik = {"exec_s": 50.0, "warmup": {"x.y": 1.0}, "tool_calls": _calls(("robot.solve_ik", 3.0), ("robot.solve_ik", 1.0))}
    S.timing([ik])
    assert ik["cold_calls"] == {"robot.solve_ik": 2.0}, ik


def test_r8_once_per_episode_tools():
    """Finding 6b: a tool called once per episode has no within-episode warm reference; use the
    low percentile of its first calls over the set, skip it where the warm-up covered it, and
    flag it cold_uncovered otherwise (too few episodes, or no warmed episode backing the ref)."""
    pp = "curobo.plan_to_pose"

    def ep(dt, warmup=None):
        return {"exec_s": 60.0, "warmup": warmup, "tool_calls": _calls((pp, dt), ("vlm.query", 3.0))}
    # one or two episodes: nothing to compare with -> flagged, nothing subtracted
    few = [ep(12.0), ep(1.1)]
    S.timing(few)
    assert all(d["cold_uncovered"] == [pp] and d["cold_s"] == 0.0 and d["exec_warm_s"] == 60.0 for d in few), few
    # four unwarmed episodes: p10 of the first calls (1.0) is the reference; flagged (may be cold too)
    eps = [ep(12.0), ep(1.0), ep(1.2), ep(1.1)]
    S.timing(eps)
    assert eps[0]["cold_calls"] == {pp: 11.0} and eps[0]["exec_warm_s"] == 49.0, eps[0]
    assert eps[2]["cold_calls"] == {pp: 0.2} and all(d["cold_xref"] == [pp] for d in eps)
    assert all(d["cold_uncovered"] == [pp] for d in eps)
    # a warmed episode backs the reference: the unwarmed cold one is measured, not flagged;
    # the warmed ones subtract nothing (their load happened before the start snap)
    w = {pp: 9.0}
    mix = [ep(12.0), ep(1.0, w), ep(1.2, w), ep(1.1, w)]
    S.timing(mix)
    assert mix[0]["cold_calls"] == {pp: 11.0} and mix[0]["cold_uncovered"] == [], mix[0]
    assert all(d["cold_calls"] == {} and d["cold_uncovered"] == [] and d["cold_xref"] == [] for d in mix[1:]), mix
    # a once-called tool of a warmed perception bundle with no reference: not flagged
    sam = {"exec_s": 20.0, "warmup": {"sam3.segment_box": 5.0}, "tool_calls": _calls(("sam3.segment_text", 2.0))}
    S.timing([sam])
    assert sam["cold_uncovered"] == [] and sam["cold_s"] == 0.0, sam
    # the report sentence names the uncovered tools
    from collections import Counter
    txt = S._uncovered_text({"cold_uncovered": Counter({pp: 2}), "episodes": 2})
    assert "`curobo.plan_to_pose` (2/2)" in txt and "Not covered by the warm-up" in txt, txt
    assert S._uncovered_text({"cold_uncovered": Counter(), "episodes": 2}) == ""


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
