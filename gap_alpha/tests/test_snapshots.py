"""Simulator-free tests of the rehearsal snapshot analyzer and the LIBERO adapter.

    python gap_alpha/tests/test_snapshots.py      (or: python -m pytest gap_alpha/tests -q)

A synthetic rehearsal.jsonl (the schema gap.runtime.rehearsal writes) for three
environments of a pick-and-place graph -> snapshots.analyze -> App. E.2 report.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # gap.runtime.rehearsal (pure-python helpers only)
import snapshots as S  # noqa: E402

W = [0.0]


def snap(ev, *, obj_z=0.02, obj_x=0.5, g=1.0, contacts=(("can", "table"),), steps=0, **kw):
    W[0] += 1.0
    return {"kind": "snap", "ev": ev, **kw, "w": W[0], "steps": steps, "t_sim": steps / 20.0,
            "bodies": {"can": {"p": [obj_x, 0.0, obj_z], "q": [1, 0, 0, 0]}, "basket": {"p": [0.6, 0.2, 0.01], "q": [1, 0, 0, 0]},
                       "table": {"p": [0, 0, 0], "q": [1, 0, 0, 0]}},
            "arms": {"robot0": {"ee": [obj_x, 0.0, obj_z + 0.1], "g": g}},
            "contacts": sorted([sorted(c) for c in contacts])}


def cp(sg, visit, name, passed, validate=True):
    return {"kind": "checkpoint", "sg": sg, "visit": visit, "name": name, "passed": passed, "validate": validate,
            "eval_error": None, "diagnostics": {"z": 0.2} if not passed else None}


def episode(kind: str) -> list[dict]:
    rows = [{"kind": "meta", "schema": "gap.rehearsal/1", "env": "libero_object_all_variance/0", "seed": "3",
             "frame": "robot0_base", "control_freq": 20.0, "bodies": ["basket", "can", "table"], "arms": ["robot0"]},
            snap("start")]
    # grasp_sg: close on the can and lift it
    rows += [snap("node_start", node="grasp_sg.close", steps=10),
             snap("node_end", node="grasp_sg.close", ok=True, g=0.3, contacts=(("can", "table"), ("can", "robot0.finger")), steps=40)]
    if kind == "drop":  # the can slips: contact lost, falls back to the table
        rows += [snap("node_start", node="grasp_sg.lift", g=0.3, contacts=(("can", "table"), ("can", "robot0.finger")), steps=40),
                 snap("node_end", node="grasp_sg.lift", ok=True, g=0.0, obj_x=0.55, steps=90),
                 snap("sg_exit", sg="grasp_sg", visit=0, exit="grasped", error_path=False, elapsed_s=3.0, g=0.0, obj_x=0.55, steps=90),
                 cp("grasp_sg", 0, "held_after_grasp", False), cp("grasp_sg", 0, "probe_height", False, validate=False)]
        rows += [snap("final", exit_status="failure", g=0.0, obj_x=0.55, steps=100)]
        return rows
    rows += [snap("node_start", node="grasp_sg.lift", g=0.3, contacts=(("can", "table"), ("can", "robot0.finger")), steps=40),
             snap("node_end", node="grasp_sg.lift", ok=True, g=0.3, obj_z=0.15, contacts=(("can", "robot0.finger"),), steps=90),
             snap("sg_exit", sg="grasp_sg", visit=0, exit="grasped", error_path=False, elapsed_s=3.0, g=0.3, obj_z=0.15,
                  contacts=(("can", "robot0.finger"),), steps=90),
             cp("grasp_sg", 0, "held_after_grasp", True)]
    held = (("can", "robot0.finger"),)
    if kind == "error":  # transport node raises: the episode ends with the can in the hand
        rows += [snap("node_start", node="transport_sg.move_above", g=0.3, obj_z=0.15, contacts=held, steps=90),
                 snap("node_end", node="transport_sg.move_above", ok=False, g=0.3, obj_z=0.15, contacts=held, steps=95),
                 snap("sg_exit", sg="transport_sg", visit=0, exit="failed", error_path=True, elapsed_s=1.0, g=0.3, obj_z=0.15,
                      contacts=held, steps=95),
                 snap("final", exit_status="failure", g=0.3, obj_z=0.15, contacts=held, steps=95)]
        return rows
    rows += [snap("node_start", node="transport_sg.move_above", g=0.3, obj_z=0.15, contacts=held, steps=90),
             snap("node_end", node="transport_sg.move_above", ok=True, g=0.3, obj_z=0.15, obj_x=0.6, contacts=held, steps=200),
             snap("node_start", node="transport_sg.release", g=0.3, obj_z=0.15, obj_x=0.6, contacts=held, steps=200),
             snap("node_end", node="transport_sg.release", ok=True, g=1.0, obj_z=0.03, obj_x=0.6, contacts=(("basket", "can"),), steps=240),
             snap("sg_exit", sg="transport_sg", visit=0, exit="placed", error_path=False, elapsed_s=4.0, g=1.0, obj_z=0.03, obj_x=0.6,
                  contacts=(("basket", "can"),), steps=240),
             cp("transport_sg", 0, "in_basket", True),
             snap("final", exit_status="success", g=1.0, obj_z=0.03, obj_x=0.6, contacts=(("basket", "can"),), steps=240)]
    return rows


LOGS = {
    "ok": "SUCCESS (exit=success, 50.0s)\nreward: 1.0000  success=True\nphysical execution: 20.00 s  (control: 12.00 s @ 20.0 Hz × 240 steps; compute: 8.00 s)\n",
    "drop": "FAILURE (exit=failure, 30.0s)\nreward: 0.0000  success=False\n",
    "error": "FAILURE (exit=failure, 30.0s)\nreward: 0.0000  success=False\nerror: boom\n",
    "limit": "Claude AI usage limit reached; session limit\n",
}


def _make(tmp: Path) -> Path:
    rdir = tmp / "rehearsal"
    for inst, kind in ((3, "ok"), (7, "drop"), (12, "error"), (14, "limit")):
        d = rdir / f"ep{inst}"
        d.mkdir(parents=True)
        (d / "gap_run.log").write_text(LOGS[kind])
        if kind != "limit":
            (d / "rehearsal.jsonl").write_text("\n".join(json.dumps(r) for r in episode(kind)) + "\n{\"kind\": \"snap\", \"ev")
        if kind == "error":
            (d / "dag_trace.json").write_text(json.dumps({"events": [
                {"event_type": "error_recorded", "node_name": "transport_sg.move_above", "detail": {"error": "IK failed for target"}}]}))
    return rdir


def test_analyzer_and_report():
    tmp = Path(tempfile.mkdtemp())
    try:
        st, diags, md = S.analyze(_make(tmp), title="T", iteration=2)
        assert st["episodes"] == 3 and st["invalid"] == 1 and st["successes"] == 1, st
        res = {r["instance"]: r for r in st["results"]}
        # R8: every row also carries control_s / exec_s / exec_warm_s / cold_s / host (cycle="control": cycle_time = control_s)
        r3 = {k: res[3][k] for k in ("instance", "valid", "success", "cycle_time", "score", "graph_ok")}
        assert r3 == {"instance": 3, "valid": True, "success": True, "cycle_time": 12.0, "score": 1.0, "graph_ok": True}, res[3]
        assert res[3]["control_s"] == 12.0 and {"exec_s", "exec_warm_s", "cold_s", "host"} <= set(res[3]), res[3]
        assert res[14]["valid"] is False
        # per-node validation k/N over environments: grasp_sg passed in 2 of 3, transport_sg 1/3 (not reached in 1)
        assert "| grasp_sg | 0.67 (2/3) |" in md, md
        assert "| transport_sg | 0.33 (1/3; evaluated 1, died inside before its exit 1, not reached 1) |" in md, md
        # contact changes and the inferred outcome
        d7 = next(d for d in diags if d["instance"] == 7)
        lift = next(r for r in d7["runs"] if r["node"] == "grasp_sg.lift")
        assert ("can", "robot0.finger") in lift["diff"]["lost"], lift["diff"]
        assert "contact lost can-robot0.finger" in md
        assert st["subgraphs"]["grasp_sg"]["lifted"] == 2 and st["subgraphs"]["grasp_sg"]["robot_contact_gained"] == 2, st["subgraphs"]
        # causes
        d12 = next(d for d in diags if d["instance"] == 12)
        assert d12["cause"] == "node transport_sg.move_above error: IK failed for target", d12["cause"]
        assert d7["cause"] == "graph finished without task success", d7["cause"]
        assert "failed validation: grasp_sg/held_after_grasp" in md and "probes at that exit: probe_height=fail" in md, md
        assert "gripper_open_fraction=0.00" in md and "contacts: [can-table]" in md, md
        assert "## Iteration 2 Feedback" in md and "## Optimization signal" in md
        # one episode dir works too
        st1, _, _ = S.analyze(tmp / "rehearsal" / "ep3")
        assert st1["episodes"] == 1 and st1["successes"] == 1
    finally:
        shutil.rmtree(tmp)


def test_libero_pool_excludes_test_seeds():
    env = {k: os.environ.get(k) for k in ("GAP_ALPHA_LIBERO_SUITE", "GAP_ALPHA_LIBERO_TASKS", "GAP_ALPHA_LIBERO_INITS",
                                          "GAP_ALPHA_LIBERO_TEST_SEEDS")}
    try:
        from adapters.libero import Libero
        os.environ.update(GAP_ALPHA_LIBERO_SUITE="libero_object_all_variance", GAP_ALPHA_LIBERO_TASKS="0",
                          GAP_ALPHA_LIBERO_INITS="50", GAP_ALPHA_LIBERO_TEST_SEEDS="41-50")
        ad = Libero()
        p = ad.pool(None)
        assert p == list(range(1, 41)), p
        assert ad.episode_argv(Path("/g"), 7, Path("/o"))[-4:] == ["/g", "libero_object_all_variance/0", "7", "/o"]
        try:  # a requested pool that touches a test scene, even through an aliasing seed, is refused
            ad.pool("1-5,91")
            raise AssertionError("test seed 91 (= init 40) leaked")
        except SystemExit:
            pass
        assert ad.pool("1-5,51") == [1, 2, 3, 4, 5]  # 51 aliases seed 1
        os.environ.update(GAP_ALPHA_LIBERO_TASKS="0-1", GAP_ALPHA_LIBERO_TEST_SEEDS="1-45")
        ad = Libero()
        p = ad.pool(None)
        assert len(p) == 10 and "libero_object_all_variance:1:46" in p and not any(ad.is_test(i) for i in p), p
        assert ad.split("libero_object_all_variance:1:46") == ("libero_object_all_variance", 1, 46)
        assert ad.episode_argv(Path("/g"), "libero_object_all_variance:1:46", Path("/o"))[-3:-1] == ["libero_object_all_variance/1", "46"]
    finally:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_recorder_contact_normalization():
    try:
        from gap.runtime.rehearsal import contact_pairs, robot_part
    except Exception:  # gap's runtime deps (numpy) unavailable in this interpreter
        return
    assert robot_part("gripper0_finger1") == "robot0.finger"
    assert robot_part("gripper1_right_inner_knuckle") == "robot1.finger"
    assert robot_part("robot0_right_hand") == "robot0.hand"
    assert robot_part("robot1_link7") == "robot1.link"
    assert robot_part("alphabet_soup") is None

    class B:
        def __init__(self, c):
            self.contacts = frozenset(c)

    class Wd:
        bodies = {"can": B({"gripper0_finger1", "gripper0_finger2", "table"}), "table": B({"can"})}

    assert contact_pairs(Wd()) == [["can", "robot0.finger"], ["can", "table"]]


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
