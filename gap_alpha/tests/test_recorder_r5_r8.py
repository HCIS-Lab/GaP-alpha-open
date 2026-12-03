"""Simulator-free tests of the recorder side of R5 and R8 (2026-11-11 audit).

    python gap_alpha/tests/test_recorder_r5_r8.py      (or: python -m pytest gap_alpha/tests -q)

R5  the rehearsal recorder's ``sg_exit`` row carries the subgraph's bound outputs, compacted
    (OBB -> {t:obb,c,half,yaw}, pose -> {t:pose,p,q}; clouds/masks summarized, never dumped),
    and a failing compaction never loses the row.
R8  every snap carries ``phys`` (sim physics wall s since reset); ``ctx.tool`` sub-calls carry
    ``dt_ms`` in the trace; the opt-in warm-up ($GAP_WARMUP=1) runs one throw-away call per
    recipe (perception bundles, each curobo planner cache the graph uses, the connector's IK)
    between bundle boot and the recorder's ``start`` snap, never moves the robot, never raises.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

OBB = {"center": {"x": .65, "y": -.10, "z": .04}, "extent": {"x": .03, "y": .03, "z": .037},
       "orientation": {"w": .7071, "x": 0, "y": 0, "z": -.7071}}


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


class _Conn:
    """Connector stub: latency info only (no world_snapshot)."""

    def __init__(self, steps=0, phys=0.0, with_phys=True):
        self.steps, self.phys, self.with_phys = steps, phys, with_phys

    def get_latency_info(self):
        li = {"control_steps": self.steps, "control_freq": 20.0}
        if self.with_phys:
            li["sim_physics_wall_s"] = self.phys
        return li


def test_compact_output_formats():
    from gap.runtime.rehearsal import compact_output

    assert compact_output(OBB) == {"t": "obb", "c": [.65, -.1, .04], "half": [.03, .03, .037], "yaw": -90.0}
    tilted = dict(OBB, orientation={"w": .9239, "x": .3827, "y": 0, "z": 0})
    assert compact_output(tilted)["q"] == [.9239, .3827, 0.0, 0.0]
    pose = {"position": {"x": np.float32(.5), "y": 0, "z": .2}, "rotation": {"w": 0, "x": 1, "y": 0, "z": 0}}
    assert compact_output(pose) == {"t": "pose", "p": [.5, 0.0, .2], "q": [0.0, 1.0, 0.0, 0.0]}
    assert compact_output({"x": 1, "y": 2, "z": 3}) == [1.0, 2.0, 3.0]
    cloud = compact_output({"points": np.ones((5000, 3), np.float32)})
    assert cloud == {"t": "cloud", "n": 5000, "mean": [1.0, 1.0, 1.0]}, cloud
    assert compact_output({"points": np.zeros((0, 3))}) == {"t": "cloud", "n": 0}
    mask = np.zeros((512, 800), np.uint8)
    mask[:10, :10] = 255
    assert compact_output(mask) == {"t": "array", "shape": [512, 800], "dtype": "uint8", "nnz": 100}
    assert compact_output(np.arange(3.0)) == [0.0, 1.0, 2.0]
    assert compact_output("x" * 500) == "x" * 200
    long = compact_output([OBB] * 20)
    assert long["t"] == "list" and long["n"] == 20 and long["first"]["t"] == "obb", long
    assert compact_output([1.0] * 7) == [1.0] * 7
    nested = compact_output({"poses": [pose], "joint_state": {"positions": np.zeros(7)}, "ok": True})
    assert nested["poses"][0]["t"] == "pose" and nested["joint_state"]["positions"] == [0.0] * 7
    assert nested["ok"] is True
    assert compact_output(object()) == "<object>"


def test_recorder_sg_exit_outputs_and_phys():
    try:
        from gap.runtime.executor import SubgraphExitEvent
        from gap.runtime.rehearsal import RehearsalRecorder
    except Exception:  # gap's runtime deps unavailable in this interpreter
        return
    tmp = Path(tempfile.mkdtemp())
    try:
        conn = _Conn(steps=120, phys=2.5)
        rec = RehearsalRecorder(tmp / "r.jsonl", connector=conn)
        bound = {"target_obb": OBB, "target_cloud": {"points": np.zeros((5000, 3), np.float32)},
                 "target_mask": np.zeros((512, 800), np.uint8)}
        rec.sg_exit(SubgraphExitEvent("target_sg", 0, bound, "found", False, 1.0))
        rec.sg_exit(SubgraphExitEvent("grasp_sg", 0, {}, "error", True, 0.5))
        rec._fh.flush()
        raw = (tmp / "r.jsonl").read_text().splitlines()
        rows = [json.loads(x) for x in raw]
        r0 = rows[0]
        assert r0["ev"] == "sg_exit" and r0["sg"] == "target_sg", r0
        o = r0["outputs"]
        assert o["target_obb"] == {"t": "obb", "c": [.65, -.1, .04], "half": [.03, .03, .037], "yaw": -90.0}, o
        assert o["target_cloud"]["n"] == 5000 and o["target_cloud"]["t"] == "cloud", o
        assert o["target_mask"] == {"t": "array", "shape": [512, 800], "dtype": "uint8", "nnz": 0}, o
        assert len(raw[0]) < 1024, len(raw[0])
        assert r0["phys"] == 2.5 and r0["steps"] == 120 and r0["t_sim"] == 6.0, r0
        assert rows[1]["outputs"] == {} and rows[1]["error_path"] is True, rows[1]
        assert bound["target_mask"].shape == (512, 800)   # the recorder never mutates the outputs
    finally:
        shutil.rmtree(tmp)


def test_recorder_outputs_never_lose_the_row():
    try:
        from gap.runtime.rehearsal import RehearsalRecorder
    except Exception:
        return
    tmp = Path(tempfile.mkdtemp())
    try:
        class Boom(dict):
            def items(self):
                raise RuntimeError("boom")

            def keys(self):
                raise RuntimeError("boom")

            def __iter__(self):
                raise RuntimeError("boom")

        class Ev:
            sg_name, visit_index, exit_value, error_path, elapsed_s = "s", 0, "ok", False, 0.1
            bound_outputs = Boom(a=1)

        class Weird:
            def __array__(self, *a, **k):
                raise RuntimeError("no array")

        rec = RehearsalRecorder(tmp / "r.jsonl", connector=_Conn(with_phys=False))
        rec.sg_exit(Ev())
        Ev.bound_outputs = {"bad": {"points": Weird()}, "good": OBB, "huge": {f"k{i}": "v" * 199 for i in range(40)}}
        rec.sg_exit(Ev())
        rec._fh.flush()
        rows = _rows(tmp / "r.jsonl")
        assert len(rows) == 2 and rows[0]["outputs"] is None, rows[0]
        assert "phys" not in rows[0]          # connector without sim_physics_wall_s: key absent
        o = rows[1]["outputs"]
        assert o["good"]["t"] == "obb" and o["bad"]["t"] == "error", o
        assert set(o["huge"]) == {"t", "chars"}, o["huge"]   # over the per-output cap: a stub
    finally:
        shutil.rmtree(tmp)


def test_meta_warmup_and_start_snap():
    try:
        from gap.runtime.rehearsal import RehearsalRecorder
    except Exception:
        return
    tmp = Path(tempfile.mkdtemp())
    try:
        class Trace:
            on_node_start = on_node_end = None

        class Ex:
            trace = Trace()
            subgraph_exit_hook = None

        rec = RehearsalRecorder(tmp / "r.jsonl", connector=_Conn(steps=0, phys=0.0))
        rec.warmup = {"grounding-dino.detect": 12.3}
        rec.attach(Ex())
        rec.finish("success")
        rows = _rows(tmp / "r.jsonl")
        assert rows[0]["kind"] == "meta" and rows[0]["warmup"] == {"grounding-dino.detect": 12.3}, rows[0]
        start = rows[1]
        assert start["ev"] == "start" and start["steps"] == 0 and start["phys"] == 0.0, start
        rec2 = RehearsalRecorder(tmp / "r2.jsonl", connector=_Conn())
        rec2.attach(Ex())
        rec2.finish()
        assert "warmup" not in _rows(tmp / "r2.jsonl")[0]
    finally:
        shutil.rmtree(tmp)


def test_subcall_dt_ms():
    try:
        from gap.runtime.context import NodeContext
        from gap.runtime.tracing import DagTrace
        from gap_core.tools import ToolRegistry
    except Exception:
        return
    tmp = Path(tempfile.mkdtemp())
    try:
        reg = ToolRegistry()

        def ping(x: int = 0) -> dict:
            return {"y": x + 1}

        reg.register_callable("t.ping", ping, summary="ping", tags=())
        trace = DagTrace(tmp)
        trace.add_node("n", {"type": "script", "script": "n.py"})
        ctx = NodeContext(reg, trace=trace, node_id="n")
        assert ctx.tool("t.ping", x=1) == {"y": 2}
        ev = [e for e in trace._events if e.event_type == "subcall_recorded"]
        assert len(ev) == 1 and isinstance(ev[0].detail.get("dt_ms"), float), [e.detail for e in ev]
        trace.record_subcall("n", 1, "t.ping", None, {"y": 0})   # old call shape: no dt_ms
        assert "dt_ms" not in trace._events[-1].detail

        class OldTrace:   # a duck-typed trace with the pre-R8 signature keeps working
            calls = []

            def record_subcall(self, node_name, seq, tool, request, response):
                self.calls.append(tool)

        ctx2 = NodeContext(reg, trace=OldTrace(), node_id="n")
        ctx2.tool("t.ping")
        assert OldTrace.calls == ["t.ping"]
    finally:
        shutil.rmtree(tmp)


class _Reg:
    """Minimal tool registry for the warm-up: records calls, some tools fail."""

    def __init__(self, tools, fail=()):
        self.tools, self.fail, self.calls = tools, set(fail), []

    def __contains__(self, name):
        return name in self.tools

    def invoke(self, name, ctx, **kw):
        self.calls.append((name, sorted(kw)))
        if name in self.fail:
            raise RuntimeError(f"{name} broke")
        return self.tools[name](**kw)


def _obs():
    return {"cameras": [{"name": "agentview_image", "rgb": np.zeros((64, 80, 3), np.uint8),
                         "depth": np.ones((64, 80), np.float32), "intrinsics": np.eye(3),
                         "pose": {"position": {"x": 0, "y": 0, "z": 1}, "rotation": {"w": 1, "x": 0, "y": 0, "z": 0}}}],
            "arms": [{"joint_state": {"positions": np.zeros(7)},
                      "ee_pose": {"position": {"x": .5, "y": 0, "z": .3}, "rotation": {"w": 0, "x": 1, "y": 0, "z": 0}}}]}


def test_warmup_recipes_and_guard():
    try:
        from gap.runtime import warmup
    except Exception:
        return
    noop = lambda **kw: {}  # noqa: E731
    tools = {n: noop for n in ("grounding-dino.detect", "sam3.segment_box", "geometry.mask_to_world_points",
                               "geometry.filter_and_compute_obb", "curobo.plan_directed_linear", "robot.solve_ik",
                               "vlm.query")}
    tools["robot.get_observation"] = lambda **kw: _obs()

    class IK:
        planned = []

        def plan_linear(self, start, end, *, arm_id=0, seed_joints=None):
            self.planned.append((start["position"]["z"], round(end["position"]["z"], 6), len(seed_joints)))
            return {"waypoints": []}

    conn = _Conn(steps=5)
    conn.ik = IK()
    reg = _Reg(tools, fail={"sam3.segment_box"})
    old = os.environ.pop("GAP_WARMUP_IK", None)
    try:
        times = warmup.run(reg, conn, ["grounding-dino", "sam3", "geometry", "curobo"])
    finally:
        if old is not None:
            os.environ["GAP_WARMUP_IK"] = old
    assert set(times) == {"grounding-dino.detect", "sam3.segment_box", "geometry.mask_to_world_points",
                          "geometry.filter_and_compute_obb", "curobo.plan_directed_linear",
                          "robot.go_to_pose_cartesian[plan_linear]", "robot.solve_ik"}, times
    assert all(isinstance(v, float) for v in times.values())
    assert "vlm.query" not in [c[0] for c in reg.calls]           # no recipe: never called
    assert IK.planned == [(.3, .28, 7)], IK.planned                 # plans only, 2 cm below the EE
    # only booted bundles; no curobo bundle -> no in-process IK either
    reg2 = _Reg(tools)
    t2 = warmup.run(reg2, _Conn(), ["grounding-dino"])
    assert set(t2) == {"grounding-dino.detect"}, t2


def test_warmup_curobo_pose_planners():
    """Finding 6: the pose-planner caches the graphs hit once per episode get a recipe with the
    graph call's cache-key parameters (plan only); tool_names / graph scanning gate them; a
    referenced curobo tool without a recipe is logged."""
    try:
        from gap.runtime import warmup
    except Exception:
        return
    got: dict[str, dict] = {}

    def rec(name):
        def f(**kw):
            got[name] = kw
            return {"success": True, "trajectory": None}
        return f

    tools = {n: rec(n) for n in ("curobo.plan_directed_linear", "curobo.plan_to_pose", "curobo.plan_to_grasp_poses",
                                 "robot.execute_trajectory")}
    tools["robot.get_observation"] = lambda **kw: _obs()
    reg = _Reg(tools)
    old = os.environ.get("GAP_WARMUP_IK")
    os.environ["GAP_WARMUP_IK"] = "0"
    try:
        times = warmup.run(reg, _Conn(), ["curobo"])          # no tool_names / graph: every recipe
        assert set(times) == {"curobo.plan_directed_linear", "curobo.plan_to_pose", "curobo.plan_to_grasp_poses"}, times
        assert "robot.execute_trajectory" not in [c[0] for c in reg.calls]   # never executes a plan
        p = got["curobo.plan_to_pose"]
        # transport fallback: TCP target, hand->TCP offset, no world (self-collision-only cache key)
        assert p["tcp_offset"] == {"x": 0.0, "y": 0.0, "z": 0.1029} and "world_config" not in p, p
        assert abs(p["target_pose"]["position"]["z"] - (0.3 - 0.1029 - 0.02)) < 1e-9, p["target_pose"]  # hand points down
        assert "num_ik_seeds" not in p and "use_cuda_graph" not in p   # the tool's defaults, as the skill
        g = got["curobo.plan_to_grasp_poses"]
        assert g["use_world_collision"] is True and g["num_ik_seeds"] == 128 and g["use_cuda_graph"] is False, g
        assert g["ignore_obstacle_names"] == ["target"] and g["grasp_pose_is_fingertip"] is True
        assert [m["name"] for m in g["world_config"]["meshes"]] == ["gap_warmup_box"]   # survives the ignore list
        assert g["world_config"]["meshes"][0]["faces"].shape == (12, 3)
        # gated by the graph's tool names
        reg2 = _Reg(tools)
        t2 = warmup.run(reg2, _Conn(), ["curobo"], tool_names=["curobo.plan_to_pose", "robot.get_observation"])
        assert set(t2) == {"curobo.plan_directed_linear", "curobo.plan_to_pose"}, t2
        # scanning a graph dir: workflow.json + scripts; unrecipe'd curobo tools are logged
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "scripts" / "g").mkdir(parents=True)
            (tmp / "workflow.json").write_text(json.dumps({"nodes": {"a": {"type": "tool", "tool": "curobo.solve_ik"}}}))
            (tmp / "scripts" / "g" / "x.py").write_text('ctx.tool(\n    "curobo.plan_to_grasp_poses", world_config=w)\n')
            names = warmup.referenced_tools(tmp)
            assert {"curobo.solve_ik", "curobo.plan_to_grasp_poses"} <= names and "curobo.plan_to_pose" not in names, names
            assert warmup.referenced_tools(tmp / "missing") is None
            recs: list[logging.LogRecord] = []

            class H(logging.Handler):
                def emit(self, record):
                    recs.append(record)
            lg = logging.getLogger("gap.runtime.warmup")
            h = H()
            lg.addHandler(h)
            lg.setLevel(logging.INFO)
            try:
                t3 = warmup.run(_Reg(tools), _Conn(), ["curobo"], graph=tmp)
            finally:
                lg.removeHandler(h)
            assert set(t3) == {"curobo.plan_directed_linear", "curobo.plan_to_grasp_poses"}, t3
            assert any("not warmed" in r.getMessage() and "curobo.solve_ik" in r.getMessage() for r in recs)
        finally:
            shutil.rmtree(tmp)
        # no curobo bundle booted: none of them
        assert warmup.run(_Reg(tools), _Conn(), ["sam3"]) == {}
    finally:
        if old is None:
            os.environ.pop("GAP_WARMUP_IK", None)
        else:
            os.environ["GAP_WARMUP_IK"] = old


def test_warmup_never_raises_and_flags_motion():
    try:
        from gap.runtime import warmup
    except Exception:
        return

    class Moving(_Conn):
        def get_latency_info(self):
            self.steps += 1          # every read sees a new step: the guard must fire
            return super().get_latency_info()

    class BadIK:
        @property
        def ik(self):
            raise ImportError("no curobo")

    recs: list[logging.LogRecord] = []

    class H(logging.Handler):
        def emit(self, record):
            recs.append(record)

    lg = logging.getLogger("gap.runtime.warmup")
    h = H()
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    try:
        reg = _Reg({"robot.get_observation": lambda **kw: _obs(),
                    "grounding-dino.detect": lambda **kw: {}})
        assert set(warmup.run(reg, Moving(), ["grounding-dino"])) == {"grounding-dino.detect"}
        assert any(r.levelno == logging.ERROR and "control_steps changed" in r.getMessage() for r in recs)
        assert any(r.getMessage().startswith("[warmup] grounding-dino.detect ") for r in recs)
        # no observation tool, a connector whose ik raises, garbage bundles: still returns
        assert warmup.run(_Reg({}), BadIK(), ["curobo"]) == {}
        assert warmup.run(None, None, None) == {}
    finally:
        lg.removeHandler(h)
    os.environ.pop("GAP_WARMUP", None)
    assert not warmup.enabled()
    os.environ["GAP_WARMUP"] = "1"
    try:
        assert warmup.enabled()
    finally:
        os.environ.pop("GAP_WARMUP", None)


def test_execute_warmup_before_start_snap():
    """End to end through gap.execute: warm-up after bundle boot and before the start snap;
    the episode's ctx.tool call gets dt_ms; sg_exit carries the subgraph's OBB output."""
    try:
        import gap.runtime.tool_bundle_boot as tbb
        from gap.runtime.execute import execute
        from gap_core.tools import ToolRegistry
    except Exception:
        return
    tmp = Path(tempfile.mkdtemp())
    env_keep = {k: os.environ.get(k) for k in ("GAP_WARMUP", "GAP_REHEARSAL_TIMELINE", "GAP_SKILLS_PATH")}
    orig_boot = tbb.boot_tool_bundles
    try:
        tl = tmp / "out" / "rehearsal.jsonl"
        detect_seen: list[int] = []

        def detect(image: np.ndarray, query: str) -> dict:
            detect_seen.append(len(tl.read_text().splitlines()) if tl.exists() else 0)
            return {"detections": []}

        def get_observation() -> dict:
            return _obs()

        reg = ToolRegistry()
        reg.register_callable("grounding-dino.detect", detect, summary="d", tags=())
        reg.register_callable("robot.get_observation", get_observation, summary="o", tags=())

        class Conn(_Conn):
            tool_registry = reg

        class Mgr:
            def loaded_bundles(self):
                return ["grounding-dino"]

            def shutdown_all(self):
                pass

        tbb.boot_tool_bundles = lambda *a, **k: Mgr()
        wf = tmp / "wf"
        (wf / "scripts").mkdir(parents=True)
        (wf / "scripts" / "perceive.py").write_text(
            "from typing import TypedDict\n"
            "import numpy as np\n"
            "class Output(TypedDict):\n    obb: dict\n    mask: object\n"
            "def run(ctx) -> Output:\n"
            "    ctx.tool('grounding-dino.detect', image=np.zeros((4, 4, 3), np.uint8), query='can.')\n"
            f"    return {{'obb': {OBB!r}, 'mask': np.zeros((64, 80), np.uint8)}}\n")
        graph = {
            "version": 3, "meta": {"name": "warm"},
            "nodes": {"target_sg": {"type": "subgraph", "ref": "target_sg"},
                      "done": {"type": "end", "status": "success"}},
            "edges": [["START", "target_sg"]],
            "conditional_edges": {"target_sg": {"router_field": "exit", "mapping": {"found": "done"}}},
            "subgraphs": {"target_sg": {
                "skill": "generic", "inputs": {},
                "outputs": {"target_obb": {"$ref": "perceive.obb"}, "target_mask": {"$ref": "perceive.mask"}},
                "nodes": {"perceive": {"type": "script", "script": "scripts/perceive.py"},
                          "found": {"type": "noop"}},
                "edges": [["START", "perceive"], ["perceive", "found"], ["found", "END"]],
                "conditional_edges": {}, "exit": {"router_field": None, "success_values": ["found"]}}},
        }
        (wf / "workflow.json").write_text(json.dumps(graph))
        os.environ["GAP_WARMUP"] = "1"
        os.environ["GAP_REHEARSAL_TIMELINE"] = str(tl)
        empty = tmp / "skills"
        empty.mkdir()
        res = execute(wf, Conn(), skills=str(empty), trace_dir=tmp / "out" / "trace")
        assert res.error is None and res.success, res.error
        assert res.warmup is not None and "grounding-dino.detect" in res.warmup, res.warmup
        assert detect_seen[0] == 0 and detect_seen[1] >= 2, detect_seen   # warm-up before the meta/start rows
        rows = _rows(tl)
        assert rows[0]["kind"] == "meta" and "grounding-dino.detect" in rows[0]["warmup"], rows[0]
        assert rows[1]["ev"] == "start" and rows[1]["steps"] == 0 and "phys" in rows[1], rows[1]
        ex = next(r for r in rows if r.get("ev") == "sg_exit")
        assert ex["outputs"]["target_obb"]["t"] == "obb" and ex["outputs"]["target_obb"]["yaw"] == -90.0, ex
        assert ex["outputs"]["target_mask"]["t"] == "array", ex
        dag = json.loads(next((tmp / "out" / "trace").rglob("dag_trace.json")).read_text())
        sub = [e for e in dag["events"] if e["event_type"] == "subcall_recorded"]
        assert sub and all("dt_ms" in e["detail"] for e in sub), sub
    finally:
        tbb.boot_tool_bundles = orig_boot
        for k, v in env_keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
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
