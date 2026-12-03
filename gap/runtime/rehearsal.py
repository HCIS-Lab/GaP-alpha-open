"""Rehearsal recorder: privileged state before/after every node, for the feedback F.

Paper (arXiv 2607.05369) §4.2: "GaP registers the robot and object state before and
after each rehearsing node, together with contact queries between the robot and
objects, to compute differences and infer the motion outcome."  This module is that
registration.  It is a pure observer: it reads the connector's ground-truth
``world_snapshot()`` (:class:`gap.runtime.verify.World`, the same snapshot the
checkpoints are evaluated against) and appends JSON lines to a file.

It is OFF unless ``$GAP_REHEARSAL_TIMELINE`` names the output file; then
:func:`gap.runtime.execute.execute` attaches it to the executor's existing hooks
(``DagTrace.on_node_start`` / ``on_node_end`` and
``WorkflowExecutor.subgraph_exit_hook``, chained with whatever was set before).
Nothing the recorder does can break a run: every failure is logged once and the
episode continues.

Rows (schema ``gap.rehearsal/1``, one JSON object per line, ``kind`` first):

``meta``        schema, env (suite/task), seed, frame, control_freq, bodies, arms, workflow,
                and ``warmup`` {tool: s} when the opt-in warm-up ran before the
                ``start`` snap (:mod:`gap.runtime.warmup`, ``$GAP_WARMUP=1``)
``snap``        ``ev`` = ``start`` | ``node_start`` | ``node_end`` | ``sg_exit`` | ``final``;
                node events carry ``node`` (``"<subgraph>.<node>"`` for subgraph nodes,
                tool and script nodes only; ``"<end node>.recovery"`` with ``recovery``
                = its tool names for an end node's recovery actions) and, at node_end,
                ``ok``; ``sg_exit``
                carries ``sg``, ``visit`` (0-based per subgraph), ``exit``,
                ``error_path``, ``elapsed_s`` and ``outputs`` = {name: compact value} of
                the subgraph's bound outputs (partial or ``{}`` on an error path; absent
                in older files), see :func:`compact_output`:
                  OBB    {"t": "obb", "c": [x,y,z], "half": [hx,hy,hz], "yaw": deg}
                         (+ ``"q"`` [w,x,y,z] when the box is not upright)
                  pose   {"t": "pose", "p": [x,y,z], "q": [w,x,y,z]}
                  cloud  {"t": "cloud", "n": N, "mean": [x,y,z]}
                  array  <= 16 values: the list; else {"t": "array", "shape": [..],
                         "dtype": str} (+ ``"nnz"`` for a 2-D mask)
                  list   <= 8 items (or <= 16 numbers): the list; else
                         {"t": "list", "n": N, "first": ..}
                  {x,y,z(,w)} vectors become [x,y,z] / [w,x,y,z]; strings are cut to
                  200 chars; clouds, masks and images are never dumped;
                ``final`` carries ``exit_status`` and ``error``.  Every snap has
                  ``w``        wall time (s, epoch)
                  ``steps``    control steps since reset (connector latency info)
                  ``t_sim``    steps / control_freq (s): the episode's control time
                  ``phys``     wall seconds the simulator spent stepping physics since
                               reset (``sim_physics_wall_s``; absent for connectors
                               without it and in older files).  The execution time
                               between two snaps (§5.2: control + compute) is
                               dt_sim + dw - dphys
                  ``bodies``   {name: {"p": [x,y,z], "q": [w,x,y,z], "lo": [..], "hi": [..]}}
                  ``arms``     {"robot0": {"ee": [x,y,z], "g": gripper open fraction}, ...}
                  ``contacts`` sorted unique owner-level pairs [[a, b], ...]; robot links
                               are normalized to ``robot<k>.finger|hand|link``
``checkpoint``  sg, visit, name, passed, validate, eval_error, diagnostics: every
                ``validate=True`` result the executor evaluated at that exit, plus the
                ``validate=False`` probes, which the recorder evaluates itself on the
                same exit (the executor never runs probes)

Poses are in the connector's frame (robot0 base for the LIBERO/VAB adapter).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA = "gap.rehearsal/1"
ENV_VAR = "GAP_REHEARSAL_TIMELINE"

_ROBOT_RX = re.compile(r"^(robot|gripper|mount)(\d+)_(.*)$")
_ROBOT_PREFIXES = ("robot", "gripper", "mount", "panda_", "Robotiq", "finger_")


def _r(x: Any, nd: int = 4) -> Any:
    """Round floats (and lists/arrays of them) for compact JSON."""
    try:
        import numpy as np

        if isinstance(x, np.ndarray):
            x = x.tolist()
        elif isinstance(x, np.generic):
            x = x.item()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(x, float):
        return round(x, nd) if math.isfinite(x) else None
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    return x


_XYZ, _WXYZ = ("x", "y", "z"), ("w", "x", "y", "z")
_OUT_MAX_CHARS = 2000  # per output, after compaction


def _vec(v: Any) -> list | None:
    """{x,y,z} / {w,x,y,z} dict or a flat sequence of numbers -> rounded list (else None)."""
    if isinstance(v, dict):
        keys = set(v)
        order = _WXYZ if keys == set(_WXYZ) else _XYZ if keys == set(_XYZ) else None
        return _r([float(v[k]) for k in order]) if order else None
    try:
        import numpy as np

        arr = np.asarray(v, dtype=float).reshape(-1)
    except Exception:
        return None
    return _r(arr.tolist())


def _yaw_deg(q: list) -> float:
    w, x, y, z = q
    return round(math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))), 1)


def compact_output(v: Any, depth: int = 0) -> Any:
    """A small JSON summary of one subgraph output for the ``sg_exit`` row.  Paper §4.2: the
    feedback "analyzes the physical execution data to isolate geometric root causes"; a returned
    OBB or pose can then be placed against the privileged body state of the same row.  OBBs and
    poses keep their numbers; clouds, masks and images are summarized, never dumped.  Pure."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None  # type: ignore[assignment]
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) or (np is not None and isinstance(v, np.generic)):
        return _r(v)
    if isinstance(v, str):
        return v[:200]
    if isinstance(v, dict):
        if "center" in v and "extent" in v:
            c, half = _vec(v["center"]), _vec(v["extent"])
            q = _vec(v.get("orientation")) if v.get("orientation") is not None else None
            out: dict[str, Any] = {"t": "obb", "c": c, "half": half}
            if q is not None and len(q) == 4:
                out["yaw"] = _yaw_deg(q)
                if abs(q[1]) > 1e-3 or abs(q[2]) > 1e-3:  # not upright: yaw alone is not the box
                    out["q"] = q
            return out
        if "position" in v and "rotation" in v:
            return {"t": "pose", "p": _vec(v["position"]), "q": _vec(v["rotation"])}
        if v and set(v) in (set(_XYZ), set(_WXYZ)):
            vec = _vec(v)
            if vec is not None:
                return vec
        if "points" in v:
            pts = np.asarray(v["points"], dtype=float).reshape(-1, 3) if np is not None else v["points"]
            out = {"t": "cloud", "n": len(pts)}
            if len(pts) and np is not None:
                out["mean"] = _r(pts.mean(axis=0))
            return out
        if depth >= 2:
            return {"t": "dict", "keys": [str(k) for k in list(v)[:8]], "n": len(v)}
        return {str(k): compact_output(x, depth + 1) for k, x in v.items()}
    if np is not None and isinstance(v, np.ndarray):
        if v.size <= 16:
            return _r(v.tolist())
        out = {"t": "array", "shape": list(v.shape), "dtype": str(v.dtype)}
        if v.ndim == 2:
            out["nnz"] = int(np.count_nonzero(v))
        return out
    if isinstance(v, (list, tuple)):
        if len(v) <= 16 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return _r(list(v))
        if len(v) <= 8:
            return [compact_output(x, depth + 1) for x in v]
        return {"t": "list", "n": len(v), "first": compact_output(v[0], depth + 1)}
    return f"<{type(v).__name__}>"


def compact_outputs(bound: Any) -> dict[str, Any]:
    """{name: compact_output(value)} for a subgraph's bound outputs; one output that fails
    or is still too large becomes a stub instead of losing the others."""
    out: dict[str, Any] = {}
    for k, v in dict(bound or {}).items():
        try:
            c = compact_output(v)
            n = len(json.dumps(c, default=str, separators=(",", ":")))
            out[str(k)] = c if n <= _OUT_MAX_CHARS else {"t": type(v).__name__, "chars": n}
        except Exception as exc:  # noqa: BLE001
            out[str(k)] = {"t": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
    return out


def robot_part(name: str) -> str | None:
    """'gripper0_finger1' -> 'robot0.finger'; 'robot1_link7' -> 'robot1.link'; non-robot -> None."""
    if not name.startswith(_ROBOT_PREFIXES):
        return None
    m = _ROBOT_RX.match(name)
    idx, rest = (m.group(2), m.group(3)) if m else ("0", name)
    low = rest.lower()
    if any(k in low for k in ("finger", "pad", "tip", "knuckle")):
        part = "finger"
    elif any(k in low for k in ("hand", "eef", "palm", "grip")) or (m and m.group(1) == "gripper"):
        part = "hand"
    else:
        part = "link"
    return f"robot{idx}.{part}"


def contact_pairs(world: Any) -> list[list[str]]:
    """Owner-level contact pairs from the World's per-body contact sets, robot side normalized."""
    out: set[tuple[str, str]] = set()
    for name, body in (getattr(world, "bodies", None) or {}).items():
        for other in getattr(body, "contacts", ()) or ():
            a, b = robot_part(str(name)) or str(name), robot_part(str(other)) or str(other)
            if a != b:
                out.add(tuple(sorted((a, b))))  # type: ignore[arg-type]
    return [list(p) for p in sorted(out)]


class RehearsalRecorder:
    """Appends ground-truth snapshots at node boundaries to a JSONL file (thread-safe)."""

    def __init__(self, path: str | Path, connector: Any, *, workflow_dir: str | Path | None = None,
                 probes: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connector = connector
        self.workflow_dir = Path(workflow_dir) if workflow_dir else None
        self.probes = probes
        self._lock = threading.RLock()
        self._fh = open(self.path, "a", buffering=1)  # line-buffered: a killed job keeps every row
        self._warned: set[str] = set()
        self._executor: Any = None
        self._emitted_cp: set[int] = set()
        self._probe_cache: dict[str, list] = {}
        self._control_freq: float | None = None
        self.warmup: dict[str, float] | None = None  # set by execute() when the opt-in warm-up ran

    # ------------------------------------------------------------------ plumbing
    def _warn_once(self, what: str) -> None:
        if what not in self._warned:
            self._warned.add(what)
            logger.warning("rehearsal recorder: %s failed; continuing without it", what, exc_info=True)

    def _write(self, row: dict) -> None:
        with self._lock:
            self._fh.write(json.dumps(row, default=str, separators=(",", ":")) + "\n")

    def _latency(self) -> tuple[int | None, float | None, float | None]:
        """(control_steps, control_freq, sim_physics_wall_s) since reset, None where unknown."""
        fn = getattr(self.connector, "get_latency_info", None)
        if fn is None:
            return None, None, None
        try:
            li = dict(fn())
        except Exception:
            self._warn_once("get_latency_info")
            return None, None, None
        steps = li.get("control_steps")
        freq = li.get("control_freq")
        phys = li.get("sim_physics_wall_s")
        try:
            phys = float(phys) if phys is not None else None
        except (TypeError, ValueError):
            phys = None
        return (int(steps) if steps is not None else None), (float(freq) if freq else None), phys

    def _extra_arms(self, arms: dict) -> None:
        """Arms beyond robot0 (bimanual scenes): read gripper<k>_eef / finger joint from the MuJoCo sim,
        expressed in robot0's base frame like the World. World.robot_view only carries robot0."""
        env = getattr(self.connector, "env", None)
        if env is None:
            return
        from gap.connector.world_adapter import _quat_wxyz_to_rotmat, find_mujoco_sim

        sim = find_mujoco_sim(env)
        if sim is None:
            return
        import numpy as np

        model, data = sim.model, sim.data

        def bid(name: str) -> int | None:
            try:
                return int(model.body_name2id(name))
            except Exception:
                return None

        base = bid("robot0_base") if bid("robot0_base") is not None else bid("robot0_link0")
        t, Rt = np.zeros(3), np.eye(3)
        if base is not None:
            t = np.asarray(data.body_xpos)[base].astype(float)
            Rt = _quat_wxyz_to_rotmat(np.asarray(data.body_xquat)[base].astype(float)).T
        for k in range(1, 4):
            eef = bid(f"gripper{k}_eef")
            if eef is None:
                break
            ee = Rt @ (np.asarray(data.body_xpos)[eef].astype(float) - t)
            g = None
            try:
                addr = model.get_joint_qpos_addr(f"gripper{k}_finger_joint1")
                addr = addr[0] if isinstance(addr, tuple) else addr
                g = float(np.clip(np.asarray(data.qpos)[int(addr)] / 0.04, 0.0, 1.0))
            except Exception:
                pass
            arms[f"robot{k}"] = {"ee": _r(ee), "g": _r(g, 3)}

    def _state(self) -> dict:
        """bodies / arms / contacts / steps / t_sim / phys from one world snapshot."""
        st: dict[str, Any] = {"w": round(time.time(), 3)}
        steps, freq, phys = self._latency()
        if freq:
            self._control_freq = freq
        st["steps"] = steps
        st["t_sim"] = round(steps / freq, 3) if steps is not None and freq else None
        if phys is not None and math.isfinite(phys):
            st["phys"] = round(phys, 3)
        fn = getattr(self.connector, "world_snapshot", None)
        if fn is None:
            return st
        try:
            world = fn()
        except Exception:
            self._warn_once("world_snapshot")
            return st
        bodies = {}
        for name, b in (world.bodies or {}).items():
            row = {"p": _r(b.position), "q": _r(b.quaternion_wxyz)}
            if getattr(b, "aabb_lower", None) is not None:
                row["lo"], row["hi"] = _r(b.aabb_lower), _r(b.aabb_upper)
            bodies[str(name)] = row
        st["bodies"] = bodies
        arms = {}
        rv = getattr(world, "robot_view", None)
        if rv is not None:
            arms["robot0"] = {"ee": _r(rv.ee_position), "g": _r(float(rv.gripper_open_fraction), 3)}
        try:
            self._extra_arms(arms)
        except Exception:
            self._warn_once("extra arms")
        st["arms"] = arms
        st["contacts"] = contact_pairs(world)
        st["_world"] = world  # consumed by sg_exit probes, never written
        return st

    def _snap(self, ev: str, **fields: Any) -> Any:
        with self._lock:
            st = self._state()
            world = st.pop("_world", None)
            self._write({"kind": "snap", "ev": ev, **fields, **st})
            return world

    # ------------------------------------------------------------------ hooks
    def attach(self, executor: Any) -> None:
        """Chain onto the executor's node-boundary and subgraph-exit hooks and write the meta row."""
        self._executor = executor
        trace = executor.trace
        prev_start, prev_end = trace.on_node_start, trace.on_node_end
        prev_exit = executor.subgraph_exit_hook

        def on_start(name: str, success: Any) -> None:
            self.node_start(name)
            if prev_start is not None:
                prev_start(name, success)

        def on_end(name: str, success: Any) -> None:
            self.node_end(name, success)
            if prev_end is not None:
                prev_end(name, success)

        def on_exit(event: Any) -> None:
            self.sg_exit(event)
            if prev_exit is not None:
                prev_exit(event)

        trace.on_node_start, trace.on_node_end = on_start, on_end
        executor.subgraph_exit_hook = on_exit
        # An end node's recovery runs its tool calls through ctx.tool, which fires no node hooks:
        # record it as a pseudo node "<end>.recovery" so its state change (e.g. the abort recovery
        # opening the gripper over the container) has a pre/post difference like every other node.
        prev_rec = getattr(executor, "_run_recovery", None)
        if callable(prev_rec):
            def run_recovery(node_name: str, node: Any) -> Any:
                actions = [getattr(x, "tool", None) for x in (getattr(node, "recovery", None) or [])]
                if not actions:
                    return prev_rec(node_name, node)
                name = f"{node_name}.recovery"
                try:
                    self._snap("node_start", node=name, recovery=actions, end_status=getattr(node, "status", None))
                except Exception:
                    self._warn_once("recovery snapshot")
                try:
                    return prev_rec(node_name, node)
                finally:
                    try:
                        self._snap("node_end", node=name, ok=True, recovery=actions)
                    except Exception:
                        self._warn_once("recovery snapshot")

            executor._run_recovery = run_recovery
        try:
            self._meta(executor)
            self._snap("start")
        except Exception:
            self._warn_once("start snapshot")

    def _meta(self, executor: Any) -> None:
        env = getattr(self.connector, "env", None)
        suite, task = getattr(env, "suite_name", None), getattr(env, "task_id", None)
        _, freq, _ = self._latency()
        names: list[str] = []
        arms: list[str] = []
        fn = getattr(self.connector, "world_snapshot", None)
        if fn is not None:
            try:
                w = fn()
                names = sorted(map(str, w.bodies))
                arms = ["robot0"] if getattr(w, "robot_view", None) is not None else []
            except Exception:
                self._warn_once("world_snapshot (meta)")
        self._write({"kind": "meta", "schema": SCHEMA,
                     "env": os.environ.get("GAP_REHEARSAL_TASK") or (f"{suite}/{task}" if suite is not None else None),
                     "seed": os.environ.get("GAP_SIM_SEED"), "frame": "robot0_base" if env is not None else None,
                     "control_freq": freq, "bodies": names, "arms": arms,
                     "workflow": str(getattr(executor, "workflow_dir", "") or self.workflow_dir or ""),
                     **({"warmup": self.warmup} if self.warmup is not None else {}),
                     "w": round(time.time(), 3)})

    def node_start(self, name: str) -> None:
        try:
            self._snap("node_start", node=name)
        except Exception:
            self._warn_once("node_start snapshot")

    def node_end(self, name: str, success: Any) -> None:
        try:
            self._snap("node_end", node=name, ok=bool(success))
        except Exception:
            self._warn_once("node_end snapshot")

    def sg_exit(self, event: Any) -> None:
        outs = None
        try:  # outside the lock (pure); a failure here never loses the snap row
            outs = compact_outputs(getattr(event, "bound_outputs", None))
        except Exception:
            self._warn_once("sg_exit outputs")
        try:
            world = self._snap("sg_exit", sg=event.sg_name, visit=event.visit_index, exit=event.exit_value,
                               error_path=bool(event.error_path), elapsed_s=round(float(event.elapsed_s), 3),
                               outputs=outs)
        except Exception:
            self._warn_once("sg_exit snapshot")
            world = None
        try:
            self._emit_checkpoints(event.sg_name, event.visit_index)
        except Exception:
            self._warn_once("checkpoint rows")
        if self.probes and world is not None:
            try:
                self._run_probes(event, world)
            except Exception:
                self._warn_once("checkpoint probes")

    def _cp_row(self, cp: Any, sg: str | None, visit: int | None, validate: bool) -> dict:
        return {"kind": "checkpoint", "sg": sg if sg is not None else getattr(cp, "subgraph", None), "visit": visit,
                "name": cp.name, "passed": bool(cp.passed), "validate": validate, "eval_error": cp.eval_error,
                "diagnostics": cp.diagnostics, "w": round(time.time(), 3)}

    def _emit_checkpoints(self, sg: str | None, visit: int | None) -> None:
        """validate=True results the executor just appended for this subgraph (or all left, at the end)."""
        ex = self._executor
        if ex is None:
            return
        with self._lock:
            for cp in list(getattr(ex, "checkpoint_results", []) or []):
                if id(cp) in self._emitted_cp or (sg is not None and getattr(cp, "subgraph", None) != sg):
                    continue
                self._emitted_cp.add(id(cp))
                self._write(self._cp_row(cp, sg, visit, True))

    def _run_probes(self, event: Any, world: Any) -> None:
        """Evaluate the subgraph's checkpoints the executor did not: validate=False probes always,
        and validate=True ones too when the executor's enforcement is off (normal exits only)."""
        wd = self.workflow_dir or getattr(self._executor, "workflow_dir", None)
        if wd is None:
            return
        path = Path(wd) / "checkpoints" / f"{event.sg_name}.py"
        if not path.exists():
            return
        from gap.runtime.verify import evaluate_checkpoint, load_checkpoints

        key = str(path)
        if key not in self._probe_cache:
            self._probe_cache[key] = list(load_checkpoints(path))
        enforcement_off = getattr(self._executor, "checkpoints", "warn") == "off"
        for cp in self._probe_cache[key]:
            if cp.validate and not (enforcement_off and not event.error_path):
                continue
            res = evaluate_checkpoint(cp, world, dict(event.bound_outputs or {}))
            self._write(self._cp_row(res, event.sg_name, event.visit_index, bool(cp.validate)))

    def finish(self, exit_status: str | None = None, error: Any = None) -> None:
        """Final snapshot (before the connector closes) and any checkpoint rows not yet written."""
        try:
            self._emit_checkpoints(None, None)
        except Exception:
            self._warn_once("checkpoint rows (final)")
        try:
            self._snap("final", exit_status=exit_status, error=str(error)[:500] if error is not None else None)
        except Exception:
            self._warn_once("final snapshot")
        try:
            with self._lock:
                self._fh.close()
        except Exception:
            pass


def from_env(connector: Any, workflow_dir: str | Path | None = None) -> RehearsalRecorder | None:
    """A recorder writing to ``$GAP_REHEARSAL_TIMELINE``, or None when it is unset (the default).
    ``$GAP_REHEARSAL_PROBES=0`` skips evaluating the validate=False probes."""
    path = os.environ.get(ENV_VAR, "").strip()
    if not path or connector is None:
        return None
    try:
        return RehearsalRecorder(path, connector, workflow_dir=workflow_dir,
                                 probes=os.environ.get("GAP_REHEARSAL_PROBES", "1") != "0")
    except Exception:
        logger.warning("rehearsal recorder: cannot open %s; recording disabled", path, exc_info=True)
        return None


__all__ = ["RehearsalRecorder", "SCHEMA", "compact_output", "compact_outputs", "contact_pairs", "from_env",
           "robot_part"]
