"""Analyze Failure from rehearsal snapshots (paper Alg. 1 line 6, §4.2, App. E.2), task-agnostic.

    python gap_alpha/snapshots.py REHEARSAL_DIR_OR_EPISODE_DIR [--graph G] [--out REPORT.md]

Input per episode directory (``ep<instance>/``):
  rehearsal.jsonl   written by gap.runtime.rehearsal when $GAP_REHEARSAL_TIMELINE is set:
                    ground-truth bodies / arms / contact pairs at every node start and end,
                    every subgraph exit, and the end of the episode; checkpoint rows
  gap_run.log       `gap run` stdout: "reward: R  success=B", "SUCCESS|FAILURE (exit=...)",
                    "physical execution: ... (control: C s @ F Hz × S steps; ...)",
                    "checkpoint: CheckpointResult(...)", "error: ..."
  dag_trace.json    (optional) node error messages; per tool call its duration (subcall
                    `dt_ms`, else the timestamp delta) for the execution-time breakdown;
                    node_data/<sg>.<node>/output.json rebuilds subgraph outputs for runs
                    recorded before `sg_exit` carried them (marked from_trace)

Output: per node run and per subgraph visit, the pre/post difference of the registered
state ("compute differences and infer the motion outcome"):
  - object moved (cm), lifted / lowered (z change > LIFT), rotated (deg)
  - contact pairs gained / lost (robot <-> object, object <-> object/table)
  - gripper open-fraction change, end-effector travel
  - control time spent (s), execution time (control + compute, physics stepping excluded)
  - what the subgraph returned (OBB / pose), located against the ground-truth bodies
per environment: which subgraph's checkpoints passed, how the episode ended (cause), the
episode's cycle time (control time, or with cycle="exec" the warm execution time of §5.2:
control + compute between the start and final snapshots, minus first-call model loads);
and the App. E.2 report through feedback.render.
Nothing here knows the task: objects are whatever bodies the World snapshot exposes.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import feedback as F

MOVE = 0.01      # an object "moved" when its position changed by more than 1 cm
LIFT = 0.02      # ... "lifted" / "lowered" when its z changed by more than 2 cm
ROT = 15.0       # ... "rotated" when its orientation changed by more than 15 deg
GRIP = 0.1       # a gripper open-fraction change larger than this is an open / close
CLOSED = 0.1     # gripper open fraction below this = closed
STATIC = ("table", "table_top", "floor")  # scenery: reported in contacts, never as a moved object


_WARNED: set[str] = set()


def _safe(fn, *args, default=None):
    """The R5/R8 additions (outputs vs ground truth, execution time) are extras of the report:
    one that fails on unexpected data is skipped (reported once on stderr), never the analysis."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        if fn.__name__ not in _WARNED:
            _WARNED.add(fn.__name__)
            print(f"snapshots: {fn.__name__} failed ({type(e).__name__}: {e}); continuing without it", file=sys.stderr)
        return default


# ---------------------------------------------------------------- loading
def _instance(name: str):
    s = name[2:] if name.startswith("ep") else name
    return int(s) if s.isdigit() else s


def parse_log(text: str) -> dict:
    out: dict = {}
    m = re.search(r"^reward: ([-\d.]+)\s+success=(\w+)", text, re.M)
    out["reward"] = float(m.group(1)) if m else None
    out["success"] = bool(m and m.group(2) == "True")
    m = re.search(r"^(SUCCESS|FAILURE) \(exit=([^,]*), ([\d.]+)s\)", text, re.M)
    out["graph_status"] = m.group(1) if m else None
    out["exit_status"] = m.group(2) if m else None
    out["graph_duration_s"] = float(m.group(3)) if m else None
    m = re.search(r"\(control: ([\d.]+) s @ ([\d.]+) Hz × (\d+) steps", text)
    out["control_s"] = float(m.group(1)) if m else None
    out["steps"] = int(m.group(3)) if m else None
    # gap/cli/run.py: compute = duration - sim physics wall (so physics = duration - compute);
    # "warmup: X s" is printed when compute excludes the opt-in warm-up (gap.runtime.warmup)
    m = re.search(r"; compute: ([\d.]+) s\)", text)
    out["compute_s"] = float(m.group(1)) if m else None
    m = re.search(r"^sim wallclock: ([\d.]+) s", text, re.M)
    out["sim_wall_s"] = float(m.group(1)) if m else None
    m = re.search(r"^warmup: ([\d.]+) s", text, re.M)
    out["warmup_s"] = float(m.group(1)) if m else None
    m = re.search(r"^host=(\S+)", text, re.M)
    out["host"] = m.group(1).split(".")[0] if m else None
    m = re.search(r"^error: (.*)$", text, re.M)
    out["error"] = m.group(1)[:400] if m else ""
    m = re.search(r"terminated at end node '([^']+)' \((\w+)\)", text)
    out["end"] = {"node": m.group(1), "status": m.group(2)} if m else None
    # an end node's recovery actions (executor._run_recovery): "End node 'abort' (failure): running 2
    # recovery action(s)" then "recovery[i] <tool> OK|failed"
    m = re.search(r"End node '([^']+)' \((\w+)\): running \d+ recovery action", text)
    out["recovery"] = ({"end": m.group(1), "status": m.group(2),
                        "actions": [f"{a} {s}" for a, s in re.findall(r"recovery\[\d+\] (\S+) (OK|failed)", text)]}
                       if m else None)
    low = text.lower()
    out["session_limit"] = "session limit" in low or "usage limit" in low
    cps = []
    for line in re.findall(r"^checkpoint: CheckpointResult\((.*)\)$", text, re.M):
        c = {}
        for k in ("name", "subgraph"):
            mm = re.search(rf"{k}='([^']*)'", line)
            c[k] = mm.group(1) if mm else "?"
        c["passed"] = "passed=True" in line
        mm = re.search(r"eval_error=('([^']*)'|\"([^\"]*)\"|None)", line)
        c["eval_error"] = (mm.group(2) or mm.group(3)) if mm and mm.group(1) != "None" else None
        cps.append({"kind": "checkpoint", "sg": c["subgraph"], "visit": None, "name": c["name"], "passed": c["passed"],
                    "validate": True, "eval_error": c["eval_error"], "diagnostics": None})
    out["log_checkpoints"] = cps
    return out


def _trace_dir(d: Path) -> Path | None:
    """gap run --trace-dir <ep> (jobs/episode_robodojo.sh) or <ep>/trace (jobs/episode_libero.sh)."""
    return next((x for x in (d, d / "trace") if (x / "dag_trace.json").exists()), None)


def _trace_events(d: Path) -> list[dict]:
    t = _trace_dir(d)
    if t is None:
        return []
    try:
        return json.loads((t / "dag_trace.json").read_text()).get("events", []) or []
    except (OSError, ValueError, AttributeError):
        return []


def _node_errors(d: Path, events: list[dict] | None = None) -> dict[str, str]:
    """node -> last recorded error message (dag_trace.json error_recorded events)."""
    ev = _trace_events(d) if events is None else events
    return {e.get("node_name", ""): str((e.get("detail") or {}).get("error", ""))[:400]
            for e in ev if e.get("event_type") == "error_recorded"}


def _workflow(path: Path | None) -> dict:
    """subgraphs of a workflow.json (a graph dir, or an episode's trace dir), {} when unreadable."""
    if path is None:
        return {}
    try:
        return json.loads((Path(path) / "workflow.json").read_text()).get("subgraphs") or {}
    except (OSError, ValueError, AttributeError):
        return {}


def _nodes(spec: dict) -> dict:
    n = spec.get("nodes") or {}
    return n if isinstance(n, dict) else {str(x.get("name", i)): x for i, x in enumerate(n) if isinstance(x, dict)}


def tool_calls(events: list[dict], sgs: dict | None = None) -> list[dict]:
    """Every tool call of the episode in execution order: {"node", "sg", "tool", "dt", "approx"}.
    Script nodes' calls are dag_trace subcall_recorded events: `dt_ms` times the dispatch alone
    (gap.runtime.context); older traces only have the event timestamps, so dt is the delta to
    the node start or the previous call (includes the trace I/O and the script's own work:
    approx). A tool node has no subcall: its node_finished duration_ms is the call (its tool
    name from the workflow's node spec)."""
    types = {e.get("node_name"): (e.get("detail") or {}).get("node_type") for e in events
             if e.get("event_type") == "node_registered"}
    prev: dict[str, float] = {}
    out = []
    for e in events:
        t, n, ts = e.get("event_type"), e.get("node_name") or "", e.get("timestamp")
        det = e.get("detail") or {}
        sg = n.rpartition(".")[0] or n
        if t == "node_started":
            prev[n] = ts
        elif t == "subcall_recorded" and det.get("tool"):
            if det.get("dt_ms") is not None:
                dt, approx = float(det["dt_ms"]) / 1000.0, False
            elif ts is not None and prev.get(n) is not None:
                dt, approx = ts - prev[n], True
            else:
                dt, approx = None, True
            prev[n] = ts
            if dt is not None:
                out.append({"node": n, "sg": sg, "tool": str(det["tool"]), "dt": max(0.0, dt), "approx": approx})
        elif t == "node_finished" and types.get(n) == "tool" and det.get("duration_ms") is not None:
            spec = _nodes((sgs or {}).get(sg) or {}).get(n.rpartition(".")[2]) or {}
            out.append({"node": n, "sg": sg, "tool": str(spec.get("tool") or f"node:{n.rpartition('.')[2]}"),
                        "dt": float(det["duration_ms"]) / 1000.0, "approx": False, "tool_node": True})
    return out


# ---------------------------------------------------------------- subgraph outputs (sg_exit "outputs")
_ND = re.compile(r"<ndarray shape=\(([^)]*)\) dtype=(\w+)>")
_XYZ, _WXYZ = ("x", "y", "z"), ("w", "x", "y", "z")


def _vec(v) -> list | None:
    if isinstance(v, dict):
        keys = _WXYZ if "w" in v else _XYZ
        v = [v.get(k) for k in keys]
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v):
        return [round(float(x), 4) for x in v]
    return None


def _yaw(q: list) -> float:
    w, x, y, z = q
    return round(math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))), 1)


def compact_json(v, depth: int = 0):
    """gap.runtime.rehearsal.compact_output for a JSON value of a trace's node output (arrays
    there are "<ndarray shape=(..) dtype=..>" strings): OBB / pose numbers kept, the rest summarized."""
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4) if isinstance(v, float) else v
    if isinstance(v, str):
        m = _ND.fullmatch(v.strip())
        if m:
            return {"t": "array", "shape": [int(x) for x in m.group(1).split(",") if x.strip()], "dtype": m.group(2)}
        return v[:200]
    if isinstance(v, dict):
        if "center" in v and "extent" in v:
            out = {"t": "obb", "c": _vec(v["center"]), "half": _vec(v["extent"])}
            q = _vec(v.get("orientation")) if v.get("orientation") is not None else None
            if q is not None and len(q) == 4:
                out["yaw"] = _yaw(q)
                if abs(q[1]) > 1e-3 or abs(q[2]) > 1e-3:
                    out["q"] = q
            return out
        if "position" in v and "rotation" in v:
            return {"t": "pose", "p": _vec(v["position"]), "q": _vec(v["rotation"])}
        if v and set(v) in (set(_XYZ), set(_WXYZ)) and _vec(v) is not None:
            return _vec(v)
        if "points" in v:
            p = v["points"]
            m = _ND.fullmatch(p.strip()) if isinstance(p, str) else None
            if m:
                return {"t": "cloud", "n": int(m.group(1).split(",")[0])}
            if isinstance(p, list):
                out = {"t": "cloud", "n": len(p)}
                if p and all(isinstance(x, list) and len(x) == 3 for x in p):
                    out["mean"] = [round(sum(x[i] for x in p) / len(p), 4) for i in range(3)]
                return out
        if depth >= 2:
            return {"t": "dict", "keys": [str(k) for k in list(v)[:8]], "n": len(v)}
        return {str(k): compact_json(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        if len(v) <= 16 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            return [round(float(x), 4) for x in v]
        if len(v) <= 8:
            return [compact_json(x, depth + 1) for x in v]
        return {"t": "list", "n": len(v), "first": compact_json(v[0], depth + 1)}
    return f"<{type(v).__name__}>"


def _follow(v, path: list[str]):
    for p in path:
        if isinstance(v, list) and re.fullmatch(r"-?\d+", p):
            v = v[int(p)]
        elif isinstance(v, dict):
            v = v[p]
        else:
            raise KeyError(p)
    return v


def trace_outputs(tdir: Path, sg: str, spec: dict) -> dict:
    """A subgraph's declared outputs rebuilt from the trace (runs recorded before the recorder's
    sg_exit carried them): `subgraphs[sg].outputs[name] = {"$ref": "<node>.<key>[.<i>...]"}`
    resolved in node_data/<sg>.<node>/output.json. The trace keeps only the LAST run of each
    node, so this is the subgraph's last visit; refs to the subgraph's own inputs are skipped."""
    out = {}
    for name, o in (spec.get("outputs") or {}).items():
        ref = o.get("$ref") if isinstance(o, dict) else None
        if not isinstance(ref, str) or "." not in ref:
            continue
        node, *path = ref.split(".")
        if node == "in":
            continue
        try:
            v = json.loads((tdir / "node_data" / f"{sg}.{node}" / "output.json").read_text())
            out[str(name)] = compact_json(_follow(v, path))
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
    return out


def _outputs_from_trace(d: Path, snaps: list[dict]) -> None:
    """Fill the last sg_exit row of each subgraph with trace-rebuilt outputs, when no sg_exit
    row carries `outputs` (recorded before the recorder wrote them)."""
    exits = [s for s in snaps if s.get("ev") == "sg_exit"]
    if not exits or any("outputs" in s for s in exits):
        return
    t = _trace_dir(d)
    sgs = _workflow(t) if t is not None else {}
    if not sgs:
        return
    last = {s.get("sg"): s for s in exits}
    for sg, s in last.items():
        if sg in sgs:
            outs = trace_outputs(t, sg, sgs[sg])
            if outs:
                s["outputs"] = outs
                s["outputs_from_trace"] = True


def checkpoint_rationales(graph: Path | None) -> dict[str, str]:
    if graph is None:
        return {}
    try:
        from analyze import checkpoint_meta
        return {k: v["rationale"] for k, v in checkpoint_meta(Path("."), Path(graph)).items()}
    except Exception:
        return {}


def checkpoint_sidecars(graph: Path | None) -> dict[str, dict[str, dict]]:
    """subgraph -> {checkpoint name -> {"rationale", "validate"}} from the graph's checkpoints/<sg>.py."""
    if graph is None:
        return {}
    try:
        from analyze import checkpoint_meta_by_sg
        return checkpoint_meta_by_sg(Path(graph))
    except Exception:
        return {}


TIMEOUT_MARK = "(killed by episode timeout)"
GRAPH_STARTED = "gap.runtime.executor:"


def startup_hang(log: str) -> bool:
    """The episode hit episode_libero.sh's timeout before the graph's first node ran (the
    executor logs every subgraph/node it enters): a node stuck loading models or booting tool
    bundles (e.g. a hung read on a network file system). That is infrastructure, not the graph's behaviour,
    so it is retried like a job that died, not scored as a failed episode. A graph that
    started and then hung is a failed episode."""
    return TIMEOUT_MARK in log and GRAPH_STARTED not in log


# open-robot-skills tools/vlm/tools.py, when every attempt to start a VLM request failed
VLM_DOWN_MARK = "claude_code backend unavailable after"


def vlm_unavailable(log: str) -> bool:
    """A VLM request of the episode found the backend down after all its retries: the vlm tool's
    claude_code backend starts the claude CLI per request, and on a slow file system the CLI may not
    finish its start-up handshake within the SDK's timeout ("Control request timeout: initialize").
    That is infrastructure, not the graph's behaviour.
    Decided on the event, not on the outcome (an episode that still succeeded is rerun too), so
    the retry does not bias the success rate."""
    return VLM_DOWN_MARK in log


# CUDA's allocator errors (torch.OutOfMemoryError's text, the runtime's error string and enum name)
CUDA_OOM = re.compile(r"CUDA out of memory|CUDA error: out of memory|cudaErrorMemoryAllocation|OutOfMemoryError")


def cuda_oom(log: str) -> bool:
    """A tool or the planner ran out of GPU memory during the episode. One episode peaks at about 11 GB, so
    co-runners on the same GPU (a batch job's slots, or other users' processes on a shared card) can make
    sam3 / cuRobo / grounding-dino fail, which reroutes the graph (fallback planners, abort) and slows it.
    That is the machine, not the graph. Decided on the event, not on the outcome (warm-up OOMs and episodes
    that still succeeded are rerun too), so the retry does not bias the success rate. With the perception
    cache on, a rerun would replay the failed attempt's cached perception; env.example.sh sets
    GAP_PERCEPTION_CACHE=0, so a rerun measures everything again."""
    return bool(CUDA_OOM.search(log))


# The perceiving-objects skill's disk cache answered a perception call (the graph scripts log this line on a
# hit). With the cache on (GAP_PERCEPTION_CACHE=1) a rerun of an instance replays the perception of an earlier
# attempt: a valid task outcome, but with no perception compute in its execution time. Flagged, not invalid:
# cycle-time numbers are reported with and without them.
PERCEPTION_REPLAY = "perceiving-objects cache HIT"

# the OS error of a write to a full file system (Python's OSError text, the C library's message)
DISK_FULL = re.compile(r"\[Errno 28\]|No space left on device")


def disk_full(log: str) -> bool:
    """A write of the episode failed with ENOSPC (a full disk or quota): log lines get lost ("--- Logging
    error ---"), a cuRobo planning call can fail with "[Errno 28] No space left on device". That is the
    machine, not the graph; decided on the event like cuda_oom. A failed write can also lose its own error
    message, so an episode damaged without a trace in gap_run.log is not caught here."""
    return bool(DISK_FULL.search(log))


# The line an episode's shared-tool stub writes to its gap_run.log when the job's shared sam3 / grounding-dino
# server (GAP_SHARED_TOOLS=1, gap_core/rpc/broker.py) was lost while the episode was attached. A copy of
# gap_core/rpc/attach.py's SHARED_LOST_MARK (a test keeps them equal): this module runs under the system
# python3, without gap_core.
SHARED_LOST_MARK = "[shared-tools] INFRA:"


def shared_lost(log: str) -> bool:
    """The job's shared perception server crashed, wedged, hit a sticky CUDA error or could not be reached
    while this episode was attached to it, or refused the episode, or kept its call queued until its own
    call timeout was near. Every episode attached to a lost server generation gets the marker, including
    ones whose own calls were fine: with k episodes on one server a crash cannot be attributed to the graph
    that happened to be calling. That is the job's infrastructure, not the graph; decided on the event like
    cuda_oom (an episode that still succeeded is rerun too). Not exactly neutral: an episode's exposure to
    a loss grows with how long it stays attached, so long episodes (often failures running into the
    timeout) are rerun, i.e. resampled, more often; negligible while losses are rare (report the reruns
    per arm of a comparison, and pause one with more than a few percent shared-lost episodes)."""
    return SHARED_LOST_MARK in log


def graph_ok(ep: dict) -> bool | None:
    """Did the graph itself complete, i.e. end at a success end node? (None: the log does not say.)
    Independent of the environment's success predicate: a graph can fail at its abort end node
    and the task still count as solved (the abort recovery opened the gripper over the target)."""
    if ep.get("end"):
        return ep["end"]["status"] == "success"
    if ep.get("graph_status"):
        return ep["graph_status"] == "SUCCESS"
    return None


def load_episode(d: Path) -> dict:
    d = Path(d)
    rows = []
    f = d / "rehearsal.jsonl"
    if f.exists():
        for line in f.read_text(errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a job killed mid-write leaves a partial last line
    log = (d / "gap_run.log").read_text(errors="replace") if (d / "gap_run.log").exists() else ""
    ep = {"id": d.name, "instance": _instance(d.name), "dir": str(d), **parse_log(log), "has_log": bool(log),
          "startup_hang": startup_hang(log), "vlm_unavailable": vlm_unavailable(log), "cuda_oom": cuda_oom(log),
          "disk_full": disk_full(log), "shared_lost": shared_lost(log), "perception_replay": PERCEPTION_REPLAY in log}
    ep["meta"] = next((r for r in rows if r.get("kind") == "meta"), {})
    ep["snaps"] = [r for r in rows if r.get("kind") == "snap"]
    cps = [r for r in rows if r.get("kind") == "checkpoint"]
    # the recorder's rows carry the visit index; fall back to the log's validate=True lines
    ep["checkpoints"] = cps or ep.pop("log_checkpoints")
    ep.pop("log_checkpoints", None)
    events = _trace_events(d)
    ep["node_errors"] = _node_errors(d, events)
    try:  # analysis extras: never let a malformed trace lose the episode
        _outputs_from_trace(d, ep["snaps"])
        ep["tool_calls"] = tool_calls(events, _workflow(_trace_dir(d)))
    except Exception:  # noqa: BLE001
        ep.setdefault("tool_calls", [])
    # the graph the episode ran, as jobs/episode_libero.sh logs it ("host=... graph=<dir> task=...")
    mg = re.search(r"^host=.*?\bgraph=(\S+)", log, re.M)
    ep["graph"] = mg.group(1) if mg else None
    return ep


# ---------------------------------------------------------------- state differences
def _ang(q1, q2) -> float:
    dot = abs(sum(a * b for a, b in zip(q1, q2)))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def _robot(name: str) -> bool:
    return name.startswith("robot")


def diff(a: dict, b: dict, between: set | None = None) -> dict:
    """Pre/post difference of two snaps and the inferred motion outcome.
    `between`: contact pairs seen at intermediate snapshots (a subgraph visit spans several nodes);
    an object counts as held when a robot touched it at any of them."""
    out: dict = {"objects": {}, "arms": {}, "gained": [], "lost": [], "events": []}
    ta, tb = a.get("t_sim"), b.get("t_sim")
    out["t_sim"] = round(tb - ta, 3) if ta is not None and tb is not None else None
    out["wall"] = round(b.get("w", 0) - a.get("w", 0), 2)
    # execution time (§5.2): control time + wall time not spent stepping physics; snaps without
    # `phys` (recorded before it) get it in diagnose() from the log's physics total (approx)
    pa_, pb_ = a.get("phys"), b.get("phys")
    out["exec"] = (round(out["t_sim"] + (b.get("w", 0) - a.get("w", 0)) - (pb_ - pa_), 2)
                   if out["t_sim"] is not None and pa_ is not None and pb_ is not None else None)
    ca = {tuple(p) for p in a.get("contacts", [])}
    cb = {tuple(p) for p in b.get("contacts", [])}
    out["gained"] = sorted(cb - ca)
    out["lost"] = sorted(ca - cb)
    ba, bb = a.get("bodies", {}), b.get("bodies", {})
    for name in sorted(set(ba) & set(bb)):
        if name in STATIC:
            continue
        pa, pb = ba[name]["p"], bb[name]["p"]
        moved = math.dist(pa, pb)
        dz = pb[2] - pa[2]
        rot = _ang(ba[name]["q"], bb[name]["q"]) if ba[name].get("q") and bb[name].get("q") else 0.0
        if moved > MOVE or rot > ROT:
            out["objects"][name] = {"moved_cm": round(moved * 100, 1), "dz_cm": round(dz * 100, 1),
                                    "rot_deg": round(rot), "z": round(pb[2], 3)}
            held = any(_robot(x) and name in p for p in (ca | cb | (between or set())) for x in p)
            kind = "lifted" if dz > LIFT else "lowered" if dz < -LIFT else "moved"
            out["events"].append(f"{kind}" if held else f"{kind}_unheld")
    for arm in sorted(set(a.get("arms", {})) & set(b.get("arms", {}))):
        xa, xb = a["arms"][arm], b["arms"][arm]
        ga, gb = xa.get("g"), xb.get("g")
        dee = math.dist(xa["ee"], xb["ee"]) if xa.get("ee") and xb.get("ee") else 0.0
        rec = {"g": [ga, gb], "ee_cm": round(dee * 100, 1)}
        if ga is not None and gb is not None and abs(gb - ga) > GRIP:
            rec["gripper"] = "closed" if gb < ga else "opened"
        out["arms"][arm] = rec
    for p in out["gained"]:
        if any(_robot(x) for x in p) and not all(_robot(x) for x in p):
            out["events"].append("robot_contact_gained")
    for p in out["lost"]:
        if any(_robot(x) for x in p) and not all(_robot(x) for x in p):
            out["events"].append("robot_contact_lost")
    return out


def _fmt_pair(p) -> str:
    return "-".join(p)


def diff_text(dd: dict) -> str:
    parts = []
    for name, o in dd["objects"].items():
        parts.append(f"{name} moved {o['moved_cm']:.1f} cm (dz {o['dz_cm']:+.1f} cm, rot {o['rot_deg']} deg, now z={o['z']:.3f})")
    for arm, x in dd["arms"].items():
        if x.get("gripper") or x["ee_cm"] > 1.0:
            g = f"gripper {x['g'][0]:.2f}->{x['g'][1]:.2f}" if x["g"][0] is not None and x["g"][1] is not None else ""
            parts.append(f"{arm} ee travelled {x['ee_cm']:.1f} cm{', ' + g if g else ''}")
    if dd["gained"]:
        parts.append("contact gained " + ", ".join(map(_fmt_pair, dd["gained"])))
    if dd["lost"]:
        parts.append("contact lost " + ", ".join(map(_fmt_pair, dd["lost"])))
    return "; ".join(parts) or "no object, gripper or contact change"


def state_text(s: dict) -> list[str]:
    """E.2 state numbers of one snap: gripper open fraction, object z, contact list."""
    arms = ", ".join(f"{k} gripper_open_fraction={v['g']:.2f} ee=({v['ee'][0]:+.3f},{v['ee'][1]:+.3f},{v['ee'][2]:.3f})"
                     for k, v in s.get("arms", {}).items() if v.get("g") is not None and v.get("ee"))
    objs = ", ".join(f"{n} z={b['p'][2]:.3f}" for n, b in sorted(s.get("bodies", {}).items()) if n not in STATIC)
    con = ", ".join(map(_fmt_pair, s.get("contacts", []))) or "none"
    return [x for x in (arms and f"robot: {arms}", objs and f"objects: {objs}", f"contacts: [{con}]") if x]


# ---------------------------------------------------------------- per episode
def node_runs(ep: dict) -> list[dict]:
    """node_start/node_end pairs (a node still open at the end ran out the episode: 'unfinished')."""
    open_: dict[str, dict] = {}
    runs = []
    for s in ep["snaps"]:
        if s["ev"] == "node_start":
            open_[s["node"]] = {"node": s["node"], "pre": s}
        elif s["ev"] == "node_end" and s.get("node") in open_:
            r = open_.pop(s["node"])
            r.update(post=s, status="ok" if s.get("ok") else "error")
            runs.append(r)
    last = ep["snaps"][-1] if ep["snaps"] else None
    for r in open_.values():
        r.update(post=last, status="unfinished")
        runs.append(r)
    runs.sort(key=lambda r: r["pre"].get("w", 0))
    for r in runs:
        r["sg"] = r["node"].rpartition(".")[0] or r["node"]
        r["error"] = ep["node_errors"].get(r["node"]) if r["status"] != "ok" else None
        r["diff"] = diff(r["pre"], r["post"]) if r["post"] else None
    return runs


def visits(ep: dict, runs: list[dict]) -> list[dict]:
    """Subgraph visits: the sg_exit rows, each with the node runs since the subgraph was entered.
    A visit with no exit row (episode ended inside it) is closed at the last snapshot."""
    exits = [s for s in ep["snaps"] if s["ev"] == "sg_exit"]
    out, used = [], set()
    for e in exits:
        mine = [r for r in runs if r["sg"] == e["sg"] and id(r) not in used and r["pre"].get("w", 0) <= e.get("w", 0) + 1e-3]
        used.update(id(r) for r in mine)
        pre = mine[0]["pre"] if mine else e
        out.append({"sg": e["sg"], "visit": e.get("visit"), "exit": e.get("exit"), "error_path": e.get("error_path"),
                    "runs": mine, "pre": pre, "post": e, "unfinished": False,
                    "outputs": e.get("outputs"), "from_trace": bool(e.get("outputs_from_trace"))})
    rest = [r for r in runs if id(r) not in used]
    for r in rest:  # nodes after the last exit of their subgraph (episode ended there) or top-level nodes
        if out and out[-1].get("open") and out[-1]["sg"] == r["sg"]:
            out[-1]["runs"].append(r)
            out[-1]["post"] = r["post"]
            out[-1]["unfinished"] = out[-1]["unfinished"] or r["status"] == "unfinished"
        else:
            out.append({"sg": r["sg"], "visit": None, "exit": None, "error_path": False, "runs": [r], "pre": r["pre"],
                        "post": r["post"], "unfinished": r["status"] == "unfinished", "open": True, "outputs": None})
    out.sort(key=lambda v: v["pre"].get("w", 0))
    for v in out:
        seen = {tuple(p) for r in v["runs"] for s in (r["pre"], r["post"]) if s for p in s.get("contacts", [])}
        v["diff"] = diff(v["pre"], v["post"], seen) if v["post"] else None
        v["failed_node"] = next((r for r in v["runs"] if r["status"] != "ok"), None)
        # the recorder's "<end>.recovery" pseudo node (an end node's recovery actions)
        rec = next((r for r in v["runs"] if r["node"].endswith(".recovery") and r["pre"].get("recovery") is not None), None)
        v["recovery"] = rec["pre"]["recovery"] if rec is not None else None
    return out


def _recovery_visit(ep: dict, vis: list[dict], final: dict | None) -> None:
    """Episodes recorded before the recorder wrapped the recovery: the log says an end node ran
    recovery actions, and the final snapshot is taken after them, so the last snapshot before the
    final one -> the final one is the recovery's pre/post (nothing else runs in between)."""
    rec = ep.get("recovery")
    if not rec or any(v.get("recovery") is not None for v in vis):
        return
    # only the recorder's own "final" row is known to come after the recovery; without it (its world
    # snapshot failed) the recovery ran but its effect is unknown: record it without a difference
    if final is None or final.get("ev") != "final":
        if ep["snaps"]:
            last = ep["snaps"][-1]
            vis.append({"sg": rec["end"], "visit": None, "exit": None, "error_path": False, "runs": [], "pre": last,
                        "post": None, "unfinished": False, "open": True, "diff": None, "failed_node": None,
                        "recovery": rec["actions"] or ["?"], "from_log": True})
        return
    before = [s for s in ep["snaps"] if s is not final and s["ev"] != "final"]
    if not before:
        return
    pre = before[-1]
    vis.append({"sg": rec["end"], "visit": None, "exit": None, "error_path": False, "runs": [], "pre": pre, "post": final,
                "unfinished": False, "open": True, "diff": diff(pre, final), "failed_node": None,
                "recovery": rec["actions"] or ["?"], "from_log": True})


def exec_time(ep: dict, first: dict | None, final: dict | None) -> tuple[float | None, bool, float | None]:
    """Execution time of the episode (paper §5.2 "warm up ... before measuring the execution
    time"; §5.3.2 counts OBB generation and motion): control time + the wall time between the
    recorder's start snap (after env reset, bundle boot and the opt-in warm-up) and its final
    snap that was not spent stepping physics:
        exec_s = t_sim_final + (w_final - w_start) - (phys_final - phys_start)
    Runs recorded before the snaps carried `phys`: the log's physics total (duration - compute,
    minus a printed warm-up) stands in for the phys difference, labelled approx.
    Physics stepping happens inside the window, so the compute part is >= 0; a log total larger
    than the window (beyond 1 s) does not describe these snapshots: None.
    Returns (exec_s, approx, physics wall s per control s or None)."""
    if not first or not final or final.get("t_sim") is None:
        return None, False, None
    t, dw = float(final["t_sim"]), final.get("w", 0) - first.get("w", 0)
    if first.get("phys") is not None and final.get("phys") is not None:
        return round(t + max(0.0, dw - (final["phys"] - first["phys"])), 2), False, None
    dur = ep.get("sim_wall_s") or ep.get("graph_duration_s")
    if dur is None or ep.get("compute_s") is None:
        return None, True, None
    phys = max(0.0, dur - ep["compute_s"] - (ep.get("warmup_s") or 0.0))
    if dw - phys < -1.0:
        return None, True, None
    return round(t + max(0.0, dw - phys), 2), True, (phys / t if t > 0 else None)


def _approx_exec(dd: dict | None, rate: float | None) -> None:
    """A node's / visit's execution time without `phys` on its snaps: the episode's physics wall
    allocated in proportion to control time (physics wall ~ steps)."""
    if dd and dd.get("exec") is None and dd.get("t_sim") is not None and rate is not None:
        dd["exec"] = round(dd["t_sim"] + max(0.0, dd["wall"] - rate * dd["t_sim"]), 2)
        dd["exec_approx"] = True


def diagnose(ep: dict) -> dict:
    runs = node_runs(ep)
    vis = visits(ep, runs)
    final = next((s for s in reversed(ep["snaps"]) if s["ev"] == "final"), ep["snaps"][-1] if ep["snaps"] else None)
    _recovery_visit(ep, vis, final)
    first = ep["snaps"][0] if ep["snaps"] else None
    control_s = final.get("t_sim") if final and final.get("t_sim") is not None else ep.get("control_s")
    start = next((s for s in ep["snaps"] if s["ev"] == "start"), first)
    exec_s, exec_approx, rate = _safe(exec_time, ep, start, final, default=(None, False, None))
    for x in runs + vis:
        _safe(_approx_exec, x.get("diff"), rate)
    invalid_why = None
    if ep["session_limit"]:
        invalid_why = "runtime VLM hit the account session limit"
    elif ep.get("shared_lost"):  # first: the loss itself can leave a startup hang, an OOM or no reward line
        invalid_why = "shared tool server lost (infrastructure)"
    elif ep.get("startup_hang"):
        invalid_why = "timed out before the graph started (infrastructure)"
    elif ep.get("vlm_unavailable"):  # adapters/libero.py classify() retries these; when the retries run
        invalid_why = "VLM backend unavailable (infrastructure)"  # out they are not measurements either
    elif ep.get("cuda_oom"):
        invalid_why = "CUDA out of memory on a shared GPU (infrastructure)"
    elif ep.get("disk_full"):
        invalid_why = "disk full (infrastructure)"
    elif ep["reward"] is None:
        invalid_why = "no result line (job died)" if ep["has_log"] else "no gap_run.log"
    # the node that ended the episode: one still running at the end, else the LAST failed run
    # (an earlier error may have been recovered through on_error)
    bad_run = (next((r for r in runs if r["status"] == "unfinished" and not r["node"].endswith(".recovery")), None)
               or next((r for r in reversed(runs) if r["status"] != "ok"), None))
    err_exit = next((v for v in vis if v.get("error_path")), None)
    gok = graph_ok(ep)
    # how the graph failed, computed whether or not the task predicate held
    if bad_run is not None:
        fail = f"node {bad_run['node']} {bad_run['status']}" + (f": {bad_run['error'][:200]}" if bad_run.get("error") else "")
    elif err_exit is not None:
        fail = f"subgraph {err_exit['sg']} exited through on_error '{err_exit['exit']}'"
    elif ep["end"] and ep["end"]["status"] != "success":
        fail = f"graph ended at '{ep['end']['node']}' ({ep['end']['status']})"
    elif ep.get("error"):
        fail = f"graph error: {ep['error'][:200]}"
    else:
        fail = "graph finished without task success"
    rec = ep.get("recovery")
    if invalid_why:
        cause = f"INVALID: {invalid_why}"
    elif ep["success"] and gok is not False:
        cause = "success"
    elif ep["success"] and rec and rec["status"] != "success":
        cause = f"success only through end node '{rec['end']}' recovery after {fail}"
    elif ep["success"]:
        cause = f"success although the graph failed: {fail}"
    else:
        cause = fail
    episode_diff = diff(first, final) if first and final else None
    d = {"id": ep["id"], "instance": ep["instance"], "success": ep["success"], "reward": ep["reward"],
         "invalid": invalid_why is not None, "cause": cause, "control_s": control_s, "runs": runs, "visits": vis,
         "checkpoints": ep["checkpoints"], "final": final, "first": first, "episode_diff": episode_diff,
         "meta": ep["meta"], "error_node": bad_run["node"] if bad_run else None, "graph": ep.get("graph"),
         "graph_ok": gok, "end_node": (ep["end"] or {}).get("node") or (rec or {}).get("end"), "recovery": rec,
         "exec_s": exec_s, "exec_approx": exec_approx, "host": ep.get("host"),
         "tool_calls": ep.get("tool_calls") or [], "warmup": (ep.get("meta") or {}).get("warmup"),
         "perception_replay": bool(ep.get("perception_replay"))}
    d["root"] = root_cause(d)
    return d


def graph_failed(d: dict) -> bool:
    """The graph did not complete (task failed, or the task predicate held only after a failure end node)."""
    return not d["success"] or d.get("graph_ok") is False


def _cp_visit(c: dict, v: dict) -> bool:
    return c["sg"] == v["sg"] and (c.get("visit") is None or v.get("visit") is None or c["visit"] == v["visit"])


def root_cause(d: dict) -> dict | None:
    """The earliest point in execution order where the episode went wrong (§4.2 "isolate geometric
    root causes"): the first subgraph visit whose validate=True checkpoint failed or that died
    inside (left on_error, a node failed or was still running). Later failures in the same
    episode are reported as probable consequences. None for an episode where nothing failed."""
    if not graph_failed(d):
        return None
    bad = [c for c in d["checkpoints"] if c.get("validate", True) and not c["passed"]]
    for v in d["visits"]:
        if v.get("recovery") is not None:
            continue
        mine = [c for c in bad if _cp_visit(c, v)]
        if mine:
            return {"sg": v["sg"], "visit": v.get("visit"), "kind": "validation", "checks": [c["name"] for c in mine],
                    "node": None, "v": v}
        if died_inside(v):
            fn = v["failed_node"]
            return {"sg": v["sg"], "visit": v.get("visit"), "kind": "died", "checks": [],
                    "node": fn["node"] if fn else None, "status": fn["status"] if fn else "on_error", "v": v}
    if bad:
        return {"sg": bad[0]["sg"], "visit": bad[0].get("visit"), "kind": "validation", "checks": [bad[0]["name"]],
                "node": None, "v": None}
    return None


# ---------------------------------------------------------------- aggregate
CYCLES = ("control", "exec")
# first calls whose excess over the warm calls is a model load / kernel compile: every tool
# bundle except the VLM (each call spawns its own CLI), plus the in-process cuRobo IK
COLD_ROBOT = ("robot.go_to_pose_cartesian", "robot.solve_ik")
# robot tools whose dt is mostly the blocking motion (physics stepping, already removed from
# exec_s as a whole): their first-call excess is workload, not a load, once a warm-up ran
COLD_MOTION = ("robot.go_to_pose_cartesian",)
# a tool called at most once per episode: reference = this low percentile of its first-call dt
# over the analyzed episodes, when at least XREF_MIN episodes call it
XREF_Q = 0.1
XREF_MIN = 3


def _cold_tool(tool: str) -> bool:
    pre = tool.split(".")[0]
    return tool in COLD_ROBOT or (pre not in ("robot", "vlm") and not tool.startswith("node:"))


def _wkey(tool: str) -> str:
    """What a warm-up call loads: the tool's own cache for cuRobo and the connector (one planner
    per parameter key), the whole bundle process for the others (one model per bundle)."""
    tool = tool.split("[")[0]
    pre = tool.split(".")[0]
    return tool if pre in ("curobo", "robot") else pre


def _warmed(d: dict, tool: str, bundle: bool = False) -> bool:
    """The episode's warm-up (meta.warmup labels, gap.runtime.warmup) called this tool (bundle:
    or loaded what it uses, _wkey)."""
    labels = list(d.get("warmup") or {})
    if bundle:
        return _wkey(tool) in {_wkey(k) for k in labels}
    return any(k == tool or k.startswith(tool + "[") for k in labels)


def _low_pct(xs: list[float], q: float = XREF_Q) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    return xs[int(q * (len(xs) - 1))] if xs else None


def _cat(tool: str) -> str:
    """Time category of a tool call for the cycle-time breakdown (§5.6: fewer VLM requests,
    cheaper perception, less IK / motion planning)."""
    if tool.startswith("vlm."):
        return "vlm"
    if tool.startswith("curobo.") or tool in ("robot.solve_ik", "robot.plan_linear"):
        return "plan"
    if tool.startswith("robot.") or tool.startswith("node:"):
        return "robot"
    return "perception"


def _median(xs: list[float]) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def timing(diags: list[dict]) -> None:
    """Per episode: cold_s = sum over tools of the first call's excess over that tool's warm
    reference, floored at 0; exec_warm_s = exec_s - cold_s. A safety net for loads the warm-up
    did not cover (a warmed first call costs ~ a later one, so it adds ~0).

    Reference of a tool, in order:
      1. the median of every later (2nd, 3rd, ...) call of the tool in this set of episodes;
      2. none of the episodes calls it twice: if this episode's warm-up called it, nothing is
         subtracted (the load happened before the start snap); else the XREF_Q low percentile
         of its first-call dt over the episodes of the set (XREF_MIN or more), listed in
         d["cold_xref"]; with fewer episodes, the tool goes to d["cold_uncovered"] (its load,
         if any, stays inside exec_warm_s) unless the warm-up loaded what it uses (_wkey: the
         same perception bundle). A cross-episode reference that no warmed episode backs
         (every first call in it may be cold) is used and also flagged uncovered.
    Motion tools (COLD_MOTION: their dt is the blocking motion, whose physics exec_s already
    removed) count only in episodes without a warm-up (meta.warmup), where their first call
    may still carry the connector's cuRobo load; with a warm-up their excess is workload.
    Without a trace: cold_s None, exec_warm_s = exec_s. Idempotent; sets d["cold_s"],
    d["cold_calls"], d["cold_xref"], d["cold_uncovered"], d["exec_warm_s"]."""
    later: dict[str, list[float]] = defaultdict(list)
    first: dict[str, list[float]] = defaultdict(list)
    backed: set[str] = set()   # tools whose first call some warmed-up episode of the set made
    for d in diags:
        seen: set[str] = set()
        for c in d.get("tool_calls") or []:
            if c["tool"] in seen:
                later[c["tool"]].append(c["dt"])
            else:
                first[c["tool"]].append(c["dt"])
                if _warmed(d, c["tool"], bundle=True):
                    backed.add(c["tool"])
            seen.add(c["tool"])
    ref = {k: _median(v) for k, v in later.items()}
    xref = {k: _low_pct(v) for k, v in first.items() if len([x for x in v if x is not None]) >= XREF_MIN}
    for d in diags:
        calls = d.get("tool_calls") or []
        seen, cold, xr, unc = set(), {}, [], []
        for c in calls:
            t = c["tool"]
            if t in seen or not _cold_tool(t) or (t in COLD_MOTION and d.get("warmup")):
                seen.add(t)
                continue
            seen.add(t)
            r = ref.get(t)
            if r is None:
                if _warmed(d, t):
                    continue
                r = xref.get(t)
                if r is not None:
                    xr.append(t)
                if (t not in backed) if r is not None else not _warmed(d, t, bundle=True):
                    unc.append(t)
            if r is not None and c["dt"] is not None and c["dt"] - r > 0:
                cold[t] = round(c["dt"] - r, 2)
        d["cold_calls"] = cold
        d["cold_xref"] = xr
        d["cold_uncovered"] = unc
        d["cold_s"] = round(sum(cold.values()), 2) if calls else None
        ex = d.get("exec_s")
        d["exec_warm_s"] = round(max(0.0, ex - (d["cold_s"] or 0.0)), 2) if ex is not None else None


def cycle_key(cycle: str) -> str:
    if cycle not in CYCLES:
        raise ValueError(f"cycle must be one of {CYCLES}, not {cycle!r}")
    return "exec_warm_s" if cycle == "exec" else "control_s"


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 2) if xs else None


def _exec_stats(st: dict, valid: list[dict]) -> None:
    """Execution-time part of aggregate(): episode medians / means, per-subgraph execution time and
    tool-call time by category (warm), first-call loads, warm-up and host counts."""
    n = len(valid)
    st["mean_exec_s"] = _mean(d.get("exec_s") for d in valid)
    st["median_exec_s"] = _median([d.get("exec_s") for d in valid])
    st["mean_exec_warm_s"] = _mean(d.get("exec_warm_s") for d in valid)
    st["median_exec_warm_s"] = _median([d.get("exec_warm_s") for d in valid])
    st["mean_cold_s"] = _mean(d.get("cold_s") for d in valid)
    st["median_cold_s"] = _median([d.get("cold_s") for d in valid])
    st["exec_known"] = sum(d.get("exec_s") is not None for d in valid)
    st["exec_approx"] = sum(bool(d.get("exec_approx")) and d.get("exec_s") is not None for d in valid)
    st["warmed_up"] = sum(bool(d.get("warmup")) for d in valid)
    st["hosts"] = Counter(d.get("host") or "?" for d in valid)
    st["cold_uncovered"] = Counter(t for d in valid for t in d.get("cold_uncovered") or [])
    t_ex: dict[str, float] = defaultdict(float)
    calls: dict[str, Counter] = defaultdict(Counter)
    for d in valid:
        for v in d["visits"]:
            if v["diff"] and v["diff"].get("exec") is not None:
                t_ex[_vkey(v)] += v["diff"]["exec"]
        for c in d.get("tool_calls") or []:
            k = _cat(c["tool"])
            calls[c["sg"]][k + "_s"] += c["dt"]
            calls[c["sg"]][k + "_n"] += 1
        for tool, ex in (d.get("cold_calls") or {}).items():
            sg = next((c["sg"] for c in d["tool_calls"] if c["tool"] == tool), None)
            if sg:  # the categories keep the warm part; the first-call excess is its own entry
                calls[sg]["cold_s"] += ex
                calls[sg][_cat(tool) + "_s"] -= ex
    st["sg_exec_s"] = {k: round(v / n, 2) for k, v in t_ex.items()} if n else {}
    st["sg_calls"] = {sg: {k: round(x / n, 2) for k, x in c.items()} for sg, c in calls.items()} if n else {}


def aggregate(diags: list[dict], cycle: str = "control") -> dict:
    """cycle="control": cycle time = control seconds (the default and every run before R8);
    "exec": the warm execution time exec_warm_s (timing()). The other metric is always
    computed and reported too."""
    key = cycle_key(cycle)
    _safe(timing, diags)
    valid = [d for d in diags if not d["invalid"]]
    n = len(valid)
    st: dict = {"episodes": n, "invalid": len(diags) - n, "successes": sum(d["success"] for d in valid),
                "causes": Counter(re.sub(r"[-+]?\d+\.\d+", "#", d["cause"]) for d in valid), "cycle": cycle,
                "invalid_causes": Counter(d["cause"].removeprefix("INVALID: ") for d in diags if d["invalid"])}
    ct = [d[key] for d in valid if d["success"] and d.get(key) is not None]
    st["mean_cycle_s"] = round(sum(ct) / len(ct), 2) if ct else None
    # graph outcome next to the task predicate: completed = ended at a success end node
    st["graph_completed"] = sum(d.get("graph_ok") is True for d in valid)
    st["successes_completed"] = sum(bool(d["success"]) and d.get("graph_ok") is not False for d in valid)
    st["successes_via_recovery"] = sum(bool(d["success"]) and d.get("graph_ok") is False for d in valid)
    ctc = [d[key] for d in valid if d["success"] and d.get("graph_ok") is not False and d.get(key) is not None]
    st["mean_cycle_completed_s"] = round(sum(ctc) / len(ctc), 2) if ctc else None
    allct = [d["control_s"] for d in valid if d["control_s"] is not None]
    st["mean_control_s"] = round(sum(allct) / len(allct), 2) if allct else None
    _safe(_exec_stats, st, valid)
    sgs: dict[str, Counter] = defaultdict(Counter)
    t_sg: dict[str, float] = defaultdict(float)
    for d in valid:
        for v in d["visits"]:
            c = sgs[_vkey(v)]
            c["visits"] += 1
            if v["failed_node"] is not None:
                c[f"node_{v['failed_node']['status']}"] += 1
            if v.get("error_path"):
                c["on_error_exit"] += 1
            for e in (v["diff"] or {}).get("events", []):
                c[e] += 1
            for arm in (v["diff"] or {}).get("arms", {}).values():
                if arm.get("gripper"):
                    c[f"gripper_{arm['gripper']}"] += 1
            if v["diff"] and v["diff"]["t_sim"] is not None:
                t_sg[_vkey(v)] += v["diff"]["t_sim"]
    st["subgraphs"] = {k: dict(v) for k, v in sgs.items()}
    st["sg_control_s"] = {k: round(v / n, 2) for k, v in t_sg.items()} if n else {}
    st["results"] = results(diags, cycle)
    return st


def _vkey(v: dict) -> str:
    """Row key of a visit in the per-node tables: the subgraph, or "<end>.recovery" for end-node recovery."""
    return f"{v['sg']}.recovery" if v.get("recovery") is not None else v["sg"]


def results(diags: list[dict], cycle: str = "control") -> list[dict]:
    """Per-episode results for the acceptance rule (protocol.py). Cycle time = control seconds
    (cycle="control") or the warm execution time exec_warm_s (cycle="exec", paper §5.2/§5.6).
    `success` is the task predicate (the paper's I(success)); `graph_ok` says whether the graph
    itself completed (protocol.cycle_check, rule "paired", compares only completed cycles).
    Every row also carries control_s, exec_s, exec_warm_s, cold_s and the host, whichever
    metric is the cycle time (host balance: warm compute differs ~30% between nodes)."""
    key = cycle_key(cycle)
    if any("exec_warm_s" not in d for d in diags):
        _safe(timing, diags)

    def f(x):
        return float(x) if x is not None else None
    return [{"instance": d["instance"], "valid": not d["invalid"], "success": bool(d["success"]),
             "cycle_time": f(d.get(key)), "score": d["reward"], "graph_ok": d.get("graph_ok"),
             "control_s": f(d["control_s"]), "exec_s": f(d.get("exec_s")), "exec_warm_s": f(d.get("exec_warm_s")),
             "cold_s": f(d.get("cold_s")), "exec_approx": bool(d.get("exec_approx")), "host": d.get("host")}
            for d in diags]


# ---------------------------------------------------------------- App. E.2 report
SG_KEYS = (("visits", "visits"), ("node_error", "node errors"), ("node_unfinished", "unfinished"),
           ("on_error_exit", "on_error exits"), ("robot_contact_gained", "robot contact gained"),
           ("robot_contact_lost", "robot contact lost"), ("gripper_closed", "gripper closed"),
           ("gripper_opened", "gripper opened"), ("lifted", "object lifted"), ("lowered", "object lowered"),
           ("moved", "object moved (held)"), ("lifted_unheld", "object lifted unheld"),
           ("lowered_unheld", "object fell / lowered unheld"), ("moved_unheld", "object disturbed unheld"))


def _sg_feedback(c: dict, t: float | None) -> str:
    parts = [f"{lab} {c[k]}" for k, lab in SG_KEYS if c.get(k)]
    s = ("Physical outcome over its visits: " + ", ".join(parts) + ".") if parts else ""
    if t is not None:
        s += f" Mean control time {t:.1f} s per episode."
    return s.strip()


def _calls_text(c: dict | None) -> str:
    """'VLM 14.0 calls × 3.1 s, perception 2.1 s, IK/plan 0.4 s, robot calls 12.3 s (incl. their
    motion), first-call model loads 30.1 s' from per-episode means of one subgraph's tool calls."""
    c = c or {}
    parts = []
    if c.get("vlm_n"):
        parts.append(f"VLM {c['vlm_n']:.1f} calls × {c['vlm_s'] / c['vlm_n']:.1f} s")
    if c.get("perception_s"):
        parts.append(f"perception tools {c['perception_s']:.1f} s")
    if c.get("plan_s"):
        parts.append(f"IK/plan {c['plan_s']:.1f} s")
    if c.get("robot_s"):
        parts.append(f"robot calls {c['robot_s']:.1f} s (incl. their motion)")
    if (c.get("cold_s") or 0) >= 0.05:
        parts.append(f"first-call model loads {c['cold_s']:.1f} s on top")
    return ", ".join(parts)


def _sg_time(stats: dict, sg: str) -> str:
    t = (stats.get("sg_exec_s") or {}).get(sg)
    if t is None:
        return ""
    ct = _calls_text((stats.get("sg_calls") or {}).get(sg))
    return f"Mean execution time {t:.1f} s per episode" + (f" ({ct})" if ct else "") + "."


def exec_text(d: dict) -> str:
    """One case line: the episode's execution time, its cold part and the per-subgraph split."""
    if d.get("exec_s") is None:
        return ""
    per: dict[str, float] = defaultdict(float)
    for v in d["visits"]:
        if v["diff"] and v["diff"].get("exec") is not None:
            per[_vkey(v)] += v["diff"]["exec"]
    cold = d.get("cold_s")
    comp = d["exec_s"] - (d["control_s"] or 0.0)
    return (f"execution time {d['exec_s']:.1f} s (control {d['control_s'] or 0:.1f} s + compute {comp:.1f} s"
            + (f"; first-call model loads {cold:.1f} s, warm {d['exec_warm_s']:.1f} s" if cold else "")
            + ("; approx: no physics timing on the snapshots" if d.get("exec_approx") else "") + ")"
            + (": " + ", ".join(f"`{k}` {x:.1f} s" for k, x in per.items()) if per else ""))


# ---------------------------------------------------------------- privileged numbers of named bodies
def _norm(s: str) -> str:
    return re.sub(r"[\s\-]+", "_", str(s).strip().lower())


def checkpoint_bodies(graph: Path | None) -> dict[str, dict[str, list[str]]]:
    """subgraph -> {checkpoint name -> body names its predicate reads (w.body('<name>') literals)},
    from the graph's checkpoints/<sg>.py sidecars. Empty when the graph is unknown."""
    out: dict[str, dict[str, list[str]]] = {}
    if graph is None or not (Path(graph) / "checkpoints").is_dir():
        return out
    for f in sorted((Path(graph) / "checkpoints").glob("*.py")):
        try:
            src = f.read_text(errors="replace")
        except OSError:
            continue
        src = src.split("# --- end original builder block ---")[0]
        for chunk in src.split("add_checkpoint(")[1:]:
            m = re.match(r"\s*(?:name\s*=\s*)?['\"]([^'\"]+)['\"]", chunk)
            if not m:
                continue
            names = list(dict.fromkeys(re.findall(r"w\.body\(\s*['\"]([^'\"]+)['\"]", chunk)))
            if names:
                out.setdefault(f.stem, {})[m.group(1)] = names
    return out


def input_producers(graph: Path | None) -> dict[str, dict[str, list[str]]]:
    """subgraph -> {declared input -> subgraphs whose declared outputs have that name}, from the
    graph's workflow.json: where a subgraph's inputs (e.g. the OBB it grasps) come from."""
    out: dict[str, dict[str, list[str]]] = {}
    if graph is None:
        return out
    try:
        sgs = json.loads((Path(graph) / "workflow.json").read_text()).get("subgraphs") or {}
    except (OSError, ValueError):
        return out
    for sg, spec in sgs.items():
        for name in (spec.get("inputs") or {}):
            prod = [o for o, ospec in sgs.items() if o != sg and name in (ospec.get("outputs") or {})]
            if prod:
                out.setdefault(sg, {})[name] = prod
    return out


def resolve_body(name: str, bodies) -> str | None:
    """The snapshot body a predicate's body literal refers to ('alphabet soup' -> 'alphabet_soup')."""
    n = _norm(name)
    names = list(bodies)
    for b in names:
        if _norm(b) == n:
            return b
    hits = [b for b in names if n in _norm(b) or _norm(b) in n]
    return hits[0] if len(hits) == 1 else None


def body_numbers(s: dict | None, names: list[str]) -> str:
    """Privileged numbers of the bodies a checkpoint names, at one snapshot: z of each, and for
    each later body B and the first body A, whether A's center is inside B's AABB and their xy
    distance. Stands in for diagnostics a generated checkpoint does not provide (App. E.2 quotes
    the measured quantity next to every failed validation)."""
    if not s:
        return ""
    bodies = s.get("bodies", {})
    got = [(n, resolve_body(n, bodies)) for n in names]
    got = [(n, b) for n, b in got if b is not None]
    if not got:
        return ""
    parts = [f"{b} z={bodies[b]['p'][2]:.3f}" for _, b in got]
    a = got[0][1]
    pa = bodies[a]["p"]
    for _, b in got[1:]:
        if b == a:
            continue
        pb, lo, hi = bodies[b]["p"], bodies[b].get("lo"), bodies[b].get("hi")
        if lo and hi:
            inside = all(lo[i] <= pa[i] <= hi[i] for i in range(3))
            parts.append(f"{a} center inside {b} AABB: {'yes' if inside else 'no'}")
        parts.append(f"{a}-{b} xy distance {math.dist(pa[:2], pb[:2]) * 100:.1f} cm")
    return ", ".join(parts)


def held_bodies(s: dict | None) -> list[str]:
    """Non-robot bodies in contact with a robot part at a snapshot."""
    if not s:
        return []
    return sorted({x for p in s.get("contacts", []) if any(_robot(y) for y in p) for x in p if not _robot(x)})


def wrong_hold(d: dict, cpb: dict[str, dict[str, list[str]]]) -> dict | None:
    """The first subgraph exit (execution order) where the robot held bodies, none of which is a
    body that subgraph's checkpoints name: the robot handled another object than the one the
    graph's own postconditions are about. Generic: the names come from the predicates."""
    for v in d["visits"]:
        if v.get("recovery") is not None or v["sg"] not in cpb:
            continue
        held = held_bodies(v["post"])
        bodies = (v["post"] or {}).get("bodies", {})
        named = {resolve_body(n, bodies) or n for names in cpb[v["sg"]].values() for n in names}
        if held and not set(held) & named:
            return {"sg": v["sg"], "held": held, "named": sorted(named)}
    return None


# ---------------------------------------------------------------- returned outputs vs ground truth
NEAR = 0.03      # an output "is on" a body when inside its AABB or within 3 cm of it (AABBs of
FAR = 0.05       # rotated bodies overestimate); "not on" the named body when > 5 cm from its centre
_NAME_KEY = re.compile(r"object|target|container|query|name|label", re.I)
_NOT_NAME_KEY = re.compile(r"camera|frame|link|arm|robot|tool|mode|axis|axes|file|path", re.I)


def aabb_center(b: dict) -> list[float]:
    """Centre of a body's world AABB (lo+hi)/2; its `p` (body-frame origin, e.g. the bottom of a
    basket) only when no AABB was recorded."""
    lo, hi = b.get("lo"), b.get("hi")
    if lo and hi:
        return [(a + c) / 2 for a, c in zip(lo, hi)]
    return list(b["p"])


def _box_dist(x: list[float], b: dict, k: int = 3) -> float | None:
    lo, hi = b.get("lo"), b.get("hi")
    if not (lo and hi):
        return None
    return math.sqrt(sum(max(lo[i] - x[i], 0.0, x[i] - hi[i]) ** 2 for i in range(k)))


def locate(xyz, bodies: dict, xy_only: bool = False) -> list[tuple[float, str, bool]]:
    """(distance to the AABB centre, body, inside its AABB) for every non-scenery body, nearest
    first; xy_only for poses (an end-effector pose is not the gripper body's point in z)."""
    k = 2 if xy_only else 3
    out = []
    for n, b in bodies.items():
        if n in STATIC or not b.get("p"):
            continue
        bd = _box_dist(list(xyz), b, k)
        out.append((math.dist(list(xyz)[:k], aabb_center(b)[:k]), n, bd == 0.0))
    return sorted(out)


def perceived_names(graph: Path | None) -> dict[str, list[str]]:
    """subgraph -> string literals its nodes pass as an object / target / container / query /
    name / label input (e.g. a perception node's object_name "alphabet soup can"), from the
    graph's workflow.json."""
    out: dict[str, list[str]] = {}
    for sg, spec in _workflow(graph).items():
        for node in _nodes(spec).values():
            for k, v in (node.get("inputs") or {}).items():
                if isinstance(v, str) and v.strip() and _NAME_KEY.search(k) and not _NOT_NAME_KEY.search(k):
                    out.setdefault(sg, [])
                    if v not in out[sg]:
                        out[sg].append(v)
    return out


def output_named(graph: Path | None, cpb: dict, prod: dict) -> dict[tuple[str, str], list[tuple[list[str], str]]]:
    """(subgraph, output) -> the bodies that output should be on, as tiers [(names, why)] tried
    in order until one resolves against a snapshot's bodies: (1) the literals the subgraph's own
    nodes perceive (perceived_names), (2) the bodies its checkpoints name, (3) the bodies the
    checkpoints of the subgraphs consuming that output name (inverted input_producers). Generic:
    nothing here knows the task's objects."""
    lit = perceived_names(graph)
    out: dict[tuple[str, str], list[tuple[list[str], str]]] = {}
    for sg, spec in _workflow(graph).items():
        for o in (spec.get("outputs") or {}):
            tiers = []
            if lit.get(sg):
                tiers.append((lit[sg], f"the body `{sg}`'s perception input names"))
            own = list(dict.fromkeys(n for names in (cpb.get(sg) or {}).values() for n in names))
            if own:
                tiers.append((own, f"the body `{sg}`'s checkpoints name"))
            for c, m in prod.items():
                if sg in (m.get(o) or []):
                    names = list(dict.fromkeys(n for ns in (cpb.get(c) or {}).values() for n in ns))
                    if names:
                        tiers.append((names, f"a body `{c}`'s checkpoints name (it consumes `{o}`)"))
            out[(sg, str(o))] = tiers
    return out


def _named_body(tiers, bodies: dict) -> tuple[list[str], str]:
    for names, why in tiers or []:
        got = list(dict.fromkeys(b for b in (resolve_body(n, bodies) for n in names) if b))
        if got:
            return got, why
    return [], ""


def _point(c) -> tuple[list[float], bool, str] | None:
    """(xyz, xy_only, description) of a compact output that has a location: an OBB centre, a
    pose position (xy only), a cloud mean."""
    if not isinstance(c, dict):
        return None
    t = c.get("t")
    if t == "obb" and c.get("c"):
        x, h = c["c"], c.get("half") or [0, 0, 0]
        yaw = f", yaw {c['yaw']:.0f}°" if c.get("yaw") is not None else ""
        return x, False, (f"center ({x[0]:.3f},{x[1]:.3f},{x[2]:.3f}), half {h[0] * 100:.1f}×{h[1] * 100:.1f}×"
                          f"{h[2] * 100:.1f} cm{yaw}")
    if t == "pose" and c.get("p"):
        x = c["p"]
        return x, True, f"position ({x[0]:.3f},{x[1]:.3f},{x[2]:.3f})"
    if t == "cloud" and c.get("mean"):
        x = c["mean"]
        return x, False, f"{c.get('n', '?')} points, mean ({x[0]:.3f},{x[1]:.3f},{x[2]:.3f})"
    return None


def _short(c) -> str:
    if isinstance(c, dict):
        t = c.get("t")
        if t == "array":
            return "array " + "×".join(map(str, c.get("shape", []))) + (f", {c['nnz']} nonzero" if "nnz" in c else "")
        if t == "cloud":
            return f"{c.get('n', '?')} points"
        if t == "error":
            return f"not recorded: {c.get('error', '')[:60]}"
        if t:
            return str(t)
        return "{" + ", ".join(list(c)[:4]) + "}"
    return json.dumps(c, default=str)[:60]


def _where(xyz, xy_only: bool, bodies: dict, names: list[str], why: str) -> str:
    """'0.2 cm from tomato_sauce (inside its AABB); 33.1 cm from alphabet_soup (<why>)'."""
    loc = locate(xyz, bodies, xy_only)
    if not loc:
        return "no body to compare with"
    xy, box = ("xy ", "its xy footprint") if xy_only else ("", "its AABB")
    d0, n0, in0 = loc[0]
    s = f"{xy}{d0 * 100:.1f} cm from {n0}" + (f" (inside {box})" if in0 else "")
    if n0 in names:
        return s + f", {why}"
    named = [x for x in loc if x[1] in names]
    if named:
        dn, nn, inn = named[0]
        return s + f"; {xy}{dn * 100:.1f} cm from {nn}" + (f" (inside {box})" if inn else "") + f" ({why})"
    if len(loc) > 1:
        return s + f"; next {loc[1][1]} {loc[1][0] * 100:.1f} cm"
    return s


def output_text(v: dict, named: dict | None = None) -> list[str]:
    """What a subgraph visit returned, located against the ground truth of its own sg_exit row:
    an OBB centre / cloud mean against each body's AABB centre and inside test, a pose by xy only
    (the returned TCP point is not the gripper body the recorder tracks: 10 cm apart in z).
    Masks, clouds and arrays are only summarized."""
    outs = v.get("outputs")
    if not outs or not v.get("post"):
        return []
    bodies = v["post"].get("bodies", {})
    src = " (rebuilt from the trace: the subgraph's last visit)" if v.get("from_trace") else ""
    lines, other = [], []
    for name, c in outs.items():
        pt = _point(c)
        if pt is None or not bodies:
            other.append(f"`{name}` ({_short(c)})")
            continue
        xyz, xy_only, desc = pt
        names, why = _named_body((named or {}).get((v["sg"], name)), bodies)
        lines.append(f"returned `{name}` {desc}: {_where(xyz, xy_only, bodies, names, why)}{src}")
    if other:
        lines.append("also returned: " + ", ".join(other))
    return lines


def _obb_hits(v: dict, named: dict | None):
    """(output, nearest (d, body, inside), on-body?, named bodies, why, d to the named body) for
    each OBB output of a visit."""
    bodies = (v.get("post") or {}).get("bodies", {})
    for name, c in (v.get("outputs") or {}).items():
        pt = _point(c)
        if pt is None or not isinstance(c, dict) or c.get("t") != "obb" or not bodies:
            continue
        xyz = pt[0]
        loc = locate(xyz, bodies)
        if not loc:
            continue
        names, why = _named_body((named or {}).get((v["sg"], name)), bodies)
        dn = min((x[0] for x in loc if x[1] in names), default=None)
        yield name, loc, names, why, dn, bodies, xyz


def _near(xyz, b: dict, x: tuple) -> bool:
    bd = _box_dist(xyz, b)
    return x[2] or (bd if bd is not None else x[0]) <= NEAR


def wrong_output(d: dict, named: dict | None) -> dict | None:
    """The first visit (execution order) that returned an OBB on a body it does not name: the
    centre is inside, or within NEAR of, the AABB of a non-named body while the named body's
    AABB centre is more than FAR away. {sg, out, nearest, d_near, named, d_named, why}."""
    for v in d["visits"]:
        if v.get("recovery") is not None or not v.get("outputs"):
            continue
        for name, loc, names, why, dn, bodies, xyz in _obb_hits(v, named):
            if not names or dn is None or dn <= FAR:
                continue
            on = next((x for x in loc if x[1] not in names and _near(xyz, bodies[x[1]], x)), None)
            if on:
                return {"sg": v["sg"], "out": name, "nearest": on[1], "d_near": on[0], "named": names,
                        "d_named": dn, "why": why, "visit": v}
    return None


def output_summary(valid: list[dict], sg: str, named: dict | None) -> str:
    """Per subgraph, over every exit that recorded outputs: for each OBB output the nearest-body
    histogram, and the median distance to the named body with its inside-AABB count."""
    per: dict[str, dict] = defaultdict(lambda: {"near": Counter(), "dn": [], "inside": 0, "n": 0, "names": None})
    trace = False
    for d in valid:
        for v in d["visits"]:
            if v["sg"] != sg or v.get("recovery") is not None or not v.get("outputs"):
                continue
            trace = trace or bool(v.get("from_trace"))
            for name, loc, names, why, dn, bodies, xyz in _obb_hits(v, named):
                p = per[name]
                p["n"] += 1
                p["near"][loc[0][1]] += 1
                if names:
                    p["names"] = p["names"] or names
                    p["dn"].append(dn)
                    p["inside"] += any(x[2] for x in loc if x[1] in names)
    parts = []
    for name, p in per.items():
        s = f"`{name}` nearest " + ", ".join(f"{b} {m}" for b, m in p["near"].most_common())
        if p["names"] and p["dn"]:
            s += (f"; to {' / '.join(p['names'])} median {_median(p['dn']) * 100:.1f} cm, inside its AABB "
                  f"{p['inside']}/{p['n']}")
        parts.append(s)
    if not parts:
        return ""
    return ("Returned OBBs located against the ground truth at the exit" + (" (rebuilt from the trace)" if trace else "")
            + ": " + "; ".join(parts) + ".")


def upstream_evidence(d: dict, sg: str, prod: dict, named: dict | None) -> list[str]:
    """For a subgraph whose inputs come from other subgraphs: where the producers' returned
    outputs were (their last visit before `sg`'s first visit), against the ground truth."""
    first = next((v for v in d["visits"] if v["sg"] == sg and v.get("recovery") is None), None)
    if first is None:
        return []
    lines = []
    for inp, srcs in (prod.get(sg) or {}).items():
        for p in srcs:
            pv = [v for v in d["visits"] if v["sg"] == p and v.get("outputs") and inp in v["outputs"]
                  and v["pre"].get("w", 0) <= first["pre"].get("w", 0)]
            if not pv:
                continue
            v = pv[-1]
            pt = _point(v["outputs"][inp])
            bodies = (v.get("post") or {}).get("bodies", {})
            if pt is None or not bodies:
                continue
            names, why = _named_body((named or {}).get((p, inp)), bodies)
            lines.append(f"upstream evidence: `{p}` returned `{inp}` {_where(pt[0], pt[1], bodies, names, why)}"
                         + (" (rebuilt from the trace)" if v.get("from_trace") else ""))
    return lines


# ---------------------------------------------------------------- App. E.2 report
def _visit_lines(v: dict, named: dict | None = None) -> list[str]:
    lines = []
    dd = v["diff"] or {}
    t = f"{dd['t_sim']:.1f} s control" if dd.get("t_sim") is not None else "? s control"
    ex = f"exit '{v['exit']}'" + (" (on_error path)" if v.get("error_path") else "") if v["exit"] is not None else "no exit (episode ended inside)"
    lines.append(f"what the subgraph did ({t}, {dd.get('wall', 0):.1f} s wall; returned {ex}): {diff_text(dd) if dd else '-'}")
    lines += _safe(output_text, v, named, default=[])
    if v["post"]:
        lines += [f"after: {x}" for x in state_text(v["post"])]
    for r in v["runs"][:8]:
        rd = r["diff"] or {}
        t = f"{rd['t_sim']:.1f} s" if rd.get("t_sim") is not None else "?"
        lines.append(f"  node `{r['node']}` {r['status']} ({t} control): {diff_text(rd) if rd else '-'}")
    fn = v["failed_node"]
    if fn is not None:
        fd = fn["diff"] or {}
        if fn["status"] == "unfinished":
            lines.append(f"node `{fn['node']}` was still running when the episode ended (budget, timeout or crash); "
                         "no post-state was recorded after its start")
        else:
            lines.append(f"node `{fn['node']}` {fn['status']} after {fd.get('wall', 0):.1f} s wall"
                         + (f": {fn['error']}" if fn.get("error") else ""))
    return lines


def _check_text(c: dict, v: dict | None, cpb: dict) -> str:
    s = f"{c['sg']}/{c['name']}" + (f" (eval_error {c['eval_error']})" if c.get("eval_error") else "")
    if c.get("diagnostics"):
        return s + f" {json.dumps(c['diagnostics'], default=str)[:160]}"
    nums = body_numbers(v["post"] if v else None, cpb.get(c["sg"], {}).get(c["name"], []))
    return s + (f" [measured at the exit: {nums}]" if nums else "")


def _case(d: dict, cpb: dict | None = None, prod: dict | None = None, named: dict | None = None) -> dict | None:
    """The visit where the episode first went wrong (root_cause), with the E.2 state numbers and
    what it returned; the node where it finally failed, if later, is listed as the probable
    consequence."""
    cpb = cpb or {}
    prod = prod or {}
    root = d.get("root")
    v = root["v"] if root else None
    bad_cp = [c for c in d["checkpoints"] if c.get("validate", True) and not c["passed"]]
    if v is None:
        v = next((v for v in d["visits"] if v.get("recovery") is None
                  and (v["failed_node"] is not None or v.get("error_path"))), None)
    if v is None and d["visits"]:
        v = next((v for v in reversed(d["visits"]) if v.get("recovery") is None), None)
    node = v["sg"] if v else "-"
    lines = _visit_lines(v, named) if v else []
    if root:
        what = (f"validation {', '.join('`' + x + '`' for x in root['checks'])} failed" if root["kind"] == "validation"
                else f"died inside ({'node `' + root['node'] + '` ' + root['status'] if root.get('node') else 'left through on_error'})")
        lines.insert(0, f"earliest failure in execution order: `{root['sg']}` {what}")
        wr = wrong_hold(d, cpb)
        if wr and wr["sg"] == root["sg"]:
            src = _upstream(root["sg"], prod)
            lines.insert(1, f"detected at `{root['sg']}`, but it acted on {', '.join(wr['held'])}, not {' / '.join(wr['named'])}: "
                            "the error starts upstream" + (f", in {src}" if src else ""))
            for i, x in enumerate(_safe(upstream_evidence, d, root["sg"], prod, named, default=[])):
                lines.insert(2 + i, x)
        en = d.get("error_node")
        if en and (en.rpartition(".")[0] or en) != root["sg"]:
            lines.append(f"later, probably as a consequence: {d['cause'].split(' recovery after ')[-1]}")
        if v is not None and v.get("recovery") is None and root["sg"] in cpb and died_inside(v):
            for name, names in cpb[root["sg"]].items():
                nums = body_numbers(v["post"], names)
                if nums:
                    lines.append(f"`{root['sg']}/{name}` was not evaluated (the subgraph did not exit normally); "
                                 f"at the end of the visit: {nums}")
    if bad_cp:
        lines.append("failed validation: " + "; ".join(
            _check_text(c, next((x for x in d["visits"] if x.get("recovery") is None and _cp_visit(c, x)), None), cpb)
            for c in bad_cp[:4]))
    wh = wrong_hold(d, cpb)
    if wh and not (root and wh["sg"] == root["sg"]):
        lines.append(f"at the exit of `{wh['sg']}` the robot held {', '.join(wh['held'])}, not "
                     f"{' / '.join(wh['named'])} (the bodies `{wh['sg']}`'s checkpoints name)")
    probes = [c for c in d["checkpoints"] if not c.get("validate", True) and v and _cp_visit(c, v)]
    if probes:
        lines.append("probes at that exit: " + "; ".join(
            f"{c['name']}={'pass' if c['passed'] else 'fail'}" + (f" {json.dumps(c['diagnostics'], default=str)[:120]}" if c.get("diagnostics") else "")
            for c in probes[:4]))
    rv = next((x for x in d["visits"] if x.get("recovery") is not None), None)
    if rv is not None:
        rd = rv["diff"] or {}
        lines.append(f"end node `{rv['sg']}` recovery ({', '.join(rv['recovery'])}): {diff_text(rd) if rd else '-'}")
        if rv["post"]:
            lines += [f"after the recovery: {x}" for x in state_text(rv["post"])]
    ed = d["episode_diff"]
    graph = ("graph completed" if d.get("graph_ok") else
             f"graph ended at '{d['end_node']}'" if d.get("end_node") else "graph did not complete")
    lines.append(f"episode: reward {d['reward']} ({graph}), control time {d['control_s']} s; "
                 f"start->end: {diff_text(ed) if ed else '-'}")
    et = _safe(exec_text, d, default="")
    if et:
        lines.append(et)
    return {"env": d["instance"], "node": node, "kind": d["cause"].split(":")[0], "headline": d["cause"], "lines": lines}


def _order(diags: list[dict]) -> list[str]:
    """Subgraphs in execution order (first entry over the episodes, by mean position)."""
    pos: dict[str, list[int]] = defaultdict(list)
    for d in diags:
        seen = []
        for v in d["visits"]:
            if v.get("recovery") is None and v["sg"] not in seen:
                seen.append(v["sg"])
        for i, sg in enumerate(seen):
            pos[sg].append(i)
    return sorted(pos, key=lambda k: (sum(pos[k]) / len(pos[k]), k))


def _upstream(sg: str, prod: dict) -> str:
    p = prod.get(sg) or {}
    return ", ".join(f"`{' / '.join(srcs)}` (gives `{sg}` its `{name}`)" for name, srcs in p.items())


def _producer_counts(valid: list[dict], sg: str, prod: dict) -> str:
    """'`target_sg` returned `target_obb` nearest tomato_sauce in 16, alphabet_soup in 13 of the
    29 environments': where the producers of `sg`'s inputs put them, over all environments."""
    parts = []
    for inp, srcs in (prod.get(sg) or {}).items():
        for p in srcs:
            near: Counter = Counter()
            for d in valid:
                pv = [v for v in d["visits"] if v["sg"] == p and v.get("outputs") and inp in v["outputs"]]
                pt = _point(pv[-1]["outputs"][inp]) if pv else None
                loc = locate(pt[0], pv[-1]["post"].get("bodies", {}), pt[1]) if pt and pv[-1].get("post") else []
                if loc:
                    near[loc[0][1]] += 1
            if near:
                parts.append(f"`{p}` returned `{inp}` nearest " + ", ".join(f"{b} in {m}" for b, m in near.most_common())
                             + f" of the {sum(near.values())} environments that recorded it")
    return "; ".join(parts)


def _wrong_output_lines(valid: list[dict], named: dict | None) -> list[str]:
    """Producer outputs on a body other than the one the subgraph names, counted over all valid
    environments (also those that still succeeded), with whether the subgraph's own validate=True
    checkpoints passed there (a size-only check cannot tell two same-sized bodies apart)."""
    groups: dict[tuple, list] = defaultdict(list)
    for d in valid:
        w = wrong_output(d, named)
        if w:
            groups[(w["sg"], w["out"], " / ".join(w["named"]), w["why"])].append((d, w))
    out = []
    for (sg, o, nm, why), pairs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        near = Counter(w["nearest"] for _, w in pairs)
        cps = sum(1 for d, w in pairs
                  if (mine := [c for c in d["checkpoints"] if c.get("validate", True) and _cp_visit(c, w["visit"])])
                  and all(c["passed"] for c in mine))
        succ = sum(bool(d["success"]) for d, _ in pairs)
        out.append(f"- in {len(pairs)} of the {len(valid)} environments `{sg}` returned `{o}` on "
                   + ", ".join(f"{b} ({m}x)" for b, m in near.most_common())
                   + f", median {_median([w['d_near'] for _, w in pairs]) * 100:.1f} cm from that body's AABB centre, not on {nm} "
                   f"({why}; median {_median([w['d_named'] for _, w in pairs]) * 100:.1f} cm away)"
                   + (f"; `{sg}`'s validate=True checkpoints passed in {cps} of them, so they do not tell these bodies apart"
                      if cps else "")
                   + (f"; {succ} of them still counted as task successes" if succ else "")
                   + f". Everything downstream acts on what `{sg}` returns: revise how `{sg}` selects the object first.")
    return out


def _time_line(stats: dict) -> str:
    """§5.6 cycle-time signal (cycle="exec"): where the warm execution time goes (per subgraph,
    its mean execution time minus its first-call model loads)."""
    sc = stats.get("sg_calls") or {}
    se = {k: max(0.0, v - (sc.get(k) or {}).get("cold_s", 0.0))
          for k, v in (stats.get("sg_exec_s") or {}).items() if not k.endswith(".recovery")}
    if not se:
        return ""
    sg, t = max(se.items(), key=lambda kv: kv[1])
    ct = _calls_text(sc.get(sg))
    return (f"- the cycle time is the warm execution time (median {stats.get('median_exec_warm_s') or 0:.1f} s per episode; "
            "warm mean per subgraph " + ", ".join(f"`{k}` {x:.1f} s" for k, x in se.items())
            + f"): `{sg}` takes the most ({t:.1f} s per episode" + (f"; {ct}" if ct else "") + "); fewer VLM requests, "
            "a cheaper perception path, reusing perception results across subgraphs and less IK / motion planning "
            "shorten it (paper §5.6) without lowering the success rate.")


def signal(stats: dict, diags: list[dict], rows: list[dict], cpb: dict | None = None,
           prod: dict | None = None, named: dict | None = None) -> list[str]:
    """Templated from the numbers above (not inferred), App. E.2 style: one line per node where
    episodes FIRST went wrong, in execution order (later failures marked as probable
    consequences). An episode whose first failed check is at X while the robot held a body X's
    checkpoints do not name was detected at X but went wrong upstream (X acts on what its inputs
    point at): it gets its own line naming the subgraphs that produce X's inputs. Then other
    wrong-object contacts, successes reached only through a failure end node's recovery, unheld
    object motion, and where time goes."""
    cpb = cpb or {}
    prod = prod or {}
    out = []
    valid = [d for d in diags if not d["invalid"]]
    gfail = [d for d in valid if graph_failed(d)]
    order = _order(valid)
    roots: dict[str, list[dict]] = defaultdict(list)
    upstream: dict[str, list[tuple[dict, dict]]] = defaultdict(list)   # detected at sg, wrong object held there
    for d in gfail:
        if d.get("root"):
            w = wrong_hold(d, cpb)
            if w and w["sg"] == d["root"]["sg"]:
                upstream[w["sg"]].append((d, w))
            else:
                roots[d["root"]["sg"]].append(d)
    for sg in sorted(set(roots) | set(upstream), key=lambda k: order.index(k) if k in order else len(order)):
        if upstream.get(sg):
            pairs = upstream[sg]
            held = Counter(", ".join(w["held"]) for _, w in pairs)
            nm = " / ".join(pairs[0][1]["named"])
            src = _upstream(sg, prod)
            pc = _safe(_producer_counts, valid, sg, prod, default="")
            out.append(f"- in {len(pairs)} of the {len(gfail)} failing environments the failure is first detected at `{sg}`, but "
                       f"the robot held " + ", ".join(f"{h} ({m}x)" for h, m in held.most_common())
                       + f" there, not {nm} (the bodies `{sg}`'s checkpoints name): `{sg}` acted on the object its inputs "
                       f"pointed at, so the error starts upstream"
                       + (f", in {src}" + (f" [{pc}]" if pc else "") + "; revise how that subgraph selects the object first" if src
                          else "; revise how the object it acts on is selected first")
                       + (f" (the later failures in those environments, "
                          + ", ".join(f"`{k}` in {m}" for k, m in Counter(
                              (d["error_node"].rpartition(".")[0] or d["error_node"]) for d, _ in pairs
                              if d.get("error_node") and (d["error_node"].rpartition(".")[0] or d["error_node"]) != sg).most_common())
                          + ", are consequences)" if any(d.get("error_node") and (d["error_node"].rpartition(".")[0] or d["error_node"]) != sg
                                                         for d, _ in pairs) else "")
                       + ".")
        if not roots.get(sg):
            continue
        ds = roots[sg]
        why = Counter()
        for d in ds:
            r = d["root"]
            if r["kind"] == "validation":
                why.update(f"validation `{x}` failed" for x in r["checks"])
            else:
                why[f"node `{r['node']}` {r['status']}" if r.get("node") else "left through on_error"] += 1
        down = Counter((d["error_node"].rpartition(".")[0] or d["error_node"]) for d in ds
                       if d.get("error_node") and (d["error_node"].rpartition(".")[0] or d["error_node"]) != sg)
        line = (f"- `{sg}` is where {len(ds)} of the {len(gfail)} failing environments first go wrong "
                f"({', '.join(f'{k} in {m}' for k, m in why.most_common())})")
        if down:
            line += ("; the later failures in those environments ("
                     + ", ".join(f"`{k}` in {m}" for k, m in down.most_common())
                     + ") are probably consequences, so revise `" + sg + "` first")
        else:
            line += f"; revise what `{sg}` computes or how it moves so it completes and its postcondition holds"
        via = sum(bool(d["success"]) for d in ds)
        if via:
            line += f" ({via} of these still counted as task successes, see below)"
        out.append(line + ".")
    out += _safe(_wrong_output_lines, valid, named, default=[])
    wh = Counter()   # wrong-object holds that are not already the root line above
    for d in gfail:
        w = wrong_hold(d, cpb)
        if w and not (d.get("root") and w["sg"] == d["root"]["sg"]):
            wh[(w["sg"], ", ".join(w["held"]), " / ".join(w["named"]))] += 1
    for (sg, held, named), m in wh.most_common(3):
        out.append(f"- in {m} of the {len(gfail)} failing environments, the robot held {held} at the exit "
                   f"of `{sg}`, not {named} (the bodies `{sg}`'s checkpoints name): it handled another object, so the error "
                   f"is upstream of `{sg}`'s motion (which object it was sent to).")
    via = [d for d in valid if d["success"] and d.get("graph_ok") is False]
    if via:
        after = Counter((d["error_node"] or "?") for d in via)
        ends = Counter(d.get("end_node") or "?" for d in via)
        ex = next((d for d in via if any(v.get("recovery") is not None for v in d["visits"])), None)
        rv = next((v for v in ex["visits"] if v.get("recovery") is not None), None) if ex else None
        out.append(f"- {len(via)} of the {stats['successes']} task successes were reached only through the recovery of end node "
                   + ", ".join(f"`{k}`" for k in ends) + " after "
                   + ", ".join(f"`{k}` failed ({m}x)" for k, m in after.most_common())
                   + ": the graph did not complete there; the task predicate became true during the recovery"
                   + (f" (env {ex['instance']}: {diff_text(rv['diff'])})" if rv and rv.get("diff") else "")
                   + ". Make the graph complete in these environments instead of relying on the recovery.")
    unheld = sum(c.get("moved_unheld", 0) + c.get("lowered_unheld", 0) + c.get("lifted_unheld", 0)
                 for k, c in stats["subgraphs"].items() if not k.endswith(".recovery"))
    if unheld:
        out.append(f"- {unheld} subgraph visit(s) moved an object the robot was not holding (knocked over, dropped or pushed); "
                   "revise the approach / release motion of those subgraphs.")
    if stats.get("cycle") == "exec":
        tl = _safe(_time_line, stats, default="")
        if tl:
            out.append(tl)
    elif not out and stats["sg_control_s"]:
        sg, t = max(((k, v) for k, v in stats["sg_control_s"].items() if not k.endswith(".recovery")),
                    key=lambda kv: kv[1], default=(None, 0))
        if sg:
            out.append(f"- no dominant node-level failure; `{sg}` takes the most control time ({t:.1f} s per episode): "
                       "reduce cycle time there without lowering the success rate.")
    return out


LEFT_UNVALIDATED = "(left on_error / unfinished)"


def died_inside(v: dict) -> bool:
    """The visit entered its subgraph and did not leave it through a normal exit: it left through
    on_error, a node was still running when the episode ended, or a node raised with no on_error
    (the executor re-raises, so no sg_exit row is written: an open visit with a failed node)."""
    if v.get("recovery") is not None:
        return False
    return bool(v.get("error_path") or v.get("unfinished") or (v.get("open") and v.get("failed_node") is not None))


def _graph_for(diags: list[dict], graph: Path | None) -> Path | None:
    if graph is not None:
        return Path(graph)
    g = next((d.get("graph") for d in diags if d.get("graph")), None)
    return Path(g) if g else None


def validation_episodes(valid: list[dict], sidecars: dict[str, dict] | None = None) -> list[dict]:
    """Per valid episode, the validate=True checks for feedback.node_validation.

    The executor evaluates validate=True checkpoints only on a normal subgraph exit, so a subgraph
    entered and then died inside (died_inside) leaves no row; for a subgraph with a postcondition
    that is a failed validation, not "not reached": add a synthetic failed check (flagged
    `synthetic`, so the report can say it was never evaluated). The validated subgraphs come from
    the rehearsed graph's checkpoints/ sidecars (a subgraph that never exits normally never emits
    a row), unioned with the subgraphs whose validate=True rows were observed."""
    eps = [{"id": d["instance"], "checks": [{"node": c["sg"], "name": c["name"], "passed": c["passed"],
                                             "validate": c.get("validate", True)} for c in d["checkpoints"]]} for d in valid]
    validated = {sg for sg, m in (sidecars or {}).items() if any(c.get("validate", True) for c in m.values())}
    validated |= {c["node"] for e in eps for c in e["checks"] if c["validate"]}
    for e, d in zip(eps, valid):
        for v in d["visits"]:
            if v["sg"] in validated and died_inside(v):
                e["checks"].append({"node": v["sg"], "name": LEFT_UNVALIDATED, "passed": False, "validate": True,
                                    "synthetic": True})
    return eps


def _uncovered_text(stats: dict) -> str:
    """Warning for tools whose first-call load timing() could neither rule out nor measure."""
    unc = stats.get("cold_uncovered") or {}
    if not unc:
        return ""
    return ("Not covered by the warm-up and called once per episode, so a first-call load would stay in the "
            "warm execution time: " + ", ".join(f"`{t}` ({k}/{stats['episodes']})" for t, k in
                                                  sorted(unc.items(), key=lambda x: (-x[1], x[0]))) + ". ")


def exec_summary(stats: dict) -> str:
    """The execution-time sentence of the metrics paragraph, naming the cycle metric in use."""
    if not stats.get("exec_known"):
        return (" Cycle metric used for acceptance: " + ("warm execution time" if stats.get("cycle") == "exec"
                                                          else "control time") + " (no execution timing recorded).")
    n = stats["episodes"]
    ap = stats.get("exec_approx") or 0
    hosts = ", ".join(f"{h} {m}" for h, m in (stats.get("hosts") or Counter()).most_common() if h != "?")

    def f(x):
        return "n/a" if x is None else f"{x:.1f}"
    return (f" Execution time per episode (paper §5.2: control time plus the compute between the start and the final "
            f"snapshot, physics stepping excluded): median {f(stats['median_exec_s'])} s, of which first-call model loads "
            f"{f(stats['median_cold_s'])} s, warm {f(stats['median_exec_warm_s'])} s (means {f(stats['mean_exec_s'])} / "
            f"{f(stats['mean_cold_s'])} / {f(stats['mean_exec_warm_s'])} s; tool models warmed up before the start in "
            f"{stats.get('warmed_up', 0)}/{n}"
            + (f"; approx in {ap} recorded without physics timing" if ap else "") + (f"; hosts {hosts}" if hosts else "")
            + "). " + _uncovered_text(stats) + "Cycle metric used for acceptance: "
            + ("warm execution time (exec_warm_s)." if stats.get("cycle") == "exec" else "control time."))


def report(stats: dict, diags: list[dict], title: str, iteration: int = 0, graph: Path | None = None) -> str:
    valid = [d for d in diags if not d["invalid"]]
    n = stats["episodes"]
    graph = _graph_for(diags, graph)
    side = checkpoint_sidecars(graph)
    cpb = checkpoint_bodies(graph)
    prod = input_producers(graph)
    named = _safe(output_named, graph, cpb, prod, default={})
    cycle = stats.get("cycle", "control")
    eps = validation_episodes(valid, side)
    order = _order(valid) + [k for k in stats["subgraphs"] if k not in _order(valid)]
    rows = F.node_validation(eps, order)
    rat = checkpoint_rationales(graph)
    vt: dict[str, dict] = defaultdict(dict)
    for d in valid:
        for c in d["checkpoints"]:
            if c.get("validate", True):
                vt[c["sg"]][c["name"]] = rat.get(c["name"], c["name"])
    for r in rows:  # a validated subgraph that emitted no rows: what its sidecar says it checks
        if r["node"] not in vt:
            m = {k: c["rationale"] or k for k, c in side.get(r["node"], {}).items() if c.get("validate", True)}
            if m:
                vt[r["node"]] = m
    vtext = {sg: " ".join(f"`{k}`: {v[:160]}." for k, v in m.items()) for sg, m in vt.items()}
    fb = {sg: " ".join(x for x in (_sg_feedback(c, stats["sg_control_s"].get(sg)), _safe(_sg_time, stats, sg, default=""),
                                   _safe(output_summary, valid, sg, named, default="")) if x)
          for sg, c in stats["subgraphs"].items()}
    sr = stats["successes"] / n if n else 0.0
    via = stats["successes_via_recovery"]
    extra = (f"Task successes {stats['successes']}/{n}"
             + (f" ({stats['successes_completed']} with the graph completing at a success end node, {via} only through a "
                f"failure end node's recovery after a node failed)" if via else "")
             + f"; graph completed in {stats['graph_completed']}/{n}. "
             + ("Cycle time (warm execution time of successful episodes) " if cycle == "exec" else
                "Cycle time (control time of successful episodes) ") + f"{stats['mean_cycle_s']} s"
             + ((f" ({stats['mean_cycle_completed_s']} s over the completed ones)" if stats["mean_cycle_completed_s"] is not None
                 else " (no success completed the graph)") if via else "")
             + f"; mean control time over all episodes {stats['mean_control_s']} s."
             + (f" {stats['invalid']} episode(s) excluded ("
                + ("; ".join(f"{k}: {v}" for k, v in stats["invalid_causes"].most_common()) if stats.get("invalid_causes")
                   else "no result, timed out before the graph started, or the runtime VLM hit the session limit")
                + ")." if stats["invalid"] else "")
             + _safe(exec_summary, stats, default=""))
    cases = F.pick_cases([c for c in (_case(d, cpb, prod, named) for d in valid if graph_failed(d)) if c])
    statics = any(x in STATIC for d in valid for v in d["visits"] for s in (v["pre"], v["post"]) if s
                  for p in s.get("contacts", []) for x in p)
    notes = ["State notation: positions in m in the robot-base frame; gripper_open_fraction 0 = closed, 1 = open; contacts are "
             "the simulator's contact pairs at owner level (robot<k>.finger/hand/link, object"
             + (", table" if statics else "; no support surface (table/floor) is registered in this simulator, so resting on "
                "it shows as no contact") + "); a node's difference is its post-state minus its pre-state; `unheld` = no "
             "robot contact before or after. Validation k/N: environments where the subgraph's validate=True checkpoints "
             "held, over all N; `evaluated` = its exit was reached and the checkpoints were evaluated, `died inside` = it "
             "was entered but never exited normally (checkpoints not evaluated, counted as failed), `not reached` = never "
             "entered. `<end>.recovery` rows are the recovery actions of an end node, not a subgraph. A failing environment "
             "is one where the task failed, or succeeded only through a failure end node's recovery."]
    outcome = (f"the graph completed in {stats['graph_completed']} of {n} environments"
               + (f"; {via} of the {stats['successes']} task successes came only through a failure end node's recovery"
                  if via else ""))
    return F.render(title=title, iteration=iteration, n=n, terminal_name="success rate", terminal=sr, extra_metrics=extra,
                    rows=rows, validation_text=vtext, node_feedback=fb, causes=stats["causes"], cases=cases,
                    signal=signal(stats, diags, rows, cpb, prod, named), notes=notes, outcome=outcome)


def episode_dirs(rdir: Path) -> list[Path]:
    rdir = Path(rdir)
    if (rdir / "rehearsal.jsonl").exists() or (rdir / "gap_run.log").exists():
        return [rdir]
    return sorted((d for d in rdir.glob("ep*") if d.is_dir()), key=lambda p: (len(p.name), p.name))


def analyze(rdir: str | Path, title: str = "Rehearsal report", iteration: int = 0,
            graph: str | Path | None = None, cycle: str = "control") -> tuple[dict, list[dict], str]:
    """cycle: "control" (control seconds, the default) or "exec" (warm execution time, §5.2)
    as stats["results"][i]["cycle_time"]; both are in every result row and in the report."""
    cycle_key(cycle)
    diags = [diagnose(load_episode(d)) for d in episode_dirs(Path(rdir))]
    stats = aggregate(diags, cycle)
    return stats, diags, report(stats, diags, title, iteration, Path(graph) if graph else None)


def jsonable(stats: dict) -> dict:
    return json.loads(json.dumps(stats, default=lambda o: dict(o) if isinstance(o, Counter) else str(o)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rdir", help="a rehearsal dir of ep*/ episodes, or one episode dir")
    ap.add_argument("--out")
    ap.add_argument("--graph", help="the graph that was rehearsed (for checkpoint rationales)")
    ap.add_argument("--cycle-time", choices=CYCLES, default="control",
                    help="cycle time metric: control seconds (default) or warm execution time (paper §5.2)")
    a = ap.parse_args()
    st, dg, md = analyze(a.rdir, graph=a.graph, cycle=a.cycle_time)
    if a.out:
        Path(a.out).write_text(md)
    else:
        print(md)
    print(json.dumps(jsonable({k: v for k, v in st.items() if k != "results"}), indent=1)[:3000])
