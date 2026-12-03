"""Opt-in model warm-up before the measured part of an episode.

Paper (arXiv 2607.05369) §5.2: "We warm up the cuTAMP cache before measuring the
execution time."  Each ``gap run`` boots fresh tool-bundle subprocesses, and every model
loads lazily on its first call (Grounding DINO, SAM3, the cuRobo MotionPlanner and its
kernels, the connector's in-process cuRobo planner).  Without a warm-up those loads
(median ~107 s per episode in our runs) land inside the first perception and motion
nodes and are counted as execution time.

:func:`run` makes one throw-away call per *recipe* (not per bundle), through the tool
registry directly (no ``ctx.tool``: no guard counters, no trace, no skill-level caches
such as the perceiving-objects cache).  :func:`gap.runtime.execute.execute` runs it
between bundle boot and the rehearsal recorder's ``start`` snap when
``$GAP_WARMUP=1``, so the recorder's start->final window excludes it.

What is warmed (each only when its bundle is booted and its tool is registered):

* ``grounding-dino.detect``, ``sam3.segment_box``, ``geometry.mask_to_world_points``,
  ``geometry.filter_and_compute_obb``;
* the curobo bundle's planner caches.  It keeps one cached planner per *parameter key*,
  so a recipe only helps when it hits the key the graph uses:
  ``curobo.plan_directed_linear`` (directed planner, the skills' straight-down descend);
  ``curobo.plan_to_pose`` (pose planner, self-collision only: the transport skill's
  fallback, ``tcp_offset`` = hand->TCP 0.1029 m, no world); ``curobo.plan_to_grasp_poses``
  (pose planner with a mesh-collision cache, 128 IK seeds, goalset 32: the grasp skill's
  collision-aware fallback).  These two are gated by ``tool_names`` (the tools the graph
  references, :func:`referenced_tools`) when it is given; with ``tool_names=None`` both
  are warmed whenever the curobo bundle is booted;
* the connector's in-process cuRobo (``robot.go_to_pose_cartesian`` -> ``ik.plan_linear``,
  ``robot.solve_ik``).

Other ``curobo.*`` tools the graph references (``solve_ik``, ``batch_grasp_feasibility``,
``plan_with_grasped_object``, ...) have no recipe and are logged as not warmed; their
first-call load is left to the cold residual of ``gap_alpha.snapshots.timing``.

Nothing here moves the robot: the motion recipes only plan (no ``execute_trajectory``).
The connector's ``control_steps`` are compared before and after, and a change is logged
as an error.  Every failure is logged and skipped; the warm-up never stops an episode.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENV_VAR = "GAP_WARMUP"
#: ``$GAP_WARMUP_IK=0`` skips the connector's in-process cuRobo planners.
IK_ENV_VAR = "GAP_WARMUP_IK"
#: Franka panda_hand -> fingertip centre along the hand's local +z (the skills' HAND_TO_TCP_Z_M).
HAND_TO_TCP_Z_M = 0.1029
#: Tools whose cache :func:`_recipes` can warm only when the graph references them (or always,
#: with ``tool_names=None``).
GATED = ("curobo.plan_to_pose", "curobo.plan_to_grasp_poses")
_TOOL_RE = re.compile(r"""["']([a-z][a-z0-9_-]*\.[a-z_][a-z0-9_]*)["']""")


def referenced_tools(graph: str | Path | None) -> set[str] | None:
    """Tool names a workflow directory references: every ``"ns.name"`` string literal in its
    ``workflow.json`` and in its ``*.py`` scripts (the generated graphs copy their skill scripts
    into ``scripts/``).  A superset is fine: it only gates the recipes in :data:`GATED`.
    ``None`` when ``graph`` is not a readable directory (the caller then warms everything)."""
    try:
        if graph is None:
            return None
        root = Path(graph)
        if root.is_file():
            root = root.parent
        if not root.is_dir():
            return None
        names: set[str] = set()
        files = [root / "workflow.json"] + [p for p in root.rglob("*.py") if "__pycache__" not in p.parts]
        for f in files:
            try:
                names.update(_TOOL_RE.findall(f.read_text(errors="replace")))
            except OSError:
                continue
        return names
    except Exception as exc:  # noqa: BLE001
        logger.warning("[warmup] cannot scan %s for tool names: %s", graph, exc)
        return None


def enabled() -> bool:
    return os.environ.get(ENV_VAR, "").strip() == "1"


def _latency(connector: Any) -> dict:
    fn = getattr(connector, "get_latency_info", None)
    if fn is None:
        return {}
    try:
        return dict(fn() or {})
    except Exception:  # noqa: BLE001
        return {}


def _pick_camera(obs: Any) -> dict | None:
    cams = (obs or {}).get("cameras") or []
    if isinstance(cams, dict):
        cams = list(cams.values())
    cams = [c for c in cams if isinstance(c, dict) and c.get("rgb") is not None]
    if not cams:
        return None
    return next((c for c in cams if "agentview" in str(c.get("name", ""))), cams[0])


def _lowered(pose: dict, dz: float) -> dict:
    p = pose["position"]
    return {"position": {"x": float(p["x"]), "y": float(p["y"]), "z": float(p["z"]) - dz},
            "rotation": dict(pose["rotation"])}


def _tcp_lowered(hand: dict, dz: float) -> dict:
    """The fingertip (TCP) pose of a panda_hand pose, ``dz`` below it: hand position +
    HAND_TO_TCP_Z_M along the hand's local +z, then -dz in world z."""
    p, q = hand["position"], hand["rotation"]
    w, qx, qy, qz = (float(q[k]) for k in ("w", "x", "y", "z"))
    ax, ay, az = 2.0 * (qx * qz + w * qy), 2.0 * (qy * qz - w * qx), 1.0 - 2.0 * (qx * qx + qy * qy)
    return {"position": {"x": float(p["x"]) + HAND_TO_TCP_Z_M * ax, "y": float(p["y"]) + HAND_TO_TCP_Z_M * ay,
                         "z": float(p["z"]) + HAND_TO_TCP_Z_M * az - dz},
            "rotation": dict(q)}


def _far_box_world() -> dict:
    """A one-mesh collision world (4 cm cube 2 m away from the robot base, out of reach) so the
    grasp planner is built with its mesh-collision cache, as with the graph's real world."""
    import numpy as np

    h = 0.02
    v = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)], dtype=np.float32)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int32)
    return {"meshes": [{"name": "gap_warmup_box", "vertices": v, "faces": f,
                        "pose": {"position": {"x": 2.0, "y": 2.0, "z": 2.0},
                                 "rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}}]}


def _recipes(tool_registry: Any, connector: Any, bundles: set[str], obs: Any,
             tool_names: set[str] | None = None) -> list[tuple[str, Callable[[], Any]]]:
    """(label, thunk) per warm-up call, for the booted bundles whose tool is registered.
    ``tool_names`` (the graph's referenced tools) gates the :data:`GATED` recipes; None warms them."""
    import numpy as np

    def has(name: str) -> bool:
        try:
            return name in tool_registry and (name not in GATED or tool_names is None or name in tool_names)
        except Exception:  # noqa: BLE001
            return False

    def call(name: str, **kw: Any) -> Callable[[], Any]:
        return lambda: tool_registry.invoke(name, None, **kw)

    out: list[tuple[str, Callable[[], Any]]] = []
    cam = _pick_camera(obs)
    arm = ((obs or {}).get("arms") or [None])[0] or {}
    if cam is not None:
        rgb = np.asarray(cam["rgb"])
        h, w = rgb.shape[:2]
        box = {"x1": 0.4 * w, "y1": 0.4 * h, "x2": 0.6 * w, "y2": 0.6 * h}
        if "grounding-dino" in bundles and has("grounding-dino.detect"):
            out.append(("grounding-dino.detect", call("grounding-dino.detect", image=rgb, query="object.")))
        if "sam3" in bundles and has("sam3.segment_box"):
            out.append(("sam3.segment_box", call("sam3.segment_box", image=rgb, box=box)))
        if ("geometry" in bundles and has("geometry.mask_to_world_points")
                and all(cam.get(k) is not None for k in ("depth", "intrinsics", "pose"))):
            mask = np.zeros(np.asarray(cam["depth"]).shape[:2], dtype=np.uint8)
            mask[int(0.4 * h):int(0.6 * h), int(0.4 * w):int(0.6 * w)] = 255
            out.append(("geometry.mask_to_world_points",
                        call("geometry.mask_to_world_points", mask=mask, depth=cam["depth"],
                             intrinsics=cam["intrinsics"], camera_pose=cam["pose"])))
    if "geometry" in bundles and has("geometry.filter_and_compute_obb"):
        pts = (np.random.default_rng(0).normal(size=(2000, 3)) * 0.02 + [0.6, 0.0, 0.05]).astype(np.float32)
        out.append(("geometry.filter_and_compute_obb", call("geometry.filter_and_compute_obb", points={"points": pts})))
    js = arm.get("joint_state")
    if "curobo" in bundles and js is not None and has("curobo.plan_directed_linear"):
        # The skills' straight-down descend config (grasp/transport _descend_linear).
        out.append(("curobo.plan_directed_linear",
                    call("curobo.plan_directed_linear", start_joint_position=js, endpoint_mode="DISTANCE",
                         explicit_direction={"x": 0.0, "y": 0.0, "z": -1.0}, distance=0.02,
                         allowed_axes=["Z"], orientation_mode="LOCK")))
    hand = arm.get("ee_pose")
    if "curobo" in bundles and js is not None and hand is not None:
        # The pose-planner cache is keyed by (robot, with_collision, mesh_cache, thresholds,
        # num_ik_seeds, use_cuda_graph, max_goalset), so each recipe repeats its graph call's
        # parameters; max_attempts (not in the key) is 1 to keep the throw-away plan short.
        tgt = _tcp_lowered(hand, 0.02)
        if has("curobo.plan_to_pose"):
            # transporting-objects transport_descend_linear._cartesian fallback: TCP target,
            # tcp_offset = hand->TCP, no world_config (self-collision-only planner).
            out.append(("curobo.plan_to_pose",
                        call("curobo.plan_to_pose", target_pose=tgt, start_joint_position=js,
                             tcp_offset={"x": 0.0, "y": 0.0, "z": HAND_TO_TCP_Z_M}, max_attempts=1)))
        if has("curobo.plan_to_grasp_poses"):
            # grasp_descend_linear._planner_grasp: world collision on (mesh cache 32 for a world
            # of <= 28 meshes), 128 IK seeds, no CUDA graph, goalset capacity 32.
            out.append(("curobo.plan_to_grasp_poses",
                        call("curobo.plan_to_grasp_poses", world_config=_far_box_world(),
                             start_joint_position=js, grasp_poses=[tgt], grasp_pose_is_fingertip=True,
                             use_world_collision=True, use_cuda_graph=False,
                             robot_collision_sphere_buffer=-0.01, collision_activation_distance=0.005,
                             ignore_obstacle_names=["target"], use_grasp_approach=False,
                             num_ik_seeds=128, max_attempts=1)))
    # The connector's in-process cuRobo (robot.go_to_pose_cartesian -> ik.plan_linear, directed
    # planner; robot.solve_ik and the plan_linear fallback -> plan_to_pose, pose planner). Only
    # when the graph plans motions at all (curobo bundle booted). Plans only, never executes.
    ee = arm.get("ee_pose")
    if "curobo" in bundles and ee is not None and os.environ.get(IK_ENV_VAR, "1") != "0":
        try:  # the lazy property builds the backend and may raise (no cuRobo, 6-DOF arm)
            ik = getattr(connector, "ik", None) if connector is not None else None
        except Exception as exc:  # noqa: BLE001
            logger.warning("[warmup] connector.ik unavailable: %s", exc)
            ik = None
        if ik is not None and callable(getattr(ik, "plan_linear", None)):
            seed = js.get("positions") if isinstance(js, dict) else None
            seed = [float(x) for x in seed] if seed is not None else None
            out.append(("robot.go_to_pose_cartesian[plan_linear]",
                        lambda: ik.plan_linear(ee, _lowered(ee, 0.02), arm_id=0, seed_joints=seed)))
        if has("robot.solve_ik"):
            out.append(("robot.solve_ik", call("robot.solve_ik", pose=_lowered(ee, 0.02))))
    return out


def run(tool_registry: Any, connector: Any, bundles: Iterable[str] | None, *,
        graph: str | Path | None = None, tool_names: Iterable[str] | None = None) -> dict[str, float]:
    """Run every recipe of :func:`_recipes` for the booted bundles (and the connector's
    in-process planners); return ``{label: seconds}`` for the calls that ran (failed ones too,
    with their time).

    ``tool_names`` (or, when it is None, :func:`referenced_tools` of ``graph``) are the tools
    the graph references: they gate the :data:`GATED` recipes, and referenced ``curobo.*``
    tools without a recipe are logged.  Neither given: every recipe runs.

    Logs ``[warmup] <tool> X.XX s`` per call and a total.  Never raises.
    """
    times: dict[str, float] = {}
    t_all = time.perf_counter()
    try:
        booted = set(bundles or ())
        names: set[str] | None = None
        try:
            names = set(tool_names) if tool_names is not None else referenced_tools(graph)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[warmup] bad tool_names: %s", exc)
        before = _latency(connector).get("control_steps")
        obs = None
        try:
            if "robot.get_observation" in tool_registry:
                obs = tool_registry.invoke("robot.get_observation", None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[warmup] robot.get_observation failed: %s", exc)
        try:
            recipes = _recipes(tool_registry, connector, booted, obs, names)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[warmup] cannot build the warm-up calls: %s", exc)
            recipes = []
        if names is not None and "curobo" in booted:
            labels = {lab for lab, _ in recipes}
            cold = sorted(n for n in names if n.startswith("curobo.") and n not in labels)
            if cold:
                logger.info("[warmup] not warmed (no recipe, or its inputs missing): %s; their first "
                            "call loads inside the measured window", ", ".join(cold))
        for label, thunk in recipes:
            t = time.perf_counter()
            try:
                thunk()
                times[label] = round(time.perf_counter() - t, 3)
                logger.info("[warmup] %s %.2f s", label, times[label])
            except Exception as exc:  # noqa: BLE001
                times[label] = round(time.perf_counter() - t, 3)
                logger.warning("[warmup] %s failed after %.2f s: %s: %s", label, times[label],
                               type(exc).__name__, str(exc)[:300])
        after = _latency(connector).get("control_steps")
        if before != after:
            logger.error("[warmup] control_steps changed during the warm-up (%s -> %s): the warm-up "
                         "moved the robot and the episode's control time is off", before, after)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[warmup] aborted: %s", exc, exc_info=True)
    logger.info("[warmup] total %.2f s (%d calls; bundles: %s)", time.perf_counter() - t_all, len(times),
                ", ".join(sorted(set(bundles or ()))) or "none")
    return times


__all__ = ["ENV_VAR", "GATED", "HAND_TO_TCP_Z_M", "IK_ENV_VAR", "enabled", "referenced_tools", "run"]
