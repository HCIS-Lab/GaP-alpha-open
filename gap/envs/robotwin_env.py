"""RoboTwin (SAPIEN, bimanual) backend for gap — out-of-process bridge.

RoboTwin pins its own stack (python 3.10, torch 2.4, sapien 3, its own
cuRobo build) that cannot share gap's venv, so the simulator runs in
RoboTwin's interpreter as :mod:`gap.envs.robotwin_server` and this module
is the thin client: :class:`RoboTwinEnv` speaks the env surface the
connector expects, :class:`RoboTwinConnector` routes motion to RoboTwin's
own (table-aware cuRobo) planner instead of gap's Franka IK backends and
registers the embodiment-description tools (``robot.describe_*``,
``robot.grasp_frame``, ``robot.wait_steps``, ``sim.get_object_pose``) that
the arm-agnostic open-robot-skills bundles ask for.

Usage::

    gap run <graph> --sim robotwin_packing/0
    conn = gap.connector.sim("robotwin", task="robotwin_packing/0")

Suite ``robotwin_<task>`` selects the RoboTwin task module (``packing``
for the WBCD-2026 challenge); the task id offsets the evaluation seed
(``100000 + id``, the WBCD eval's first seed block).

Configuration (env vars):

- ``GAP_ROBOTWIN_ROOT`` — RoboTwin checkout (default ``../RoboTwin`` next to
  the graph-as-policy checkout).
- ``GAP_ROBOTWIN_PYTHON`` — RoboTwin interpreter (default
  ``../envs/robotwin/bin/python``).
- ``GAP_ROBOTWIN_TASK_CONFIG`` — task_config yml name (default ``wbcd``).
- ``GAP_ROBOTWIN_HEAD_CAMERA`` — override the head camera type
  (e.g. ``Large_D435`` for 640x480 perception).
- ``GAP_ROBOTWIN_EXPERT_CHECK=1`` — skip seeds RoboTwin's scripted expert
  cannot solve (the WBCD eval protocol; slower resets).
- ``GAP_ROBOTWIN_LOG`` — server log path (default: a temp file).
- ``GAP_ROBOTWIN_SIM_STEP_BUDGET`` — sim steps (1/250 s) of robot motion per
  episode (default 100000 ≈ the eval ``step_lim`` of 2000 actions for
  ``packing`` × ~50 sim steps per action). Once spent, every further
  motion / observation request raises, so the graph runs out and the run
  reports the final ``check_success``.
- ``GAP_ROBOTWIN_EPISODE_WALL_S`` — wall-clock backstop per episode (default
  1800 s) that ends the episode the same way.

Arms: arm 0 = ``left`` (x < 0), arm 1 = ``right`` (x > 0). Tools that omit
``arm_id`` act on the *active* arm: a motion without ``arm_id`` while the
active hand is empty picks the arm whose base is nearest the target in x
(the side that can reach it); a hand that is holding something stays
active until it opens.
"""

from __future__ import annotations

import logging
import math
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from gap_core.errors import ToolError
from gap_core.tools import ToolRegistry
from gap_core.types import make_pose

from gap.connector.sim import SimConnector
from gap.envs.registry import EnvConfig

logger = logging.getLogger(__name__)

_ARMS = ("left", "right")
#: Sim steps (dt = 1/250 s) per gap "control step" (``sim.step`` /
#: ``robot.wait_steps`` / settle counts).
_SIM_STEPS_PER_CONTROL = 10
#: A planned move that ends farther than this from its target is reported as
#: a failure (the planner's world is the table only; contacts can stall it).
_TRACKING_TOLERANCE_M = 0.03
_SERVER = Path(__file__).with_name("robotwin_server.py")
#: RoboTwin camera → gap camera name. Perception skills recognise wrist
#: cameras by ``"eye_in_hand"`` in the name.
_CAMERA_NAMES = {
    "head_camera": "head_camera",
    "left_camera": "left_eye_in_hand",
    "right_camera": "right_eye_in_hand",
}
_RT_CAMERA = {v: k for k, v in _CAMERA_NAMES.items()}
#: Commands still served after the episode budget is spent (end-of-run
#: success check, video, checkpoint world state).
_AFTER_BUDGET_OK = ("describe", "check_success", "world", "finger_contacts",
                    "enable_video", "save_video", "close", "reset")


def _default_root() -> Path:
    return Path(__file__).resolve().parents[3] / "RoboTwin"


def _default_python() -> Path:
    return Path(__file__).resolve().parents[3] / "envs" / "robotwin" / "bin" / "python"


def _pose_to_arr(pose: dict) -> np.ndarray:
    p, r = pose["position"], pose.get("rotation") or {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}
    return np.array([p["x"], p["y"], p["z"], r["w"], r["x"], r["y"], r["z"]], dtype=np.float64)


def _vec(d: Any, default=(0.0, 0.0, -1.0)) -> np.ndarray:
    if d is None:
        return np.asarray(default, dtype=np.float64)
    if isinstance(d, dict):
        return np.array([d.get("x", 0.0), d.get("y", 0.0), d.get("z", 0.0)], dtype=np.float64)
    return np.asarray(d, dtype=np.float64).reshape(3)


def _xyz(v) -> dict:
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


# ---------------------------------------------------------------------------
# Wire client
# ---------------------------------------------------------------------------


class _Client:
    def __init__(self, sock: socket.socket) -> None:
        import msgpack
        import msgpack_numpy

        msgpack_numpy.patch()
        self._msgpack = msgpack
        self._sock = sock
        self._lock = threading.Lock()

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("robotwin server closed the connection")
            buf.extend(chunk)
        return bytes(buf)

    def call(self, cmd: str, **args: Any) -> Any:
        data = self._msgpack.packb({"cmd": cmd, "args": args}, use_bin_type=True)
        with self._lock:
            self._sock.sendall(struct.pack(">I", len(data)) + data)
            (n,) = struct.unpack(">I", self._recv_exact(4))
            resp = self._msgpack.unpackb(self._recv_exact(n), raw=False, strict_map_key=False)
        if not resp.get("ok"):
            raise RuntimeError(f"robotwin.{cmd}: {resp.get('error')}")
        return resp.get("result")


# ---------------------------------------------------------------------------
# Env (client side)
# ---------------------------------------------------------------------------


class RoboTwinEnv:
    """Env surface over the RoboTwin bridge server."""

    def __init__(
        self,
        suite_name: str,
        task_id: int,
        *,
        camera_names: list[str] | None = None,
        enable_render: bool = False,
        task_config: str | None = None,
        head_camera_type: str | None = None,
        expert_check: bool | None = None,
        max_steps: int = 1_000_000,
        startup_timeout_s: float = 600.0,
    ) -> None:
        self.task_name = suite_name.removeprefix("robotwin").lstrip("_") or "packing"
        self.task_id = int(task_id)
        self.camera_names = list(camera_names) if camera_names else None
        self.max_steps = int(max_steps)
        self._sim_step_count = 0
        self._current_done = False
        self._obs_cache: dict | None = None
        self._dirty = True
        self._obs_lock = threading.Lock()
        self._call_lock = threading.Lock()
        self.info: dict = {}
        self._budget_steps = int(os.environ.get("GAP_ROBOTWIN_SIM_STEP_BUDGET") or 100_000)
        self._wall_s = float(os.environ.get("GAP_ROBOTWIN_EPISODE_WALL_S") or 1800)
        self._raw_steps = 0
        self._t_reset = time.time()
        self._exhausted: str | None = None

        root = Path(os.environ.get("GAP_ROBOTWIN_ROOT") or _default_root())
        python = Path(os.environ.get("GAP_ROBOTWIN_PYTHON") or _default_python())
        if not (root / "envs" / f"{self.task_name}.py").is_file():
            raise FileNotFoundError(
                f"RoboTwin task {self.task_name!r} not found under {root} "
                "(set GAP_ROBOTWIN_ROOT)"
            )
        if not python.exists():
            raise FileNotFoundError(f"RoboTwin python not found: {python} (set GAP_ROBOTWIN_PYTHON)")
        task_config = task_config or os.environ.get("GAP_ROBOTWIN_TASK_CONFIG") or "wbcd"
        head_camera_type = head_camera_type or os.environ.get("GAP_ROBOTWIN_HEAD_CAMERA") or None
        if expert_check is None:
            expert_check = os.environ.get("GAP_ROBOTWIN_EXPERT_CHECK", "") in ("1", "true", "yes")

        tmp = Path(tempfile.mkdtemp(prefix="gap_robotwin_"))
        port_file = tmp / "port"
        log_path = Path(os.environ.get("GAP_ROBOTWIN_LOG") or tmp / "server.log")
        cmd = [str(python), str(_SERVER), "--task", self.task_name,
               "--task-config", task_config, "--port-file", str(port_file)]
        if head_camera_type:
            cmd += ["--head-camera-type", head_camera_type]
        if expert_check:
            cmd += ["--expert-check"]
        self._log_file = open(log_path, "ab")  # noqa: SIM115 — lives with the process
        logger.info("robotwin: starting server (%s), log=%s", " ".join(cmd), log_path)
        self._proc = subprocess.Popen(
            cmd, cwd=str(root), stdout=self._log_file, stderr=subprocess.STDOUT,
        )
        deadline = time.time() + startup_timeout_s
        while not port_file.exists():
            if self._proc.poll() is not None:
                raise RuntimeError(f"robotwin server exited (code {self._proc.returncode}); see {log_path}")
            if time.time() > deadline:
                self._proc.kill()
                raise TimeoutError(f"robotwin server did not start; see {log_path}")
            time.sleep(0.2)
        port = int(port_file.read_text())
        sock = socket.create_connection(("127.0.0.1", port), timeout=None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._client = _Client(sock)
        self.log_path = log_path
        self.reset()

    # -- bridge ------------------------------------------------------------

    def call(self, cmd: str, **args: Any) -> Any:
        if cmd not in _AFTER_BUDGET_OK:
            self._check_budget()
        with self._call_lock:
            out = self._client.call(cmd, **args)
        if cmd not in ("get_obs", "describe", "check_success", "world", "finger_contacts",
                       "enable_video", "save_video"):
            self._dirty = True
            if isinstance(out, dict) and "steps" in out:
                self._sim_step_count += int(out["steps"]) // _SIM_STEPS_PER_CONTROL
                self._raw_steps += int(out["steps"])
        return out

    def _check_budget(self) -> None:
        if self._exhausted is None:
            if self._raw_steps >= self._budget_steps:
                self._exhausted = f"{self._raw_steps} sim steps >= budget {self._budget_steps}"
            elif time.time() - self._t_reset > self._wall_s:
                self._exhausted = f"wall clock > {self._wall_s:.0f} s"
            if self._exhausted is not None:
                logger.warning("robotwin: episode budget exhausted (%s); ending the episode",
                               self._exhausted)
        if self._exhausted is not None:
            raise ToolError("robotwin", f"episode budget exhausted ({self._exhausted})")

    # -- lifecycle ---------------------------------------------------------

    def reset(self, seed: int | None = None) -> tuple[dict, dict]:
        seed = 100000 + self.task_id if seed is None else int(seed)
        out = self.call("reset", seed=seed, episode=self.task_id)
        self.info = out["info"]
        self._sim_step_count = 0
        self._raw_steps = 0
        self._t_reset = time.time()
        self._exhausted = None
        self._current_done = False
        logger.info("robotwin: reset task=%s seed=%s objects=%s",
                    self.task_name, out["seed"], list(self.info.get("objects", {})))
        return self.get_observation(), dict(self.info)

    def close(self) -> None:
        try:
            self._client.call("close")
        except Exception:
            pass
        try:
            self._proc.wait(timeout=30)
        except Exception:
            self._proc.kill()
        try:
            self._log_file.close()
        except Exception:
            pass

    # -- observation -------------------------------------------------------

    def _fetch(self) -> dict:
        wanted = [_RT_CAMERA.get(c, c) for c in self.camera_names] if self.camera_names else None
        raw = self.call("get_obs", cameras=wanted)
        obs: dict[str, Any] = {}
        for rt_name, cam in raw["cameras"].items():
            images = {"rgb": cam["rgb"]}
            if cam.get("depth") is not None:
                images["depth"] = cam["depth"]
            obs[_CAMERA_NAMES.get(rt_name, rt_name)] = {
                "images": images, "intrinsics": cam["intrinsics"], "pose": cam["pose"],
            }
        for i, arm in enumerate(raw["arms"]):
            obs[f"robot_joint_pos_{i}"] = np.array(arm["joints"] + [arm["gripper"]])
            obs[f"robot_cartesian_pos_{i}"] = np.array(arm["tcp_pose"] + [arm["gripper"]])
        obs["cube_poses"] = {k: np.asarray(v) for k, v in raw["objects"].items()}
        obs["box_qpos"] = raw.get("box_qpos")
        obs["success"] = raw.get("success", False)
        return obs

    def get_observation(self) -> dict:
        """Cached observation; re-rendered only after the scene changed.

        The runtime polls this at 10 Hz from a background thread, so idle
        polls must not trigger a (ray-traced) render."""
        self._check_budget()
        with self._obs_lock:
            if self._dirty or self._obs_cache is None:
                self._dirty = False
                self._obs_cache = self._fetch()
            return self._obs_cache

    def refresh_camera_obs(self) -> None:
        self._dirty = True

    # -- stepping ----------------------------------------------------------

    def _step_once(self) -> None:
        self.call("wait", steps=_SIM_STEPS_PER_CONTROL)
        self._sim_step_count += 1

    def _set_gripper(self, fraction: float, arm_id: int = 0) -> None:
        self.call("set_gripper", arm=_ARMS[arm_id], fraction=float(fraction))

    def move_to_joints_blocking(self, target, tolerance=0.01, max_steps=120, arm_id=0) -> None:
        self.call("move_to_joints", arm=_ARMS[arm_id], joints=[float(v) for v in target])

    # -- success / video ---------------------------------------------------

    def task_completed(self) -> bool:
        done = bool(self.call("check_success")["success"])
        self._current_done = done
        return done

    def compute_reward(self) -> float:
        return 1.0 if self.task_completed() else 0.0

    def enable_video_capture(self, enabled: bool = True, clear: bool = True) -> None:
        self.call("enable_video", enabled=bool(enabled), clear=bool(clear))


# ---------------------------------------------------------------------------
# Connector
# ---------------------------------------------------------------------------


class RoboTwinConnector(SimConnector):
    """SimConnector whose motion goes through RoboTwin's planner, with the
    embodiment-description tools the arm-agnostic skills expect."""

    def __init__(self, env: RoboTwinEnv, config: EnvConfig, **kwargs: Any) -> None:
        super().__init__(env, config, **kwargs)
        self._active_arm = 0
        self._bases = [np.asarray(b, dtype=np.float64) for b in env.arm_bases]
        self._table_z = float(env.info.get("table_z", 0.74))

    # -- arm selection -----------------------------------------------------

    def _holding(self, arm_id: int) -> bool:
        obs = self.env.get_observation()
        return float(obs[f"robot_joint_pos_{arm_id}"][-1]) < 0.5

    def _arm(self, arm_id: int | None, target_xyz: Any = None) -> int:
        if arm_id is not None and int(arm_id) >= 0:
            self._active_arm = int(arm_id)
        elif target_xyz is not None and not self._holding(self._active_arm):
            x = float(np.asarray(target_xyz)[0])
            self._active_arm = int(np.argmin([abs(x - b[0]) for b in self._bases]))
        return self._active_arm

    # -- tool registration -------------------------------------------------

    def _register_robot_tools(self, reg: ToolRegistry) -> None:
        # The base registers bound methods, so the arm-aware overrides below
        # (_tool_move_to_joints, _tool_execute_trajectory, go_home, ...) are
        # what robot.* dispatches to; only the extra tools are added here.
        super()._register_robot_tools(reg)
        rc = reg.register_callable
        rc("robot.describe_arm", self.describe_arm,
           summary="This arm's id, side, base position and TCP offset (active arm by default).")
        rc("robot.describe_gripper", self.describe_gripper,
           summary="Parallel-jaw hand geometry: closing/approach axes in the TCP frame, span, finger reach.")
        rc("robot.describe_workspace", self.describe_workspace,
           summary="Table height, hover clearance and safe transport height for this arm.")
        rc("robot.grasp_frame", self.grasp_frame,
           summary="TCP orientation whose approach axis and jaw-closing heading are the given world directions.")
        rc("robot.wait_steps", self.wait_steps,
           summary="Hold every arm in place for N control steps.", tags=("sim_step",))

    def _register_extra_tools(self, reg: ToolRegistry) -> None:
        super()._register_extra_tools(reg)
        reg.register_callable(
            "sim.get_object_pose", self.get_object_pose,
            summary="Ground-truth world pose of a named scene object (sim only).")

    # -- getters -----------------------------------------------------------

    def get_ee_pose(self, arm_id: int | None = None):
        """TCP pose (centre between the finger pads) in world frame."""
        return super().get_ee_pose(arm_id=self._arm(arm_id))

    def _tool_get_ee_pose(self, arm_id: int | None = None) -> dict:
        return {"pose": self.get_ee_pose(arm_id=arm_id)}

    def _tool_get_gripper_pose(self, arm_id: int | None = None) -> dict:
        return {"pose": self.get_ee_pose(arm_id=arm_id)}

    def get_gripper_fraction(self, arm_id: int | None = None) -> float:
        return super().get_gripper_fraction(arm_id=self._arm(arm_id))

    def _tool_get_gripper(self, arm_id: int | None = None) -> dict:
        return {"position": self.get_gripper_fraction(arm_id=arm_id)}

    def get_object_pose(self, name: str) -> dict:
        objs = self.env.get_observation().get("cube_poses", {})
        if name not in objs:
            matches = [k for k in objs if k.startswith(name) or name in k]
            if len(matches) != 1:
                raise ToolError("sim.get_object_pose", f"unknown object {name!r}; have {sorted(objs)}")
            name = matches[0]
        arr = np.asarray(objs[name])
        return {"name": name, "pose": make_pose(arr[:3], arr[3:7])}

    # -- motion ------------------------------------------------------------

    def _move(self, tool: str, pose: dict, arm_id: int | None, linear: bool) -> dict:
        if not pose or not pose.get("position"):
            raise ToolError(tool, "pose required")
        arr = _pose_to_arr(pose)
        if not pose.get("rotation"):
            arr[3:] = _pose_to_arr(self.get_ee_pose(arm_id))[3:]
        arm = self._arm(arm_id, arr[:3])
        out = self.env.call("move_to_pose", arm=_ARMS[arm], pose=arr.tolist(), linear=linear)
        if not out.get("success"):
            raise ToolError(tool, f"{_ARMS[arm]} arm: motion plan failed ({out.get('status')}) "
                                  f"for target xyz={np.round(arr[:3], 3).tolist()}")
        # RoboTwin's planner only knows the table: a plan can succeed and the
        # arm still stall on the box/flaps. Report that instead of pretending.
        err = float(out.get("position_error", 0.0))
        if err > _TRACKING_TOLERANCE_M:
            reached = np.round(out.get("tcp_pose", [np.nan] * 3)[:3], 3).tolist()
            raise ToolError(tool, f"{_ARMS[arm]} arm stopped {err:.3f} m short of "
                                  f"xyz={np.round(arr[:3], 3).tolist()} (reached {reached}); "
                                  "likely blocked by contact with the scene (e.g. the box)")
        logger.info("%s arm=%s target=%s err=%.4f", tool, _ARMS[arm],
                    np.round(arr[:3], 3).tolist(), out.get("position_error", float("nan")))
        return out

    def go_to_pose(
        self,
        pose: dict,
        tolerance: float = 0.0,
        max_steps: int = 0,
        tcp_offset: Any | None = None,
        arm_id: int | None = None,
        z_approach: float = 0.0,
        nonblocking: bool = False,
    ) -> None:
        """Plan (collision-aware against the table) and move the TCP to a
        world-frame pose. ``z_approach > 0`` first stops that far above."""
        if z_approach > 0 and pose and pose.get("position"):
            above = {"position": dict(pose["position"]), "rotation": pose.get("rotation")}
            above["position"]["z"] = float(above["position"]["z"]) + float(z_approach)
            self._move("robot.go_to_pose", above, arm_id, linear=False)
            arm_id = self._active_arm
        self._move("robot.go_to_pose", pose, arm_id, linear=False)

    def go_to_pose_cartesian(self, pose: dict, arm_id: int | None = None) -> None:
        """Move the TCP along a (near-)straight line to a world-frame pose."""
        self._move("robot.go_to_pose_cartesian", pose, arm_id, linear=True)

    def move_to_joints(self, target_joints, tolerance=0.01, max_steps=120, arm_id=None,
                       settle_steps=None) -> None:
        self.env.move_to_joints_blocking(target_joints, arm_id=self._arm(arm_id))

    def _tool_move_to_joints(self, joint_config: Any, tolerance: float = 0.0, max_steps: int = 0,
                             arm_id: int | None = None) -> None:
        from gap.connector.core import _as_positions

        positions = _as_positions(joint_config) if joint_config is not None else []
        if not positions:
            raise ToolError("robot.move_to_joints", "joint_config required")
        self.move_to_joints(positions, arm_id=arm_id)

    def _tool_execute_trajectory(self, trajectory: Any, subsample: int = 0, tolerance: float = 0.0,
                                 max_steps_per_waypoint: int = 0, arm_id: int | None = None) -> None:
        from gap.connector.core import _as_positions

        if not trajectory or not trajectory.get("waypoints"):
            raise ToolError("robot.execute_trajectory", "trajectory required")
        arm = self._arm(arm_id)
        for wp in trajectory["waypoints"][:: max(1, subsample)]:
            self.env.move_to_joints_blocking(_as_positions(wp), arm_id=arm)

    def go_home(self, arm_id: int | None = None) -> None:
        arms = [int(arm_id)] if arm_id is not None and int(arm_id) >= 0 else range(self.num_arms)
        for a in arms:
            out = self.env.call("go_home", arm=_ARMS[a])
            if not out.get("success"):
                raise ToolError("robot.go_home", f"{_ARMS[a]} arm: plan failed ({out.get('status')})")

    def set_gripper(self, fraction: float, arm_id: int | None = None) -> None:
        self._gripper_fraction = float(np.clip(fraction, 0.0, 1.0))
        self.env._set_gripper(self._gripper_fraction, arm_id=self._arm(arm_id))

    def open_gripper(self, settle_steps: int = 40, arm_id: int | None = None) -> dict:
        arm = self._arm(arm_id)
        out = self.env.call("set_gripper", arm=_ARMS[arm], fraction=1.0,
                            settle_steps=max(int(settle_steps), 0) * 2)
        return {"position": float(out["position"])}

    def close_gripper(self, settle_steps: int = 60, arm_id: int | None = None) -> dict:
        arm = self._arm(arm_id)
        out = self.env.call("set_gripper", arm=_ARMS[arm], fraction=0.0,
                            settle_steps=max(int(settle_steps), 0) * 2)
        return {"position": float(out["position"])}

    def wait_steps(self, steps: int = 1) -> dict:
        self.env.call("wait", steps=int(steps) * _SIM_STEPS_PER_CONTROL)
        return {"steps": int(steps)}

    def _solve_ik(self, pose, tcp_offset=None, arm_id=0):
        raise ToolError("robot.solve_ik", "the RoboTwin connector plans inside the simulator; "
                                          "use robot.go_to_pose / go_to_pose_cartesian")

    # -- embodiment description -------------------------------------------

    def describe_arm(self, arm_id: int | None = None) -> dict:
        a = self._arm(arm_id)
        base = self._bases[a]
        return {
            "arm_id": a,
            "name": _ARMS[a],
            "dof": 6,
            "model": "ARX-X5",
            "base": _xyz(base),
            # +1 for the arm on the +x side; mirrored arms negate lateral offsets.
            "sign": 1 if base[0] > 0 else -1,
            # Commanded/reported poses ARE the TCP; wrist link is 0.12 m back
            # along the approach (+z) axis.
            "tcp_offset": {"x": 0.0, "y": 0.0, "z": 0.12},
            "solver": "robotwin-curobo",
            "num_arms": self.num_arms,
            "active_arm": self._active_arm,
        }

    def describe_gripper(self, arm_id: int | None = None) -> dict:
        self._arm(arm_id)
        return {
            "type": "parallel_jaw",
            "close_axis": {"x": 0.0, "y": 1.0, "z": 0.0},
            "approach_axis": {"x": 0.0, "y": 0.0, "z": 1.0},
            "span_m": 0.09,
            "max_grasp_width_m": 0.085,
            "width_fit": {"at_closed_m": 0.0, "at_open_m": 0.09},
            "finger": {"stated": True, "reach_m": 0.02, "clearance_m": 0.005},
        }

    def describe_workspace(self, arm_id: int | None = None) -> dict:
        self._arm(arm_id)
        return {
            "surface_z": self._table_z,
            "align_clearance_m": 0.08,
            # Measured (setup/probe_exec_reach.py): a top-down ARX-X5 TCP
            # tracks to ~1.00 m off the box; higher plans succeed but the
            # joints cannot follow.
            "transport_z": self._table_z + 0.26,
            "minimum_cloud_points": 30,
            "minimum_mask_pixels": 40,
            "id_quantization_m": 0.01,
        }

    def grasp_frame(
        self,
        approach: Any = None,
        close_heading_deg: float | None = None,
        arm_id: int | None = None,
    ) -> dict:
        """TCP rotation with tool z along ``approach`` (default straight
        down) and the jaws closing along world heading
        ``close_heading_deg`` (projected perpendicular to the approach).

        Parallel jaws are symmetric, so of the two equivalent headings the
        one nearest the hand's current closing direction is returned (no
        needless wrist flips); with no heading, the current one is kept.
        """
        a = self._arm(arm_id)
        z = _vec(approach)
        z = z / (np.linalg.norm(z) or 1.0)
        cur = _pose_to_arr(self.get_ee_pose(a))
        from scipy.spatial.transform import Rotation

        cur_y = Rotation.from_quat([cur[4], cur[5], cur[6], cur[3]]).as_matrix()[:, 1]
        if close_heading_deg is None:
            y = cur_y.copy()
        else:
            h = math.radians(float(close_heading_deg))
            y = np.array([math.cos(h), math.sin(h), 0.0])
        y = y - z * float(np.dot(y, z))
        if np.linalg.norm(y) < 1e-6:
            y = np.cross(z, [1.0, 0.0, 0.0])
        y /= np.linalg.norm(y)
        if np.dot(y, cur_y) < 0:
            y = -y
        x = np.cross(y, z)
        q = Rotation.from_matrix(np.stack([x, y, z], axis=1)).as_quat()  # xyzw
        return {"rotation": {"w": float(q[3]), "x": float(q[0]), "y": float(q[1]), "z": float(q[2])},
                "arm_id": a}

    # -- success / video / world -------------------------------------------

    def check_success(self) -> tuple[bool, float]:
        done = self.env.task_completed()
        return done, 1.0 if done else 0.0

    def save_video(self, output_path: str, fps: int = 10, clear: bool = False) -> dict:
        out = self.env.call("save_video", path=str(Path(output_path).resolve()),
                            fps=int(fps if fps > 0 else 10), clear=bool(clear))
        return {"success": bool(out.get("saved")), "file_path": output_path,
                "num_frames": int(out.get("frames", 0))}

    def _supports_world_state(self) -> bool:
        return True

    def world_snapshot(self):
        from gap.runtime.verify.world import Body, Robot, World

        raw = self.env.call("world", arm=_ARMS[self._active_arm])
        bodies = {}
        for name, b in raw["bodies"].items():
            bodies[name] = Body(
                name=name,
                position=np.asarray(b["position"]),
                quaternion_wxyz=np.asarray(b["quaternion_wxyz"]),
                aabb_lower=np.asarray(b["aabb_lower"]),
                aabb_upper=np.asarray(b["aabb_upper"]),
                linear_velocity=np.asarray(b["linear_velocity"]),
                angular_velocity=np.asarray(b["angular_velocity"]),
                contacts=frozenset(b["contacts"]),
                cavity_lower=np.asarray(b["cavity_lower"]) if b.get("cavity_lower") else None,
                cavity_upper=np.asarray(b["cavity_upper"]) if b.get("cavity_upper") else None,
            )
        r = raw["robot"]
        robot = Robot(
            body_name=r["body_name"],
            joint_pos=np.asarray(r["joint_pos"]),
            joint_names=tuple(f"joint{i + 1}" for i in range(len(r["joint_pos"]))),
            ee_position=np.asarray(r["ee_position"]),
            ee_quaternion_wxyz=np.asarray(r["ee_quaternion_wxyz"]),
            gripper_open_fraction=float(r["gripper_open_fraction"]),
        )
        return World(
            env_id=0, bodies=bodies, robot_view=robot, time_s=float(raw["time_s"]),
            robot_body_name=r["body_name"], robot_link_prefixes=("robot_left/", "robot_right/"),
            tabletop_body_name="table",
            sim_state={"box_qpos": raw.get("box_qpos")},
        )


# ---------------------------------------------------------------------------
# Registry factory
# ---------------------------------------------------------------------------


def make_env(
    suite_name: str,
    task_id: int,
    camera_names: list[str] | tuple[str, ...] | None = None,
    enable_render: bool = False,
    **extra: Any,
) -> tuple[RoboTwinEnv, EnvConfig]:
    env = RoboTwinEnv(suite_name, task_id, camera_names=list(camera_names) if camera_names else None,
                      enable_render=enable_render, **extra)
    info = env.info
    cams = tuple(_CAMERA_NAMES[c] for c in ("head_camera", "left_camera", "right_camera")
                 if c in info.get("cameras", ()))
    config = EnvConfig(
        arm_dof=int(info.get("arm_dof", 6)),
        num_arms=2,
        action_mode="absolute_joints",
        control_freq=250.0 / _SIM_STEPS_PER_CONTROL,
        home_joints=None,
        # Poses on the wire are already the TCP; keep the base class's TCP
        # arithmetic a no-op.
        tcp_offset=(0.0, 0.0, 0.0),
        tcp_rotation_z=None,
        # Poses are world frame already (cartesian obs is world, not base);
        # the real base positions live on env.arm_bases for arm selection.
        arm_bases=None,
        robot_urdf_path=None,
        default_cameras=cams or ("head_camera",),
        is_real=False,
    )
    env.connector_class = RoboTwinConnector
    env.arm_bases = tuple(tuple(b) for b in info.get("arm_bases", [(-0.375, -0.35, 0.78), (0.375, -0.35, 0.78)]))
    return env, config
