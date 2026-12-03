"""RoboDojo (Isaac Sim 5.1, bimanual ARX-X5) backend for gap — out-of-process bridge.

RoboDojo pins python 3.11 + Isaac Sim 5.1 + IsaacLab 2.3 + its own cuRobo v2,
so the simulator runs in RoboDojo's interpreter as
:mod:`gap.envs.robodojo_server` and this module is the thin client. It
reuses the RoboTwin bridge's client and connector (same wire protocol, same
ARX-X5 arms, same TCP / gripper conventions) and changes what differs:
process start-up, observation keys, the action budget and the embodiment
facts.

Usage::

    gap run <graph> --sim robodojo_insert_tubes/0
    conn = gap.connector.sim("robodojo", task="robodojo_insert_tubes/0")

Suite ``robodojo_<task>`` selects the RoboDojo task; the task id is the
official ``Eval_Layout`` layout id.

The episode is RoboDojo's official eval env: every GaP motion is replayed as
absolute joint actions through ``EvalEnv.take_action``, so it spends the
task's ``step_lim`` (500 actions for ``insert_tubes``) and the verdict is the
official ``reward_manager`` success / ``get_score``.

Configuration (env vars):

- ``GAP_ROBODOJO_ROOT`` — RoboDojo checkout (default ``../RoboDojo``).
- ``GAP_ROBODOJO_PYTHON`` — RoboDojo interpreter.
- ``GAP_ROBODOJO_STEP_LIM`` — override ``step_lim`` (actions); unset = official.
- ``GAP_ROBODOJO_MAX_DQ`` — max joint change (rad) per action (default 0.10).
- ``GAP_ROBODOJO_EVAL_SEED`` — ``Eval_Layout`` seed block (default 0).
- ``GAP_ROBODOJO_GT`` — ``1`` exposes ``sim.get_object_pose`` (oracle runs only).
- ``GAP_ROBODOJO_LOG`` — server log path.
- ``GAP_ROBODOJO_EPISODE_WALL_S`` — wall-clock backstop per episode (default 1800 s).
- ``GAP_ROBODOJO_ARM_OBSTACLE_MARGIN`` — padding (m) of the idle arm as a planner obstacle (default 0.01).
- ``GAP_ROBODOJO_PLANNER_JOINT_LIMITS`` — cuRobo-only joint ranges: ``one-turn`` (default), ``front``,
  ``urdf`` or a JSON object (see :mod:`gap.envs.robodojo_server`).

RoboDojo itself must carry ``patches/robodojo-gap-bridge.patch`` (idle-arm obstacles, collision spheres and
the planner joint ranges in its ``CuroboPlanner``; see the repo README).
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from gap_core.errors import ToolError
from gap_core.tools import ToolRegistry

from gap.envs.registry import EnvConfig
from gap.envs.robotwin_env import _ARMS, RoboTwinConnector, RoboTwinEnv, _Client, _xyz

logger = logging.getLogger(__name__)


def _die_with_parent() -> None:
    """Have the kernel SIGKILL the sim server when the client process dies (Linux),
    so a killed or timed-out episode cannot leave an orphan holding the GPU."""
    try:
        import ctypes
        import signal

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except Exception:
        pass

_SERVER = Path(__file__).with_name("robodojo_server.py")
_AFTER_BUDGET_OK = ("describe", "check_success", "world", "enable_video", "save_video", "close", "reset",
                    "get_obs")
_MOTION = ("move_to_pose", "move_to_joints", "go_home", "set_gripper", "wait")


def _default_root() -> Path:
    return Path(__file__).resolve().parents[3] / "RoboDojo"


def _default_python() -> Path:
    return Path(__file__).resolve().parents[3] / "envs" / "RoboDojo" / "bin" / "python"


class RoboDojoEnv(RoboTwinEnv):
    """Env surface over the RoboDojo bridge server."""

    def __init__(
        self,
        suite_name: str,
        task_id: int,
        *,
        camera_names: list[str] | None = None,
        enable_render: bool = False,
        startup_timeout_s: float = 480.0,
    ) -> None:
        self.task_name = suite_name.removeprefix("robodojo").lstrip("_") or "insert_tubes"
        self.task_id = int(task_id)
        self.camera_names = list(camera_names) if camera_names else None
        self.max_steps = 1_000_000
        self._sim_step_count = 0
        self._current_done = False
        self._obs_cache: dict | None = None
        self._dirty = True
        self._obs_lock = threading.Lock()
        self._call_lock = threading.Lock()
        self.info: dict = {}
        self._wall_s = float(os.environ.get("GAP_ROBODOJO_EPISODE_WALL_S") or 1800)
        self._t_reset = time.time()
        self._exhausted: str | None = None
        self.actions_used = 0
        #: per-move speed limit (rad per action) for move_to_pose; None = server default
        self.max_dq_override: float | None = None

        root = Path(os.environ.get("GAP_ROBODOJO_ROOT") or _default_root())
        python = Path(os.environ.get("GAP_ROBODOJO_PYTHON") or _default_python())
        if not (root / "task" / "RoboDojo" / "tasks" / f"{self.task_name}.py").is_file():
            raise FileNotFoundError(f"RoboDojo task {self.task_name!r} not found under {root} "
                                    "(set GAP_ROBODOJO_ROOT)")
        if not python.exists():
            raise FileNotFoundError(f"RoboDojo python not found: {python} (set GAP_ROBODOJO_PYTHON)")

        tmp = Path(tempfile.mkdtemp(prefix="gap_robodojo_"))
        port_file = tmp / "port"
        log_path = Path(os.environ.get("GAP_ROBODOJO_LOG") or tmp / "server.log")
        cmd = [str(python), str(_SERVER), "--task", self.task_name, "--port-file", str(port_file),
               "--eval-seed", os.environ.get("GAP_ROBODOJO_EVAL_SEED", "0"),
               "--max-dq", os.environ.get("GAP_ROBODOJO_MAX_DQ", "0.10"),
               "--step-lim", os.environ.get("GAP_ROBODOJO_STEP_LIM", "0"),
               "--arm-obstacle-margin", os.environ.get("GAP_ROBODOJO_ARM_OBSTACLE_MARGIN", "0.01")]
        if os.environ.get("GAP_ROBODOJO_PLANNER_JOINT_LIMITS") is not None:  # preset or JSON (robodojo_server)
            cmd += ["--planner-joint-limits", os.environ["GAP_ROBODOJO_PLANNER_JOINT_LIMITS"]]
        self._log_file = open(log_path, "ab")  # noqa: SIM115 — lives with the process
        logger.info("robodojo: starting server (%s), log=%s", " ".join(cmd), log_path)
        env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONNOUSERSITE="1")
        if os.environ.get("GAP_ROBODOJO_XDG_CACHE"):  # Isaac's shader/kit cache (large; keep off small home quotas)
            env.setdefault("XDG_CACHE_HOME", os.environ["GAP_ROBODOJO_XDG_CACHE"])
        # Isaac occasionally dies in start-up or in the first render (GPU
        # pagefault) and then hangs without exiting: give each attempt (spawn,
        # connect, first reset) a deadline and retry once. GAP_ROBODOJO_STARTUP_TIMEOUT_S overrides the
        # deadline: a cold node loading Isaac Sim over NFS, or several servers starting at once on one
        # node, can take longer than the default and would be killed while still healthy.
        startup_timeout_s = float(os.environ.get("GAP_ROBODOJO_STARTUP_TIMEOUT_S") or startup_timeout_s)
        self.log_path = log_path
        for attempt in range(2):
            self._proc = subprocess.Popen(cmd, cwd=str(root), stdout=self._log_file, stderr=subprocess.STDOUT,
                                          env=env, preexec_fn=_die_with_parent)
            deadline = time.time() + startup_timeout_s
            while not port_file.exists() and self._proc.poll() is None and time.time() < deadline:
                time.sleep(0.5)
            reason = (f"exit code {self._proc.returncode}" if self._proc.poll() is not None
                      else "no port before the deadline")
            if port_file.exists():
                try:
                    sock = socket.create_connection(("127.0.0.1", int(port_file.read_text())),
                                                    timeout=max(60.0, deadline - time.time()))
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._client = _Client(sock)
                    self.reset()
                    sock.settimeout(None)
                    break
                except (OSError, ConnectionError) as e:  # socket.timeout is an OSError
                    reason = f"first reset failed: {e!r}"
            logger.warning("robodojo: server start-up attempt %d failed (%s); see %s", attempt + 1, reason, log_path)
            self._proc.kill()
            try:  # after a GPU crash the process can sit in the driver and ignore SIGKILL for a while
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                logger.warning("robodojo: old server pid %d did not exit; starting a new one anyway", self._proc.pid)
            port_file.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"robodojo server did not start after 2 attempts; see {log_path}")

    # -- bridge ------------------------------------------------------------

    def call(self, cmd: str, **args: Any) -> Any:
        if cmd not in _AFTER_BUDGET_OK:
            self._check_budget()
        if cmd == "move_to_pose" and self.max_dq_override:
            args.setdefault("max_dq", self.max_dq_override)
        with self._call_lock:
            out = self._client.call(cmd, **args)
        if cmd in _MOTION:
            self._dirty = True
            if isinstance(out, dict):
                self.actions_used = int(out.get("actions_used", self.actions_used))
                self._sim_step_count = self.actions_used
                if out.get("episode_ended") and self._exhausted is None:
                    self._exhausted = (f"episode ended after {self.actions_used} actions "
                                       f"(step_lim {self.info.get('step_limit')} or success)")
                    logger.warning("robodojo: %s", self._exhausted)
        return out

    def _check_budget(self) -> None:
        if self._exhausted is None and time.time() - self._t_reset > self._wall_s:
            self._exhausted = f"wall clock > {self._wall_s:.0f} s"
        if self._exhausted is not None:
            raise ToolError("robodojo", f"episode budget exhausted ({self._exhausted})")

    # -- lifecycle ---------------------------------------------------------

    def reset(self, seed: int | None = None) -> tuple[dict, dict]:
        layout = self.task_id if seed is None else int(seed)
        out = self.call("reset", layout_id=layout)
        self.info = out["info"]
        self._sim_step_count = 0
        self.actions_used = 0
        self._t_reset = time.time()
        self._exhausted = None
        self._current_done = False
        logger.info("robodojo: reset task=%s layout=%s step_limit=%s objects=%s", self.task_name, layout,
                    self.info.get("step_limit"), list(self.info.get("objects", {})))
        return self.get_observation(), dict(self.info)

    # -- observation -------------------------------------------------------

    def _fetch(self) -> dict:
        raw = self.call("get_obs", cameras=self.camera_names)
        obs: dict[str, Any] = {}
        for name, cam in raw["cameras"].items():
            images = {"rgb": cam["rgb"]}
            if cam.get("depth") is not None:
                images["depth"] = cam["depth"]
            obs[name] = {"images": images, "intrinsics": cam["intrinsics"], "pose": cam["pose"]}
        for i, arm in enumerate(raw["arms"]):
            obs[f"robot_joint_pos_{i}"] = np.array(arm["joints"] + [arm["gripper"]])
            obs[f"robot_cartesian_pos_{i}"] = np.array(arm["tcp_pose"] + [arm["gripper"]])
        obs["cube_poses"] = {k: np.asarray(v) for k, v in raw["objects"].items()}
        obs["success"] = raw.get("success", False)
        obs["actions_used"] = raw.get("actions_used")
        return obs

    def get_observation(self) -> dict:
        """Cached observation; still served after the episode ended (the run's
        final checks, video and checkpoints read it), unlike motion."""
        with self._obs_lock:
            if self._dirty or self._obs_cache is None:
                self._dirty = False
                self._obs_cache = self._fetch()
            return self._obs_cache

    def _step_once(self) -> None:
        self.call("wait", steps=1)

    def move_to_joints_blocking(self, target, tolerance=0.01, max_steps=120, arm_id=0) -> None:
        self.call("move_to_joints", arm=_ARMS[arm_id], joints=[float(v) for v in target])

    def score(self) -> dict:
        return self.call("check_success")


class RoboDojoConnector(RoboTwinConnector):
    """RoboTwin connector with RoboDojo's embodiment facts and an opt-in
    ground-truth tool."""

    def _register_extra_tools(self, reg: ToolRegistry) -> None:
        # Skip RoboTwinConnector's unconditional sim.get_object_pose.
        super(RoboTwinConnector, self)._register_extra_tools(reg)
        if os.environ.get("GAP_ROBODOJO_GT", "") in ("1", "true", "yes"):
            reg.register_callable(
                "sim.get_object_pose", self.get_object_pose,
                summary="Ground-truth world pose of a named scene object (sim only).")

    def wait_steps(self, steps: int = 1) -> dict:
        self.env.call("wait", steps=int(steps))
        return {"steps": int(steps)}

    def go_home(self, arm_id: int | None = None) -> None:
        arms = [int(arm_id)] if arm_id is not None and int(arm_id) >= 0 else range(self.num_arms)
        for a in arms:
            self.env.call("go_home", arm=_ARMS[a])

    def open_gripper(self, settle_steps: int = 2, arm_id: int | None = None) -> dict:
        arm = self._arm(arm_id)
        out = self.env.call("set_gripper", arm=_ARMS[arm], fraction=1.0, settle_steps=min(int(settle_steps), 4))
        return {"position": float(out["position"])}

    def close_gripper(self, settle_steps: int = 2, arm_id: int | None = None) -> dict:
        arm = self._arm(arm_id)
        out = self.env.call("set_gripper", arm=_ARMS[arm], fraction=0.0, settle_steps=min(int(settle_steps), 4))
        return {"position": float(out["position"])}

    def describe_arm(self, arm_id: int | None = None) -> dict:
        out = super().describe_arm(arm_id)
        out["solver"] = "robodojo-curobo-v2"
        return out

    def describe_workspace(self, arm_id: int | None = None) -> dict:
        out = super().describe_workspace(arm_id)
        # Placeholder until measured on RoboDojo (P1b probes).
        out["transport_z"] = self._table_z + 0.20
        out["action_budget"] = {"step_limit": self.env.info.get("step_limit"),
                                "actions_used": self.env.actions_used}
        return out

    def check_success(self) -> tuple[bool, float]:
        out = self.env.score()
        logger.info("robodojo: score check ok=%s score=%s actions_used=%s", out.get("success"), out.get("score"),
                    out.get("actions_used"))
        self.env._current_done = bool(out["success"])
        score = out.get("score")
        return bool(out["success"]), float(score / 100.0) if score is not None else float(out["success"])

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
        )


def make_env(
    suite_name: str,
    task_id: int,
    camera_names: list[str] | tuple[str, ...] | None = None,
    enable_render: bool = False,
    **extra: Any,
) -> tuple[RoboDojoEnv, EnvConfig]:
    env = RoboDojoEnv(suite_name, task_id, camera_names=list(camera_names) if camera_names else None,
                      enable_render=enable_render, **extra)
    info = env.info
    cams = tuple(c for c in ("head_camera", "left_eye_in_hand", "right_eye_in_hand")
                 if c in info.get("cameras", ()))
    config = EnvConfig(
        arm_dof=int(info.get("arm_dof", 6)),
        num_arms=2,
        action_mode="absolute_joints",
        control_freq=1.0 / (0.004 * float(info.get("sim_steps_per_action", 10))),
        home_joints=None,
        tcp_offset=(0.0, 0.0, 0.0),
        tcp_rotation_z=None,
        arm_bases=None,
        robot_urdf_path=None,
        default_cameras=cams or ("head_camera",),
        is_real=False,
    )
    env.connector_class = RoboDojoConnector
    env.arm_bases = tuple(tuple(b) for b in info.get("arm_bases", [(-0.3, -0.45, 0.765), (0.3, -0.45, 0.765)]))
    return env, config


__all__ = ["RoboDojoConnector", "RoboDojoEnv", "make_env", "_xyz"]
