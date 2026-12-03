"""RoboTwin side of GaP's RoboTwin bridge.

Runs **inside the RoboTwin python environment** (python 3.10, sapien 3,
torch 2.4, RoboTwin's own cuRobo) with ``cwd`` = the RoboTwin checkout —
RoboTwin's asset paths are relative. It must therefore not import ``gap``:
only stdlib, numpy, msgpack(+numpy) and RoboTwin itself.

The GaP client (:mod:`gap.envs.robotwin_env`) spawns this script and talks
to it over a localhost TCP socket with 4-byte big-endian length-prefixed
msgpack frames: request ``{"cmd": str, "args": dict}`` → response
``{"ok": bool, "result": Any}`` or ``{"ok": False, "error": str}``.

Frame convention on the wire is **GaP's**, not RoboTwin's:

- world frame = RoboTwin world (z up, table top ≈ 0.74 m);
- every arm pose is the **TCP** (centre between the finger pads);
- gripper orientation follows GaP's parallel-jaw convention: tool **z** is
  the approach direction (pointing *out of* the palm, i.e. down for a
  top-down grasp) and the jaws close along tool **y**;
- quaternions are wxyz.

RoboTwin's own gripper frame has **x** as the approach axis and reports an
``ee`` point 0.12 m behind the TCP; the fixed rotation between the two
frames is measured from the finger geometry at reset (:meth:`_calibrate`).
"""

from __future__ import annotations

import argparse
import importlib
import os
import socket
import struct
import sys
import time
import traceback

import msgpack
import msgpack_numpy
import numpy as np
import transforms3d as t3d
import yaml

msgpack_numpy.patch()

ARMS = ("left", "right")
#: RoboTwin reports the gripper ``ee`` point this far behind the TCP along
#: the approach axis (``Robot._trans_endpose``: ``dis -= 0.12``).
EE_TO_TCP = 0.12


def _log(*a):
    print("[robotwin-server]", *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Config (mirrors script/eval_policy.py)
# ---------------------------------------------------------------------------


def load_task_args(task_name: str, task_config: str, head_camera_type: str | None) -> dict:
    from envs import CONFIGS_PATH

    with open(f"./task_config/{task_config}.yml", encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args["task_name"] = task_name
    args["task_config"] = task_config
    # GaP perception needs metric depth; RGB-only is what the WBCD policies get.
    args.setdefault("data_type", {})
    args["data_type"].update({"rgb": True, "depth": True, "endpose": True, "qpos": True,
                              "third_view": True, "pointcloud": False})
    args["render_freq"] = 0
    args["save_data"] = False
    args["eval_mode"] = True
    args["eval_video_log"] = False
    if head_camera_type:
        args["camera"]["head_camera_type"] = head_camera_type

    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), encoding="utf-8") as f:
        emb_types = yaml.safe_load(f)
    with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), encoding="utf-8") as f:
        cam_cfg = yaml.safe_load(f)
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"] = cam_cfg[head]["h"]
    args["head_camera_w"] = cam_cfg[head]["w"]

    emb = args["embodiment"]
    if len(emb) == 1:
        args["left_robot_file"] = args["right_robot_file"] = emb_types[emb[0]]["file_path"]
        args["dual_arm_embodied"] = True
    else:
        args["left_robot_file"] = emb_types[emb[0]]["file_path"]
        args["right_robot_file"] = emb_types[emb[1]]["file_path"]
        args["embodiment_dis"] = emb[2]
        args["dual_arm_embodied"] = False
    for side in ARMS:
        with open(os.path.join(args[f"{side}_robot_file"], "config.yml"), encoding="utf-8") as f:
            args[f"{side}_embodiment_config"] = yaml.safe_load(f)
    return args


# ---------------------------------------------------------------------------
# Pose helpers
# ---------------------------------------------------------------------------


def _mat(q_wxyz) -> np.ndarray:
    return t3d.quaternions.quat2mat(np.asarray(q_wxyz, dtype=np.float64))


def _quat(m: np.ndarray) -> np.ndarray:
    q = t3d.quaternions.mat2quat(m)
    return q if q[0] >= 0 else -q


def _pose7(p, R) -> list[float]:
    return [float(v) for v in p] + [float(v) for v in _quat(R)]


def _link_pose(link):
    """World pose of a sapien articulation link (API differs across 3.0 betas)."""
    for attr in ("get_entity_pose", "get_pose"):
        fn = getattr(link, attr, None)
        if fn is not None:
            return fn()
    return link.entity.get_pose()


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


class RoboTwinServer:
    def __init__(self, task_name: str, task_config: str, head_camera_type: str | None,
                 video_camera: str, video_every: int, expert_check: bool):
        from envs.utils.create_actor import UnStableError  # noqa: F401  (import check)

        self.task_name = task_name
        self.args = load_task_args(task_name, task_config, head_camera_type)
        self.video_camera = video_camera
        self.video_every = max(1, int(video_every))
        self.expert_check = expert_check
        self.env = None
        self.seed: int | None = None
        # Rotation from GaP tool frame to RoboTwin gripper frame, per arm:
        # R_world_rt = R_world_gap @ self._R_gap_rt[arm].
        self._R_gap_rt: dict[str, np.ndarray] = {}
        self._recording = False
        self._frames: list[np.ndarray] = []
        self._steps = 0
        self._success_latched = False
        self._gripper_target = {"left": 1.0, "right": 1.0}

    # -- lifecycle ---------------------------------------------------------

    def _new_env(self):
        module = importlib.import_module(f"envs.{self.task_name}")
        return getattr(module, self.task_name)()

    def _close_env(self):
        if self.env is not None:
            try:
                self.env.close_env(clear_cache=True)
            except Exception:
                _log("close_env failed:\n" + traceback.format_exc())
            self.env = None

    def cmd_reset(self, seed: int = 100000, episode: int = 0, max_tries: int = 50):
        from envs.utils.create_actor import UnStableError

        self._close_env()
        env = None
        s = int(seed)
        for _ in range(int(max_tries)):
            # A failed _init_task_env_ can leave the instance half-built (e.g.
            # a robot without planners), so every attempt starts fresh.
            env = self._new_env()
            try:
                if self.expert_check:
                    env.setup_demo(now_ep_num=episode, seed=s, is_test=True, **self.args)
                    env.play_once()
                    solvable = env.plan_success and env.check_success()
                    env.close_env()
                    if not solvable:
                        _log(f"seed {s}: expert cannot solve, skipping")
                        s += 1
                        continue
                env.setup_demo(now_ep_num=episode, seed=s, is_test=True, **self.args)
                break
            except UnStableError as e:
                _log(f"seed {s}: unstable ({e}), skipping")
                env.close_env()
                s += 1
            except Exception:
                _log(f"seed {s}: setup error, skipping\n" + traceback.format_exc())
                try:
                    env.close_env()
                except Exception:
                    pass
                s += 1
        else:
            raise RuntimeError(f"no usable seed in [{seed}, {s})")
        self.env, self.seed = env, s
        self._frames, self._steps, self._success_latched = [], 0, False
        self._gripper_target = {"left": 1.0, "right": 1.0}
        self._calibrate()
        self._maybe_capture(force=True)
        return {"seed": s, "info": self.cmd_describe()}

    def cmd_close(self):
        self._close_env()
        return True

    # -- calibration -------------------------------------------------------

    def _finger_links(self, arm: str):
        joints = self.env.robot.left_gripper if arm == "left" else self.env.robot.right_gripper
        return [j[0].get_child_link() for j in joints if j and j[0] is not None]

    def _calibrate(self):
        """Measure each hand's closing axis in RoboTwin's gripper frame and
        build the fixed GaP-tool → RoboTwin-gripper rotation."""
        for arm in ARMS:
            ee = np.asarray(self.env.get_arm_pose(arm), dtype=np.float64)
            R_w_rt = _mat(ee[3:])
            links = self._finger_links(arm)
            close_rt = None
            if len(links) >= 2:
                d = _link_pose(links[0]).p - _link_pose(links[1]).p
                close_rt = R_w_rt.T @ np.asarray(d, dtype=np.float64)
                close_rt[0] = 0.0  # drop any component along the approach axis
            if close_rt is None or np.linalg.norm(close_rt) < 1e-6:
                _log(f"{arm}: could not measure finger axis, assuming RoboTwin y")
                close_rt = np.array([0.0, 1.0, 0.0])
            close_rt /= np.linalg.norm(close_rt)
            # Snap to the nearest gripper-frame axis (the URDFs are axis-aligned).
            k = int(np.argmax(np.abs(close_rt)))
            y_g = np.zeros(3)
            y_g[k] = np.sign(close_rt[k]) or 1.0
            z_g = np.array([1.0, 0.0, 0.0])        # approach = RoboTwin x
            x_g = np.cross(y_g, z_g)
            R_rt_g = np.stack([x_g, y_g, z_g], axis=1)  # GaP axes in RT coords
            self._R_gap_rt[arm] = R_rt_g.T
            _log(f"{arm}: close axis in RT frame = {close_rt.round(3)} -> snapped {y_g}")

    # -- conversions -------------------------------------------------------

    def _tcp_gap(self, arm: str) -> list[float]:
        ee = np.asarray(self.env.get_arm_pose(arm), dtype=np.float64)
        R_w_rt = _mat(ee[3:])
        tcp = ee[:3] + R_w_rt[:, 0] * EE_TO_TCP
        R_w_g = R_w_rt @ self._R_gap_rt[arm].T
        return _pose7(tcp, R_w_g)

    def _gap_tcp_to_rt_ee(self, arm: str, pose7) -> list[float]:
        pose7 = np.asarray(pose7, dtype=np.float64)
        R_w_g = _mat(pose7[3:])
        R_w_rt = R_w_g @ self._R_gap_rt[arm]
        ee = pose7[:3] - R_w_rt[:, 0] * EE_TO_TCP
        return _pose7(ee, R_w_rt)

    # -- stepping ----------------------------------------------------------

    def _maybe_capture(self, force: bool = False):
        if not self._recording or (not force and self._steps % self.video_every):
            return
        try:
            self.env._update_render()
            cams = self.env.cameras
            if self.video_camera == "third_view":
                frame = cams.get_observer_rgb()
            else:
                cams.update_picture()
                frame = cams.get_rgb()[self.video_camera]["rgb"]
            self._frames.append(np.asarray(frame, dtype=np.uint8).copy())
        except Exception:
            _log("video capture failed:\n" + traceback.format_exc())
            self._recording = False

    def _scene_step(self):
        self.env.scene.step()
        self._steps += 1
        if self._steps % 25 == 0 and not self._success_latched:
            try:
                if self.env.check_success():
                    self._success_latched = True
            except Exception:
                pass
        self._maybe_capture()

    def _run_control(self, control_seq: dict):
        """``Base_Task.take_dense_action`` with frame capture + success latch."""
        robot = self.env.robot
        n = 0
        for key in ("left_arm", "right_arm"):
            if control_seq.get(key) is not None:
                n = max(n, control_seq[key]["position"].shape[0])
        for key in ("left_gripper", "right_gripper"):
            if control_seq.get(key) is not None:
                n = max(n, control_seq[key]["num_step"])
        for i in range(n):
            for arm in ARMS:
                a = control_seq.get(f"{arm}_arm")
                if a is not None and i < a["position"].shape[0]:
                    robot.set_arm_joints(a["position"][i], a["velocity"][i], arm)
                g = control_seq.get(f"{arm}_gripper")
                if g is not None and i < g["num_step"]:
                    robot.set_gripper(g["result"][i], arm, g["per_step"])
            self._scene_step()
        return n

    def _hold(self, n: int):
        robot = self.env.robot
        for _ in range(int(n)):
            for arm in ARMS:
                robot.set_gripper(self._gripper_target[arm], arm, 0.0)
            self._scene_step()

    # -- commands: state ---------------------------------------------------

    def cmd_describe(self):
        env = self.env
        cfg = self.args
        bases = []
        for arm in ARMS:
            ent = env.robot.left_entity if arm == "left" else env.robot.right_entity
            p = ent.get_root_pose().p
            bases.append([float(v) for v in p])
        objects = {}
        for i, actor in enumerate(getattr(env, "object", []) or []):
            objects[self._object_name(i)] = actor.get_name()
        return {
            "task_name": self.task_name,
            "task_config": cfg["task_config"],
            "seed": self.seed,
            "arm_dof": len(cfg["left_embodiment_config"]["arm_joints_name"][0]),
            "arm_bases": bases,
            "cameras": list(env.cameras.get_config().keys()),
            "home_joints": [list(map(float, env.robot.left_homestate)),
                            list(map(float, env.robot.right_homestate))]
            if hasattr(env.robot, "left_homestate") else None,
            "table_z": 0.74 + float(getattr(env, "table_z_bias", 0.0)),
            "objects": objects,
            "instruction": "Pack the objects into the box, then close both box flaps.",
            "step_limit": getattr(env, "step_lim", None),
        }

    def _object_name(self, i: int) -> str:
        names = getattr(self.env, "object_modelnames", None) or []
        raw = names[i] if i < len(names) else f"object{i}"
        base = raw.split("_", 1)[1] if "_" in raw and raw.split("_", 1)[0].isdigit() else raw
        return f"{base}_{i}"

    def cmd_get_obs(self, cameras: list | None = None):
        env = self.env
        raw = env.get_obs()
        out: dict = {"cameras": {}, "arms": [], "objects": {}, "sim_step": self._steps}
        for name, cam in raw["observation"].items():
            if cameras and name not in cameras:
                continue
            ext = np.eye(4)
            ext[:3, :4] = np.asarray(cam["extrinsic_cv"], dtype=np.float64)
            cam2world = np.linalg.inv(ext)
            entry = {
                "rgb": np.ascontiguousarray(cam["rgb"], dtype=np.uint8),
                "intrinsics": np.asarray(cam["intrinsic_cv"], dtype=np.float64),
                "pose": _pose7(cam2world[:3, 3], cam2world[:3, :3]),
            }
            if "depth" in cam:
                entry["depth"] = (np.asarray(cam["depth"], dtype=np.float32) / 1000.0)
            out["cameras"][name] = entry
        for arm in ARMS:
            js = (env.robot.get_left_arm_real_jointState() if arm == "left"
                  else env.robot.get_right_arm_real_jointState())
            out["arms"].append({
                "name": arm,
                "joints": [float(v) for v in js[:-1]],
                "gripper": float(js[-1]),
                "tcp_pose": self._tcp_gap(arm),
            })
        for i, actor in enumerate(getattr(env, "object", []) or []):
            p = actor.get_pose()
            out["objects"][self._object_name(i)] = [float(v) for v in p.p] + [float(v) for v in p.q]
        box = getattr(env, "box", None)
        if box is not None:
            p = box.get_pose()
            out["objects"]["box"] = [float(v) for v in p.p] + [float(v) for v in p.q]
            out["box_qpos"] = [float(v) for v in box.get_qpos()]
        out["success"] = bool(self._success_latched or env.check_success())
        return out

    def cmd_check_success(self):
        now = bool(self.env.check_success())
        self._success_latched = self._success_latched or now
        return {"success": bool(self._success_latched), "success_now": now}

    # -- commands: motion --------------------------------------------------

    def _plan(self, arm: str, rt_pose7):
        robot = self.env.robot
        plan = robot.left_plan_path if arm == "left" else robot.right_plan_path
        return plan(list(rt_pose7))

    def _arm_qpos(self, arm: str) -> np.ndarray:
        robot = self.env.robot
        planner = robot.left_planner if arm == "left" else robot.right_planner
        ent = robot.left_entity if arm == "left" else robot.right_entity
        qpos = ent.get_qpos()
        idx = [planner.all_joints.index(n) for n in planner.active_joints_name if n in planner.all_joints]
        return np.asarray([qpos[i] for i in idx], dtype=np.float64)

    def _ik_near(self, arm: str, rt_pose7, q_ref: np.ndarray):
        """cuRobo IK (table-aware) for a RoboTwin ee pose; returns the solution
        closest to ``q_ref`` in joint space, or None. Mirrors the frame
        handling of ``CuroboPlanner.plan_path`` (non-aloha branch)."""
        import torch
        from curobo.types.math import Pose as CuroboPose

        robot = self.env.robot
        planner = robot.left_planner if arm == "left" else robot.right_planner
        n_seeds = 16
        solvers = self.__dict__.setdefault("_ik_solvers", {})
        if arm not in solvers:
            # MotionGen's own IK is CUDA-graph captured for its plan_single
            # problem shape; a separate solver (same robot yml, same table-only
            # world as CuroboPlanner) can take our seeds.
            from curobo.geom.sdf.world import CollisionCheckerType
            from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

            o = planner.robot_origion_pose
            world = {"cuboid": {"table": {"dims": [0.7, 2, 0.04],
                                          "pose": [o.p[1], 0.0, 0.74 - o.p[2], 1, 0, 0, 0.0]}}}
            cfg = IKSolverConfig.load_from_robot_config(
                planner.yml_path, world, num_seeds=n_seeds, use_cuda_graph=False,
                collision_checker_type=CollisionCheckerType.PRIMITIVE)
            solvers[arm] = IKSolver(cfg)
        tgt = robot._trans_from_gripper_to_endlink(list(rt_pose7), arm_tag=arm)
        base = np.concatenate([np.array(planner.robot_origion_pose.p), np.array(planner.robot_origion_pose.q)])
        p, q = planner._trans_from_world_to_base(base, np.concatenate([np.array(tgt.p), np.array(tgt.q)]))
        p = np.asarray(p, dtype=np.float64) + np.asarray(planner.frame_bias[:3], dtype=np.float64)
        # one seed at q_ref (cuRobo pads the rest with random seeds); retract
        # toward q_ref so the nearest branch wins ties.
        ref = torch.as_tensor(q_ref, dtype=torch.float32).cuda()
        res = solvers[arm].solve_single(CuroboPose.from_list(list(p) + list(q)),
                                        retract_config=ref.view(1, -1), seed_config=ref.view(1, 1, -1),
                                        return_seeds=n_seeds, num_seeds=n_seeds)
        sols = res.solution.reshape(-1, q_ref.shape[0]).cpu().numpy()
        ok = res.success.reshape(-1).cpu().numpy().astype(bool)
        if not ok.any():
            return None
        sols = sols[ok]
        return sols[int(np.argmin(np.max(np.abs(sols - q_ref), axis=1)))]

    def _move_linear(self, arm: str, start: np.ndarray, goal: np.ndarray):
        """Straight-line TCP motion: chain IK over 1 cm waypoints (each seeded
        from the previous solution), then joint-interpolate through them.
        Stops before any waypoint that would need a joint jump (no continuous
        straight-line path, e.g. a wrist flip)."""
        dist = float(np.linalg.norm(goal[:3] - start[:3]))
        n = max(1, int(np.ceil(dist / 0.01)))
        q0, q1 = start[3:], goal[3:]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q_prev = self._arm_qpos(arm)
        path = [q_prev]
        status = "Success"
        for k in range(1, n + 1):
            t = k / n
            quat = (1 - t) * q0 + t * q1
            wp = np.concatenate([(1 - t) * start[:3] + t * goal[:3], quat / np.linalg.norm(quat)])
            sol = self._ik_near(arm, self._gap_tcp_to_rt_ee(arm, wp), q_prev)
            if sol is None:
                status = "IK failed"
                break
            if np.max(np.abs(sol - q_prev)) > 0.35:
                status = "no continuous straight-line path (joint jump)"
                break
            path.append(sol)
            q_prev = sol
        if len(path) == 1:
            return {"success": False, "status": status, "steps": 0, "tcp_pose": self._tcp_gap(arm)}
        dense = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            m = max(1, int(np.ceil(np.max(np.abs(b - a)) / 0.004)))
            dense.extend(a + (b - a) * (j / m) for j in range(1, m + 1))
        pos = np.asarray(dense[1:])
        vel = np.gradient(np.asarray(dense), axis=0)[1:] * 250.0
        return {"success": status == "Success", "status": status,
                "steps": self._run_control({f"{arm}_arm": {"position": pos, "velocity": vel}})}

    def cmd_move_to_pose(self, arm: str, pose: list, linear: bool = False):
        """Plan (RoboTwin cuRobo, table-aware) to a GaP TCP pose and execute.

        ``linear`` moves the TCP along a straight line via chained IK
        (RoboTwin's planner has no Cartesian mode)."""
        start = np.asarray(self._tcp_gap(arm), dtype=np.float64)
        goal = np.asarray(pose, dtype=np.float64)
        if linear:
            r = self._move_linear(arm, start, goal)
            steps = r["steps"]
            if not r["success"]:
                self._hold(10)
                return {"success": False, "status": r["status"], "steps": steps,
                        "tcp_pose": self._tcp_gap(arm)}
        else:
            res = self._plan(arm, self._gap_tcp_to_rt_ee(arm, goal))
            if res is None or res.get("status") != "Success":
                return {"success": False, "status": (res or {}).get("status", "no result"),
                        "steps": 0, "tcp_pose": self._tcp_gap(arm)}
            steps = self._run_control({f"{arm}_arm": res})
        self._hold(10)
        actual = np.asarray(self._tcp_gap(arm))
        return {"success": True, "status": "Success", "steps": steps,
                "tcp_pose": actual.tolist(),
                "position_error": float(np.linalg.norm(actual[:3] - goal[:3]))}

    def cmd_move_to_joints(self, arm: str, joints: list, max_step_rad: float = 0.01):
        robot = self.env.robot
        cur = np.asarray((robot.get_left_arm_real_jointState() if arm == "left"
                          else robot.get_right_arm_real_jointState())[:-1], dtype=np.float64)
        tgt = np.asarray(joints, dtype=np.float64)[: cur.shape[0]]
        n = max(1, int(np.ceil(np.max(np.abs(tgt - cur)) / max_step_rad)))
        pos = np.linspace(cur, tgt, n + 1)[1:]
        vel = np.zeros_like(pos)
        self._run_control({f"{arm}_arm": {"position": pos, "velocity": vel}})
        self._hold(30)
        return {"success": True, "steps": n}

    def cmd_go_home(self, arm: str):
        home = self.env.robot.left_original_pose if arm == "left" else self.env.robot.right_original_pose
        res = self._plan(arm, list(home))
        if res is None or res.get("status") != "Success":
            return {"success": False, "status": (res or {}).get("status", "no result")}
        self._run_control({f"{arm}_arm": res})
        self._hold(10)
        return {"success": True}

    def cmd_set_gripper(self, arm: str, fraction: float, settle_steps: int = 0):
        fraction = float(np.clip(fraction, 0.0, 1.0))
        res = self.env.set_gripper(set_tag=arm, **{f"{arm}_pos": fraction})
        self._gripper_target[arm] = fraction
        self._run_control({f"{arm}_gripper": res})
        if settle_steps:
            self._hold(settle_steps)
        robot = self.env.robot
        val = robot.get_left_gripper_val() if arm == "left" else robot.get_right_gripper_val()
        return {"position": float(val)}

    def cmd_wait(self, steps: int = 1):
        self._hold(steps)
        return {"sim_step": self._steps}

    def cmd_finger_contacts(self, arm: str):
        """Names of non-robot actors touching this arm's finger links."""
        names = self._canonical_names()
        fingers = {l.entity.global_id for l in self._finger_links(arm)}
        touching = set()
        for c in self.env.scene.get_contacts():
            ea, eb = c.bodies[0].entity, c.bodies[1].entity
            for mine, other in ((ea, eb), (eb, ea)):
                if mine.global_id in fingers:
                    name = names.get(other.global_id, other.get_name())
                    if not name.startswith("robot_"):
                        touching.add(name)
        return sorted(touching)

    # -- commands: ground-truth world (checkpoints) -------------------------

    def _canonical_names(self) -> dict[int, str]:
        """sapien entity global id → GaP body name. Keyed by id, not name:
        both ARX arms use identical link names and duplicate objects share
        actor names. Robot links get an arm prefix so ``Body.is_grasped``
        recognises them."""
        names: dict[int, str] = {}
        for i, actor in enumerate(getattr(self.env, "object", []) or []):
            names[actor.actor.global_id] = self._object_name(i)
        box = getattr(self.env, "box", None)
        if box is not None:
            for link in box.actor.get_links():
                names[link.entity.global_id] = "box"
        for arm in ARMS:
            ent = self.env.robot.left_entity if arm == "left" else self.env.robot.right_entity
            for link in ent.get_links():
                names[link.entity.global_id] = f"robot_{arm}/{link.get_name()}"
        return names

    @staticmethod
    def _aabb(components) -> tuple[list, list]:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for comp in components:
            try:
                box = np.asarray(comp.compute_global_aabb_tight(), dtype=np.float64)
            except Exception:
                continue
            lo, hi = np.minimum(lo, box[0]), np.maximum(hi, box[1])
        return lo.tolist(), hi.tolist()

    def cmd_world(self, arm: str = "left"):
        import sapien

        env = self.env
        names = self._canonical_names()
        contacts: dict[str, set] = {}
        for c in env.scene.get_contacts():
            ea, eb = c.bodies[0].entity, c.bodies[1].entity
            a = names.get(ea.global_id, ea.get_name())
            b = names.get(eb.global_id, eb.get_name())
            contacts.setdefault(a, set()).add(b)
            contacts.setdefault(b, set()).add(a)
        rigid = sapien.physx.PhysxRigidBaseComponent
        bodies = {}
        for i, actor in enumerate(getattr(env, "object", []) or []):
            name = self._object_name(i)
            comp = actor.actor.find_component_by_type(rigid)
            lo, hi = self._aabb([comp] if comp is not None else [])
            p = actor.get_pose()
            vel = [0.0] * 3
            avel = [0.0] * 3
            try:
                dyn = actor.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                vel, avel = list(dyn.get_linear_velocity()), list(dyn.get_angular_velocity())
            except Exception:
                pass
            bodies[name] = {"position": list(p.p), "quaternion_wxyz": list(p.q),
                            "aabb_lower": lo, "aabb_upper": hi,
                            "linear_velocity": vel, "angular_velocity": avel,
                            "contacts": sorted(contacts.get(name, ()))}
        box = getattr(env, "box", None)
        if box is not None:
            lo, hi = self._aabb(box.actor.get_links())
            p = box.get_pose()
            bodies["box"] = {"position": list(p.p), "quaternion_wxyz": list(p.q),
                             "aabb_lower": lo, "aabb_upper": hi,
                             "linear_velocity": [0.0] * 3, "angular_velocity": [0.0] * 3,
                             "contacts": sorted(contacts.get("box", ())),
                             # check_success's in-box region (x, y bounds; z floor)
                             "cavity_lower": [-0.13, -0.16, 0.74],
                             "cavity_upper": [0.13, 0.05, float(hi[2]) if np.isfinite(hi[2]) else 0.95]}
        robot = env.robot
        js = robot.get_left_arm_real_jointState() if arm == "left" else robot.get_right_arm_real_jointState()
        tcp = self._tcp_gap(arm)
        return {
            "bodies": bodies,
            "robot": {"body_name": f"robot_{arm}", "joint_pos": [float(v) for v in js[:-1]],
                      "ee_position": tcp[:3], "ee_quaternion_wxyz": tcp[3:],
                      "gripper_open_fraction": float(js[-1])},
            "time_s": self._steps * float(env.scene.get_timestep()),
            "box_qpos": [float(v) for v in box.get_qpos()] if box is not None else [],
        }

    # -- commands: video ---------------------------------------------------

    def cmd_enable_video(self, enabled: bool = True, clear: bool = True):
        if clear:
            self._frames = []
        self._recording = bool(enabled)
        if enabled:
            self._maybe_capture(force=True)
        return True

    def cmd_save_video(self, path: str, fps: int = 10, clear: bool = False):
        import imageio

        frames = self._frames
        if not frames:
            return {"saved": False, "frames": 0}
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        imageio.mimwrite(path, frames, fps=int(fps), macro_block_size=1)
        n = len(frames)
        if clear:
            self._frames = []
        return {"saved": True, "frames": n, "path": path}


# ---------------------------------------------------------------------------
# Wire
# ---------------------------------------------------------------------------


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("client closed")
        buf.extend(chunk)
    return bytes(buf)


def _send(conn: socket.socket, obj) -> None:
    data = msgpack.packb(obj, use_bin_type=True)
    conn.sendall(struct.pack(">I", len(data)) + data)


def serve(server: RoboTwinServer, port: int, port_file: str | None) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(1)
    bound = sock.getsockname()[1]
    if port_file:
        with open(port_file + ".tmp", "w") as f:
            f.write(str(bound))
        os.replace(port_file + ".tmp", port_file)
    _log(f"listening on 127.0.0.1:{bound}")
    conn, _ = sock.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        while True:
            (n,) = struct.unpack(">I", _recv_exact(conn, 4))
            req = msgpack.unpackb(_recv_exact(conn, n), raw=False, strict_map_key=False)
            cmd, args = req.get("cmd"), req.get("args") or {}
            t0 = time.time()
            try:
                result = getattr(server, f"cmd_{cmd}")(**args)
                _send(conn, {"ok": True, "result": result})
            except Exception as e:
                _log(f"{cmd} failed:\n" + traceback.format_exc())
                _send(conn, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            _log(f"{cmd} {time.time() - t0:.2f}s")
            if cmd == "close":
                break
    except ConnectionError:
        _log("client disconnected")
    finally:
        server._close_env()
        conn.close()
        sock.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="packing")
    ap.add_argument("--task-config", default="wbcd")
    ap.add_argument("--head-camera-type", default=None,
                    help="override task_config camera.head_camera_type (e.g. Large_D435)")
    ap.add_argument("--video-camera", default="head_camera",
                    help="camera recorded for video (a camera name or 'third_view')")
    ap.add_argument("--video-every", type=int, default=25, help="sim steps per video frame")
    ap.add_argument("--expert-check", action="store_true",
                    help="like the WBCD eval: skip seeds the scripted expert cannot solve")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--port-file", default=None)
    a = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    server = RoboTwinServer(a.task, a.task_config, a.head_camera_type,
                            a.video_camera, a.video_every, a.expert_check)
    serve(server, a.port, a.port_file)


if __name__ == "__main__":
    main()
