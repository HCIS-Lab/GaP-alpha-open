"""Planner joint-range presets of the RoboDojo bridge (gap/envs/robodojo_server.py).

The server imports IsaacLab at module level, so only the preset definitions are taken out of its source.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

SERVER = Path(__file__).resolve().parents[2] / "gap" / "envs" / "robodojo_server.py"
NAMES = {"_PI", "PLANNER_JOINT_PRESETS", "PLANNER_JOINT_LIMITS", "planner_joint_limits"}


def _definitions() -> dict:
    tree = ast.parse(SERVER.read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in NAMES:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(getattr(t, "id", None) in NAMES for t in node.targets):
            keep.append(node)
    ns: dict = {"json": json}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SERVER), "exec"), ns)  # noqa: S102
    return ns


def test_default_is_one_turn_on_every_arm_joint():
    ns = _definitions()
    limits = ns["planner_joint_limits"](ns["PLANNER_JOINT_LIMITS"])
    assert ns["PLANNER_JOINT_LIMITS"] == "one-turn"
    assert sorted(limits) == [f"joint{i}" for i in range(1, 7)]
    assert all(lo == pytest.approx(-math.pi, abs=1e-3) and hi == pytest.approx(math.pi, abs=1e-3)
               for lo, hi in limits.values())


def test_front_keeps_the_old_tabletop_limit_and_urdf_overrides_nothing():
    ns = _definitions()
    f = ns["planner_joint_limits"]
    assert f("front")["joint1"] == [-1.8, 1.8]
    assert f("front")["joint2"] == f("one-turn")["joint2"]
    assert f("urdf") == {} and f("") == {}


def test_json_is_validated():
    f = _definitions()["planner_joint_limits"]
    assert f('{"joint1": [-2.6, 3.1]}') == {"joint1": [-2.6, 3.1]}
    for bad in ('{"joint1": [1, -1]}', '{"joint1": [0]}', "[1, 2]", "not-a-preset"):
        with pytest.raises(ValueError):
            f(bad)
