"""Undo the module-level stubs tests install.

Several tests replace functions on the gap_alpha modules (``U.prepare = ...``, ``S._submit = ...``,
``adapters.get = ...``) and even on ``time`` (``S.time.sleep = ...``) without putting them back, so a later
test (e.g. test_sandbox) would run against the stubs. Snapshot those modules' attributes, ``os.environ`` and
``sys.argv`` before each test and restore them afterwards.
"""
from __future__ import annotations

import os
import sys
import time

import pytest

_MODULES = ("update", "selflearn", "launcher", "validate", "protocol", "snapshots", "analyze", "adapters")


def _watched() -> list:
    mods = [time]
    for name, mod in list(sys.modules.items()):
        if mod is not None and (name in _MODULES or name.startswith("adapters.")):
            mods.append(mod)
    return mods


@pytest.fixture(autouse=True)
def _restore_module_state():
    saved = [(m, dict(vars(m))) for m in _watched()]
    env, argv = dict(os.environ), list(sys.argv)
    yield
    for mod, attrs in saved:
        ns = vars(mod)
        for k in [k for k in ns if k not in attrs]:
            delattr(mod, k)
        for k, v in attrs.items():
            if ns.get(k, object()) is not v:
                setattr(mod, k, v)
    os.environ.clear()
    os.environ.update(env)
    sys.argv[:] = argv
