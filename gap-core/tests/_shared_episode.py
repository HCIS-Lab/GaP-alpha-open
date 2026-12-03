"""One emulated episode for test_rpc_shared.py: a ``gap run`` reduced to its tool bundles.

    python _shared_episode.py SPEC_JSON

The test starts it the way jobs/episode_libero.sh starts ``gap run``: with the episode's own
environment (GAP_EP_TAG, GAP_REHEARSAL_TIMELINE, GAP_SIM_SEED and, for a shared episode,
GAP_SHARED_TOOLS_DIR/BUNDLES), which must be there at exec time for a /proc environ scan
(kill_tagged) to find it. This process first points its fd 2 at the episode's gap_run.log
(O_APPEND), so its stubs and private servers inherit the log as in production. It boots the
spec's bundles with the real ToolBundleManager over a fake skill registry (every bundle is a
stdio-msgpack bundle in ``bundle_dir``), runs the steps, and appends one JSON event per step to
``out`` as it goes, so the test can follow it.

SPEC: {"log", "out", "bundle_dir", "bundles", "call_timeout_s", "steps"}. Steps:
    ["call", tool, kwargs, {"log_has": text}?]  one call; optionally whether the log already
                                                holds ``text`` when the call returns
    ["bg", tool, kwargs] / ["join"]             a call in a thread, its outcome
    ["sleep", s] / ["touch", path] / ["wait", path, timeout_s]
    ["close"]                                   shutdown_all (twice: it must be idempotent)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _jsonable(v: Any) -> Any:
    if hasattr(v, "dtype") and hasattr(v, "shape"):
        return {"ndarray": list(v.shape), "dtype": str(v.dtype),
                "sha1": hashlib.sha1(v.tobytes()).hexdigest()}
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _outcome(fn, *args: Any, **kwargs: Any) -> dict:
    from gap_core.rpc.client import ToolRemoteError

    t0 = time.monotonic()
    try:
        ev: dict[str, Any] = {"ok": _jsonable(fn(*args, **kwargs))}
    except ToolRemoteError as e:
        ev = {"error": "ToolRemoteError", "remote_type": e.remote_type, "str": str(e),
              "remote_tb": e.remote_tb}
    except Exception as e:  # noqa: BLE001 - the test asserts on the class name
        ev = {"error": type(e).__name__, "str": str(e)}
    ev["dt"] = time.monotonic() - t0
    return ev


def main() -> int:
    spec = json.loads(sys.argv[1])
    fd = os.open(spec["log"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 2)
    os.close(fd)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    out = open(spec["out"], "a", buffering=1)

    def emit(op: str, **kw: Any) -> None:
        out.write(json.dumps({"op": op, "t": time.time(), **kw}) + "\n")

    from gap.runtime.tool_bundle_manager import ToolBundleManager

    from gap_core.tools import ToolRegistry

    info = SimpleNamespace(kind="tool", meta=SimpleNamespace(
        serving=SimpleNamespace(protocol="stdio-msgpack", env={}, command=[]),
        bundle_dir=Path(spec["bundle_dir"]), tags=[]))
    skills = SimpleNamespace(get=lambda name: info)
    tools = ToolRegistry()
    mgr = ToolBundleManager(skills, tools, call_timeout_s=spec.get("call_timeout_s"))
    try:
        mgr.boot_all(spec["bundles"])
    except Exception as e:  # noqa: BLE001
        emit("boot", error=type(e).__name__, str=str(e))
        return 0
    clients = {m.bundle: m.client for m in mgr._managed.values()}
    registered = {n: [d.summary, list(d.tags), d.metadata, d.transport]
                  for n, d in sorted(tools.runtime_tools().items())}
    emit("boot", stubs={b: c._proc.pid for b, c in clients.items()},
         argv={b: c._proc.args for b, c in clients.items()},
         registered=registered, env=dict(os.environ))

    bg: list[threading.Thread] = []
    bg_result: list[dict] = []
    closed = False
    for step in spec["steps"]:
        op = step[0]
        if op == "call":
            ev = _outcome(tools.invoke, step[1], None, **step[2])
            if len(step) > 3 and "log_has" in step[3]:
                ev["log_has"] = step[3]["log_has"] in Path(spec["log"]).read_text()
            emit("call", tool=step[1], **ev)
        elif op == "bg":
            t = threading.Thread(target=lambda s=step: bg_result.append(
                _outcome(tools.invoke, s[1], None, **s[2])))
            t.start()
            bg.append(t)
            emit("bg", tool=step[1])
        elif op == "join":
            for t in bg:
                t.join()
            emit("join", results=bg_result)
        elif op == "sleep":
            time.sleep(step[1])
        elif op == "touch":
            Path(step[1]).touch()
            emit("touch", path=step[1])
        elif op == "wait":
            deadline = time.monotonic() + step[2]
            while not Path(step[1]).exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            emit("wait", path=step[1], found=Path(step[1]).exists())
        elif op == "close":
            t0 = time.monotonic()
            mgr.shutdown_all()
            dt = time.monotonic() - t0
            for c in clients.values():
                c.close()  # a second close must be a no-op
            closed = True
            emit("close", dt=dt, rc={b: c._proc.returncode for b, c in clients.items()})
        else:
            raise SystemExit(f"unknown step {step!r}")
    if not closed:
        mgr.shutdown_all()
    emit("end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
