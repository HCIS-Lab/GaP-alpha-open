"""Shared perception servers (gap_core.rpc.broker + gap_core.rpc.attach) on the CPU.

The broker runs as a subprocess, as gap_alpha/jobs/batch.sh starts it. Every episode is a subprocess
too (_shared_episode.py): the real ToolBundleManager and ToolClient, its own gap_run.log, its
own GAP_EP_TAG. Servers start through the production local-venv branch of
:func:`gap_core.rpc.broker.server_command`: ``$LV/tools/fake/bin/python`` is a shell shim that
execs this interpreter. The fake bundle extends test_rpc_roundtrip's with probes of stderr
routing, serialization, failure modes and the server's environment.

Unix socket paths must stay under 108 bytes: socket dirs go under $GAP_SHARED_TOOLS_SOCKROOT
(as in jobs/batch.sh), default /tmp.

Numbering follows the design (T3-T23); T1/T2 live in tests/runtime/test_tool_bundle_manager.py.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pytest

from gap_core.rpc import attach, broker
from gap_core.rpc.client import ToolClient, ToolRemoteError
from gap_core.rpc.codec import decode_frame, encode_frame

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # the GaP-alpha checkout (gap/, gap_alpha/, gap-core/)
EPISODE = HERE / "_shared_episode.py"
PY = sys.executable
SOCKROOT = os.environ.get("GAP_SHARED_TOOLS_SOCKROOT", "/tmp")
MARK = attach.SHARED_LOST_MARK

_TOOLS = textwrap.dedent('''
    """Fake bundle of the shared-server tests."""
    import logging
    import os
    import threading
    import time

    import numpy as np
    from gap_core.tools import tool

    os.write(2, b"fake bundle: import-time banner\\n")  # boot output: the batch log only
    _log = logging.getLogger("fake")
    _lock = threading.Lock()
    _state = {"active": 0, "max": 0, "seq": 0, "count": 0}


    @tool(name="fake.echo", summary="Echo input back as result", tags=("test",))
    def echo(message: str, count: int = 1) -> dict:
        return {"message": message, "count": count}


    @tool(name="fake.add", summary="Add two ints", tags=("test",))
    def add(a: int, b: int) -> dict:
        return {"sum": a + b}


    @tool(name="fake.numpy_double", summary="Double an ndarray", tags=("test",))
    def numpy_double(image) -> dict:
        return {"result": np.asarray(image) * 2}


    @tool(name="fake.raise_runtime", summary="Always raises", tags=("test",))
    def raise_runtime(why: str) -> dict:
        raise RuntimeError(f"intentional: {why}")


    @tool(name="fake.say", summary="stderr lines of four kinds plus a partial one", tags=("test",))
    def say(tag: str, n: int) -> dict:
        _log.error("say %s/%d logging", tag, n)
        print(f"say {tag}/{n} print")
        os.write(2, f"say {tag}/{n} fd2\\n".encode())
        os.write(1, f"say {tag}/{n} fd1\\n".encode())
        os.write(2, f"say {tag}/{n} partial".encode())
        return {"tag": tag, "n": n}


    @tool(name="fake.oom", summary="A CUDA out-of-memory error", tags=("test",))
    def oom() -> dict:
        _log.error("SAM3 inference failed: CUDA out of memory. Tried to allocate 20.00 MiB")
        raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")


    @tool(name="fake.cuda_fatal", summary="A sticky CUDA error", tags=("test",))
    def cuda_fatal() -> dict:
        raise RuntimeError("CUDA error: an illegal memory access was encountered")


    @tool(name="fake.raise_as", summary="Log and raise an exception of class `kind`, optionally "
          "wrapped as sam3's tools wrap theirs", tags=("test",))
    def raise_as(kind: str, message: str, wrap: str = "") -> dict:
        exc = type(kind, (RuntimeError,), {})(message)
        _log.error("%s: %s", kind, message)
        if wrap:
            from gap_core.errors import PerceptionFailed
            raise PerceptionFailed(f"{wrap}{exc}") from exc
        raise exc


    @tool(name="fake.crash", summary="Abort the server", tags=("test",))
    def crash(delay: float = 0.0, touch: str = "") -> dict:
        if touch:
            open(touch, "w").close()
        time.sleep(delay)
        os.write(2, b"fake.crash: aborting now\\n")
        os.abort()


    @tool(name="fake.sleep", summary="Sleep (fail: raise first, as a model load that failed)",
          tags=("test",))
    def sleep(seconds: float, touch: str = "", fail: bool = False) -> dict:
        if touch:
            open(touch, "w").close()
        if fail:
            raise RuntimeError("model load failed")
        time.sleep(seconds)
        return {"slept": seconds}


    @tool(name="fake.env", summary="The server's environment and cwd", tags=("test",))
    def env() -> dict:
        return {"env": dict(os.environ), "cwd": os.getcwd()}


    @tool(name="fake.pid", summary="The server's pid", tags=("test",))
    def pid() -> dict:
        return {"pid": os.getpid()}


    @tool(name="fake.inflight", summary="Concurrent entries seen so far, and a sequence number",
          tags=("test",))
    def inflight(tag: str) -> dict:
        with _lock:
            _state["active"] += 1
            _state["max"] = max(_state["max"], _state["active"])
            _state["seq"] += 1
            seq = _state["seq"]
        time.sleep(0.05)
        with _lock:
            _state["active"] -= 1
        return {"max": _state["max"], "seq": seq, "tag": tag}


    @tool(name="fake.counter", summary="Stateful (not allowlisted)", tags=("test",))
    def counter() -> dict:
        _state["count"] += 1
        return {"count": _state["count"]}


    @tool(name="fake.counter_value", summary="Read the counter", tags=("test",))
    def counter_value() -> dict:
        return {"count": _state["count"]}
''').lstrip()

#: the test allowlist: every fake tool but the stateful counter, plus an unknown name, so the
#: server's own "not found" error can be compared
ALLOWED = ("fake.echo", "fake.add", "fake.numpy_double", "fake.raise_runtime", "fake.nope",
           "fake.say", "fake.oom", "fake.cuda_fatal", "fake.raise_as", "fake.crash", "fake.sleep",
           "fake.env", "fake.pid", "fake.inflight", "fake.counter_value")

def _torch_cuda_error(what: str, enum: str) -> str:
    """torch 2.12's text of a CUDA runtime error (torch.AcceleratorError), verbatim as real episodes
    logged it: every one ends with the TORCH_USE_CUDA_DSA hint."""
    return (f"CUDA error: {what}\nSearch for `{enum}' in https://docs.nvidia.com/cuda/cuda-runtime-api/"
            "group__CUDART__TYPES.html for more information.\nCUDA kernel errors might be "
            "asynchronously reported at some other API call, so the stacktrace below might be "
            "incorrect.\nFor debugging consider passing CUDA_LAUNCH_BLOCKING=1\n"
            "Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.\n")


RUNTIME_OOM = _torch_cuda_error("out of memory", "cudaErrorMemoryAllocation")


# ---------------------------------------------------------------------------- helpers


def _snapshots():
    """gap_alpha/snapshots.py, the module whose log rules classify episodes."""
    sys.path.insert(0, str(ROOT / "gap_alpha"))
    try:
        import snapshots
    finally:
        sys.path.pop(0)
    return snapshots


def _tagged(key: str, value: str) -> set[int]:
    """Our processes whose environment holds ``key=value``: episode_libero.sh's kill_tagged
    and job_wrapper.sh's GPUQ_SHIM_TAG sweep (grep -qxzF over /proc/<pid>/environ)."""
    want = f"{key}={value}".encode()
    found = set()
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if want in (d / "environ").read_bytes().split(b"\0"):
                found.add(int(d.name))
        except OSError:
            pass
    return found


def _kill_tagged(key: str, value: str) -> None:
    for pid in _tagged(key, value):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _alive(pid: int) -> bool:
    """Running: a zombie (exited, not yet reaped by its parent) is not."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state not in ("Z", "X")


def _group_gone(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


def _until(pred, timeout: float, what: str):
    deadline = time.monotonic() + timeout
    while True:
        v = pred()
        if v:
            return v
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout} s waiting for {what}")
        time.sleep(0.02)


def _read_frame(f) -> bytes:
    head = f.read(4)
    assert len(head) == 4, f"no frame (got {head!r})"
    body = f.read(struct.unpack(">I", head)[0])
    return head + body


class Episode:
    def __init__(self, job: Job, name: str, steps: list, *, shared: bool = True,
                 bundle_dir: Path | None = None, env: dict | None = None,
                 call_timeout_s: float | None = None) -> None:
        self.name = name
        self.dir = job.tmp / name
        self.dir.mkdir()
        self.log = self.dir / "gap_run.log"
        self.out = self.dir / "events.jsonl"
        self.tag = f"gap-ep-test-{name}-{uuid.uuid4().hex[:8]}"
        e = {**job.env, "GAP_EP_TAG": self.tag, "GAP_SIM_SEED": str(len(name) * 7919),
             "GAP_REHEARSAL_TIMELINE": str(self.dir / "rehearsal.jsonl")}
        if shared:
            e.update(GAP_SHARED_TOOLS_DIR=str(job.dir), GAP_SHARED_TOOLS_BUNDLES="fake")
        e.update(env or {})
        spec = {"log": str(self.log), "out": str(self.out),
                "bundle_dir": str(bundle_dir or job.fake.bundle), "bundles": ["fake"],
                "call_timeout_s": call_timeout_s, "steps": steps}
        self.proc = subprocess.Popen([PY, str(EPISODE), json.dumps(spec)], env=e,
                                     stdout=subprocess.DEVNULL)

    def events(self, op: str | None = None) -> list[dict]:
        if not self.out.exists():
            return []
        evs = [json.loads(ln) for ln in self.out.read_text().splitlines() if ln.strip()]
        return [e for e in evs if op is None or e["op"] == op]

    def event(self, op: str, timeout: float = 30.0) -> dict:
        return _until(lambda: (self.events(op) or [None])[0], timeout, f"{self.name} {op}")

    def finish(self, timeout: float = 60.0) -> list[dict]:
        assert self.proc.wait(timeout) == 0, self.text()
        return self.events()

    def calls(self) -> list[dict]:
        return self.events("call")

    def text(self) -> str:
        return self.log.read_text(errors="replace") if self.log.exists() else ""


class Job:
    """One batch job's view: a broker serving the fake bundle, and its episodes."""

    def __init__(self, fake, tmp: Path, env: dict | None = None, bundles: str = "fake") -> None:
        self.fake = fake
        self.tmp = tmp
        self.tag = f"batchjob-test-{uuid.uuid4().hex[:8]}"
        base = {k: v for k, v in os.environ.items()
                if not k.startswith("GAP_SHARED_") and k not in broker.STRIP
                and k != "GPUQ_SHIM_TAG"}
        self.env = {**base, "PYTHONPATH": f"{ROOT}{os.pathsep}{ROOT / 'gap-core' / 'src'}",
                    "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
                    "GAP_LOCAL_VENV_ROOT": str(fake.lv), "GAP_TOOL_CALL_TIMEOUT_S": "3600",
                    "GPUQ_SHIM_TAG": self.tag}
        self.dir = Path(tempfile.mkdtemp(prefix="gapsh-t", dir=SOCKROOT))
        self.sock = self.dir / "fake.sock"
        self.batch = tmp / "batch.log"
        benv = {**self.env, "GAP_SHARED_TOOLS_TEST": "1",
                "GAP_SHARED_TOOLS_TEST_ALLOW": "fake=" + ",".join(ALLOWED), **(env or {})}
        with open(self.batch, "ab") as log:
            self.proc = subprocess.Popen(
                [PY, "-m", "gap_core.rpc.broker", "serve", "--dir", str(self.dir),
                 "--bundles", bundles],
                env=benv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def ready(self) -> Job:
        _until(lambda: (self.dir / "READY").exists() or self.proc.poll() is not None, 15,
               "READY")
        assert (self.dir / "READY").exists(), self.log()
        return self

    def episode(self, name: str, steps: list, **kw) -> Episode:
        return Episode(self, name, steps, **kw)

    def log(self) -> str:
        return self.batch.read_text(errors="replace")

    def server_pids(self) -> list[int]:
        return [int(p) for p in re.findall(r"generation \d+ up \(pid (\d+)", self.log())]

    def raw_stub(self, name: str, bundle_dir: Path | None = None) -> subprocess.Popen:
        """A stub driven by hand, for byte-level checks (ToolClient hides the raw frames)."""
        d = self.tmp / name
        d.mkdir()
        env = {**self.env, "GAP_EP_TAG": f"gap-ep-test-{name}",
               "GAP_REHEARSAL_TIMELINE": str(d / "rehearsal.jsonl")}
        with open(d / "gap_run.log", "ab") as log:
            return subprocess.Popen(
                [PY, "-I", "-S", attach.__file__, "--socket", str(self.sock), "--bundle", "fake",
                 "--bundle-dir", str(bundle_dir or self.fake.bundle)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(10)
        _kill_tagged("GPUQ_SHIM_TAG", self.tag)  # job_wrapper.sh's end-of-job sweep
        shutil.rmtree(self.dir, ignore_errors=True)


def _raw_hello(job: Job, name: str, bundle_dir: Path) -> socket.socket:
    """An attach by hand: a hello on the bundle's socket, nothing read yet."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(str(job.sock))
    hello = {"proto": attach.PROTO, "bundle": "fake", "bundle_dir": str(bundle_dir),
             "pid": os.getpid(), "env": {**job.env, "GAP_REHEARSAL_TIMELINE": f"/x/{name}/t.jsonl"}}
    attach.send_record(s, attach.HELLO, json.dumps(hello).encode())
    return s


def _direct_server(fake, env: dict) -> subprocess.Popen:
    """A private server started by hand (the frames ToolClient would see)."""
    return subprocess.Popen([PY, "-m", "gap_core.rpc.server", "--bundle", "fake"],
                            cwd=fake.bundle, env=env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def _roundtrip(proc: subprocess.Popen, raw: bytes) -> bytes:
    proc.stdin.write(raw)
    proc.stdin.flush()
    return _read_frame(proc.stdout)


def _private_client(fake, env: dict) -> ToolClient:
    return ToolClient("fake", fake.bundle, use_uv=False, env=env,
                      command=[PY, "-m", "gap_core.rpc.server", "--bundle", "fake"])


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    base = tmp_path_factory.mktemp("shared")
    bundle = base / "bundles" / "fake"
    bundle.mkdir(parents=True)
    (bundle / "tools.py").write_text(_TOOLS)
    shim = base / "lv" / "tools" / "fake" / "bin" / "python"
    shim.parent.mkdir(parents=True)
    shim.write_text(f'#!/bin/sh\nexec "{PY}" "$@"\n')
    shim.chmod(0o755)
    return type("Fake", (), {"base": base, "bundle": bundle, "lv": base / "lv"})


@pytest.fixture
def make_job(fake, tmp_path):
    jobs: list[Job] = []

    def make(env: dict | None = None, bundles: str = "fake", sub: str = "job") -> Job:
        d = tmp_path / sub
        d.mkdir()
        jobs.append(Job(fake, d, env, bundles))
        return jobs[-1]

    yield make
    for j in jobs:
        j.close()


@pytest.fixture
def job(make_job) -> Job:
    return make_job().ready()


# ---------------------------------------------------------------------------- identity


def test_t3_catalog_identity(fake, job):
    """Every episode receives the server's own handshake frame, byte for byte, and its
    ToolBundleManager registers exactly what it registers with a private server."""
    direct = _direct_server(fake, job.env)
    stub = job.raw_stub("raw")
    try:
        assert _read_frame(stub.stdout) == _read_frame(direct.stdout)
    finally:
        for p in (direct, stub):
            p.stdin.close()
            p.wait(10)
    assert stub.returncode == 0

    shared = job.episode("shared", [["close"]])
    private = job.episode("private", [["close"]], shared=False)
    shared.finish()
    private.finish()
    s, p = shared.event("boot"), private.event("boot")
    assert s["registered"] == p["registered"] and "fake.say" in s["registered"]
    assert "attach.py" in " ".join(s["argv"]["fake"]) and "--socket" in s["argv"]["fake"]
    assert p["argv"]["fake"][0] == str(fake.lv / "tools" / "fake" / "bin" / "python")


def test_t4_reply_identity(fake, job):
    """Raw replies through the broker equal a private server's replies to the same request
    bytes: results, ndarrays, remote errors, unknown tools and protocol errors alike."""
    image = (np.arange(512 * 800 * 3) % 251).astype(np.uint8).reshape(512, 800, 3)
    requests = [
        {"id": "req-1", "kind": "call", "tool": "fake.echo", "args": {"message": "hi", "count": 3}},
        {"id": "req-2", "kind": "call", "tool": "fake.add", "args": {"a": 2, "b": 40}},
        {"id": "req-3", "kind": "call", "tool": "fake.numpy_double", "args": {"image": image}},
        {"id": "req-4", "kind": "call", "tool": "fake.raise_runtime", "args": {"why": "kaboom"}},
        {"id": "req-5", "kind": "call", "tool": "fake.nope", "args": {"x": 1}},
        {"id": "req-6", "kind": "ping"},
        {"id": "req-7", "kind": "call", "tool": "fake.echo", "args": [1, 2]},
    ]
    direct = _direct_server(fake, job.env)
    stub = job.raw_stub("raw")
    try:
        for p in (direct, stub):
            _read_frame(p.stdout)  # the catalog
        for req in requests:
            raw = encode_frame(req)
            want, got = _roundtrip(direct, raw), _roundtrip(stub, raw)
            assert got == want, req["id"]
        doubled = decode_frame(io.BytesIO(_roundtrip(stub, encode_frame(requests[2]))))
        np.testing.assert_array_equal(doubled["result"]["result"], image * 2)
    finally:
        for p in (direct, stub):
            p.stdin.close()
            p.wait(10)

    # the same through ToolClient: an identical ToolRemoteError
    ep = job.episode("ep", [["call", "fake.raise_runtime", {"why": "kaboom"}], ["close"]])
    ep.finish()
    shared = ep.calls()[0]
    with _private_client(fake, job.env) as c, pytest.raises(ToolRemoteError) as exc:
        c.call("fake.raise_runtime", why="kaboom")
    assert (shared["error"], shared["remote_type"], shared["str"], shared["remote_tb"]) == (
        "ToolRemoteError", exc.value.remote_type, str(exc.value), exc.value.remote_tb)


def test_t5_server_command_mirrors_toolclient(fake, monkeypatch):
    """The broker spawns a server exactly as a private ToolClient would: argv, environment,
    cwd and session, on both the `uv run` and the node-local venv path."""
    seen: list[tuple[list, dict]] = []

    class Spawned(Exception):
        pass

    def popen(argv, **kw):
        seen.append((list(argv), kw))
        raise Spawned

    monkeypatch.setattr(subprocess, "Popen", popen)
    serving_env = {"GAP_SAM3_DEVICE": "cuda:0"}
    for lv in (None, fake.lv):
        if lv is None:
            monkeypatch.delenv("GAP_LOCAL_VENV_ROOT", raising=False)
        else:
            monkeypatch.setenv("GAP_LOCAL_VENV_ROOT", str(lv))
        seen.clear()
        with pytest.raises(Spawned):
            ToolClient("fake", fake.bundle, env=serving_env)
        with pytest.raises(Spawned):
            broker.start_server("fake", str(fake.bundle), {**os.environ, **serving_env})
        (argv_c, kw_c), (argv_b, kw_b) = seen
        assert argv_b == argv_c
        assert kw_b["env"] == kw_c["env"]
        assert kw_b["cwd"] == kw_c["cwd"] == str(fake.bundle)
        assert kw_b["start_new_session"] is kw_c["start_new_session"] is True
        assert (argv_b, kw_b["env"]) == broker.server_command(
            "fake", str(fake.bundle), {**os.environ, **serving_env})
        if lv is None:
            assert argv_b[:4] == ["uv", "run", "--project", str(fake.bundle)]
        else:
            assert argv_b[0] == str(lv / "tools" / "fake" / "bin" / "python")
            assert kw_b["env"]["VIRTUAL_ENV"] == str(lv / "tools" / "fake")


def test_t6_environment(fake, job):
    """The server runs with the first episode's environment minus STRIP; later episodes that
    differ only in STRIP keys attach silently, other keys give a note, CRITICAL keys a refusal."""
    a = job.episode("A", [["call", "fake.env", {}], ["close"]])
    a.finish()
    episode_env = a.event("boot")["env"]
    server_env = a.calls()[0]["ok"]["env"]
    venv = fake.lv / "tools" / "fake"
    expected = {k: v for k, v in episode_env.items()
                if k not in broker.STRIP and not k.startswith("GAP_SHARED_")}
    expected.update(VIRTUAL_ENV=str(venv), PATH=f"{venv / 'bin'}{os.pathsep}{episode_env['PATH']}")
    # the venv shim is a /bin/sh script: it keeps its own PWD/SHLVL/_ and drops the entries whose
    # names are no shell identifiers (bash's exported functions), for a private server alike
    def by_shell(e: dict) -> dict:
        return {k: v for k, v in e.items() if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)
                and k not in ("PWD", "OLDPWD", "SHLVL", "_")}

    assert by_shell(server_env) == by_shell(expected)
    assert "GAP_EP_TAG" not in server_env and "GAP_SIM_SEED" not in server_env
    assert "GAP_REHEARSAL_TIMELINE" not in server_env
    assert server_env["GPUQ_SHIM_TAG"] == job.tag

    b = job.episode("B", [["call", "fake.add", {"a": 1, "b": 1}], ["close"]])
    b.finish()
    assert b.calls()[0]["ok"] == {"sum": 2} and "differs" not in job.log()

    c = job.episode("C", [["call", "fake.add", {"a": 1, "b": 2}], ["close"]], env={"FOO": "x"})
    c.finish()
    assert c.calls()[0]["ok"] == {"sum": 3}
    assert re.search(r"environment of \S+/C differs from generation 1's in FOO", job.log())

    d = job.episode("D", [["close"]], env={"OMP_NUM_THREADS": "3"})
    d.finish()
    assert d.event("boot")["error"] == "ToolBundleStartupError"
    assert f"{MARK} shared fake server lost: environment mismatch: OMP_NUM_THREADS" in d.text()
    assert len(job.server_pids()) == 1


# ---------------------------------------------------------------------------- serving


def test_t7_stderr_reaches_the_caller(fake, job):
    """3 concurrent episodes x 20 calls: each log holds exactly its own stderr lines (Python
    logging, print, fd 2, fd 1 and a partial line), all of them by the time call() returns;
    boot output goes to the batch log only."""
    go = job.tmp / "go"
    eps = []
    for tag in ("aa", "bb", "cc"):
        steps = [["wait", str(go), 30]] + [
            ["call", "fake.say", {"tag": tag, "n": n}, {"log_has": f"say {tag}/{n} partial"}]
            for n in range(20)] + [["close"]]
        eps.append((tag, job.episode(tag, steps)))
    for _, ep in eps:
        ep.event("boot")
    go.touch()
    for tag, ep in eps:
        ep.finish()
        calls = ep.calls()
        assert all(c["ok"] == {"tag": tag, "n": n} and c["log_has"] for n, c in enumerate(calls))
        text = ep.text()
        for n in range(20):
            for kind in ("logging", "print", "fd2", "fd1", "partial"):
                assert text.count(f"say {tag}/{n} {kind}") == 1, (tag, n, kind)
        for other in {"aa", "bb", "cc"} - {tag}:
            assert f"say {other}/" not in text
        assert "import-time banner" not in text
        assert text.count("[shared-tools] fake.say gen=1 queue_s=") == 20
    assert "[fake#1] fake bundle: import-time banner" in job.log()


def test_t8_calls_are_serialized_in_fifo_order(fake, job):
    """One call in flight at a time, served in arrival order, each with its queue line."""
    go = job.tmp / "go"
    eps = [job.episode(t, [["wait", str(go), 30]]
                       + [["call", "fake.inflight", {"tag": t}]] * 30 + [["close"]])
           for t in ("aa", "bb", "cc")]
    for ep in eps:
        ep.event("boot")
    go.touch()
    for ep in eps:
        ep.finish()
        calls = ep.calls()
        assert len(calls) == 30 and all(c["ok"]["max"] == 1 for c in calls)
        assert ep.text().count("[shared-tools] fake.inflight gen=1 queue_s=") == 30

    started, rb, rc = job.tmp / "started", job.tmp / "rb", job.tmp / "rc"
    b = job.episode("B", [["touch", str(rb)], ["wait", str(started), 30],
                          ["call", "fake.inflight", {"tag": "B"}], ["close"]])
    c = job.episode("C", [["touch", str(rc)], ["wait", str(started), 30], ["sleep", 0.3],
                          ["call", "fake.inflight", {"tag": "C"}], ["close"]])
    a = job.episode("A", [["wait", str(rb), 30], ["wait", str(rc), 30],
                          ["call", "fake.sleep", {"seconds": 1.5, "touch": str(started)}],
                          ["close"]])
    for ep in (a, b, c):
        ep.finish()
    assert b.calls()[0]["ok"]["seq"] < c.calls()[0]["ok"]["seq"]
    queue_s = float(re.search(r"fake\.inflight gen=1 queue_s=([\d.]+)", b.text()).group(1))
    assert queue_s >= 1.4


def test_t9_oom_stays_the_callers(fake, job):
    """A CUDA OOM is the caller's own error: its text reaches only the caller's log (so
    snapshots.cuda_oom retries that one episode), and the server and co-runners carry on."""
    S = _snapshots()
    go = job.tmp / "go"
    a = job.episode("A", [["call", "fake.pid", {}], ["wait", str(go), 30], ["call", "fake.oom", {}],
                          ["call", "fake.pid", {}], ["close"]])
    others = [job.episode(n, [["call", "fake.pid", {}], ["wait", str(go), 30]]
                          + [["call", "fake.echo", {"message": n}]] * 10
                          + [["call", "fake.pid", {}], ["close"]]) for n in ("B", "C")]
    for ep in (a, *others):
        ep.event("call")
    go.touch()
    for ep in (a, *others):
        ep.finish()
        pids = {c["ok"]["pid"] for c in ep.calls() if c["tool"] == "fake.pid"}
        assert pids == set(job.server_pids()) and len(pids) == 1
        assert MARK not in ep.text()
    oom = a.calls()[1]
    assert oom["error"] == "ToolRemoteError" and "CUDA out of memory" in oom["str"]
    assert S.cuda_oom(a.text())
    for ep in others:
        assert not S.cuda_oom(ep.text())
        assert all("ok" in c for c in ep.calls())
    assert "lost" not in job.log()


def test_t9_sticky_pattern_spares_allocation_failures():
    """STICKY_CUDA over error frames as the broker sees them ("<type>: <message>"): torch's CUDA
    runtime OOM carries the TORCH_USE_CUDA_DSA hint about "device-side assertions", which must
    not make it sticky; a triggered assert, an illegal access or a failed launch are."""
    S = _snapshots()
    oom = [("AcceleratorError", RUNTIME_OOM),
           ("PerceptionFailed", f"SAM3 box prompt inference failed: {RUNTIME_OOM}"),
           ("OutOfMemoryError", "CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total "
                                "capacity of 23.53 GiB of which 9.06 MiB is free.")]
    for kind, message in oom:
        assert not broker.STICKY_CUDA.search(f"{kind}: {message}"), kind
        assert S.cuda_oom(message), kind  # the caller's own OOM retry, as with a private server
    alloc = "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"
    assert not broker.STICKY_CUDA.search(f"RuntimeError: {alloc}")
    sticky = [("AcceleratorError", _torch_cuda_error("device-side assert triggered", "cudaErrorAssert")),
              ("AcceleratorError", _torch_cuda_error("an illegal memory access was encountered",
                                                     "cudaErrorIllegalAddress")),
              ("PerceptionFailed", "SAM3 inference failed: " + _torch_cuda_error(
                  "unspecified launch failure", "cudaErrorLaunchFailure")),
              ("RuntimeError", "CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling "
                               "`cublasSgemm( handle, opa, opb, m, n, k, &alpha, a, lda, b, ldb)`")]
    for kind, message in sticky:
        assert broker.STICKY_CUDA.search(f"{kind}: {message}"), message.splitlines()[0]


def test_t9_torch_runtime_oom_stays_the_callers(fake, job):
    """torch's CUDA-runtime OOM, raised as is and wrapped as sam3 wraps it, is the caller's own
    error like the allocator's OOM: no marker anywhere, same server, co-runner untouched."""
    S = _snapshots()
    go = job.tmp / "go"
    a = job.episode("A", [["call", "fake.pid", {}], ["wait", str(go), 30],
                          ["call", "fake.raise_as", {"kind": "AcceleratorError", "message": RUNTIME_OOM}],
                          ["call", "fake.raise_as", {"kind": "AcceleratorError", "message": RUNTIME_OOM,
                                                     "wrap": "SAM3 inference failed: "}],
                          ["call", "fake.pid", {}], ["close"]])
    b = job.episode("B", [["call", "fake.pid", {}], ["wait", str(go), 30]]
                    + [["call", "fake.echo", {"message": "b"}]] * 5 + [["call", "fake.pid", {}], ["close"]])
    for ep in (a, b):
        ep.event("call")
    go.touch()
    for ep in (a, b):
        ep.finish()
        assert MARK not in ep.text()
        assert {c["ok"]["pid"] for c in ep.calls() if c["tool"] == "fake.pid"} == set(job.server_pids())
    raw, wrapped = a.calls()[1:3]
    assert raw["remote_type"] == "AcceleratorError" and wrapped["remote_type"] == "PerceptionFailed"
    assert "TORCH_USE_CUDA_DSA" in raw["str"] and "TORCH_USE_CUDA_DSA" in wrapped["str"]
    assert S.cuda_oom(a.text()) and not S.cuda_oom(b.text())
    assert all("ok" in c for c in b.calls())
    assert "lost" not in job.log() and len(job.server_pids()) == 1


# ---------------------------------------------------------------------------- losses


def test_t10_crash_marks_every_attached_episode(fake, job):
    """A crash during A's call marks A, B (its call queued) and C (attached, idle); the crash
    text lands in A's log; the next episode gets generation 2 with identical catalog bytes."""
    S = _snapshots()
    first = job.raw_stub("first")
    catalog1 = _read_frame(first.stdout)
    first.stdin.close()
    assert first.wait(10) == 0

    crashing, go_c = job.tmp / "crashing", job.tmp / "go_c"
    c = job.episode("C", [["call", "fake.pid", {}], ["wait", str(go_c), 60],
                          ["call", "fake.echo", {"message": "c"}]])
    c.event("call")
    rb = job.tmp / "rb"
    b = job.episode("B", [["touch", str(rb)], ["wait", str(crashing), 30],
                          ["call", "fake.echo", {"message": "b"}]])
    a = job.episode("A", [["wait", str(rb), 30],
                          ["call", "fake.crash", {"delay": 1.0, "touch": str(crashing)}]])
    a.finish()
    b.finish()
    _until(lambda: MARK in c.text(), 10, "C's marker")
    go_c.touch()
    c.finish()
    for ep in (a, b, c):
        assert MARK in ep.text() and S.shared_lost(ep.text()), ep.name
        assert ep.calls()[-1]["error"] == "ToolClientError", ep.name
    assert "fake.crash: aborting now" in a.text()
    # lost() marks the episodes first and logs once the old group is gone
    lost = _until(lambda: re.search(r"generation 1 lost: server exited \(signal SIGABRT\) during "
                                    r"fake\.crash; marked 3 episode\(s\): (.*)", job.log()),
                  10, "the loss line")
    assert sorted(lost.group(1).split(", ")) == sorted(str(e.dir) for e in (a, b, c))

    d = job.raw_stub("D")
    try:
        assert _read_frame(d.stdout) == catalog1
        reply = _roundtrip(d, encode_frame({"id": "req-1", "kind": "call", "tool": "fake.pid",
                                            "args": {}}))
        pid2 = decode_frame(io.BytesIO(reply))["result"]["pid"]
    finally:
        d.stdin.close()
        d.wait(10)
    assert job.server_pids() == [c.calls()[0]["ok"]["pid"], pid2]


def test_t10b_loss_lists_only_the_episodes_it_marked(capfd):
    """An episode that detached a moment before a loss is still in its generation's conns (its
    reader thread waits for the hub lock): it gets no X and writes no marker, so the batch log
    must not list it either (the G2 job compares that list with the markers)."""
    hub = broker.Hub("fake", "/nonexistent.sock", frozenset(), broker.Limits.from_env({}))
    proc = subprocess.Popen(["sleep", "60"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True)
    gen = broker.Gen(1, proc)
    gen.err_eof.set()  # no stderr pump in this test
    hub.gen = gen
    peers = {}
    for ep in ("attached", "detached"):
        mine, peer = socket.socketpair()
        conn = broker.Conn(mine, "fake", 5.0)
        conn.ep, conn.gen = ep, gen
        gen.conns.add(conn)
        peers[ep] = (mine, peer)
    next(c for c in gen.conns if c.ep == "detached").drop()  # its stub closed cleanly
    try:
        hub.lost(gen, "server exited (signal SIGKILL) during fake.echo")
        assert proc.poll() is not None and not gen.conns
        kind, payload = attach.recv_record(peers["attached"][1])
        assert kind == attach.FAULT and json.loads(payload)["gen"] == 1
        assert attach.recv_record(peers["detached"][1]) is None
        assert "lost: server exited (signal SIGKILL) during fake.echo; marked 1 episode(s): " \
               "attached\n" in capfd.readouterr().err
    finally:
        for s in (s for pair in peers.values() for s in pair):
            s.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)


_REPLY_THEN_DIE = textwrap.dedent('''
    import os, signal, sys
    n = int.from_bytes(sys.stdin.buffer.read(4), "big")
    sys.stdin.buffer.read(n)
    sys.stdout.buffer.write(bytes.fromhex(sys.argv[1]))
    sys.stdout.buffer.flush()
    os.kill(os.getpid(), signal.SIGKILL)
''')


def test_t10d_death_right_after_a_reply_is_a_loss(capfd):
    """A server that dies right after its reply, its stderr EOF seen by the pump while the call was
    still in flight (the pump leaves a death during a call to the worker): the caller keeps the
    reply, and the generation is lost (every attached episode marked), not served on as if alive."""
    hub = broker.Hub("fake", "/nonexistent.sock", frozenset(), broker.Limits.from_env({}))
    reply = encode_frame({"id": "req-1", "kind": "result", "result": {"message": "hi", "count": 1}})
    proc = subprocess.Popen([PY, "-c", _REPLY_THEN_DIE, reply.hex()], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    gen = broker.Gen(1, proc)
    hub.gen = gen
    threading.Thread(target=hub._pump, args=(gen,), daemon=True).start()
    mine, peer = socket.socketpair()
    conn = broker.Conn(mine, "fake", 5.0)
    conn.ep, conn.gen = "A", gen
    gen.conns.add(conn)
    read_frame = hub._read_frame

    def read_then_eof(g, deadline, call):  # the worker is slow to take err_lock after the reply
        raw = read_frame(g, deadline, call)
        assert g.err_eof.wait(10) and not g.err_open
        return raw
    hub._read_frame = read_then_eof
    request = encode_frame({"id": "req-1", "kind": "call", "tool": "fake.echo", "args": {"message": "hi"}})
    try:
        hub._serve_call(gen, broker.Call(conn, request, "req-1", "fake.echo", time.monotonic(),
                                         float("inf")))
        assert hub.gen is None and hub.n_lost == 1 and not gen.conns
        kinds = []
        while (rec := attach.recv_record(peer)) is not None:
            kinds.append(rec[0])
            if rec[0] == attach.FRAME:
                assert rec[1] == reply  # the reply stays the caller's
            if rec[0] == attach.FAULT:
                assert json.loads(rec[1])["reason"] == ("server exited (signal SIGKILL) after its "
                                                        "reply to fake.echo")
        assert kinds == [attach.ERR, attach.FRAME, attach.FAULT], kinds
        assert "lost: server exited (signal SIGKILL) after its reply to fake.echo; marked 1 " \
               "episode(s): A\n" in capfd.readouterr().err
    finally:
        mine.close()
        peer.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)


def test_t10c_refusals_are_logged_and_counted(capfd):
    """Each episode the broker marks on its own gets a batch-log line, up to REFUSAL_LOG_MAX per
    reason (a dead hub refuses every later episode), and every one counts in the stats line."""
    hub = broker.Hub("fake", "/nonexistent.sock", frozenset(), broker.Limits.from_env({}))
    n = broker.REFUSAL_LOG_MAX + 2
    pairs = [socket.socketpair() for _ in range(n + 1)]
    try:
        for k, (mine, _) in enumerate(pairs):
            conn = broker.Conn(mine, "fake", 5.0)
            conn.ep = f"ep{k}"
            hub._refuse(conn, "too many server generations in this job" if k < n else "bundle dir "
                        "mismatch", 4, "" if k < n else " (it needs /a, this job's server runs /b)")
        for _, peer in pairs:
            kind, payload = attach.recv_record(peer)
            assert kind == attach.FAULT and json.loads(payload)["gen"] == 4
        err = capfd.readouterr().err
        assert err.count("too many server generations in this job") == broker.REFUSAL_LOG_MAX
        assert "refused ep0: too many server generations in this job\n" in err
        assert "further ones for this reason are only counted" in err and f"refused ep{n - 1}:" not in err
        assert f"refused ep{n}: bundle dir mismatch (it needs /a, this job's server runs /b)" in err
        assert f" refused={n + 1} " in hub.stats_line()
    finally:
        for s in (s for pair in pairs for s in pair):
            s.close()


def test_t11_sticky_cuda_error(fake, job):
    """The caller first gets the unchanged error (as from a private server), then every
    attached episode is marked and the next attach boots generation 2."""
    b = job.episode("B", [["call", "fake.pid", {}], ["wait", str(job.tmp / "never"), 60]])
    b.event("call")
    a = job.episode("A", [["call", "fake.cuda_fatal", {}], ["call", "fake.echo", {"message": "x"}]])
    a.finish()
    with _private_client(fake, job.env) as client, pytest.raises(ToolRemoteError) as exc:
        client.call("fake.cuda_fatal")
    fatal, after = a.calls()
    assert (fatal["error"], fatal["remote_type"], fatal["str"], fatal["remote_tb"]) == (
        "ToolRemoteError", exc.value.remote_type, str(exc.value), exc.value.remote_tb)
    assert after["error"] == "ToolClientError"
    assert "server lost: sticky CUDA error in fake.cuda_fatal (generation 1" in a.text()
    _until(lambda: MARK in b.text(), 5, "B's marker")
    b.proc.kill()
    d = job.episode("D", [["call", "fake.pid", {}], ["close"]])
    d.finish()
    assert len(job.server_pids()) == 2 and d.calls()[0]["ok"]["pid"] == job.server_pids()[1]


def test_t12_wedged_server_is_lost(fake, make_job):
    """No reply within the warm-call timeout loses the generation and its whole process
    group; the first call of a tool gets the longer model-load timeout."""
    job = make_job({"GAP_SHARED_CALL_TIMEOUT_S": "2", "GAP_SHARED_LOAD_TIMEOUT_S": "5"}).ready()
    b = job.episode("B", [["call", "fake.pid", {}], ["wait", str(job.tmp / "never"), 60]])
    b.event("call")
    a = job.episode("A", [["call", "fake.sleep", {"seconds": 3}],
                          ["call", "fake.sleep", {"seconds": 30}]])
    a.finish()
    first, wedged = a.calls()
    assert first["ok"] == {"slept": 3}
    assert wedged["error"] == "ToolClientError" and wedged["dt"] < 6
    assert "no reply within 2 s to fake.sleep" in a.text()
    _until(lambda: MARK in b.text(), 3, "B's marker")
    b.proc.kill()
    # lost() marks the episodes first, then stops the group (TERM, 2 s, KILL)
    _until(lambda: _group_gone(job.server_pids()[0]), 10, "the old process group's exit")


def test_t12_error_reply_keeps_the_first_call_timeout(fake, make_job):
    """A tool counts as loaded once it returned a result, not after an error: a first call whose
    model load raised (CUDA OOM in .to(), an NFS read error) leaves the model unloaded, so the next
    call loads it again and still gets the first-call timeout."""
    job = make_job({"GAP_SHARED_CALL_TIMEOUT_S": "1", "GAP_SHARED_LOAD_TIMEOUT_S": "8"}).ready()
    a = job.episode("A", [["call", "fake.sleep", {"seconds": 0, "fail": True}],
                          ["call", "fake.sleep", {"seconds": 2}],
                          ["call", "fake.sleep", {"seconds": 2}]])
    a.finish()
    failed, loaded, warm = a.calls()
    assert failed["error"] == "ToolRemoteError" and "model load failed" in failed["str"]
    assert loaded["ok"] == {"slept": 2}
    assert warm["error"] == "ToolClientError" and "no reply within 1 s to fake.sleep" in a.text()


def test_t13_abandoned_call(fake, make_job):
    """An episode killed during its call (kill_tagged) leaves a call without a caller: no reply
    within GAP_SHARED_ABANDON_S loses the generation, and its co-runner is marked."""
    job = make_job({"GAP_SHARED_ABANDON_S": "2"}).ready()
    b = job.episode("B", [["call", "fake.pid", {}], ["wait", str(job.tmp / "never"), 60]])
    b.event("call")
    started = job.tmp / "started"
    a = job.episode("A", [["call", "fake.sleep", {"seconds": 30, "touch": str(started)}]])
    _until(started.exists, 30, "A's call")
    t0 = time.monotonic()
    _kill_tagged("GAP_EP_TAG", a.tag)
    a.proc.wait(10)
    _until(lambda: MARK in b.text(), 8, "B's marker")
    assert time.monotonic() - t0 < 5
    # logged after the marks, once the old group is gone
    _until(lambda: "a call abandoned by its episode got no reply within 2 s" in job.log(), 10,
           "the loss line")
    b.proc.kill()


def test_t14_client_timeout_kills_only_the_stub(fake, job):
    """ToolClient's own call timeout kills the stub's group only: the shared server lives on,
    its late reply is discarded, and the next episode's replies are in sync."""
    a = job.episode("A", [["call", "fake.pid", {}], ["call", "fake.sleep", {"seconds": 2}],
                          ["close"]], call_timeout_s=1)
    a.finish()
    pid, timeout = a.calls()
    assert timeout["error"] == "ToolCallTimeout"
    assert not _alive(a.event("boot")["stubs"]["fake"])
    b = job.episode("B", [["call", "fake.add", {"a": 20, "b": 22}], ["call", "fake.pid", {}],
                          ["close"]])
    b.finish()
    assert b.calls()[0]["ok"] == {"sum": 42}
    assert b.calls()[1]["ok"] == pid["ok"]
    assert MARK not in a.text() + b.text() and "lost" not in job.log()


def test_t14_client_timeout_mirrors_toolclient(monkeypatch):
    """The broker reads an episode's call timeout as its ToolClient does (ToolBundleManager passes
    none explicitly): unset or unparsable is the client's 600 s default, not "no timeout"."""
    from gap_core.rpc import client

    for raw in (None, "", "  ", "0", "-5", "abc", "12.5", " 3600 "):
        if raw is None:
            monkeypatch.delenv("GAP_TOOL_CALL_TIMEOUT_S", raising=False)
        else:
            monkeypatch.setenv("GAP_TOOL_CALL_TIMEOUT_S", raw)
        assert broker.client_timeout(os.environ) == client._resolve_call_timeout(None), raw
    limits = broker.Limits.from_env({})
    assert "600 s" in (limits.problem({}) or "")  # load_s 1800 is not below the default 600
    assert limits.problem({"GAP_TOOL_CALL_TIMEOUT_S": "3600"}) is None
    assert limits.problem({"GAP_TOOL_CALL_TIMEOUT_S": "0"}) is None  # the client never times out


def test_t14_queued_past_its_budget_marks_that_episode_alone(fake, job):
    """ToolClient's call timeout also counts the time a call waits in the broker's queue. A call
    still queued CLIENT_MARGIN_S before its episode's timeout fires marks that episode (its delay
    is the shared server's, not a failed call of its graph); the call ahead of it, the server and
    the other episodes carry on."""
    started = job.tmp / "started"
    a = job.episode("A", [["call", "fake.sleep", {"seconds": 5, "touch": str(started)}],
                          ["call", "fake.pid", {}], ["close"]])
    # B's call is due 2 s after it was queued; its own client would fire 60 s later
    b = job.episode("B", [["wait", str(started), 30], ["call", "fake.echo", {"message": "b"}]],
                    env={"GAP_TOOL_CALL_TIMEOUT_S": f"{broker.CLIENT_MARGIN_S + 2:g}"})
    b.finish()
    late = b.calls()[0]
    assert late["error"] == "ToolClientError" and late["dt"] < 4.5, late
    assert (f"{MARK} shared fake server lost: no reply to fake.echo before its episode's own call "
            "timeout") in b.text()
    a.finish()
    assert a.calls()[0]["ok"] == {"slept": 5} and "ok" in a.calls()[1] and MARK not in a.text()
    log = job.log()
    assert re.search(r"refused \S+/B: no reply to fake\.echo before its episode's own call timeout "
                     r"\(queued; ", log), log
    assert "lost" not in log and len(job.server_pids()) == 1


def test_t14_in_flight_past_its_budget_goes_on_as_abandoned(fake, make_job):
    """A call in flight when its budget runs out: its episode is marked alone and the call goes on
    as abandoned, so a server that still answers within GAP_SHARED_ABANDON_S is kept."""
    job = make_job({"GAP_SHARED_ABANDON_S": "10"}).ready()
    go = job.tmp / "go"
    c = job.episode("C", [["call", "fake.pid", {}], ["wait", str(go), 60], ["call", "fake.pid", {}],
                          ["close"]])
    c.event("call")
    b = job.episode("B", [["call", "fake.sleep", {"seconds": 4}]],
                    env={"GAP_TOOL_CALL_TIMEOUT_S": f"{broker.CLIENT_MARGIN_S + 1.5:g}"})
    b.finish()
    late = b.calls()[0]
    assert late["error"] == "ToolClientError" and late["dt"] < 3.5, late
    assert "no reply to fake.sleep before its episode's own call timeout" in b.text()
    assert re.search(r"refused \S+/B: no reply to fake\.sleep .*\(in flight; ", job.log())
    go.touch()  # C's call queues behind B's abandoned one, which the server answers at 4 s
    c.finish()
    assert c.calls()[0]["ok"] == c.calls()[1]["ok"] and MARK not in c.text()
    assert "lost" not in job.log() and len(job.server_pids()) == 1


def test_t15_close(fake, job):
    """close() is quick, idempotent and clean (stub rc 0, no marker), and leaves the shared
    server running; a close during an in-flight call discards that reply."""
    a = job.episode("A", [["call", "fake.pid", {}], ["close"]])
    a.finish()
    close = a.event("close")
    assert close["dt"] < 1 and close["rc"] == {"fake": 0}
    assert MARK not in a.text()

    started = job.tmp / "started"
    c = job.episode("C", [["bg", "fake.sleep", {"seconds": 1.0, "touch": str(started)}],
                          ["wait", str(started), 30], ["close"], ["join"]])
    c.finish()
    assert c.event("close")["rc"] == {"fake": 0}
    assert c.event("join")["results"][0]["error"] in ("ToolClientError", "ValueError")
    d = job.episode("D", [["call", "fake.add", {"a": 1, "b": 2}], ["call", "fake.pid", {}],
                          ["close"]])
    d.finish()
    assert d.calls()[0]["ok"] == {"sum": 3} and d.calls()[1]["ok"] == a.calls()[0]["ok"]
    assert MARK not in c.text() + d.text() and "lost" not in job.log()


def test_t16_broker_death(fake, job):
    """A dead broker marks its idle attached episode at once, a later episode cannot reach it
    (marker, startup error), and the orphaned server exits on stdin EOF."""
    a = job.episode("A", [["call", "fake.pid", {}], ["wait", str(job.tmp / "never"), 60]])
    server = a.event("call")["ok"]["pid"]
    job.proc.kill()
    t0 = time.monotonic()
    _until(lambda: MARK in a.text(), 1.5, "A's marker")
    assert time.monotonic() - t0 < 1.0 + 0.5
    assert "lost the job's shared tool broker" in a.text()
    b = job.episode("B", [["close"]])
    b.finish()
    assert b.event("boot")["error"] == "ToolBundleStartupError"
    assert "cannot reach the job's shared tool broker (ECONNREFUSED" in b.text()
    _until(lambda: not _alive(server), 5, "the server's exit")
    a.proc.kill()


def test_t17_boot_failure_and_generation_cap(fake, make_job, tmp_path):
    """A server that cannot boot marks its episode; after GAP_SHARED_MAX_GENERATIONS failed
    generations every further episode is refused at once."""
    broken = tmp_path / "broken" / "fake"  # same dir name (the venv shim), no tools.py
    broken.mkdir(parents=True)
    job = make_job({"GAP_SHARED_MAX_GENERATIONS": "2"}).ready()
    for name in ("A", "B"):
        ep = job.episode(name, [["close"]], bundle_dir=broken)
        ep.finish()
        assert ep.event("boot")["error"] == "ToolBundleStartupError"
        assert f"{MARK} shared fake server lost: server boot failed" in ep.text()
    t0 = time.monotonic()
    c = job.episode("C", [["close"]], bundle_dir=broken)
    c.finish()
    assert "server lost: too many server generations in this job" in c.text()
    assert time.monotonic() - t0 < 5
    log = job.log()
    assert "generation 1 failed to boot" in log and "generation 2 failed to boot" in log
    assert "has no `tools.py`" in log and "generation 3" not in log
    # the server's own exit status (SystemExit: rc 1), not the broker's SIGTERM
    assert "failed to boot (the server exited before its catalog; rc=1)" in log, log
    assert "refused " in log and "too many server generations in this job" in log


def test_t17_no_boot_for_an_episode_that_left(fake, make_job, tmp_path):
    """An episode that gave up while it waited behind another episode's boot (its startup
    watchdog) gets no boot of its own: that would use up a generation and hold the hub lock for
    up to the boot timeout, for nobody."""
    failing = tmp_path / "failing" / "fake"
    failing.mkdir(parents=True)
    (failing / "tools.py").write_text("import time\ntime.sleep(3)\nraise SystemExit(1)\n")
    job = make_job().ready()
    a = _raw_hello(job, "A", failing)
    time.sleep(0.5)
    b = _raw_hello(job, "B", failing)  # waits for the hub lock behind A's boot
    time.sleep(0.5)
    b.close()
    try:
        kind, payload = attach.recv_record(a)
        assert kind == attach.FAULT and json.loads(payload)["reason"] == "server boot failed"
    finally:
        a.close()
    _until(lambda: "refused /x/B: episode left before its server booted" in job.log(), 10,
           "B's refusal")
    job.proc.send_signal(signal.SIGTERM)
    assert job.proc.wait(15) == 0
    log = job.log()
    assert "generation 1 failed to boot" in log and "generation 2" not in log, log
    assert re.search(r"stats fake: generations=1 lost=1 refused=2 ", log), log


def test_t18_allowlist(fake, job):
    """A call outside the allowlist is refused (marker) and never reaches the server."""
    a = job.episode("A", [["call", "fake.pid", {}], ["call", "fake.counter", {}]])
    a.finish()
    assert a.calls()[1]["error"] == "ToolClientError"
    assert "server lost: tool fake.counter is not allowed on a shared server" in a.text()
    b = job.episode("B", [["call", "fake.counter_value", {}], ["call", "fake.pid", {}],
                          ["close"]])
    b.finish()
    assert b.calls()[0]["ok"] == {"count": 0}
    assert b.calls()[1]["ok"] == a.calls()[0]["ok"]
    assert re.search(r"refused \S+/A: tool fake\.counter is not allowed on a shared server",
                     job.log())


def test_t19_bundle_dir_mismatch(fake, job, tmp_path):
    other = tmp_path / "other" / "fake"
    other.mkdir(parents=True)
    shutil.copy(fake.bundle / "tools.py", other)
    a = job.episode("A", [["call", "fake.pid", {}], ["close"]])
    a.finish()
    b = job.episode("B", [["close"]], bundle_dir=other)
    b.finish()
    assert b.event("boot")["error"] == "ToolBundleStartupError"
    assert "server lost: bundle dir mismatch" in b.text()


def test_t20_refuses_what_it_cannot_serve(make_job):
    cases = (({}, "vlm"), ({}, "fake,curobo"), ({"GAP_SHARED_CALL_TIMEOUT_S": "3600"}, "fake"),
             ({"GAP_SHARED_LOAD_TIMEOUT_S": "4000"}, "fake"),
             ({"GAP_TOOL_CALL_TIMEOUT_S": ""}, "fake"))  # unset: the episodes' 600 s < load 1800
    for i, (env, bundles) in enumerate(cases):
        job = make_job(env, bundles, sub=f"job{i}")
        assert job.proc.wait(15) == 2, job.log()
        assert not (job.dir / "READY").exists()
        assert "not serving" in job.log()


def test_t21_sigterm_shutdown(fake, job):
    """Job end: an attached episode is marked, the server goes, one stats line per bundle,
    and the sockets are removed."""
    a = job.episode("A", [["call", "fake.pid", {}], ["close"]])
    a.finish()
    b = job.episode("B", [["call", "fake.pid", {}], ["wait", str(job.tmp / "never"), 60]])
    server = b.event("call")["ok"]["pid"]
    job.proc.send_signal(signal.SIGTERM)
    assert job.proc.wait(15) == 0
    _until(lambda: not _alive(server), 10, "the server's exit")
    assert not job.sock.exists()
    assert re.search(r"stats fake: generations=1 lost=0 refused=0 calls=2 episodes=2 wait_s_total=",
                     job.log())
    _until(lambda: MARK in b.text(), 5, "B's marker")
    assert "broker stopping (job end)" in b.text()
    b.proc.kill()


def test_t21_sigterm_during_a_boot(fake, make_job, tmp_path):
    """A SIGTERM while a server boots: the boot gives up (it holds the hub lock, which the shutdown
    needs, for up to the boot timeout), its episode is marked, and the broker exits with its stats
    well within jobs/batch.sh's 60 s before KILL."""
    slow = tmp_path / "slow" / "fake"
    slow.mkdir(parents=True)
    (slow / "tools.py").write_text("import time\ntime.sleep(120)\n")
    job = make_job().ready()
    a = job.episode("A", [["close"]], bundle_dir=slow)

    def servers() -> set[int]:  # the job's tag minus the broker and episode A's own processes
        return _tagged("GPUQ_SHIM_TAG", job.tag) - _tagged("GAP_EP_TAG", a.tag) - {job.proc.pid}

    booting = _until(servers, 15, "the booting server")
    time.sleep(1.0)
    t0 = time.monotonic()
    job.proc.send_signal(signal.SIGTERM)
    assert job.proc.wait(15) == 0
    assert time.monotonic() - t0 < 10
    log = job.log()
    assert "generation 1 failed to boot (the broker is stopping" in log, log
    assert re.search(r"stats fake: generations=1 lost=1 refused=1 calls=0 ", log), log
    a.finish()
    assert a.event("boot")["error"] == "ToolBundleStartupError"
    assert f"{MARK} shared fake server lost: broker stopping (job end)" in a.text()
    _until(lambda: not any(_alive(p) for p in booting), 10, "the booting server's exit")


def test_t22_tags(fake, job):
    """kill_tagged of one episode finds its stub, never the shared server (GAP_EP_TAG is
    stripped); the job's GPUQ_SHIM_TAG sweep finds the broker and the server."""
    a = job.episode("A", [["call", "fake.pid", {}], ["wait", str(job.tmp / "never"), 60]])
    server = a.event("call")["ok"]["pid"]
    stub = a.event("boot")["stubs"]["fake"]
    ep_tagged = _tagged("GAP_EP_TAG", a.tag)
    assert ep_tagged == {a.proc.pid, stub}
    assert {job.proc.pid, server} <= _tagged("GPUQ_SHIM_TAG", job.tag)
    _kill_tagged("GAP_EP_TAG", a.tag)
    a.proc.wait(10)
    b = job.episode("B", [["call", "fake.pid", {}], ["close"]])
    b.finish()
    assert b.calls()[0]["ok"]["pid"] == server


def test_t23_malformed_frame(fake, job):
    """A frame the server could not decode is refused on its connection only."""
    a = job.episode("A", [["call", "fake.pid", {}], ["wait", str(job.tmp / "go"), 60],
                          ["call", "fake.pid", {}], ["close"]])
    a.event("call")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(str(job.sock))
    hello = {"proto": attach.PROTO, "bundle": "fake", "bundle_dir": str(fake.bundle), "pid": 1,
             "env": {**a.event("boot")["env"], "GAP_REHEARSAL_TIMELINE": "/x/raw/t.jsonl"}}
    attach.send_record(s, attach.HELLO, json.dumps(hello).encode())
    kind, catalog = attach.recv_record(s)
    assert kind == attach.FRAME and decode_frame(io.BytesIO(catalog))["kind"] == "catalog"
    body = b"\x92\x01\x02"  # msgpack [1, 2]: not a mapping
    attach.send_record(s, attach.FRAME, struct.pack(">I", len(body)) + body)
    kind, payload = attach.recv_record(s)
    assert kind == attach.FAULT and json.loads(payload)["reason"] == "malformed frame"
    assert attach.recv_record(s) is None
    s.close()
    (job.tmp / "go").touch()
    a.finish()
    first, second = a.calls()
    assert first["ok"] == second["ok"] and MARK not in a.text()
    assert len(job.server_pids()) == 1
    assert "refused /x/raw: malformed frame" in job.log()


def test_fault_hooks(fake, make_job):
    """GAP_SHARED_TOOLS_FAULT (G2's fault injection): kill@N kills the server right after the
    N-th forwarded call, once per FAULT_ONCE prefix; stop@M wedges it."""
    once = str(fake.base / "fault-once")
    env = {"GAP_SHARED_TOOLS_FAULT": "fake:kill@2", "GAP_SHARED_TOOLS_FAULT_ONCE": once}
    job = make_job(env, sub="kill").ready()
    # a call that is still running when the kill comes (as a GPU call of 0.1-0.5 s would be)
    a = job.episode("A", [["call", "fake.add", {"a": 1, "b": 1}],
                          ["call", "fake.sleep", {"seconds": 1}]])
    a.finish()
    assert a.calls()[0]["ok"] == {"sum": 2} and a.calls()[1]["error"] == "ToolClientError"
    assert "server lost: server exited (signal SIGKILL) during fake.sleep" in a.text()
    assert Path(f"{once}.fake").exists()
    again = make_job(env, sub="again").ready()
    b = again.episode("B", [["call", "fake.add", {"a": 1, "b": 1}],
                            ["call", "fake.add", {"a": 1, "b": 2}], ["close"]])
    b.finish()
    assert [c["ok"] for c in b.calls()] == [{"sum": 2}, {"sum": 3}]

    stop = make_job({"GAP_SHARED_TOOLS_FAULT": "fake:stop@2", "GAP_SHARED_CALL_TIMEOUT_S": "1"},
                    sub="stop").ready()
    c = stop.episode("C", [["call", "fake.add", {"a": 1, "b": 1}],
                           ["call", "fake.add", {"a": 1, "b": 2}]])
    c.finish()
    assert c.calls()[1]["error"] == "ToolClientError"
    assert "no reply within 1 s to fake.add" in c.text()
