"""Job-level broker of the shared perception servers (``GAP_SHARED_TOOLS=1``).

    python -m gap_core.rpc.broker serve --dir D --bundles sam3,grounding-dino

gap_alpha/jobs/batch.sh starts it once per batch job that runs k episodes at once on one GPU. It
owns ONE tool server per served bundle for all of them; every other bundle (vlm, curobo,
geometry) stays a private server per episode. Episodes attach through
:mod:`gap_core.rpc.attach`, which ToolBundleManager passes as their ToolClient's command, on one
Unix socket per bundle, ``D/<bundle>.sock``. ``D/READY`` (the comma list of served bundles) is
written once every socket listens; no server has booted at that point.

Why an episode sees what its private server would have given it:

- a server generation starts lazily, with the first attaching episode's environment minus
  :data:`STRIP` (per-episode keys) and with ToolClient's own argv, cwd and new session
  (:func:`server_command`). A later attach whose environment differs in a :data:`CRITICAL`
  key is refused;
- every episode receives the server's own catalog frame, and requests and replies are relayed
  as raw bytes, never re-encoded (the server echoes each client's own request id);
- calls run one at a time, in FIFO order: sam3 is not thread-safe, and server.py is
  sequential anyway;
- what the server writes to stderr during a call goes to that call's episode as complete
  lines, before the reply (the server writes its reply last). Boot and idle output goes to
  the batch log (this process's stderr).

Failure handling: a crash, a wedge (no reply within the warm-call or first-call timeout), a
call abandoned by its episode, a sticky CUDA error or a failed boot loses the generation.
Every episode attached to it gets an ``X`` record, so its stub writes
:data:`~gap_core.rpc.attach.SHARED_LOST_MARK` and the adapter retries the episode as
infrastructure: a co-runner's fault must not be scored as this episode's graph. The next
attach boots a new generation, at most ``GAP_SHARED_MAX_GENERATIONS`` per bundle and job, so a
broken node drains its job fast instead of failing every episode slowly. An episode whose call
would outlast its own ToolClient timeout, which counts the time the call waited in the queue
behind co-runners' calls, is marked alone :data:`CLIENT_MARGIN_S` before that timeout fires.

Imports: stdlib, gap_core.rpc.codec (msgpack, numpy) and the client's default call timeout.
No torch, no CUDA.
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import re
import select
import signal
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .attach import (
    ALLOW,
    ERR,
    FAULT,
    FRAME,
    HELLO,
    MAX_RECORD,
    PROTO,
    SHAREABLE,
    RecordError,
    encode_record,
    recv_record,
)
from .client import DEFAULT_TOOL_CALL_TIMEOUT_S
from .codec import FrameError, decode_frame

#: Hello-environment keys that never reach the shared server. They differ per episode: the
#: episode tag (episode_libero.sh's kill_tagged must not hit the co-runners' server), the seed,
#: task and timeline of the episode, the shell's cwd, and the broker's own GAP_SHARED_* keys.
#: The tool bundles read none of them.
STRIP = frozenset({"GAP_EP_TAG", "GAP_SIM_SEED", "GAP_REHEARSAL_TASK", "GAP_REHEARSAL_TIMELINE",
                   "GAP_ROBODOJO_TIMELINE", "PWD", "OLDPWD"})
STRIP_PREFIX = "GAP_SHARED_"

#: Keys that change what a server computes, or with which code: an episode that differs from
#: the running generation in one of them is refused rather than served by a different setup.
CRITICAL = re.compile(r"^(CUDA_.*|PYTORCH_.*|TORCH_.*|HF_.*|UV_.*|GAP_SAM3_.*|GAP_DINO_.*"
                      r"|OMP_NUM_THREADS|MKL_NUM_THREADS|PATH|PYTHONPATH|LD_LIBRARY_PATH"
                      r"|VIRTUAL_ENV|GAP_LOCAL_VENV_ROOT|CC)$")

#: Errors after which a CUDA context is not trusted any more. An allocation failure is not one
#: of them (out of memory, CUBLAS_STATUS_ALLOC_FAILED from cublasCreate): it stays the caller's
#: own error (the adapter retries that one episode) and the server keeps running. No
#: "device-side assert" alternative: torch appends "Compile with `TORCH_USE_CUDA_DSA` to enable
#: device-side assertions." to EVERY CUDA runtime error, the plain "CUDA error: out of memory"
#: included, whereas a triggered assert reads "CUDA error: device-side assert triggered".
STICKY_CUDA = re.compile(
    r"CUDA error: (?!out of memory|CUBLAS_STATUS_ALLOC_FAILED)|illegal memory access"
    r"|unspecified launch failure|CUBLAS_STATUS_EXECUTION_FAILED|CUBLAS_STATUS_INTERNAL_ERROR"
    r"|CUDNN_STATUS_EXECUTION_FAILED|CUDNN_STATUS_INTERNAL_ERROR|cudaErrorIllegalAddress"
    r"|cudaErrorLaunchFailure")

#: An episode's ToolClient times a call from its own write, so the time the call waits in the
#: broker's queue counts too. A call still unanswered this long before that timeout fires gets
#: its episode marked (Hub._late): the delay is the shared server's, and the client's own
#: timeout would score it as the graph's failed call. Covers the mark's send (at most
#: GAP_SHARED_SEND_TIMEOUT_S, 30 s, to a frozen stub; milliseconds otherwise) and the worker's
#: 1 s check interval.
CLIENT_MARGIN_S = 60.0

HELLO_TIMEOUT_S = 30.0
EXIT_WAIT_S = 3.0      # for a crashing server to exit, so its last stderr words reach the caller
STOP_WAIT_S = 10.0     # at shutdown, for an in-flight call
STOP_EOF_GRACE_S = 5.0  # at shutdown, for a server to exit on stdin EOF (as ToolClient.close)
TAIL_LINES = 50
RECENT_CALLS = 20
LINE_CAP = 64 * 1024   # stderr without a newline is passed on at this size
REFUSAL_LOG_MAX = 10   # batch-log lines per refusal reason; further ones are only counted
JOB = os.environ.get("GAP_JOB_ID", "local")  # an id for log lines; set by whatever started the batch
_LEN = struct.Struct(">I")


def client_timeout(env: Mapping[str, str]) -> float | None:
    """The call timeout an episode's ToolClient applies, given the episode's environment: what
    gap_core.rpc.client._resolve_call_timeout returns without an explicit argument, as
    ToolBundleManager constructs its clients. Unset or unparsable: the client's default (600 s);
    not positive: none."""
    raw = env.get("GAP_TOOL_CALL_TIMEOUT_S", "").strip()
    if not raw:
        return DEFAULT_TOOL_CALL_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_TOOL_CALL_TIMEOUT_S
    return value if value > 0 else None


@dataclass(frozen=True)
class Limits:
    """The broker's timeouts and caps, read from the environment at start."""

    call_s: float           # warm call (measured service time 0.1-0.5 s on an RTX 4090)
    load_s: float           # first call of a tool per generation: model load (15-21 s)
    boot_s: float           # spawn to catalog
    abandon_s: float        # reply wait after the calling episode left
    max_generations: int    # per bundle and job, failed boots included
    send_s: float           # socket send to one stub

    @classmethod
    def from_env(cls, env: dict[str, str]) -> Limits:
        def num(key: str, default: float) -> float:
            return float(env.get(key, "").strip() or default)

        return cls(call_s=num("GAP_SHARED_CALL_TIMEOUT_S", 300),
                   load_s=num("GAP_SHARED_LOAD_TIMEOUT_S", 1800),
                   boot_s=num("GAP_SHARED_BOOT_TIMEOUT_S", 600),
                   abandon_s=num("GAP_SHARED_ABANDON_S", 60),
                   max_generations=int(num("GAP_SHARED_MAX_GENERATIONS", 4)),
                   send_s=num("GAP_SHARED_SEND_TIMEOUT_S", 30))

    def problem(self, env: dict[str, str]) -> str | None:
        """Why these limits cannot serve this job, or None. The broker must give up on a wedged
        server before the episodes' own ToolClient timeout fires: that one kills only the stub
        and scores the episode as a failed call, while the broker's marks it infrastructure.
        (A call that also waited in the queue is covered by Hub._late.)"""
        client_s = client_timeout(env)
        if client_s is not None and max(self.call_s, self.load_s) >= client_s:
            return (f"GAP_SHARED_CALL_TIMEOUT_S={self.call_s:g} and GAP_SHARED_LOAD_TIMEOUT_S="
                    f"{self.load_s:g} must both be below the episodes' call timeout, "
                    f"{client_s:g} s (GAP_TOOL_CALL_TIMEOUT_S; unset: the client's "
                    f"{DEFAULT_TOOL_CALL_TIMEOUT_S:g} s)")
        return None


def server_command(bundle: str, bundle_dir: str,
                   env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """argv and environment of ``bundle``'s tool server exactly as ToolClient builds them for a
    private server (gap_core.rpc.client: default command, ``use_uv=True``), with ``env`` in
    place of the episode's os.environ: the job's node-local venv copy when
    ``$GAP_LOCAL_VENV_ROOT/tools/<bundle dir name>/bin/python`` exists (client.local_venv),
    else ``uv run --project``. gap-core/tests/test_rpc_shared.py pins the two against each
    other."""
    cmd = ["python", "-m", "gap_core.rpc.server", "--bundle", bundle]
    full_env = dict(env)
    root = full_env.get("GAP_LOCAL_VENV_ROOT")
    venv = Path(root) / "tools" / Path(bundle_dir).name if root else None
    if venv is not None and (venv / "bin" / "python").exists():
        full_env["VIRTUAL_ENV"] = str(venv)
        full_env["PATH"] = f"{venv / 'bin'}{os.pathsep}{full_env.get('PATH', '')}"
        return [str(venv / "bin" / "python"), *cmd[1:]], full_env
    return ["uv", "run", "--project", str(bundle_dir), "--", *cmd], full_env


def start_server(bundle: str, bundle_dir: str, env: dict[str, str]) -> subprocess.Popen:
    """Spawn one server generation: ToolClient's argv, cwd and own session, all three stdio
    streams piped to the broker (stderr is routed per call)."""
    argv, full_env = server_command(bundle, bundle_dir, env)
    return subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, cwd=bundle_dir, env=full_env,
                            start_new_session=True)


# ---------------------------------------------------------------------------- batch log

_log_lock = threading.Lock()


def _emit(text: str) -> None:
    """Write to the batch log (this process's stderr), one write per call so lines stay whole.
    Never raises: a full disk (ENOSPC on the log) must not take the job's servers down."""
    view = memoryview(text.encode(errors="replace"))
    with _log_lock:
        try:
            while view:
                view = view[os.write(2, view):]
        except OSError:
            pass


def log(msg: str) -> None:
    _emit(f"{time.strftime('%Y-%m-%d %H:%M:%S')} gap_shared_tools: {msg}\n")


def _exit_text(proc: subprocess.Popen) -> str:
    rc = proc.poll()
    if rc is None:
        return "still running"
    if rc < 0:
        try:
            return f"signal {signal.Signals(-rc).name}"
        except ValueError:
            return f"signal {-rc}"
    return f"rc={rc}"


def _decode(raw: bytes) -> dict:
    """The server's own frame validation (codec.decode_frame) of one raw frame, which must fill
    its record exactly."""
    if len(raw) < _LEN.size or _LEN.unpack_from(raw)[0] != len(raw) - _LEN.size:
        raise FrameError("the record does not hold exactly one frame")
    return decode_frame(io.BytesIO(raw))  # type: ignore[return-value]  # not None: non-empty


def _send_within(sock: socket.socket, data: bytes, timeout_s: float) -> None:
    """sendall with a deadline on a blocking socket (whose reader thread must block without
    one): non-blocking sends, waiting for room in between."""
    deadline = time.monotonic() + timeout_s
    view = memoryview(data)
    while view:
        try:
            view = view[sock.send(view, socket.MSG_DONTWAIT):]
            continue
        except BlockingIOError:
            pass
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"send not taken within {timeout_s:g} s")
        select.select([], [sock], [], left)


def _peer_left(sock: socket.socket) -> bool:
    """Has the stub at the other end closed or died? While its reader thread waits for the hub
    lock nothing reads its socket, so Conn.gone cannot tell. A stub sends nothing between its
    hello and the catalog, so a readable socket without data is its end of stream."""
    try:
        return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except BlockingIOError:
        return False
    except OSError:  # e.g. ECONNRESET
        return True


# ---------------------------------------------------------------------------- state


class Conn:
    """One attached episode: its stub's socket."""

    def __init__(self, sock: socket.socket, bundle: str, send_s: float) -> None:
        self.sock = sock
        self.bundle = bundle
        self.send_s = send_s
        self.wlock = threading.Lock()
        self.closed = False          # under wlock: nothing is sent any more
        self.gone = False            # the stub ended the stream, or the broker dropped it
        self.t_gone = 0.0
        self.gen: Gen | None = None  # the generation it attached to
        self.ep = "?"                # its episode dir, for the batch log
        self.client_s: float | None = None  # its ToolClient's call timeout (client_timeout)

    def send(self, kind: bytes, payload: bytes) -> bool:
        """Send one record within the send timeout. A stub that does not take it in time (its
        episode is frozen) is dropped, so the worker or pump never waits on it for longer; the
        stub then sees the end of the stream and writes the marker."""
        with self.wlock:
            if self.closed:
                return False
            try:
                _send_within(self.sock, encode_record(kind, payload), self.send_s)
                return True
            except OSError:
                self._drop_locked()
                return False

    def fault(self, reason: str, gen_n: int) -> bool:
        """Tell the stub why it lost its server (it writes the marker and exits 3), then drop.
        False when nothing was sent: the stub had detached already and writes no marker."""
        info = {"reason": reason, "bundle": self.bundle, "gen": gen_n, "job": JOB}
        sent = self.send(FAULT, json.dumps(info).encode())
        self.drop()
        return sent

    def drop(self) -> None:
        with self.wlock:
            self._drop_locked()

    def _drop_locked(self) -> None:
        if self.closed:
            return
        self.closed = True
        if not self.gone:
            self.t_gone = time.monotonic()
            self.gone = True
        try:
            # wakes the reader thread blocked in recv; it closes the socket itself, so the fd
            # number is never reused under it
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class Gen:
    """One server process of a bundle, from boot to loss."""

    def __init__(self, n: int, proc: subprocess.Popen) -> None:
        assert proc.stdin and proc.stdout and proc.stderr
        self.n = n
        self.proc = proc
        self.in_fd = proc.stdin.fileno()         # the boot's, then the worker's only
        self.out_fd = proc.stdout.fileno()
        self.err_fd = proc.stderr.fileno()       # read under err_lock while err_open
        for fd in (self.in_fd, self.out_fd, self.err_fd):
            os.set_blocking(fd, False)
        self.catalog_raw = b""
        self.conns: set[Conn] = set()            # under hub.lock
        self.seen_tools: set[str] = set()        # worker only: tools that answered a result
        self.err_lock = threading.Lock()         # guards owner, linebuf, stderr reads
        self.owner: Conn | None = None           # the episode whose call is in flight
        self.linebuf = bytearray()
        self.err_open = True                     # False once the pump closed stderr at EOF
        self.tail: collections.deque[str] = collections.deque(maxlen=TAIL_LINES)
        self.err_eof = threading.Event()


@dataclass
class Call:
    conn: Conn
    raw: bytes   # the frame exactly as the episode's ToolClient wrote it
    rid: str
    tool: str
    t_enq: float
    due: float   # its episode is marked if unanswered by then (CLIENT_MARGIN_S; inf: never)


class _Failed(Exception):
    """A server read or write that did not complete: kind eof, frame, timeout, abandon, or
    stopping (a boot the broker's shutdown cut short)."""

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(detail or kind)
        self.kind = kind


# ---------------------------------------------------------------------------- one bundle


class Hub:
    """The shared server of one bundle: its socket, its generations, its FIFO call queue.

    Threads: an acceptor, one reader per connection, ONE worker (one call in flight) and one
    stderr pump per generation. Lock order: ``lock`` before a conn's ``wlock``, a generation's
    ``err_lock`` before a conn's ``wlock``; ``lock`` is never taken while holding ``err_lock``.
    ``calls_cv`` and ``stats_lock`` are leaves: nothing is taken while holding them.
    """

    def __init__(self, name: str, sock_path: str, allow: frozenset[str], limits: Limits,
                 fault: tuple[str, int] | None = None, fault_once: str = "") -> None:
        self.name = name
        self.sock_path = sock_path
        self.allow = allow
        self.limits = limits
        self.fault = fault                 # test hook: (kill|stop, n-th forwarded call)
        self.fault_once = fault_once
        self.lock = threading.RLock()      # guards everything down to `noted`
        self.gen: Gen | None = None        # the live generation
        self.n_gen = 0
        self.dead = False
        self.stopping = False
        self.bundle_dir: str | None = None
        self.env: dict[str, str] = {}      # the live generation's environment
        self.catalog_raw0: bytes | None = None
        self.noted: set[frozenset[str]] = set()
        # the FIFO of calls (None: the worker's stop); a deque the worker can also scan for
        # calls that passed their episode's budget while another call is in flight
        self.calls: collections.deque[Call | None] = collections.deque()
        self.calls_cv = threading.Condition()
        self.idle = threading.Event()
        self.idle.set()
        self.listener: socket.socket | None = None
        # worker-side statistics
        self.forwarded = 0
        self.n_lost = 0
        self.recent: collections.deque[tuple[str, str, str]] = collections.deque(
            maxlen=RECENT_CALLS)
        self.episodes: set[str] = set()
        self.waits: list[float] = []
        self.services: list[float] = []
        # episodes marked on their own (refused attaches and calls, late calls), any thread
        self.stats_lock = threading.Lock()
        self.n_refused = 0
        self.refusals: collections.Counter[str] = collections.Counter()

    # ------------------------------------------------------------------ start and stop

    def listen(self) -> None:
        try:
            os.unlink(self.sock_path)  # a stale socket of an earlier broker
        except FileNotFoundError:
            pass
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(self.sock_path)
        os.chmod(self.sock_path, 0o600)
        s.listen(64)
        self.listener = s
        threading.Thread(target=self._accept, name=f"{self.name}-accept", daemon=True).start()
        threading.Thread(target=self._work, name=f"{self.name}-worker", daemon=True).start()

    def begin_stop(self) -> None:
        # without `lock`: a boot holds it for up to boot_s, and must see this to give up (_check)
        self.stopping = True
        if self.listener is not None:
            try:
                self.listener.shutdown(socket.SHUT_RDWR)  # wakes accept()
            except OSError:
                pass
            self.listener.close()

    def stop(self) -> None:
        """Job end: mark any still-attached episode (normally none), stop the server."""
        with self.lock:
            gen, self.gen = self.gen, None
            if gen is not None:
                for c in list(gen.conns):
                    c.fault("broker stopping (job end)", gen.n)
                gen.conns.clear()
        if gen is not None:
            # stdin EOF first (a clean exit, as ToolClient.close does), unless a call is still
            # in flight: the worker may be writing to that pipe
            self._kill(gen, STOP_EOF_GRACE_S if self.idle.is_set() else 0.0)
        self._put(None)
        try:
            os.unlink(self.sock_path)
        except FileNotFoundError:
            pass

    def stats_line(self) -> str:
        waits = sorted(self.waits)
        p95 = waits[min(len(waits) - 1, int(0.95 * len(waits)))] if waits else 0.0
        p50 = statistics.median(self.services) if self.services else 0.0
        return (f"stats {self.name}: generations={self.n_gen} lost={self.n_lost} "
                f"refused={self.n_refused} calls={len(waits)} episodes={len(self.episodes)} "
                f"wait_s_total={sum(waits):.3f} wait_s_max={max(waits, default=0.0):.3f} "
                f"wait_s_p95={p95:.3f} service_s_p50={p50:.3f}")

    # ------------------------------------------------------------------ generations

    def _boot(self, env: dict[str, str]) -> bool:
        """Under ``lock``: start the next generation and read its catalog. A failed boot uses
        up its generation too."""
        assert self.bundle_dir is not None
        self.n_gen += 1
        t0 = time.monotonic()
        try:
            gen = Gen(self.n_gen, start_server(self.name, self.bundle_dir, env))
        except (OSError, ValueError) as exc:  # ValueError: a NUL byte in the environment
            self.n_lost += 1
            log(f"{self.name}: generation {self.n_gen} failed to start: {exc}")
            return False
        # the pump reads stderr from the start: a chatty boot must not block on a full pipe
        threading.Thread(target=self._pump, args=(gen,), name=f"{self.name}#{gen.n}-stderr",
                         daemon=True).start()
        try:
            raw = self._read_frame(gen, t0 + self.limits.boot_s, None)
            frame = _decode(raw)
            if frame.get("kind") != "catalog":
                raise FrameError(f"its first frame is {frame.get('kind')!r}, not the catalog")
            if self.catalog_raw0 is not None and raw != self.catalog_raw0:
                raise FrameError("its catalog differs from generation 1's")
        except (_Failed, FrameError) as exc:
            kind = getattr(exc, "kind", "")
            why = {"eof": "the server exited before its catalog",
                   "timeout": f"no catalog within {self.limits.boot_s:g} s",
                   "stopping": "the broker is stopping"}.get(kind, str(exc))
            if kind == "eof":  # let it exit: the log must show its own status, not our SIGTERM
                try:
                    gen.proc.wait(EXIT_WAIT_S)
                except subprocess.TimeoutExpired:
                    pass
            self._kill(gen, 0.0)
            gen.err_eof.wait(EXIT_WAIT_S)
            self.n_lost += 1
            log(f"{self.name}: generation {gen.n} failed to boot ({why}; "
                f"{_exit_text(gen.proc)}){self._tail(gen)}")
            return False
        gen.catalog_raw = raw
        if self.catalog_raw0 is None:
            self.catalog_raw0 = raw
        self.env = env
        self.gen = gen
        log(f"{self.name}: generation {gen.n} up (pid {gen.proc.pid}, "
            f"{len(frame.get('tools') or [])} tools, boot {time.monotonic() - t0:.1f} s)")
        return True

    def lost(self, gen: Gen, reason: str) -> None:
        """Lose ``gen`` if it is still the live generation (idempotent): mark every episode
        attached to it and kill its server before a new one can boot, so two generations never
        hold VRAM at once."""
        with self.lock:
            if gen is not self.gen:
                return
            self.gen = None
            self.n_lost += 1
            # A stub that detached cleanly a moment ago stays in conns until its reader thread
            # gets `lock`; it is sent nothing and writes no marker, so it is not listed: the list
            # must equal the episodes whose logs carry the marker. The caller first: each send
            # to a frozen stub can take send_s, and the caller's own client timer is running.
            owner = gen.owner
            marked = [c for c in sorted(gen.conns, key=lambda c: c is not owner)
                      if c.fault(reason, gen.n)]
            gen.conns.clear()
            self._kill(gen, 0.0)
        gen.err_eof.wait(EXIT_WAIT_S)
        eps = ", ".join(sorted(c.ep for c in marked)) or "-"
        recent = "".join(f"\n    {t} {tool} {ep}" for ep, tool, t in list(self.recent))
        log(f"{self.name}: generation {gen.n} lost: {reason}; marked {len(marked)} "
            f"episode(s): {eps}\n  last calls (time, tool, episode):{recent or ' -'}"
            f"{self._tail(gen)}")

    def _refuse(self, conn: Conn, reason: str, gen_n: int, detail: str = "") -> None:
        """Mark one episode on its own, without losing the generation: ``X`` to its stub (it
        writes the marker and exits), a batch-log line and the stats count. At most
        REFUSAL_LOG_MAX lines per reason: a dead hub refuses every later episode of the job."""
        conn.fault(reason, gen_n)
        with self.stats_lock:
            self.n_refused += 1
            self.refusals[reason] += 1
            n = self.refusals[reason]
        if n <= REFUSAL_LOG_MAX:
            more = "; further ones for this reason are only counted" if n == REFUSAL_LOG_MAX else ""
            log(f"{self.name}: refused {conn.ep}: {reason}{detail}{more}")

    def _kill(self, gen: Gen, eof_grace_s: float) -> None:
        """Stop a generation's whole process group: TERM, 2 s, KILL. With ``eof_grace_s``, close
        its stdin first and give it that long to exit by itself. Otherwise its pipes stay open
        until the broker exits (at most max_generations per bundle): the worker may still be
        using them, and a closed fd number could be reused under it."""
        proc = gen.proc
        if eof_grace_s:
            try:
                proc.stdin.close()  # type: ignore[union-attr]  # set: Popen(stdin=PIPE)
                proc.wait(eof_grace_s)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for sig, wait_s in ((signal.SIGTERM, 2.0), (signal.SIGKILL, 5.0)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break  # the whole group is gone
            try:
                proc.wait(wait_s)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            log(f"{self.name}: generation {gen.n} (pid {proc.pid}) did not exit after SIGKILL")

    def _tail(self, gen: Gen) -> str:
        lines = list(gen.tail)
        if not lines:
            return ""
        return f"\n  stderr tail of generation {gen.n}:" + "".join(
            f"\n    [{self.name}#{gen.n}] {ln}" for ln in lines)

    # ------------------------------------------------------------------ server I/O

    def _check(self, deadline: float, call: Call | None) -> float:
        """Seconds left before ``deadline``; raises once it passed. During a boot (no ``call``)
        it also raises once the broker is stopping, so a shutdown never waits for a boot. During
        a call it first marks the episodes whose calls passed their budget (:meth:`_late`), then
        raises once the calling episode left more than abandon_s ago."""
        now = time.monotonic()
        if now >= deadline:
            raise _Failed("timeout")
        if call is None:
            if self.stopping:
                raise _Failed("stopping")
            return deadline - now
        if now >= call.due and not call.conn.gone:
            self._late(call, now, in_flight=True)
        with self.calls_cv:
            late = [c for c in self.calls if c is not None and now >= c.due and not c.conn.gone]
        for c in late:
            self._late(c, now, in_flight=False)
        conn = call.conn
        if conn.gone and now - conn.t_gone > self.limits.abandon_s:
            raise _Failed("abandon")
        return deadline - now

    def _late(self, call: Call, now: float, in_flight: bool) -> None:
        """Worker only: mark the episode of a call that passed its budget (Call.due), alone. Its
        ToolClient's own timeout, which also counts the queue, would fire within
        CLIENT_MARGIN_S and score a failed call, whereas the wait is the shared server's: the
        calls of co-runners ahead of it took long. A queued call is then skipped; a call in
        flight goes on as abandoned (F3): the server is kept if it still answers within
        abandon_s, else the generation is lost."""
        conn = call.conn
        state = "in flight" if in_flight else "queued"
        self._refuse(conn, f"no reply to {call.tool} before its episode's own call timeout",
                     conn.gen.n if conn.gen is not None else self.n_gen,
                     f" ({state}; {now - call.t_enq:.1f} s since the episode sent it, its "
                     f"timeout {conn.client_s:g} s less {CLIENT_MARGIN_S:g} s)")

    def _write(self, gen: Gen, data: bytes, deadline: float, call: Call) -> None:
        view = memoryview(data)
        while view:
            try:
                view = view[os.write(gen.in_fd, view):]
                continue
            except BlockingIOError:
                pass
            except OSError as exc:  # EPIPE: the server is gone
                raise _Failed("eof") from exc
            select.select([], [gen.in_fd], [], min(1.0, self._check(deadline, call)))

    def _read_exact(self, gen: Gen, n: int, deadline: float, call: Call | None) -> bytearray:
        # into one preallocated buffer: os.read(n) would allocate n bytes for each of the ~20
        # pipe-sized pieces a 1.2 MB camera frame arrives in
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            try:
                k = os.readv(gen.out_fd, [view[got:]])
            except BlockingIOError:
                select.select([gen.out_fd], [], [], min(1.0, self._check(deadline, call)))
                continue
            if not k:
                raise _Failed("eof")
            got += k
        return buf

    def _read_frame(self, gen: Gen, deadline: float, call: Call | None) -> bytes:
        head = self._read_exact(gen, _LEN.size, deadline, call)
        (size,) = _LEN.unpack(head)
        if size > MAX_RECORD - _LEN.size:
            raise _Failed("frame", f"a frame of {size} bytes")
        return bytes(head + self._read_exact(gen, size, deadline, call))

    # ------------------------------------------------------------------ stderr routing

    def _route_stderr(self, gen: Gen, flush: bool) -> bool:
        """Under ``gen.err_lock``: read what the server's stderr holds now and pass it on, to
        the episode whose call is in flight (complete lines; all of it when ``flush``) or else
        to the batch log. Returns False at EOF."""
        eof = False
        while gen.err_open:
            try:
                chunk = os.read(gen.err_fd, 1 << 16)
            except BlockingIOError:
                break
            except OSError:
                chunk = b""
            if not chunk:
                eof = True
                break
            gen.linebuf += chunk
        if flush or eof or len(gen.linebuf) >= LINE_CAP:
            cut = len(gen.linebuf)
        else:
            cut = gen.linebuf.rfind(b"\n") + 1
        if cut:
            out = bytes(gen.linebuf[:cut])
            del gen.linebuf[:cut]
            lines = out.decode(errors="replace").splitlines()
            gen.tail.extend(lines)
            owner = gen.owner
            if owner is None or not owner.send(ERR, out):
                _emit("".join(f"[{self.name}#{gen.n}] {ln}\n" for ln in lines))
        return not eof

    def _pump(self, gen: Gen) -> None:
        """Route a generation's stderr until EOF. EOF while no call is in flight is a server
        that died idle; during a call the worker sees the death and handles it."""
        while True:
            select.select([gen.err_fd], [], [], 1.0)
            with gen.err_lock:
                if self._route_stderr(gen, flush=False):
                    continue
                idle = gen.owner is None
                gen.err_open = False
                gen.proc.stderr.close()  # type: ignore[union-attr]  # set: Popen(stderr=PIPE)
                break
        gen.err_eof.set()
        if idle:
            try:
                gen.proc.wait(EXIT_WAIT_S)
            except subprocess.TimeoutExpired:
                pass
            self.lost(gen, f"server exited ({_exit_text(gen.proc)}) while idle")

    # ------------------------------------------------------------------ calls

    def _put(self, call: Call | None) -> None:
        with self.calls_cv:
            self.calls.append(call)
            self.calls_cv.notify()

    def _work(self) -> None:
        """The one worker: calls in FIFO order, one in flight."""
        while True:
            with self.calls_cv:
                while not self.calls:
                    self.calls_cv.wait()
                call = self.calls.popleft()
            if call is None:
                return
            with self.lock:
                gen = self.gen
                if self.stopping or gen is None or call.conn.gone or call.conn.gen is not gen:
                    continue  # its episode left, or its generation was lost
                self.idle.clear()
            try:
                now = time.monotonic()
                if now >= call.due:  # past its budget already (the worker was busy elsewhere)
                    self._late(call, now, in_flight=False)
                else:
                    self._serve_call(gen, call)
            except Exception:  # noqa: BLE001 - this thread must survive: it serves the job
                log(f"{self.name}: broker error during {call.tool}:\n{traceback.format_exc()}")
                self.lost(gen, f"broker error during {call.tool}")
            finally:
                self.idle.set()

    def _fault_fires(self, action: str) -> bool:
        """Test hook (GAP_SHARED_TOOLS_FAULT): does ``action`` fire at this forwarded call?"""
        if self.fault != (action, self.forwarded):
            return False
        if self.fault_once:
            try:
                os.close(os.open(f"{self.fault_once}.{self.name}",
                                 os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                return False
        log(f"{self.name}: test fault {action}@{self.forwarded}")
        return True

    def _serve_call(self, gen: Gen, call: Call) -> None:
        conn, t0 = call.conn, time.monotonic()
        queue_s = t0 - call.t_enq
        with gen.err_lock:
            self._route_stderr(gen, flush=True)  # written before this call: the batch log
            gen.owner = conn
        self.recent.append((conn.ep, call.tool, time.strftime("%H:%M:%S")))
        limit = self.limits.call_s if call.tool in gen.seen_tools else self.limits.load_s
        self.forwarded += 1
        pid = gen.proc.pid
        try:
            if self._fault_fires("stop"):
                os.killpg(pid, signal.SIGSTOP)
            self._write(gen, call.raw, t0 + limit, call)
            if self._fault_fires("kill"):
                os.killpg(pid, signal.SIGKILL)
            raw = self._read_frame(gen, t0 + limit, call)
            reply = _decode(raw)
        except (_Failed, FrameError) as exc:
            kind = exc.kind if isinstance(exc, _Failed) else "frame"
            if kind in ("eof", "frame"):
                try:  # a crashing server is still writing its last words (the crash report)
                    gen.proc.wait(EXIT_WAIT_S)
                except subprocess.TimeoutExpired:
                    pass
            with gen.err_lock:
                self._route_stderr(gen, flush=True)  # to the caller, so its log has the crash
            # the owner stays set until the loss is recorded: a pump that sees this crash's
            # stderr EOF with no owner would record a server that died idle
            self.lost(gen, {
                "eof": f"server exited ({_exit_text(gen.proc)}) during {call.tool}",
                "frame": f"malformed reply to {call.tool}",
                "timeout": f"no reply within {limit:g} s to {call.tool}",
                "abandon": f"a call abandoned by its episode got no reply within "
                           f"{self.limits.abandon_s:g} s",
            }[kind])
            with gen.err_lock:
                gen.owner = None
            return
        service_s = time.monotonic() - t0
        with gen.err_lock:  # the drain barrier: all stderr of this call precedes the reply
            self._route_stderr(gen, flush=True)
            gen.owner = None
            # the pump met stderr EOF while this call was in flight and left the death to this
            # worker: the server exited right after its reply (e.g. killed), unseen by anyone else
            died = not gen.err_open
        if reply.get("kind") == "result":
            # warm only once it answered: a first call that failed (e.g. an OOM in the model's
            # .to(), an NFS read error) leaves the model unloaded, so the next call loads it
            # again. A tool whose calls keep failing keeps load_s, which is still below the
            # client's timeout; a wedge in it is only detected later.
            gen.seen_tools.add(call.tool)
        if str(reply.get("id", "")) != call.rid:
            self.lost(gen, f"reply id mismatch in {call.tool}")
            return
        self.waits.append(queue_s)
        self.services.append(service_s)
        # to a caller that left meanwhile, both sends are no-ops: the reply is discarded
        conn.send(ERR, f"[shared-tools] {call.tool} gen={gen.n} queue_s={queue_s:.3f} "
                       f"service_s={service_s:.3f}\n".encode())
        conn.send(FRAME, raw)
        if died:  # the reply already sent stays valid for its caller
            try:
                gen.proc.wait(EXIT_WAIT_S)
            except subprocess.TimeoutExpired:
                pass
            self.lost(gen, f"server exited ({_exit_text(gen.proc)}) after its reply to {call.tool}")
            return
        err = reply.get("error") if reply.get("kind") == "error" else None
        if isinstance(err, dict) and STICKY_CUDA.search(f"{err.get('type')}: {err.get('message')}"):
            self.lost(gen, f"sticky CUDA error in {call.tool}")

    # ------------------------------------------------------------------ connections

    def _accept(self) -> None:
        assert self.listener is not None
        while True:
            try:
                sock, _ = self.listener.accept()
            except OSError as exc:
                if self.stopping:
                    return  # begin_stop closed the listener
                log(f"{self.name}: accept failed ({exc}); retrying")  # e.g. EMFILE
                time.sleep(1.0)
                continue
            threading.Thread(target=self._serve_conn, args=(sock,), name=f"{self.name}-conn",
                             daemon=True).start()

    def _serve_conn(self, sock: socket.socket) -> None:
        conn = Conn(sock, self.name, self.limits.send_s)
        try:
            hello = self._read_hello(conn)
            if hello is not None and self._attach(conn, hello):
                self._read_calls(conn)
        finally:
            # close first: the stub's clean exit must not wait for `lock` (held by a boot or a
            # loss); a loss that still finds this conn sends nothing to a closed one
            conn.drop()
            sock.close()
            with self.lock:
                if conn.gen is not None:
                    conn.gen.conns.discard(conn)

    def _read_hello(self, conn: Conn) -> dict | None:
        try:
            conn.sock.settimeout(HELLO_TIMEOUT_S)
            try:
                rec = recv_record(conn.sock)
            finally:
                conn.sock.settimeout(None)
            if rec is not None and rec[0] == HELLO:
                hello = json.loads(rec[1])
                if (hello.get("proto") == PROTO and hello.get("bundle") == self.name
                        and isinstance(hello.get("env"), dict)):
                    return hello
        except (OSError, RecordError, ValueError, AttributeError):
            pass
        self._refuse(conn, "protocol error", self.n_gen, " (in its hello)")
        return None

    def _attach(self, conn: Conn, hello: dict) -> bool:
        raw_env: dict[str, str] = hello["env"]
        env = {k: v for k, v in raw_env.items()
               if k not in STRIP and not k.startswith(STRIP_PREFIX)}
        timeline = raw_env.get("GAP_REHEARSAL_TIMELINE")
        conn.ep = os.path.dirname(timeline) if timeline else f"pid {hello.get('pid')}"
        # the stub's environment is its ToolClient's spawn environment (os.environ plus the
        # bundle's serving env, which sets no timeout): the episode's own timeout setting
        conn.client_s = client_timeout(raw_env)
        with self.lock:
            refused = self._admit(conn, env, str(hello.get("bundle_dir", "")))
            if refused:
                self._refuse(conn, *refused)
                return False
            assert self.gen is not None
            conn.gen = self.gen
            self.gen.conns.add(conn)
            self.episodes.add(conn.ep)
            conn.send(FRAME, self.gen.catalog_raw)  # the server's own handshake frame
        return True

    def _admit(self, conn: Conn, env: dict[str, str],
               bundle_dir: str) -> tuple[str, int, str] | None:
        """Under ``lock``: why this episode cannot attach (the reason its stub reports, the
        generation, a detail for the batch log), or None once a generation is live."""
        n = self.gen.n if self.gen is not None else self.n_gen
        if self.stopping:
            return "broker stopping (job end)", n, ""
        if self.dead:
            return "too many server generations in this job", n, ""
        if self.bundle_dir is None:
            self.bundle_dir = bundle_dir
        elif os.path.realpath(bundle_dir) != os.path.realpath(self.bundle_dir):
            return ("bundle dir mismatch", n,
                    f" (it needs {bundle_dir}, this job's server runs {self.bundle_dir})")
        if self.gen is None:
            # It may have waited for `lock` behind another boot and left meanwhile (startup
            # watchdog): a boot for it would use up a generation and hold `lock` for nothing.
            if _peer_left(conn.sock):
                return "episode left before its server booted", n, ""
            if self.n_gen >= self.limits.max_generations:
                self.dead = True
                log(f"{self.name}: all {self.limits.max_generations} server generations of "
                    f"this job are used up; refusing every further episode")
                return "too many server generations in this job", n, ""
            if self._boot(env):
                return None
            why = "broker stopping (job end)" if self.stopping else "server boot failed"
            return why, self.n_gen, ""
        diff = sorted(k for k in self.env.keys() | env.keys() if self.env.get(k) != env.get(k))
        critical = [k for k in diff if CRITICAL.match(k)]
        if critical:
            return (f"environment mismatch: {', '.join(critical)}", n,
                    f" (its environment differs from generation {n}'s)")
        if diff and frozenset(diff) not in self.noted:
            self.noted.add(frozenset(diff))
            log(f"{self.name}: note: the environment of {conn.ep} differs from generation "
                f"{self.gen.n}'s in {', '.join(diff)} (attached; the server keeps its own)")
        return None

    def _read_calls(self, conn: Conn) -> None:
        """Queue the episode's frames until it closes. A frame the server would choke on, or a
        call outside the allowlist, is refused here and never reaches the shared server."""
        assert conn.gen is not None
        while True:
            try:
                rec = recv_record(conn.sock)
            except RecordError as exc:
                self._refuse(conn, "protocol error", conn.gen.n, f" ({exc})")
                return
            except OSError:
                return
            if rec is None:
                return
            kind, raw = rec
            if kind != FRAME:
                self._refuse(conn, "protocol error", conn.gen.n, f" (a {kind!r} record)")
                return
            try:
                frame = _decode(raw)
            except FrameError as exc:
                self._refuse(conn, "malformed frame", conn.gen.n, f" ({exc})")
                return
            if frame.get("kind") == "call":
                tool = str(frame.get("tool", ""))
                if tool not in self.allow:
                    self._refuse(conn, f"tool {tool} is not allowed on a shared server",
                                 conn.gen.n)
                    return
            else:  # forwarded too: the server answers ProtocolError, as to a private client
                tool = f"(frame kind {frame.get('kind')!r})"
            now = time.monotonic()
            due = now + conn.client_s - CLIENT_MARGIN_S if conn.client_s else math.inf
            self._put(Call(conn, raw, str(frame.get("id", "")), tool, now, due))


# ---------------------------------------------------------------------------- serve


def _test_hooks(env: dict[str, str]) -> tuple[dict[str, frozenset[str]],
                                              dict[str, tuple[str, int]], str]:
    """Fake bundles and fault injection for the CPU tests and the GPU fault-injection job;
    ignored unless GAP_SHARED_TOOLS_TEST=1.

    GAP_SHARED_TOOLS_TEST_ALLOW="b=b.t1,b.t2;c=c.t": extra shareable bundles and allowlists.
    GAP_SHARED_TOOLS_FAULT="sam3:kill@N,grounding-dino:stop@M": SIGKILL the server group right
    after forwarding the bundle's N-th call of this job, or SIGSTOP it before forwarding call M.
    GAP_SHARED_TOOLS_FAULT_ONCE=<prefix>: a fault fires only if <prefix>.<bundle> can still be
    created, so the retry jobs run clean."""
    if env.get("GAP_SHARED_TOOLS_TEST") != "1":
        return {}, {}, ""
    allow: dict[str, frozenset[str]] = {}
    for entry in env.get("GAP_SHARED_TOOLS_TEST_ALLOW", "").split(";"):
        bundle, _, tools = entry.partition("=")
        if bundle.strip():
            allow[bundle.strip()] = frozenset(t.strip() for t in tools.split(",") if t.strip())
    faults: dict[str, tuple[str, int]] = {}
    for entry in env.get("GAP_SHARED_TOOLS_FAULT", "").split(","):
        bundle, _, spec = entry.partition(":")
        action, _, n = spec.partition("@")
        if bundle.strip():
            if action not in ("kill", "stop"):
                raise ValueError(f"GAP_SHARED_TOOLS_FAULT: unknown action in {entry!r}")
            faults[bundle.strip()] = (action, int(n))
    return allow, faults, env.get("GAP_SHARED_TOOLS_FAULT_ONCE", "")


def serve(sock_dir: str, bundles: list[str]) -> int:
    """Run until SIGTERM/SIGINT/SIGHUP. Exits 2 when it cannot serve this job (jobs/batch.sh then
    runs the manifest unshared), 0 after a clean stop."""
    env = dict(os.environ)
    try:
        limits = Limits.from_env(env)
        problem = limits.problem(env)
        test_allow, faults, fault_once = _test_hooks(env)
    except ValueError as exc:
        log(f"bad setting: {exc}")
        return 2
    if problem:
        log(f"not serving: {problem}")
        return 2
    allow = {**ALLOW, **test_allow}
    bad = [b for b in bundles if b not in allow]
    if not bundles or bad:
        log(f"not serving {', '.join(bad) or 'nothing'}: only {', '.join(SHAREABLE)} can be "
            f"shared (vlm, curobo and geometry stay per episode)")
        return 2
    if not os.path.isdir(sock_dir):
        log(f"not serving: {sock_dir} is not a directory")
        return 2

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    hubs = [Hub(b, os.path.join(sock_dir, f"{b}.sock"), allow[b], limits, faults.get(b),
                fault_once) for b in bundles]
    try:
        for h in hubs:
            h.listen()
    except OSError as exc:
        log(f"not serving: cannot listen ({exc})")
        return 2
    tmp = os.path.join(sock_dir, ".READY.tmp")
    with open(tmp, "w") as f:
        f.write(",".join(bundles) + "\n")
    os.replace(tmp, os.path.join(sock_dir, "READY"))
    log(f"ready: {','.join(bundles)} in {sock_dir} (pid {os.getpid()}, job {JOB}; timeouts: "
        f"call {limits.call_s:g} s, first call {limits.load_s:g} s, boot {limits.boot_s:g} s, "
        f"abandon {limits.abandon_s:g} s; at most {limits.max_generations} generations)")

    while not stop.wait(1.0):
        pass
    log("stopping")
    for h in hubs:
        h.begin_stop()
    deadline = time.monotonic() + STOP_WAIT_S
    for h in hubs:
        h.idle.wait(max(0.0, deadline - time.monotonic()))
    for h in hubs:
        h.stop()
    for h in hubs:
        log(h.stats_line())
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gap_core.rpc.broker",
                                 description="The job's shared tool servers (GAP_SHARED_TOOLS=1).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve the bundles on <dir>/<bundle>.sock until SIGTERM")
    s.add_argument("--dir", required=True, help="node-local socket dir (AF_UNIX: < 108 bytes)")
    s.add_argument("--bundles", required=True, help="comma list, e.g. sam3,grounding-dino")
    a = ap.parse_args(argv)
    return serve(a.dir, [b.strip() for b in a.bundles.split(",") if b.strip()])


if __name__ == "__main__":
    sys.exit(main())
