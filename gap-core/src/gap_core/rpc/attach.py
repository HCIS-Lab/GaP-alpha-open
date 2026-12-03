"""Episode-side stub of the job's shared tool servers (``GAP_SHARED_TOOLS=1``).

A batch job that runs k episodes at once on one GPU can share ONE sam3 and ONE grounding-dino
server among them (:mod:`gap_core.rpc.broker`): those two hold about 8 of an episode's 11 GB of
VRAM, while their calls keep the GPU busy for about 1.4 s of an 84 s graph. An episode reaches
the shared server through this stub. ToolBundleManager passes it as the ``command`` of an
unchanged ToolClient (``use_uv=False``), so to ToolClient, the server and the codec the stub is
just the bundle's stdio child. The stub

1. connects to the broker's Unix socket and sends a hello with its environment, which is
   exactly the environment the episode's private server would have started with;
2. relays every RPC frame the ToolClient writes to its stdin, byte for byte;
3. writes what the broker relays: the server's frames (catalog, then replies, byte for byte)
   to stdout, and the server's stderr output of this episode's own calls to fd 2, i.e. the
   episode's gap_run.log, so per-episode log rules (CUDA OOM, ...) see the same evidence;
4. on the loss of the shared server or of the broker, writes a :data:`SHARED_LOST_MARK` line to
   fd 2 and exits 3. The episode's ToolClient then fails exactly as on a dead private server,
   and the adapter retries the episode as infrastructure: a co-runner's crash, or the queue of
   a shared server, must never be scored as this episode's graph.

Stdlib only, without package-relative imports: it runs as ``python -I -S attach.py`` on the
episode's interpreter. The broker imports its constants and record framing from here.

Records (both directions): 1 type byte, 4-byte big-endian payload length, payload.
Stub -> broker: ``H`` hello (JSON, exactly once, first), ``F`` one RPC frame as ToolClient wrote it.
Broker -> stub: ``F`` one RPC frame, ``E`` bytes for fd 2, ``X`` fault (JSON; the broker closes).
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import socket
import struct
import sys
import threading

PROTO = 1

#: First text of the line the stub writes to the episode's log when the job's shared server (or
#: the broker) is lost while the episode depends on it. gap_alpha/snapshots.py keeps a copy for
#: classify(): such an episode is retried as infrastructure.
SHARED_LOST_MARK = "[shared-tools] INFRA:"

#: Bundles a broker may serve. vlm stays per episode (k episodes would queue ~50 s of VLM calls
#: each), curobo too (planner state per process, and only ~1 GB), geometry runs on the CPU.
SHAREABLE = ("grounding-dino", "sam3")

#: The only tools a shared server runs: the stateless calls the SR graphs use. Stateful ones
#: (sam3.tracker_*) would leak one episode's session into another and are refused.
ALLOW = {
    "grounding-dino": frozenset({"grounding-dino.detect"}),
    "sam3": frozenset({"sam3.segment_box", "sam3.segment_point", "sam3.segment_text"}),
}

HELLO, FRAME, ERR, FAULT = b"H", b"F", b"E", b"X"
CONNECT_TIMEOUT_S = 30.0
MAX_RECORD = 1 << 30  # a larger length can only be a desynchronized stream
_REC = struct.Struct(">cI")
_LEN = struct.Struct(">I")  # the RPC frame's own length header (gap_core.rpc.codec)


class RecordError(Exception):
    """A record stream ended inside a record or announced an impossible length."""


def encode_record(kind: bytes, payload: bytes) -> bytes:
    return _REC.pack(kind, len(payload)) + payload


def send_record(sock: socket.socket, kind: bytes, payload: bytes) -> None:
    """Send one record, blocking (the broker sends with its own deadline instead)."""
    sock.sendall(encode_record(kind, payload))


def recv_record(sock: socket.socket) -> tuple[bytes, bytes] | None:
    """Read one record: ``(kind, payload)``, or None at a clean end of stream between records."""
    head = _recv_exact(sock, _REC.size)
    if head is None:
        return None
    kind, size = _REC.unpack(head)
    if size > MAX_RECORD:
        raise RecordError(f"record of {size} bytes")
    payload = _recv_exact(sock, size) if size else b""
    if payload is None:
        raise RecordError("stream ended inside a record")
    return kind, bytes(payload)


def _recv_exact(sock: socket.socket, n: int) -> bytearray | None:
    # into one preallocated buffer: recv(n) would allocate n bytes for every partial read (with
    # 1.2 MB camera frames that tripled the stub's relay time)
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:])
        if not k:
            if got:
                raise RecordError("stream ended inside a record")
            return None
        got += k
    return buf


def _read_exact_fd(fd: int, n: int) -> bytearray | None:
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = os.readv(fd, [view[got:]])
        if not k:
            return None
        got += k
    return buf


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def lost_line(bundle: str, reason: str) -> str:
    return (f"{SHARED_LOST_MARK} shared {bundle} server lost: {reason}; "
            f"this episode is retried as infrastructure\n")


def _mark(bundle: str, reason: str) -> int:
    try:
        _write_all(2, lost_line(bundle, reason).encode())
    except OSError:
        pass  # the log is gone too; the exit code still fails the episode's ToolClient
    return 3


def _relay_stdin(sock: socket.socket, stdin_closed: threading.Event) -> None:
    """ToolClient -> broker, one complete frame per record. EOF (also inside a frame, when the
    episode died mid-write) means the ToolClient closed us: half-close, so the broker detaches
    this episode and then ends the stream, which the main loop takes as a clean close."""
    try:
        while True:
            head = _read_exact_fd(0, _LEN.size)
            body = _read_exact_fd(0, _LEN.unpack(head)[0]) if head is not None else None
            if body is None:
                break
            send_record(sock, FRAME, head + body)
    except OSError:
        return  # the socket failed: the main loop sees it and writes the marker
    stdin_closed.set()  # before the half-close, so the broker's end of stream finds it set
    try:
        sock.shutdown(socket.SHUT_WR)
    except OSError:
        pass


def _os_error_text(exc: OSError) -> str:
    if isinstance(exc, TimeoutError):
        return "timed out"
    name = errno.errorcode.get(exc.errno or 0)
    return f"{name}: {exc.strerror}" if name else str(exc)


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 clean close, 3 marker written, 2 usage error."""
    ap = argparse.ArgumentParser(
        prog="attach.py",
        description="Relay one episode's ToolClient to the job's shared tool server.")
    ap.add_argument("--socket", required=True, help="the broker's socket for this bundle")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--bundle-dir", required=True,
                    help="the bundle dir this episode resolved (the shared server's must match)")
    a = ap.parse_args(argv)

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(CONNECT_TIMEOUT_S)
        sock.connect(a.socket)
        hello = {"proto": PROTO, "bundle": a.bundle, "bundle_dir": a.bundle_dir,
                 "pid": os.getpid(), "env": dict(os.environ)}
        send_record(sock, HELLO, json.dumps(hello).encode())
        sock.settimeout(None)
    except OSError as exc:
        return _mark(a.bundle, f"cannot reach the job's shared tool broker ({_os_error_text(exc)})")

    stdin_closed = threading.Event()
    threading.Thread(target=_relay_stdin, args=(sock, stdin_closed), daemon=True).start()
    while True:
        try:
            rec = recv_record(sock)
        except (OSError, RecordError):
            rec = None
        if rec is None:
            break
        kind, payload = rec
        if kind == FRAME:
            try:
                _write_all(1, payload)
            except OSError:
                return 0  # the ToolClient closed our stdout: the episode is done with us
        elif kind == ERR:
            try:
                _write_all(2, payload)
            except OSError:
                pass  # a lost log line must not cost the episode its tools
        elif kind == FAULT:
            try:
                info = json.loads(payload)
                why = f"{info['reason']} (generation {info['gen']}, job {info['job']})"
            except (ValueError, KeyError, TypeError):
                why = "an unreadable fault record from the job's shared tool broker"
            return _mark(a.bundle, why)
        else:
            return _mark(a.bundle, f"unknown record {kind!r} from the job's shared tool broker")
    if stdin_closed.is_set():
        return 0
    return _mark(a.bundle, "lost the job's shared tool broker")


if __name__ == "__main__":
    sys.exit(main())
