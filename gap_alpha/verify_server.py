"""The VERIFY action's static type check as a small local service.

Paper §4.2, Graph Update action (5): "verify the result with static type checking and
simulation". The simulation half is the loop's rehearsal on fresh instances; this is the
static half, offered to the Graph Update agent as its verify command and used by the
harness for the fix rounds. GaP's validator imports the whole GaP venv and loads the
skill/tool registries, which takes minutes from a slow network file system, so that is
done once per update in a server process:

    python verify_server.py serve SOCKET GRAPH_DIR [--failed MARKER] [--hide DIR]...
    python verify_server.py check SOCKET [WAIT_S]       # prints VALID or the problems; exit 0/1

Every request validates the same GRAPH_DIR (the agent's graph/); a client cannot point it
anywhere else. Validating imports the agent's scripts, so each request is handled in a
forked child after the slow imports (validate.check_isolated: sandboxed when possible,
wall-clock timeout, RLIMIT_CPU): agent code cannot hang, patch or outlive the server.
A client that disconnects mid-check does not stop the server. If the server cannot
start, it writes the reason to MARKER, so the client reports "type checker unavailable"
instead of asking to retry. The server exits after IDLE_S without requests or when its
parent dies. The harness's final verdict never comes from here: update.py re-checks the
graph in a fresh validate.py process.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import sys
import time
import traceback
from pathlib import Path

IDLE_S = 3 * 3600
CLIENT_WAIT_S = 480      # how long the agent's client waits for the server to come up
MAX_SOCK = 107           # AF_UNIX sun_path is 108 bytes including the terminating NUL


def _fail(marker: str | None, msg: str) -> None:
    if marker:
        try:
            Path(marker).write_text(msg[-4000:])
        except OSError:
            pass


def serve(sock_path: str, graph_dir: str, failed: str | None = None, hide=()) -> None:
    try:
        try:  # die with the harness (Linux)
            import ctypes
            ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
        except Exception:  # noqa: BLE001
            pass
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import validate
        if len(os.fsencode(sock_path)) > MAX_SOCK:
            raise ValueError(f"socket path longer than {MAX_SOCK} bytes: {sock_path}")
        validate.warm()  # GaP imports and the registries, once: every request forks from here
        if os.path.exists(sock_path):
            os.unlink(sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        os.chmod(sock_path, 0o600)
        srv.listen(8)
        srv.settimeout(IDLE_S)
    except BaseException as e:  # noqa: BLE001
        _fail(failed, f"the verify server could not start: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        raise
    print(f"[verify] serving {graph_dir} on {sock_path}", flush=True)
    try:
        while True:
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                break
            except OSError as e:  # e.g. EINTR / ECONNABORTED: keep serving
                print(f"[verify] accept: {e}", flush=True)
                continue
            with conn:
                try:
                    conn.settimeout(30)
                    conn.recv(64)
                except OSError:
                    continue
                try:
                    probs = validate.check_isolated(graph_dir, validate.CHECK_TIMEOUT_S, hide, close=(conn, srv))
                except Exception as e:  # noqa: BLE001
                    probs = [f"validator crashed: {type(e).__name__}: {e}"]
                print(f"[verify] {time.strftime('%H:%M:%S')} {len(probs)} problem(s)", flush=True)
                try:
                    conn.settimeout(30)
                    conn.sendall(json.dumps(probs).encode())
                except OSError:  # the client went away (e.g. the agent's Bash tool timed out): keep serving
                    print("[verify] client disconnected before the answer", flush=True)
    finally:
        try:
            os.unlink(sock_path)
        except OSError:
            pass


def check(sock_path: str, wait_s: float = 900.0, proc=None, timeout_s: float | None = None) -> list[str] | None:
    """Problems found (empty = VALID), or None when the server is not reachable: not up
    within wait_s, dead (`proc`, the server's Popen, has exited), or no answer in timeout_s."""
    import validate
    timeout_s = timeout_s or validate.CHECK_TIMEOUT_S + 120
    t0 = time.time()
    while True:
        if proc is not None and proc.poll() is not None:
            return None
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(10)
            s.connect(sock_path)
            break
        except OSError:
            s.close()
            if time.time() - t0 > wait_s:
                return None
            time.sleep(2)
    try:
        with s:
            s.settimeout(timeout_s)
            s.sendall(b"check\n")
            s.shutdown(socket.SHUT_WR)
            buf = b""
            while chunk := s.recv(65536):
                buf += chunk
        return list(json.loads(buf.decode()))
    except (OSError, ValueError):
        return None


CLIENT = """#!/usr/bin/env python3
# VERIFY (paper Graph Update action 5): GaP's static type check of graph/. Run it without arguments.
import json, os, socket, sys, time
SOCK, FAILED, WAIT_S, TIMEOUT_S = {sock!r}, {failed!r}, {wait}, {timeout}
def unavailable():
    try:
        why = open(FAILED, errors="replace").read().strip().splitlines()
    except OSError:
        return False
    print("type checker unavailable: " + " | ".join(why[-6:]))
    print("(this is a harness problem, not a problem of your graph; the harness checks the graph again after you finish)")
    sys.exit(3)
t0 = time.time()
while True:
    unavailable()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.settimeout(10); s.connect(SOCK); break
    except OSError:
        s.close()
        if time.time() - t0 > WAIT_S:
            print("the static type checker is still starting; run the verify command again in a minute"); sys.exit(2)
        time.sleep(2)
try:
    s.settimeout(TIMEOUT_S)
    s.sendall(b"check\\n"); s.shutdown(socket.SHUT_WR)
    buf = b""
    while True:
        c = s.recv(65536)
        if not c: break
        buf += c
    probs = json.loads(buf.decode())
except (OSError, ValueError) as e:
    unavailable()
    print("the static type checker did not answer (%s); run the verify command again" % type(e).__name__); sys.exit(2)
print("VALID" if not probs else "\\n".join(probs))
sys.exit(1 if probs else 0)
"""


def write_client(path: Path, sock_path: str, failed: str) -> Path:
    """Write the agent's client to `path`, a location outside every agent-writable directory.
    The file and its directory end up read-only (0555)."""
    import validate
    d = path.parent
    d.mkdir(parents=True, exist_ok=True)
    d.chmod(0o755)
    if path.exists():
        path.chmod(0o755)
    path.write_text(CLIENT.format(sock=sock_path, failed=failed, wait=CLIENT_WAIT_S,
                                  timeout=int(validate.CHECK_TIMEOUT_S + 60)))
    path.chmod(0o555)
    d.chmod(0o555)
    return path


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("sock")
        ap.add_argument("graph")
        ap.add_argument("--failed")
        ap.add_argument("--hide", action="append", default=[])
        a = ap.parse_args()
        serve(a.sock, a.graph, a.failed, a.hide)
    elif sys.argv[1] == "check":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        r = check(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 900.0)
        print("validator not reachable" if r is None else ("VALID" if not r else "\n".join(r)))
        sys.exit(2 if r is None else (1 if r else 0))
