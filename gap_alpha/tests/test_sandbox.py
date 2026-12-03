"""Simulator-free tests of the Graph Update sandbox: the agent's permissions, the verify
client/server, the isolated static check, the workspace stamp, read-only checkpoints, the
skills-docs cache, the evidence description and the typed-action audit of v3 fields.

    python gap_alpha/tests/test_sandbox.py
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import update as U  # noqa: E402
import validate as VAL  # noqa: E402
import verify_server as V  # noqa: E402


def _tmp() -> Path:
    return Path(tempfile.mkdtemp(prefix="gapsb-"))


def _ws(root: Path) -> Path:
    ws = root / "alpha_ws" / "run2-0123abcd" / "iter_00"
    (ws / "graph" / "scripts").mkdir(parents=True)
    return ws


# ---------------------------------------------------------------- #16 permissions / client location
def test_agent_argv_dontask_and_exact_verify_allowlist():
    ws = _ws(_tmp())
    client = U.verifier_paths(ws)["client"]
    argv = U.claude_argv("p", verify_cmd=str(client))
    assert "acceptEdits" not in argv and argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert "--restricted" in argv and "--permission-prompts" in argv
    allowed = argv[argv.index("--allowedTools") + 1: argv.index("--output-format")]
    assert allowed == ["Read", "Edit", "Write", "Glob", "Grep", f"Bash({client})"]
    assert client.is_absolute() and ws not in client.parents and client != ws / "verify"
    no_bash = U.claude_argv("p")
    assert "Bash" not in no_bash[no_bash.index("--tools") + 1] and not any(a.startswith("Bash(") for a in no_bash)


def test_client_is_read_only_and_outside_ws():
    ws = _ws(_tmp())
    P = U.verifier_paths(ws)
    V.write_client(P["client"], str(P["sock"]), str(P["failed"]))
    assert stat.S_IMODE(P["client"].stat().st_mode) == 0o555
    assert stat.S_IMODE(P["client"].parent.stat().st_mode) == 0o555
    assert ws not in P["client"].parents and ws not in P["sock"].parents
    V.write_client(P["client"], str(P["sock"]), str(P["failed"]))  # rewritable by the harness (next run())
    assert "verify" in U.prompt_text(3, ws, True, str(P["client"])) and str(P["client"]) in U.prompt_text(3, ws, True)
    P["client"].parent.chmod(0o755)


def test_socket_path_fits_af_unix_and_unsafe_paths_fall_back():
    ws = _ws(_tmp() / ("x" * 120))
    P = U.verifier_paths(ws)
    assert len(os.fsencode(str(P["sock"]))) <= 107 and str(P["sock"]).startswith("/tmp/gapv-")
    ws2 = _ws(_tmp() / "with space")
    assert " " not in str(U.verifier_paths(ws2)["client"])


# ---------------------------------------------------------------- #18 / #19 server and client
SERVER_STUB = r"""
import sys, time, types
sys.path.insert(0, {here!r})
stub = types.ModuleType("validate")
stub.CHECK_TIMEOUT_S = 5
def warm():
    if {fail!r}:
        raise RuntimeError("cannot import gap")
stub.warm = warm
def check_isolated(graph, timeout, hide, close=()):
    time.sleep({delay!r})
    return []
stub.check_isolated = check_isolated
sys.modules["validate"] = stub
import verify_server
verify_server.serve({sock!r}, "/nonexistent", {failed!r}, [])
"""


def _server(d: Path, delay=0.0, fail=False):
    sock, failed = str(d / "s.sock"), str(d / "failed")
    code = SERVER_STUB.format(here=str(HERE), fail=fail, delay=delay, sock=sock, failed=failed)
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc, sock, failed


def test_server_survives_client_disconnect():
    d = _tmp()
    proc, sock, _ = _server(d, delay=1.0)
    try:
        t0 = time.time()
        while not os.path.exists(sock) and time.time() - t0 < 20:
            time.sleep(0.1)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(sock)
        s.sendall(b"check\n")
        s.close()  # the agent's Bash tool killed the client mid-check
        time.sleep(1.5)
        assert proc.poll() is None, "the server died when a client went away"
        assert V.check(sock, wait_s=5, proc=proc, timeout_s=10) == []
    finally:
        proc.kill()


def test_dead_server_detected_fast_with_log_tail():
    d = _tmp()
    log = d / "server.log"
    log.write_text("Traceback ...\nModuleNotFoundError: No module named 'gap'\n")
    proc = subprocess.Popen(["false"])
    proc.wait()
    t0 = time.time()
    r = U.validate(d / "graph", str(d / "nosock"), proc, log, wait_s=600)
    assert time.time() - t0 < 5 and U.unavailable(r) and "No module named 'gap'" in r[0]


def test_failed_server_writes_marker_and_client_says_unavailable():
    d = _tmp()
    proc, sock, failed = _server(d, fail=True)
    proc.wait(30)
    assert Path(failed).exists() and "cannot import gap" in Path(failed).read_text()
    client = d / "bin" / "verify"
    V.write_client(client, sock, failed)
    p = subprocess.run([str(client)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 3 and "type checker unavailable" in p.stdout and "still starting" not in p.stdout
    client.parent.chmod(0o755)


def test_client_against_live_server():
    d = _tmp()
    proc, sock, failed = _server(d)
    try:
        client = d / "bin" / "verify"
        V.write_client(client, sock, failed)
        p = subprocess.run([str(client)], capture_output=True, text=True, timeout=60)
        assert p.returncode == 0 and p.stdout.strip() == "VALID", p.stdout
        client.parent.chmod(0o755)
    finally:
        proc.kill()


def test_verifier_watcher_marks_a_crashed_server():
    d = _tmp()
    P = {"failed": d / "failed", "log": d / "log", "sock": d / "s", "client": d / "c"}
    P["log"].write_text("exec: /nope/python: not found\n")
    v = U.Verifier(subprocess.Popen(["bash", "-c", "exit 127"]), P)
    t0 = time.time()
    while not P["failed"].exists() and time.time() - t0 < 10:
        time.sleep(0.05)
    assert "code 127" in P["failed"].read_text() and "not found" in P["failed"].read_text()
    assert v.dead()


# ---------------------------------------------------------------- #17 isolated check
def _with_check(fn, timeout=3.0, hide=()):
    orig = VAL.check
    VAL.check = fn
    try:
        return VAL.check_isolated(_tmp(), timeout, hide)
    finally:
        VAL.check = orig


def test_isolated_check_times_out_and_kills_the_child():
    t0 = time.time()
    r = _with_check(lambda d: time.sleep(60) or [], timeout=1.5)
    assert time.time() - t0 < 10 and "timed out" in r[0]


def test_isolated_check_state_does_not_persist():
    def patch(d):
        VAL.CHECK_TIMEOUT_S = -1  # module-level monkeypatching by agent code
        return ["p1"]
    assert _with_check(patch) == ["p1"] and VAL.CHECK_TIMEOUT_S != -1


def test_isolated_check_exit_and_crash_are_problems():
    assert "without a result" in _with_check(lambda d: os._exit(0))[0]
    r = _with_check(lambda d: 1 / 0)
    assert "ZeroDivisionError" in r[0]


def test_isolated_check_is_read_only_offline_and_hides():
    d = _tmp()
    secret = d / "hidden" / "secret.txt"
    secret.parent.mkdir()
    secret.write_text("SECRET")

    def probe(_):
        out = []
        try:
            (d / "pwned.txt").write_text("x")
            out.append("wrote")
        except OSError:
            out.append("ro")
        try:
            out.append("read:" + secret.read_text())
        except OSError:
            out.append("hidden")
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=2)
            out.append("net")
        except OSError:
            out.append("offline")
        return out

    r = _with_check(probe, timeout=10, hide=[str(secret.parent)])
    if not VAL.LAST_SANDBOX.startswith("sandbox: no network"):
        print("     (no unprivileged user namespaces here: sandbox not tested)")
        return
    assert r == ["ro", "hidden", "offline"], r
    assert not (d / "pwned.txt").exists()


def test_isolated_check_hides_the_workspace_root_but_not_the_graph():
    root = _tmp()
    ws = _ws(root)
    other = root / "alpha_ws" / "other-run" / "iter_00" / "graph"
    other.mkdir(parents=True)
    (other / "workflow.json").write_text("OTHER")
    (ws / "graph" / "workflow.json").write_text("MINE")

    def probe(g):
        out = [Path(g, "workflow.json").read_text()]
        try:
            out.append((other / "workflow.json").read_text())
        except OSError:
            out.append("hidden")
        return out

    orig = VAL.check
    VAL.check = probe
    try:
        r = VAL.check_isolated(ws / "graph", 10, [str(root / "alpha_ws")])
    finally:
        VAL.check = orig
    if VAL.LAST_SANDBOX.startswith("sandbox: no network"):
        assert r == ["MINE", "hidden"], r
    assert str(root / "alpha_ws") in U.hide_dirs(ws)


# ---------------------------------------------------------------- #20 stamp, #21 read-only checkpoints
def _done(ws: Path):
    (ws / "graph").mkdir(parents=True, exist_ok=True)
    (ws / "graph" / "UPDATE.md").write_text("u")
    (ws / ".agent_update.json").write_text(json.dumps({"terminal_reason": "completed", "is_error": False}))


def _fake_registry(root: Path, text="v1") -> Path:
    reg = root / "robotwin-skills"
    (reg / "skills" / "perceiving-x").mkdir(parents=True)
    (reg / "skills" / "perceiving-x" / "SKILL.md").write_text(text)
    (reg / "tools" / "sam3").mkdir(parents=True)
    (reg / "tools" / "sam3" / "README.md").write_text("tool")
    return reg


def _prepare(root: Path, ws: Path, stamp):
    inc = root / "inc"
    (inc / "scripts").mkdir(parents=True, exist_ok=True)
    (inc / "checkpoints" / "sub").mkdir(parents=True, exist_ok=True)
    (inc / "workflow.json").write_text("{}")
    (inc / "checkpoints" / "sub" / "c.py").write_text("C = 1\n")
    task = root / "task.txt"
    task.write_text("task")
    U.prepare(ws, inc, root / "g0", task, "# report", None, None, stamp=stamp)


def test_stamp_written_and_checked():
    root = _tmp()
    old = U.SKILLS, U.SKILLS_CACHE
    U.SKILLS, U.SKILLS_CACHE = _fake_registry(root), root / "cache"
    try:
        ws = _ws(root)
        stamp = {"run": "/x/run2", "iter": 0, "report_sha256": "a", "incumbent_sha256": "b"}
        _prepare(root, ws, stamp)
        assert json.loads((ws / ".stamp.json").read_text()) == stamp
        _done(ws)
        assert U.done_before(ws) and U.done_before(ws, stamp)
        assert not U.done_before(ws, {**stamp, "report_sha256": "other"})
        assert not U.done_before(ws, {**stamp, "run": "/y/run2"})
        _prepare(root, ws, {**stamp, "iter": 1})  # re-prepare over a protected workspace
        assert not U.done_before(ws, stamp)
    finally:
        U.SKILLS, U.SKILLS_CACHE = old


def test_checkpoints_read_only_then_restored():
    root = _tmp()
    old = U.SKILLS, U.SKILLS_CACHE
    U.SKILLS, U.SKILLS_CACHE = _fake_registry(root), root / "cache"
    try:
        ws = _ws(root)
        _prepare(root, ws, None)
        cp = ws / "graph" / "checkpoints"
        if os.geteuid() != 0:
            for attempt in (lambda: (cp / "sub" / "c.py").write_text("x"), lambda: (cp / "new.py").write_text("x"),
                            lambda: (cp / "sub" / "c.py").rename(cp / "sub" / "d.py"),
                            lambda: (cp / "sub" / "c.py").unlink()):
                try:
                    attempt()
                    raise AssertionError("checkpoints are writable")
                except PermissionError:
                    pass
        assert stat.S_IMODE(cp.stat().st_mode) == 0o555 and stat.S_IMODE((cp / "sub").stat().st_mode) == 0o555
        U._restore_writable(ws / "graph")
        (cp / "sub" / "c.py").write_text("y")
        shutil.rmtree(ws)
    finally:
        U.SKILLS, U.SKILLS_CACHE = old


# ---------------------------------------------------------------- #23 skills docs cache
def test_skills_cache_keyed_by_path_and_content_and_atomic():
    root = _tmp()
    old = U.SKILLS_CACHE
    U.SKILLS_CACHE = root / "cache"
    try:
        a = _fake_registry(root / "a", "A")
        b = _fake_registry(root / "b", "B")  # same basename, other checkout
        ca, cb = U.skills_docs(a), U.skills_docs(b)
        assert ca != cb and (ca / "skills" / "perceiving-x" / "SKILL.md").read_text() == "A"
        assert (cb / "skills" / "perceiving-x" / "SKILL.md").read_text() == "B"
        assert (ca / "tools" / "sam3" / "README.md").exists()
        time.sleep(0.01)
        (a / "skills" / "perceiving-x" / "SKILL.md").write_text("A2")  # the registry was updated
        ca2 = U.skills_docs(a)
        assert ca2 != ca and (ca2 / "skills" / "perceiving-x" / "SKILL.md").read_text() == "A2"
        c = _fake_registry(root / "c", "C")
        outs: list = []
        ths = [threading.Thread(target=lambda: outs.append(U.skills_docs(c))) for _ in range(6)]
        [t.start() for t in ths]
        [t.join() for t in ths]
        assert len(set(outs)) == 1 and (outs[0] / "skills" / "perceiving-x" / "SKILL.md").read_text() == "C"
        assert not [p for p in U.SKILLS_CACHE.iterdir() if p.name.startswith(".")], "temporary build dirs left behind"
    finally:
        U.SKILLS_CACHE = old


# ---------------------------------------------------------------- #3 evidence naming
def test_evidence_described_as_written():
    ws = _ws(_tmp())
    for i in (3, 17):
        (ws / "evidence" / f"env{i}").mkdir(parents=True)
        (ws / "evidence" / f"env{i}" / "trace.md").write_text("t")
        (ws / "evidence" / f"env{i}" / "gap_run_tail.log").write_text("l")
    p = U.prompt_text(5, ws, False)
    assert "evidence/env<instance>/" in p and "layout" not in p and "node_data" not in p and "env17" in p
    assert "evidence/layout<instance>/" in U.prompt_text(5, ws, False, evidence_dirname="layout")
    ws2 = _ws(_tmp())
    (ws2 / "evidence" / "layout4" / "node_data").mkdir(parents=True)
    assert "evidence/layout<instance>/" in U.prompt_text(5, ws2, False) and "`node_data/`" in U.prompt_text(5, ws2, False)
    assert "evidence/" not in U.prompt_text(5, _ws(_tmp()), False)


# ---------------------------------------------------------------- #17 final verdict comes from a fresh process
def test_run_final_verdict_from_fresh_process_and_no_fix_round_when_unavailable():
    ws = _ws(_tmp())
    (ws / "graph" / "workflow.json").write_text("{}")

    class FakeV:
        sock, client, proc, paths = "s", Path("/abs/verify"), None, {"log": Path("/nonexistent")}

    calls = []
    old = U.start_verifier, U.stop_verifier, U._claude, U.validate, U.validate_fresh
    try:
        U.start_verifier, U.stop_verifier = (lambda ws, **k: FakeV()), (lambda v: None)
        U._claude = lambda *a, **k: calls.append(a[2]) or {"role": a[2], "limited": False}
        U.validate = lambda *a, **k: []                       # the server (agent-influenced) says VALID
        U.validate_fresh = lambda g, **k: ["E1 bad ref"]       # the fresh process does not
        r = U.run(ws, 3, ws / "graph")
        assert r["invalid"] == ["E1 bad ref"] and calls == ["update"]
        calls.clear()
        U.validate = lambda *a, **k: [f"{U.UNAVAILABLE}: server exited"]
        U.validate_fresh = lambda g, **k: [f"{U.UNAVAILABLE}: no python"]
        r = U.run(ws, 3, ws / "graph")
        assert calls == ["update"] and U.unavailable(r["invalid"])  # no fix round for an infrastructure failure
    finally:
        U.start_verifier, U.stop_verifier, U._claude, U.validate, U.validate_fresh = old


# ---------------------------------------------------------------- #22 audit of v3 fields
WF = {
    "version": 3, "meta": {},
    "nodes": {"sg": {"type": "subgraph", "ref": "sg"}, "done": {"type": "end", "status": "success"},
              "abort": {"type": "end", "status": "failure", "recovery": [{"tool": "robot.go_home", "inputs": {"speed": 1}}]}},
    "edges": [["__start__", "sg"]],
    "subgraphs": {"sg": {"skill": "perceiving-objects", "stage": "grasp", "inputs": {}, "outputs": {},
                         "nodes": {"s": {"type": "script", "script": "scripts/s.py", "inputs": {"k": 1}}}}},
}


def _audit(mut) -> dict:
    d = _tmp()
    for g in ("a", "b"):
        (d / g / "scripts").mkdir(parents=True)
        (d / g / "scripts" / "s.py").write_text("x = 1\n")
    (d / "a" / "workflow.json").write_text(json.dumps(WF))
    wf = json.loads(json.dumps(WF))
    mut(wf, d / "b")
    (d / "b" / "workflow.json").write_text(json.dumps(wf))
    return U.audit_dirs(d / "a", d / "b")


def test_audit_requires_is_rewrite_script():
    def m(wf, g):
        wf["requires"] = {"tools": ["sam3.segment_text"]}
        (g / "scripts" / "s.py").write_text("x = 2\n")
    a = _audit(m)
    assert a["within_action_set"] and a["counts"] == {"REWRITE_SCRIPT": 2}, a


def test_audit_top_level_nodes_like_subgraph_nodes():
    def m(wf, g):
        wf["nodes"]["abort"]["recovery"][0]["tool"] = "robot.open_gripper"
        wf["nodes"]["abort"]["recovery"][0]["inputs"]["speed"] = 2
    a = _audit(m)
    assert a["within_action_set"] and a["counts"] == {"SWAP_SKILL": 1, "SET_INPUT": 1}, a
    a = _audit(lambda wf, g: wf["nodes"].update(retry={"type": "noop"}))
    assert a["within_action_set"] and a["counts"] == {"REWIRE": 1} and "<top>.retry" in a["actions"]["REWIRE"][0]
    a = _audit(lambda wf, g: wf["nodes"]["done"].update(status="failure"))
    assert a["within_action_set"] and a["counts"] == {"REWIRE": 1}


def test_audit_subgraph_agent_alias_and_outside_fields():
    def m(wf, g):
        sg = wf["subgraphs"]["sg"]
        sg["agent"] = sg.pop("skill")
    a = _audit(m)
    assert a["within_action_set"] and a["counts"].get("SWAP_SKILL") == 2  # skill removed, agent added
    a = _audit(lambda wf, g: wf["subgraphs"]["sg"].update(stage="place"))
    assert not a["within_action_set"]
    a = _audit(lambda wf, g: wf.update(version=4))
    assert not a["within_action_set"]


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("ERR ", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
