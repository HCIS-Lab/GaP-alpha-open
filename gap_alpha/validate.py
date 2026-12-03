"""Static check of a graph directory: GaP's own generation-time validator.

    python gap_alpha/validate.py GRAPH_DIR [--timeout S] [--hide DIR]... [--checkpoint-coverage]
                                           # prints VALID or the errors; exit 0/1

Same rules `gap generate` applies before it ships a graph (load_workflow +
validate_workflow with the skill and tool registries), plus a syntax check of
every script, so a refined graph passes the same gate as a generated one.
Paper §4.2, Graph Update action (5): "verify the result with static type checking".

Validating a graph imports its scripts (GaP's script-node schema comes from
`run()`'s type hints), so it executes agent-written module-level code. The check
therefore runs in a forked child (check_isolated) after the slow GaP imports:
  - wall-clock timeout (the child's process group is killed) and RLIMIT_CPU;
  - when unprivileged user namespaces are available (no root needed): no network
    (new net namespace), every mount read-only, and the --hide directories (other
    agents' workspaces, credentials) replaced by empty tmpfs; the graph directory
    itself stays visible, read-only. Without user namespaces the child still runs
    with the time limits, and the sandbox status is printed to stderr;
  - the parent is made non-dumpable, so the child cannot ptrace it or reach its
    file descriptors through /proc, and the child's stdout goes to stderr: only the
    parent prints the verdict.
Exit codes: 0 VALID, 1 problems found, anything else = the checker itself failed.

Checkpoint coverage (checkpoint_coverage(); on with --checkpoint-coverage or when
$GAP_ALPHA_CHECKPOINT_COVERAGE is set, which update.run does): every subgraph keeps a
checkpoints/<sg>.py sidecar with a validate=True checkpoint whose `o[...]` reads are
outputs the subgraph still declares. The feedback (paper App. E.2) is computed from
these postconditions, so an update that renames an output they read, or adds a
subgraph without any, silently loses its signal. Off by default, so a loop started
with an older update.py keeps the check it started with.
"""
from __future__ import annotations

import ast
import ctypes
import json
import os
import resource
import select
import signal
import sys
import time
from pathlib import Path

CHECK_TIMEOUT_S = float(os.environ.get("GAP_ALPHA_VERIFY_TIMEOUT") or 420)

_REGISTRIES: dict[tuple[str, ...], tuple] = {}
LAST_SANDBOX = ""   # the sandbox status reported by the last check_isolated child


def _registries():
    """The skill and tool registries, loaded once per process (the server forks after warm())."""
    from gap.agent._catalog import load_codegen_registries
    from gap.skills import resolve_registries

    paths = tuple(str(p) for p in resolve_registries(required=True).paths())
    if paths not in _REGISTRIES:
        _REGISTRIES[paths] = load_codegen_registries(list(paths))
    return _REGISTRIES[paths]


def warm() -> None:
    """The slow part (GaP imports from NFS, registry loading), done before any fork."""
    import gap.agent.multi_agent  # noqa: F401
    import gap.runtime.validate  # noqa: F401
    from gap.runtime.workflow import load_workflow  # noqa: F401
    _registries()


def check(graph_dir: str | Path) -> list[str]:
    """Problems found in graph_dir (empty = VALID).

    Mirrors gap.agent.multi_agent._run_graph_validation (load_workflow, the codegen
    registries, validate_workflow, errors only), except that a validator or registry
    failure is reported as a problem instead of being swallowed into "no errors"."""
    from gap.runtime.validate import validate_workflow
    from gap.runtime.workflow import load_workflow

    d = Path(graph_dir)
    try:
        wf = load_workflow(d / "workflow.json")
    except Exception as e:  # noqa: BLE001
        return [f"workflow.json does not load: {e}"]
    probs: list[str] = []
    for sp in sorted((d / "scripts").rglob("*.py")):
        try:  # compile() rather than py_compile: no .pyc is written (the sandbox is read-only)
            compile(sp.read_bytes(), str(sp), "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as e:
            line = f" (line {e.lineno})" if getattr(e, "lineno", None) else ""
            probs.append(f"{sp.relative_to(d)}: {type(e).__name__}: {getattr(e, 'msg', None) or e}{line}")
    cov = coverage_config()
    if cov is not None:  # before the registries: reported even when they fail to load
        ignore = set(cov.get("ignore") or ())
        try:
            probs += [p for p in checkpoint_coverage(d, cov.get("known_subgraphs")) if p not in ignore]
        except Exception as e:  # noqa: BLE001
            probs.append(f"checkpoint coverage check crashed: {type(e).__name__}: {e}")
    try:
        skill_registry, tool_registry = _registries()
    except Exception as e:  # noqa: BLE001
        return probs + [f"validator could not load the skill/tool registries: {type(e).__name__}: {e}"]
    try:
        issues = validate_workflow(wf, agent_registry=None, skill_registry=skill_registry, tool_registry=tool_registry)
    except Exception as e:  # noqa: BLE001
        return probs + [f"validator crashed: {type(e).__name__}: {e}"]
    return probs + [str(i) for i in issues if i.severity == "error"]


# ---------------------------------------------------------------- checkpoint coverage
COVERAGE_ENV = "GAP_ALPHA_CHECKPOINT_COVERAGE"
CP_PREFIX = "checkpoint coverage: "


def coverage_config() -> dict | None:
    """The coverage check's settings from $GAP_ALPHA_CHECKPOINT_COVERAGE: None = off; "1" = on;
    a JSON object = on with {"ignore": [problems the incumbent already had],
    "known_subgraphs": [the incumbent's subgraphs] (see checkpoint_coverage)}."""
    v = os.environ.get(COVERAGE_ENV, "").strip()
    if not v or v == "0":
        return None
    try:
        j = json.loads(v)
    except ValueError:
        return {}
    return j if isinstance(j, dict) else {}


def _const_str(n) -> str | None:
    return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None


def _output_reads(fn, keys: set, notes: list, where: str) -> None:
    """The `o[...]` keys a 2-argument `lambda w, o:` reads (o['k'], o['k'][...], o.get('k'));
    the executor passes the subgraph's bound outputs as o (1-arg lambdas read none)."""
    if fn is None:
        return
    if not isinstance(fn, ast.Lambda):
        notes.append(f"{where} is not a lambda (not checkable statically)")
        return
    a = fn.args.posonlyargs + fn.args.args
    if len(a) < 2:
        return
    o = a[1].arg
    for m in ast.walk(fn.body):
        if isinstance(m, ast.Subscript) and isinstance(m.value, ast.Name) and m.value.id == o:
            k = _const_str(m.slice)
            keys.add(k) if k is not None else notes.append(f"{where} reads {ast.unparse(m)} (dynamic key)")
        elif (isinstance(m, ast.Call) and isinstance(m.func, ast.Attribute) and m.func.attr == "get"
              and isinstance(m.func.value, ast.Name) and m.func.value.id == o and m.args):
            k = _const_str(m.args[0])
            keys.add(k) if k is not None else notes.append(f"{where} reads {ast.unparse(m)} (dynamic key)")


def sidecar_checkpoints(src: str, notes: list | None = None) -> list[tuple[str, bool, set]]:
    """(name, validate, output keys read) of every add_checkpoint(...) call in a sidecar's
    source, read with ast only (nothing is executed). `validate` defaults to True as in
    gap.builder.Subgraph.add_checkpoint; a non-constant value counts as False."""
    notes = [] if notes is None else notes
    out = []
    for n in ast.walk(ast.parse(src)):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_checkpoint"):
            continue
        kw = {k.arg: k.value for k in n.keywords if k.arg}
        name = (_const_str(n.args[0]) if n.args else _const_str(kw.get("name"))) or "?"
        v = kw.get("validate")
        val = True if v is None else (isinstance(v, ast.Constant) and bool(v.value))
        keys: set = set()
        _output_reads(n.args[1] if len(n.args) > 1 else kw.get("predicate"), keys, notes, f"{name}.predicate")
        _output_reads(kw.get("diagnostics"), keys, notes, f"{name}.diagnostics")
        out.append((name, val, keys))
    return out


def checkpoint_coverage(graph_dir: str | Path, known_subgraphs=None, warnings: list | None = None) -> list[str]:
    """Checkpoint coverage errors of graph_dir (ast/json only, no GaP import, nothing executed).

    For every subgraph of workflow.json: checkpoints/<sg>.py exists (the name the executor
    loads), declares a validate=True checkpoint, and every `o['k']` its predicates and
    diagnostics read is an output the subgraph declares in workflow.json (not the
    generation-time sg._outputs in the sidecar). This is GaP's generation-time checkpoint
    validation (subgraph_runner._validate_checkpoint_block_static / _per_subgraph) applied
    to an updated graph.
    known_subgraphs (the incumbent's subgraphs, when the harness authors checkpoints for
    added ones): a missing sidecar of a subgraph not in it is not reported. Orphan sidecars,
    non-lambda callables and dynamic keys are appended to `warnings`, not errors.
    The problem lines are stable (no other subgraph's state in them), so the incumbent's own
    problems can be subtracted line by line."""
    d = Path(graph_dir)
    warnings = [] if warnings is None else warnings
    try:
        wf = json.loads((d / "workflow.json").read_text())
    except (OSError, ValueError):
        return []  # load_workflow reports it
    sgs = wf.get("subgraphs") if isinstance(wf, dict) else None
    sgs = sgs if isinstance(sgs, dict) else {}
    known = None if known_subgraphs is None else set(known_subgraphs)
    probs: list[str] = []
    for sg, s in sgs.items():
        f = d / "checkpoints" / f"{sg}.py"
        if not f.is_file():
            if known is None or sg in known:
                probs.append(f"{CP_PREFIX}subgraph {sg} has no checkpoints/{sg}.py, so no validate=True postcondition "
                             f"covers it and the feedback has no signal for it; checkpoints/ is read-only: keep the "
                             f"existing subgraph names (a renamed subgraph loses its checkpoints) or put new nodes "
                             f"into an existing subgraph")
            continue
        try:
            cps = sidecar_checkpoints(f.read_text(errors="replace"), warnings)
        except SyntaxError as e:
            probs.append(f"{CP_PREFIX}checkpoints/{sg}.py does not parse: {e.msg} (line {e.lineno})")
            continue
        if not any(v for _, v, _ in cps):
            probs.append(f"{CP_PREFIX}checkpoints/{sg}.py declares no validate=True checkpoint")
        outs = (s or {}).get("outputs") if isinstance(s, dict) else None
        outs = set(outs) if isinstance(outs, dict) else set()
        for name, _v, keys in cps:
            for k in sorted(keys - outs):
                probs.append(f"{CP_PREFIX}{sg}.{name} reads o[{k!r}] but subgraph {sg} does not declare output {k!r}; "
                             f"keep that output name (checkpoints are read-only and evaluate the declared outputs)")
    cdir = d / "checkpoints"
    for f in sorted(cdir.glob("*.py")) if cdir.is_dir() else []:
        if f.stem not in sgs:
            warnings.append(f"checkpoints/{f.name} belongs to no subgraph of workflow.json (orphan)")
    return probs


# ---------------------------------------------------------------- isolation
_CLONE_NEWNS, _CLONE_NEWUSER, _CLONE_NEWNET = 0x00020000, 0x10000000, 0x40000000
_MS_RDONLY, _MS_NOSUID, _MS_NODEV, _MS_NOEXEC = 1, 2, 4, 8
_MS_REMOUNT, _MS_BIND, _MS_REC, _MS_PRIVATE = 32, 4096, 16384, 1 << 18
_MS_NOATIME, _MS_NODIRATIME, _MS_RELATIME, _MS_STRICTATIME = 1024, 2048, 1 << 21, 1 << 24
# mount flags a user namespace may not clear on remount (they are "locked"), so they are kept
_LOCKED = {"nosuid": _MS_NOSUID, "nodev": _MS_NODEV, "noexec": _MS_NOEXEC, "noatime": _MS_NOATIME,
           "nodiratime": _MS_NODIRATIME, "relatime": _MS_RELATIME, "strictatime": _MS_STRICTATIME}
PR_SET_PDEATHSIG, PR_SET_DUMPABLE = 1, 4


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mount.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_void_p]
    return libc


def _mount(libc, src, target, fstype, flags, data=None) -> None:
    enc = lambda x: None if x is None else os.fsencode(str(x))  # noqa: E731
    if libc.mount(enc(src), enc(target), enc(fstype), flags, None if data is None else enc(data)) != 0:
        e = ctypes.get_errno()
        raise OSError(e, f"mount {target}: {os.strerror(e)}")


def _unescape(s: str) -> str:  # mountinfo escapes space, tab, newline and backslash as \ooo
    import re
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), s)


def sandbox(graph_dir: str | Path, hide=()) -> str:
    """Confine the calling (single-threaded, freshly forked) process. Returns a status line."""
    libc = _libc()
    uid, gid = os.getuid(), os.getgid()
    if libc.unshare(_CLONE_NEWUSER | _CLONE_NEWNS | _CLONE_NEWNET) != 0:
        return f"sandbox unavailable (unshare: {os.strerror(ctypes.get_errno())}); running with time limits only"
    try:
        for f, v in (("/proc/self/setgroups", "deny"), ("/proc/self/uid_map", f"{uid} {uid} 1"),
                     ("/proc/self/gid_map", f"{gid} {gid} 1")):
            with open(f, "w") as fh:
                fh.write(v)
    except PermissionError as e:
        # Ubuntu 24.04 with kernel.apparmor_restrict_unprivileged_userns=1: unshare() succeeds, but the new
        # user namespace has no capabilities, so the id maps cannot be written and nothing can be mounted.
        # The new net namespace is in effect (no network); the read-only mounts and hidden directories are not.
        return (f"sandbox partial: no network, mounts NOT read-only, nothing hidden (user namespace without "
                f"capabilities, AppArmor userns restriction: {e.strerror}); time limits apply")
    _mount(libc, None, "/", None, _MS_REC | _MS_PRIVATE)
    graph = Path(graph_dir).resolve()
    gfd = os.open(graph, os.O_RDONLY | os.O_DIRECTORY)  # the graph, reachable after its parents are hidden
    hidden, failed = [], []
    for h in hide:
        try:
            h = Path(h).resolve()
            # never hide "/" or the graph itself; a directory inside one already hidden is gone anyway
            if h == Path("/") or h == graph or graph in h.parents or not h.is_dir():
                continue
            _mount(libc, "tmpfs", h, "tmpfs", _MS_NOSUID | _MS_NODEV, "size=64k,mode=0755")
            hidden.append(str(h))
            if h in graph.parents:  # bring the graph back at its own path
                graph.mkdir(parents=True, exist_ok=True)
                _mount(libc, f"/proc/self/fd/{gfd}", graph, None, _MS_BIND | _MS_REC)
        except OSError as e:
            failed.append(f"hide {h}: {e}")
    os.close(gfd)
    with open("/proc/self/mountinfo") as fh:
        mounts = [ln.split() for ln in fh]
    for f in mounts:
        mp, opts = _unescape(f[4]), f[5].split(",")
        flags = _MS_BIND | _MS_REMOUNT | _MS_RDONLY
        for o in opts:
            flags |= _LOCKED.get(o, 0)
        try:
            _mount(libc, None, mp, None, flags)
        except OSError:
            if not (mp.startswith("/proc/") or mp.startswith("/sys/")):  # e.g. binfmt_misc: not writable data
                failed.append(f"read-only {mp}")
    st = f"sandbox: no network, read-only mounts, hidden {hidden}"
    return st + (f"; incomplete: {failed}" if failed else "")


def check_isolated(graph_dir: str | Path, timeout_s: float = CHECK_TIMEOUT_S, hide=(), close=()) -> list[str]:
    """check(graph_dir) in a forked, sandboxed child with a wall-clock and a CPU limit.

    `close`: sockets/files of the caller the child must not keep (e.g. the server's
    client connection, so agent code cannot answer the client itself)."""
    libc = _libc()
    libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)  # the child (same uid) cannot ptrace us or open /proc/<us>/fd/*
    r, w = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:  # ---- child
        code = 0
        try:
            os.close(r)
            for c in close:
                try:
                    c.close()
                except Exception:  # noqa: BLE001
                    pass
            os.setpgid(0, 0)
            # dumpable again (own mm, the parent stays non-dumpable): /proc/self/uid_map is root-owned otherwise
            libc.prctl(PR_SET_DUMPABLE, 1, 0, 0, 0)
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
            os.dup2(2, 1)  # anything the graph's scripts print goes to stderr, never to the verdict channel
            cpu = max(1, int(timeout_s))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))
            sys.dont_write_bytecode = True
            status = sandbox(graph_dir, hide)
            print(f"[verify] {status}", file=sys.stderr, flush=True)
            out = {"problems": check(graph_dir), "sandbox": status}
        except BaseException as e:  # noqa: BLE001
            out = {"problems": [f"validator crashed: {type(e).__name__}: {e}"]}
            code = 1
        try:
            data = json.dumps(out).encode()
            while data:
                data = data[os.write(w, data):]
        finally:
            os._exit(code)
    # ---- parent
    os.close(w)
    buf, deadline, timed_out = b"", time.time() + timeout_s, False
    try:
        while True:
            left = deadline - time.time()
            if left <= 0:
                timed_out = True
                break
            ready, _, _ = select.select([r], [], [], min(left, 5.0))
            if ready:
                chunk = os.read(r, 1 << 16)
                if not chunk:
                    break
                buf += chunk
    finally:
        os.close(r)
        if timed_out:
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
        _, status = os.waitpid(pid, 0)
        try:  # anything the child left behind in its process group
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    if timed_out:
        return [f"static check timed out after {timeout_s:.0f} s: a script in graph/scripts/ probably blocks or "
                "loops at import time (module-level code runs when the graph is validated)"]
    global LAST_SANDBOX
    try:
        out = json.loads(buf.decode())
        LAST_SANDBOX = str(out.get("sandbox", ""))
        return list(out["problems"])
    except (ValueError, KeyError, TypeError, AttributeError):
        if os.WIFSIGNALED(status):
            sig = os.WTERMSIG(status)
            why = " (CPU time limit)" if sig == signal.SIGXCPU else ""
            return [f"static check was killed by signal {signal.Signals(sig).name}{why} while importing graph/scripts/"]
        return [f"static check exited with status {os.waitstatus_to_exitcode(status)} without a result "
                "(module-level code in graph/scripts/ must not exit the process)"]


def _main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("graph")
    ap.add_argument("--timeout", type=float, default=CHECK_TIMEOUT_S)
    ap.add_argument("--hide", action="append", default=[])
    ap.add_argument("--no-isolate", action="store_true", help="validate in this process (trusted graphs only)")
    ap.add_argument("--checkpoint-coverage", action="store_true",
                    help=f"also check checkpoint coverage (default: only when ${COVERAGE_ENV} is set)")
    a = ap.parse_args(argv)
    if a.checkpoint_coverage and coverage_config() is None:
        os.environ[COVERAGE_ENV] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    warm()
    p = check(a.graph) if a.no_isolate else check_isolated(a.graph, a.timeout, a.hide)
    print("\n".join(p) if p else "VALID", flush=True)
    return 1 if p else 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
