"""Graph Update (paper Alg. 1 line 7, §4.2): an LLM agent edits the incumbent graph from the feedback F.

The agent is Claude Code (`claude -p`; by default the same model `gap generate --provider
claude_code` used) in a sandboxed workspace ws = WS_ROOT/<run>-<hash>/iter_KK:
  ws/graph/      the incumbent graph: workflow.json and scripts/ are editable; checkpoints/
                 (the validation the feedback is computed with) is read-only (dirs 0555,
                 files 0444, restored when the agent is done)
  ws/docs/       TASK.md (the task L), REPORT.md (the App. E.2 feedback), gap/ (the
                 generation-time coordinator / subgraph-agent references), skills/
                 (skill + tool docs); HISTORY.md only with --history
  ws/evidence/   only with --evidence full: per-instance node traces, node I/O, run logs
  ws/.stamp.json which loop iteration this workspace belongs to (done_before())
Outside ws, where the agent's file tools cannot reach:
  <ws parent>/.bin/iter_KK/verify     action (5) VERIFY: the client of GaP's static type
                                      check (verify_server.py); file and dir 0555
  <ws parent>/.verify/iter_KK/        the check server's socket, log and failure marker (0700)
Permissions: `--restricted` confines the file tools to ws and removes command execution;
`--permission-mode dontAsk` denies every tool call that is not allowlisted; the allowlist
is Read/Edit/Write/Glob/Grep plus `Bash(<absolute path of the verify client>)`, an exact
match: no other command, argument, spelling or chained command runs (tested with
claude 2.1.291). So the agent cannot read other conditions' graphs, run the simulator, or
modify the verify client. The verify server validates in a sandboxed child per request
(validate.check_isolated).
After the agent, the harness runs the same static check through the server; on errors the
agent gets them back (up to FIX_ROUNDS times, as GaP's own generation-time fix loop does).
The final verdict comes from a fresh validate.py process, independent of the server the
agent's code ran in. The update is then audited against the paper's typed action set
(audit_dirs()); the simulation half of VERIFY is the loop's rehearsal on fresh instances
(selflearn.py).
The static check includes checkpoint coverage (validate.checkpoint_coverage): only the
problems the incumbent did not already have are the update's. Edits outside the typed
action set (e.g. to a canonical skill script, docs/CANONICAL_SCRIPTS.md) go back to the
agent in the same fix rounds, so it can revert them. Checkpoints for subgraphs the update
adds are authored by the harness with GaP's checkpoint agent (author_checkpoints.py,
paper App. F.3), and an orphaned sidecar of a removed subgraph is deleted; both are
recorded in ws/.harness_checkpoints.json and audited as HARNESS_CHECKPOINTS, not as edits.
Likewise, after the agent and after each fix round, the harness copies in the canonical skill
script of every script/router node of a swapped (or added) subgraph, or whose file is missing,
as gap generate does (materialize_canonical_scripts): a SWAP_SKILL to a script-based skill only
points the node at the canonical stem. Recorded in ws/.harness_scripts.json and audited as
HARNESS_SCRIPTS.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# gap_alpha/ sits inside the GaP-alpha repo (next to gap/); the workspace is the directory that holds this repo
# and open-robot-skills/ (README §0). GAPTEST is the workspace (the name is historical).
GAP_REPO = Path(os.environ.get("GAP_ALPHA_REPO") or HERE.parent)
GAPTEST = Path(os.environ.get("GAP_ALPHA_WORKSPACE") or GAP_REPO.parent)
PY = Path(os.environ.get("GAP_ALPHA_PYTHON") or GAP_REPO / ".venv" / "bin" / "python")
SKILLS = Path(os.environ.get("GAP_SKILLS_PATH") or GAPTEST / "open-robot-skills")
MODEL = "claude-sonnet-5-5"
FIX_ROUNDS = 2
SKILLS_CACHE = Path(os.environ.get("GAP_ALPHA_TMP") or tempfile.gettempdir()) / "gap_alpha_skills_cache"
SERVER_WAIT_S = 3600     # harness: how long to wait for the verify server to come up (slow NFS imports)
FRESH_TIMEOUT_S = 3600   # harness: a fresh validate.py process (GaP imports + the check)
UNAVAILABLE = "static type checker unavailable"   # prefix of an infrastructure failure, not a graph problem
AUTHOR_TIMEOUT_S = 3600  # harness: GaP's checkpoint agent for the subgraphs an update adds
HARNESS_RECORD = ".harness_checkpoints.json"      # ws/<this>: checkpoint sidecars the harness wrote or removed
HARNESS_KEY = "HARNESS_CHECKPOINTS"               # their audit key: not an action of the agent
HARNESS_SCRIPTS_RECORD = ".harness_scripts.json"  # ws/<this>: canonical skill scripts the harness copied in
HARNESS_SCRIPTS_KEY = "HARNESS_SCRIPTS"           # their audit key: not an action of the agent
COVERAGE_ENV = "GAP_ALPHA_CHECKPOINT_COVERAGE"    # = validate.COVERAGE_ENV

# The machine's environment (gap_alpha/env.example.sh -> gap_alpha/env.sh, or $GAP_ALPHA_ENV). The task adapter
# may replace it and the skill registry (selflearn.main -> configure): RoboDojo validates against robotwin-skills.
ENV_SCRIPT: Path | None = Path(os.environ.get("GAP_ALPHA_ENV") or HERE / "env.sh")
EVIDENCE_DIRNAME: str | None = None   # adapter.evidence_dirname: evidence/<dirname><instance>/


def configure(env_script: Path | None = None, skills: Path | None = None, python: Path | None = None,
              evidence_dirname: str | None = None) -> None:
    global ENV_SCRIPT, SKILLS, PY, EVIDENCE_DIRNAME
    ENV_SCRIPT = env_script or ENV_SCRIPT
    SKILLS = skills or SKILLS
    PY = python or PY
    EVIDENCE_DIRNAME = evidence_dirname or EVIDENCE_DIRNAME


def _env_prefix() -> str:
    """Source the machine's environment (PYTHONPATH, $GAP_PY, ...), then pin the skill registry this run uses."""
    src = f"source {shlex.quote(str(ENV_SCRIPT))} >/dev/null 2>&1; " if ENV_SCRIPT is not None else ""
    return src + f"export GAP_SKILLS_PATH={shlex.quote(str(SKILLS))}; "


def _python() -> str:
    return "${GAP_PY:-" + str(PY) + "}" if ENV_SCRIPT is not None else shlex.quote(str(PY))


def _coverage_export(coverage: dict | None) -> str:
    """Shell prefix turning on validate.py's checkpoint coverage check (None: leave it off)."""
    return "" if coverage is None else f"export {COVERAGE_ENV}={shlex.quote(json.dumps(coverage))}; "


def _tail(path: Path, n: int = 15) -> str:
    try:
        return " | ".join(x for x in path.read_text(errors="replace").splitlines()[-n:] if x.strip())[-3000:]
    except OSError:
        return "(no log)"


# ---------------------------------------------------------------- the static check (VERIFY)
_SAFE_PATH = re.compile(r"[A-Za-z0-9_./+=@%-]+")


def _short(ws: Path) -> str:
    return hashlib.sha1(str(ws.resolve()).encode()).hexdigest()[:16]


def verifier_paths(ws: Path) -> dict[str, Path]:
    """Where the agent's verify client and the server's files live: next to ws, never in it."""
    priv = ws.parent / ".verify" / ws.name
    client = ws.parent / ".bin" / ws.name / "verify"
    # the client is allowlisted as `Bash(<path>)`: the path must not need shell quoting
    if not _SAFE_PATH.fullmatch(str(client)):
        client = Path("/tmp") / f"gapv-{_short(ws)}" / "verify"
    sock = priv / "sock"
    if len(os.fsencode(str(sock))) > 107:  # AF_UNIX path limit (108 bytes with the NUL)
        sock = Path("/tmp") / f"gapv-{_short(ws)}.sock"
    return {"dir": priv, "sock": sock, "failed": priv / "failed", "log": priv / "server.log", "client": client}


def hide_dirs(ws: Path) -> list[str]:
    """Directories the sandboxed check must not see: the other workspaces (the graph under
    check stays visible), the experiment runs, credentials; plus $GAP_ALPHA_VERIFY_HIDE."""
    out = [Path.home() / ".claude", Path.home() / ".ssh", HERE / "experiments"]
    root = ws.resolve().parent.parent  # WS_ROOT: every run's and condition's workspaces
    if len(root.parts) > 2:
        out.insert(0, root)
    out += [Path(p) for p in os.environ.get("GAP_ALPHA_VERIFY_HIDE", "").split(os.pathsep) if p]
    return [str(p) for p in out if p.is_dir()]


class Verifier:
    def __init__(self, proc: subprocess.Popen, paths: dict[str, Path]):
        self.proc, self.paths, self.stopping = proc, paths, False
        self.sock, self.client = str(paths["sock"]), paths["client"]
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        """A server that dies (bad interpreter, failed import, crash) leaves the reason in the
        failure marker, so the agent's client says "unavailable" instead of "still starting"."""
        rc = self.proc.wait()
        if not self.stopping and not self.paths["failed"].exists():
            try:
                self.paths["failed"].write_text(f"the verify server exited with code {rc}: {_tail(self.paths['log'])}")
            except OSError:
                pass

    def dead(self) -> bool:
        return self.proc.poll() is not None


def start_verifier(ws: Path, coverage: dict | None = None) -> Verifier:
    """Start the static-type-check server for ws/graph and write the agent's verify client.
    `coverage`: validate.py's checkpoint coverage settings (None: off)."""
    import verify_server as V
    P = verifier_paths(ws)
    P["dir"].mkdir(parents=True, exist_ok=True)
    P["dir"].chmod(0o700)
    P["failed"].unlink(missing_ok=True)
    P["sock"].unlink(missing_ok=True)
    hide = " ".join(f"--hide {shlex.quote(h)}" for h in hide_dirs(ws))
    cmd = _env_prefix() + _coverage_export(coverage) + (
        f"exec {_python()} {shlex.quote(str(HERE / 'verify_server.py'))} serve "
        f"{shlex.quote(str(P['sock']))} {shlex.quote(str(ws / 'graph'))} "
        f"--failed {shlex.quote(str(P['failed']))} {hide}")
    with open(P["log"], "w") as log:
        proc = subprocess.Popen(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    V.write_client(P["client"], str(P["sock"]), str(P["failed"]))
    return Verifier(proc, P)


def stop_verifier(v: Verifier | None) -> None:
    if v is None:
        return
    v.stopping = True
    if v.proc.poll() is None:
        v.proc.terminate()
        try:
            v.proc.wait(30)
        except subprocess.TimeoutExpired:
            v.proc.kill()


def unavailable(probs: list[str]) -> bool:
    return bool(probs) and all(p.startswith(UNAVAILABLE) for p in probs)


def validate(graph: Path, sock: str | None = None, proc: subprocess.Popen | None = None, log: Path | None = None,
             wait_s: float = SERVER_WAIT_S) -> list[str]:
    """Problems of graph/ (empty = VALID). With `sock`: ask the verify server (whose process is
    `proc`); a dead or unreachable server gives one UNAVAILABLE problem with its log tail.
    Without: a fresh validate.py process (validate_fresh)."""
    if not sock:
        return validate_fresh(graph)
    import verify_server as V
    r = V.check(sock, wait_s=wait_s, proc=proc)
    if r is not None:
        return r
    if proc is not None and proc.poll() is not None:
        return [f"{UNAVAILABLE}: the verify server exited with code {proc.returncode}: "
                + (_tail(log) if log else "")]
    return [f"{UNAVAILABLE}: the verify server did not answer (waited {wait_s:.0f} s for it to start)"]


def validate_fresh(graph: Path, timeout_s: float = FRESH_TIMEOUT_S, coverage: dict | None = None) -> list[str]:
    """The static check in a new validate.py process (its own GaP import; the graph's scripts
    run in a sandboxed child there), killed with its process group after timeout_s.
    `coverage`: validate.py's checkpoint coverage settings (None: off)."""
    hide = " ".join(f"--hide {shlex.quote(h)}" for h in hide_dirs(Path(graph).parent))
    cmd = _env_prefix() + _coverage_export(coverage) + (
        f"exec {_python()} {shlex.quote(str(HERE / 'validate.py'))} {shlex.quote(str(graph))} {hide}")
    p = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.communicate()
        return [f"{UNAVAILABLE}: validate.py did not finish within {timeout_s:.0f} s"]
    lines = [x for x in out.splitlines() if x.strip()]
    if p.returncode == 0 and lines and lines[-1] == "VALID":
        return []
    if p.returncode == 1 and lines and lines[-1] != "VALID":
        return lines
    return [f"{UNAVAILABLE}: validate.py exited with code {p.returncode}: {' | '.join(err.splitlines()[-12:])[-2000:]}"]


# ---------------------------------------------------------------- workspace
def _copy_graph(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("workflow.json", "multi_agent_meta.json"):
        if (src / name).exists():
            shutil.copy2(src / name, dst / name)
    for sub in ("scripts", "checkpoints"):
        if (src / sub).exists():
            shutil.copytree(src / sub, dst / sub, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))


_SKILL_SKIP = ("__pycache__", "*.pt", "*.pth", "*.bin", "*.safetensors", "*.onnx")


def _skills_stamp(reg: Path) -> str:
    """Content stamp of the registry docs copied for the agent: every file under skills/
    (through the symlinks into open-robot-skills) and tools/*/*.md, by size and mtime."""
    h = hashlib.sha256()
    base = reg / "skills"
    for root, dirs, files in os.walk(base, followlinks=True):
        dirs[:] = sorted(d for d in dirs if not any(fnmatch.fnmatch(d, p) for p in _SKILL_SKIP))
        for f in sorted(files):
            if any(fnmatch.fnmatch(f, p) for p in _SKILL_SKIP):
                continue
            fp = os.path.join(root, f)
            try:
                st = os.stat(fp)
            except OSError:
                continue
            h.update(f"{os.path.relpath(fp, base)}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    for md in sorted((reg / "tools").glob("*/*.md")):
        st = md.stat()
        h.update(f"tools/{md.parent.name}/{md.name}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


def skills_docs(reg: Path | None = None) -> Path:
    """The registry's docs, copied off NFS once per registry version: the cache key is the
    resolved registry path plus a content stamp, and the copy is built in a temporary
    directory and renamed into place, so concurrent runs never see a half-written cache."""
    reg = Path(reg or SKILLS)
    real = reg.resolve()
    key = f"{reg.name}-{hashlib.sha1(str(real).encode()).hexdigest()[:10]}-{_skills_stamp(real)}"
    cache = SKILLS_CACHE / key
    if cache.is_dir():
        return cache
    SKILLS_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=SKILLS_CACHE))
    try:
        shutil.copytree(real / "skills", tmp / "skills", symlinks=False, ignore=shutil.ignore_patterns(*_SKILL_SKIP))
        for md in (real / "tools").glob("*/*.md"):
            (tmp / "tools" / md.parent.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(md, tmp / "tools" / md.parent.name / md.name)
        tmp.chmod(0o755)
        try:
            os.rename(tmp, cache)
        except OSError:
            if not cache.is_dir():  # not "someone else finished first"
                raise
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return cache


def _docs(ws: Path, g0: Path, task_txt: Path) -> None:
    d = ws / "docs"
    (d / "gap").mkdir(parents=True, exist_ok=True)
    shutil.copy2(task_txt, d / "TASK.md")
    tr = g0 / "agent_traces"
    if (tr / "_coordinator" / "system_prompt.md").exists():
        shutil.copy2(tr / "_coordinator" / "system_prompt.md", d / "gap" / "coordinator_reference.md")
    for sp in sorted(tr.glob("*/system_prompt.md")):
        if not sp.parent.name.startswith("_"):
            shutil.copy2(sp, d / "gap" / f"subgraph_agent_reference_{sp.parent.name}.md")
    if (tr / "_checkpoint_agent" / "system_prompt.md").exists():
        shutil.copy2(tr / "_checkpoint_agent" / "system_prompt.md", d / "gap" / "checkpoint_agent_reference.md")
    shutil.copytree(skills_docs(), d / "skills", dirs_exist_ok=True)


def _evidence(ws: Path, rdir: Path, diags: list[dict], max_file: int = 150_000) -> None:
    from analyze import robot_line, state_line

    for d in diags:
        src = rdir / d["id"]
        out = ws / "evidence" / f"layout{d['layout']}"
        out.mkdir(parents=True, exist_ok=True)
        L = [f"# layout {d['layout']}: score {d['score']} - {d['cause']}", f"actions used {d['actions']}; final tubes {d['final_tubes']}", ""]
        if d["rest"]:
            first = next((sp["diff"]["pre"] for sp in d["spans"] if sp.get("diff", {}).get("pre")), None)
            if first:
                L.append("Initial ground truth: " + "; ".join(state_line(first, t, d["rest"][t]) for t in sorted(first["tubes"])))
                if first.get("rack"):
                    L.append(f"rack (label 'slot') origin {first['rack']['p']}, top z {first['rack']['top']}")
                L.append(robot_line(first))
                L.append("")
        for sp in d["spans"]:
            dd = sp.get("diff") or {}
            line = f"- `{sp['node']}` {sp['status']} {sp['t1'] - sp['t0']:.1f}s"
            if dd:
                line += f", {dd['actions']} actions"
                if dd["changes"]:
                    line += ": " + "; ".join(dd["changes"])
            if sp.get("error"):
                line += f"\n    ERROR: {sp['error']}"
            L.append(line)
        (out / "trace.md").write_text("\n".join(L) + "\n")
        log = src / "gap_run.log"
        if log.exists():
            (out / "gap_run_tail.log").write_text("\n".join(log.read_text(errors="replace").splitlines()[-150:]) + "\n")
        nd = src / "node_data"
        # each node's last resolved inputs / output only (walking assets/ and iters/ on NFS is far too slow)
        for node in sorted({sp["node"] for sp in d["spans"]}):
            for fn in ("resolved_inputs.json", "output.json"):
                f = nd / node / fn
                try:
                    data = f.read_bytes()
                except OSError:
                    continue
                if len(data) > max_file:
                    data = data[:max_file] + b"\n... [truncated]"
                (out / "node_data" / node).mkdir(parents=True, exist_ok=True)
                (out / "node_data" / node / fn).write_bytes(data)


def _protect_checkpoints(graph: Path) -> None:
    """graph/checkpoints/ read-only for the agent: files 0444 AND directories 0555, so no file
    can be replaced, added, renamed or removed there (bottom-up: a dir is locked last)."""
    cp = graph / "checkpoints"
    if not cp.is_dir():
        return
    for root, _dirs, files in os.walk(cp, topdown=False):
        for f in files:
            p = os.path.join(root, f)
            if not os.path.islink(p):
                os.chmod(p, 0o444)
        os.chmod(root, 0o555)


def _restore_writable(top: Path) -> None:
    """Undo _protect_checkpoints (and any other read-only entry) under `top`, bottom-up, so the
    harness can copy, replace and remove the tree."""
    if not top.is_dir():
        return
    for root, _dirs, files in os.walk(top, topdown=False):
        for f in files:
            p = os.path.join(root, f)
            try:
                if not os.path.islink(p):
                    os.chmod(p, os.stat(p).st_mode & 0o7777 | 0o644)
            except OSError:
                pass
        try:
            os.chmod(root, os.stat(root).st_mode & 0o7777 | 0o755)
        except OSError:
            pass


def _canonical_doc(path: Path, graph: Path, skills: Path | None = None) -> None:
    """docs/CANONICAL_SCRIPTS.md: which graph/scripts/ files are copies of a skill bundle's
    canonical script (R11, see canonical_scripts()). Never fails the workspace."""
    try:
        canon = canonical_scripts(graph, skills)
        L = ["# Canonical skill scripts", "",
             "These files in `graph/scripts/` are copies of skill-bundle implementations: `gap generate` copied "
             "them from the skill library (a script node whose script stem is a canonical script of its "
             "subgraph's skill). They are not inline scripts, so typed action 3 (REWRITE_SCRIPT) does not "
             "cover them: editing one, or adding a modified copy under another name, is outside the typed "
             "action set and the update is rejected. Change what they do through their node's declared inputs "
             "(SET_INPUT), another skill or tool (SWAP_SKILL), or a new helper script node before or after "
             "them (REWIRE + REWRITE_SCRIPT).", "",
             "To use a skill's canonical script (e.g. after a SWAP_SKILL of a subgraph's `skill`), only point the "
             "script/router node's `script` at `scripts/<subgraph>/<stem>.py`, where `<stem>.py` is a file in "
             "`docs/skills/<that skill>/scripts/`: after you finish, the harness copies the file in from the skill "
             "library, as `gap generate` does, for every such node whose subgraph's skill changed or whose file is "
             "missing. Do not write that file yourself.", ""]
        if canon:
            L += ["| graph file | skill | original |", "|---|---|---|"]
            L += [f"| `graph/{rel}` | `{sk}` | `docs/skills/{sk}/scripts/{Path(p).name}` |"
                  for rel, (sk, p) in sorted(canon.items())]
        else:
            L.append("This graph has none.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(L) + "\n")
    except Exception as e:  # noqa: BLE001
        print(f"[update] warning: docs/CANONICAL_SCRIPTS.md not written: {type(e).__name__}: {e}", file=sys.stderr)


def _norm(stamp) -> object:
    return json.loads(json.dumps(stamp, sort_keys=True))


def prepare(ws: Path, incumbent: Path, g0: Path, task_txt: Path, report_md: str, history_md: str | None,
            evidence=None, stamp: dict | None = None) -> Path:
    """Fresh agent workspace. history_md=None and evidence=None give the paper's setting: the
    agent sees the graph, the task, the GaP references and the App. E.2 feedback only.
    `stamp` (JSON-able: run, iteration, feedback and incumbent hashes) is stored in
    ws/.stamp.json; done_before(ws, stamp) only trusts a workspace with the same stamp."""
    if ws.exists():
        _restore_writable(ws)
        shutil.rmtree(ws)
    _copy_graph(incumbent, ws / "graph")
    (ws / "graph" / "UPDATE.md").unlink(missing_ok=True)
    _protect_checkpoints(ws / "graph")  # the validation library is read-only for the agent
    _docs(ws, g0, task_txt)
    _canonical_doc(ws / "docs" / "CANONICAL_SCRIPTS.md", ws / "graph")
    (ws / "docs" / "REPORT.md").write_text(report_md)
    if history_md is not None:
        (ws / "docs" / "HISTORY.md").write_text(history_md)
    if evidence is not None:
        evidence(ws)
    if stamp is not None:
        (ws / ".stamp.json").write_text(json.dumps(_norm(stamp), sort_keys=True, indent=1))
        (ws / ".stamp.json").chmod(0o444)
    return ws


# ---------------------------------------------------------------- agent
def done_before(ws: Path, stamp: dict | None = None) -> bool:
    """True if the agent already finished this update successfully in ws and, when `stamp`
    is given, ws was prepared for exactly this stamp (same run, iteration, feedback, incumbent)."""
    try:
        j = json.loads((ws / ".agent_update.json").read_text())
    except (OSError, ValueError):
        return False
    if not (j.get("terminal_reason") == "completed" and not j.get("is_error") and (ws / "graph" / "UPDATE.md").exists()):
        return False
    if stamp is None:
        return True
    try:
        return json.loads((ws / ".stamp.json").read_text()) == _norm(stamp)
    except (OSError, ValueError):
        return False


VERIFY_LINK = "verify"   # ws/<this> -> the verify client; the agent runs `./verify` (cwd = ws)


def agent_verify_command(ws: Path, client: Path) -> str:
    """The command the agent is told to run and the only one allowlisted. A workspace-relative
    `./verify` (a symlink to the client, which stays outside ws in a read-only directory, so the
    agent cannot change it): Haiku mis-copied the long absolute path (an extra `iter_00/`), the
    exact-match allowlist denied it, and the agent concluded Bash was off and never verified.
    Falls back to the absolute path if the link cannot be made."""
    link = ws / VERIFY_LINK
    try:
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(client)
        return f"./{VERIFY_LINK}"
    except OSError as e:
        print(f"[update] warning: ./{VERIFY_LINK} link not made ({e}); the agent gets the absolute path", file=sys.stderr)
        return str(client)


def claude_argv(prompt: str, model: str = MODEL, effort: str | None = None, verify_cmd: str | None = None) -> list[str]:
    """The agent's command line. dontAsk denies every tool call not on the allowlist (it does
    not auto-approve shell file commands the way acceptEdits does); the only command is the
    verify client, matched exactly by its absolute path."""
    tools = "Read,Edit,Write,Glob,Grep" + (",Bash" if verify_cmd else "")
    allowed = ["Read", "Edit", "Write", "Glob", "Grep"] + ([f"Bash({verify_cmd})"] if verify_cmd else [])
    cmd = ["claude", "-p", prompt, "--model", model, "--restricted", "--tools", tools,
           "--strict-mcp-config", "--no-session-persistence", "--permission-mode", "dontAsk",
           "--permission-prompts", "none"]
    if effort:
        cmd += ["--effort", effort]
    return cmd + ["--allowedTools", *allowed, "--output-format", "json"]


def _claude(ws: Path, prompt: str, role: str, model: str = MODEL, effort: str | None = None,
            verify_cmd: str | None = None, timeout_s: int = 3600) -> dict:
    cmd = claude_argv(prompt, model, effort, verify_cmd)
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=timeout_s, stdin=subprocess.DEVNULL)
        out, code = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out, code = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), -9
    (ws / f".agent_{role}.json").write_text(out or "")
    res = {"role": role, "exit": code, "wall_s": round(time.time() - t0, 1), "model": model, "effort": effort}
    try:
        j = json.loads(out)
        res.update(cost_usd=j.get("total_cost_usd"), turns=j.get("num_turns"), is_error=j.get("is_error"),
                   result=(j.get("result") or "")[:2000], denied=len(j.get("permission_denials") or []))
    except ValueError:
        res["result"] = (out or "")[-2000:]
    res["limited"] = bool(re.search(r"session limit|usage limit|rate limit", res.get("result", ""), re.I))
    return res


_EVIDENCE_FILES = {
    "trace.md": "every node run with its ground-truth state change",
    "node_data": "each node's resolved inputs and outputs",
    "gap_run_tail.log": "the end of the run log",
}


def evidence_text(ws: Path, dirname: str | None = None) -> str | None:
    """Describe ws/evidence/ as it is: the per-instance directory naming (the adapter's
    evidence_dirname, else the common prefix of the directories, else <instance>) and the
    files actually present."""
    ev = ws / "evidence"
    if not ev.is_dir():
        return None
    subs = sorted(p for p in ev.iterdir() if p.is_dir())
    dirname = dirname if dirname is not None else EVIDENCE_DIRNAME
    if dirname is None:
        prefixes = {re.match(r"\D*", p.name).group(0) for p in subs}
        dirname = prefixes.pop() if len(prefixes) == 1 else ""
    names = sorted({c.name for p in subs for c in p.iterdir()})
    files = ", ".join(f"`{n}{'/' if any((p / n).is_dir() for p in subs) else ''}`"
                      + (f" ({_EVIDENCE_FILES[n]})" if n in _EVIDENCE_FILES else "") for n in names)
    shown = ", ".join(p.name for p in subs[:12]) + (", ..." if len(subs) > 12 else "")
    return (f"- `evidence/{dirname}<instance>/` - one directory per rehearsal instance ({shown}), with: "
            f"{files or 'no files'}.")


_AUTHORED = ("A subgraph you add has no checkpoints; after you finish, the harness has GaP's checkpoint agent write "
             "them (the same agent as at generation), and the static check reports a subgraph whose checkpoints "
             "cannot be authored or are missing.")
_NOT_AUTHORED = ("A subgraph you add has no checkpoints and nobody can write them in this run: the static check "
                 "rejects it, so put new nodes into an existing subgraph instead of adding one.")


def prompt_text(n: int, ws: Path, agent_verify: bool, verify_cmd: str | None = None,
                evidence_dirname: str | None = None, author_checkpoints: bool = True) -> str:
    p = (HERE / "prompts" / "graph_update.md").read_text().replace("{n}", str(n))
    if not author_checkpoints:
        p = p.replace(_AUTHORED, _NOT_AUTHORED)
    extra = []
    if (ws / "docs" / "HISTORY.md").exists():
        extra.append("- `docs/HISTORY.md` - earlier iterations of this loop: each update and whether it was accepted or rejected, "
                     "with the measured effect. Do not repeat an update that measured worse unless you explain why it will work now.")
    ev = evidence_text(ws, evidence_dirname)
    if ev:
        extra.append(ev)
    p = p.replace("{extra_inputs}", "\n".join(extra))
    verify_cmd = verify_cmd or str(verifier_paths(ws)["client"])
    p = p.replace("{verify}", f"Run `{verify_cmd}` (GaP's static type checker on graph/) after your edits and fix what it "
                  "reports. It is the only command you can run: call it exactly as written, alone, without arguments, "
                  "redirections or other commands, and give the Bash tool a timeout of 600000 ms (a check can take "
                  "minutes). Any other command is denied; a denial means the command differed, not that Bash is off, so "
                  "run it again exactly as written. To look at files use Read, Glob and Grep, not Bash. You cannot "
                  "delete files: a script you no longer use can stay, the "
                  "harness removes added scripts that nothing references." if agent_verify else
                  "You cannot run any command; the harness type-checks the graph after you finish.")
    return p


def _check(ws: Path, v: Verifier, coverage: dict | None = None) -> list[str]:
    """Fix-round check through the server; if the server is unavailable, a fresh process."""
    probs = validate(ws / "graph", v.sock, v.proc, v.paths["log"])
    if unavailable(probs):
        fresh = validate_fresh(ws / "graph", coverage=coverage)
        return probs + fresh if unavailable(fresh) else fresh
    return probs


def _subgraphs(graph: Path) -> dict:
    s = json.loads((graph / "workflow.json").read_text()).get("subgraphs")
    return s if isinstance(s, dict) else {}


def _coverage(incumbent: Path, author: bool) -> dict | None:
    """validate.py's checkpoint coverage settings for this update: the incumbent's own
    coverage problems are not the update's (ignore), and with harness authoring a missing
    sidecar of an added subgraph is left to the harness (known_subgraphs). None (check off)
    if the incumbent cannot be read."""
    try:
        import validate as VAL
        return {"ignore": VAL.checkpoint_coverage(incumbent),
                "known_subgraphs": sorted(_subgraphs(incumbent)) if author else None}
    except Exception as e:  # noqa: BLE001
        print(f"[update] warning: checkpoint coverage check off: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def _outside(incumbent: Path, ws: Path, harness: dict, harness_scripts: dict | None = None) -> list[str]:
    """The audit's OUTSIDE_ACTION_SET findings so far (fed back to the agent in the fix rounds)."""
    try:
        return audit_dirs(incumbent, ws / "graph", harness=harness,
                          harness_scripts=harness_scripts)["actions"].get("OUTSIDE_ACTION_SET", [])
    except Exception as e:  # noqa: BLE001
        print(f"[update] warning: audit failed: {type(e).__name__}: {e}", file=sys.stderr)
        return []


def fix_prompt(probs: list[str], outside: list[str], verify_cmd: str | None = None) -> str:
    parts = []
    if probs:
        parts.append("The static check (GaP's type check and checkpoint coverage) rejects the graph in graph/:\n"
                     + "\n".join(probs[:40]))
    if outside:
        parts.append("These edits are outside the typed action set, so the update would be rejected; revert them "
                     "(restore the original content exactly; for a file you added, make no node use it: you cannot "
                     "delete it, the harness removes added scripts that nothing references) and express the change "
                     "with the typed actions instead:\n"
                     + "\n".join(f"- {x}" for x in outside[:40]))
    fix = ("\n\n".join(parts) + "\n\nFix these with the smallest change that keeps your update's intent (same "
           "typed-action rules; change only graph/workflow.json and graph/scripts/). Append a note on what you fixed "
           "to graph/UPDATE.md.")
    if verify_cmd:
        fix += (f"\nCheck the result with `{verify_cmd}`: call it exactly as written, alone, with a Bash timeout of "
                "600000 ms. It is the only command Bash runs; to look at files use Read, Glob and Grep. Any other "
                "command is denied, and a denial means the command differed, not that Bash is off, so run "
                f"`{verify_cmd}` anyway.")
    return fix


def run(ws: Path, n: int, incumbent: Path, model: str = MODEL, effort: str | None = None, agent_verify: bool = True,
        stamp: dict | None = None, author_checkpoints: bool = True) -> dict:
    """The agent's update of ws/graph, its fix rounds and the final verdict.

    author_checkpoints: GaP's checkpoint agent (same model/effort) writes checkpoints for the
    subgraphs the update adds (author_checkpoints.py); off, a subgraph without checkpoints is
    a static-check error the agent must fix (by not adding one)."""
    resumed = done_before(ws, stamp)
    if not resumed:  # only a harness-written record counts (written after the agent, below)
        (ws / HARNESS_RECORD).unlink(missing_ok=True)
        (ws / HARNESS_SCRIPTS_RECORD).unlink(missing_ok=True)
    harness = _load_harness(ws)
    hs = _load_harness_scripts(ws)
    cov = _coverage(incumbent, author_checkpoints)
    _protect_checkpoints(ws / "graph")  # also on a resumed workspace (restored below)
    v = start_verifier(ws, coverage=cov)
    verify_cmd = agent_verify_command(ws, v.client) if agent_verify else None
    probs: list[str] = []
    outside: list[str] = []
    try:
        if resumed:  # resumed loop: the agent already finished this update; only (re)validate it
            prev = json.loads((ws / ".agent_update.json").read_text())
            calls = [{"role": "update", "exit": 0, "wall_s": None, "cost_usd": prev.get("total_cost_usd"), "model": model,
                      "effort": effort, "turns": prev.get("num_turns"), "result": (prev.get("result") or "")[:2000],
                      "limited": False, "resumed": True}]
        else:
            calls = [_claude(ws, prompt_text(n, ws, agent_verify, verify_cmd, author_checkpoints=author_checkpoints),
                             "update", model, effort, verify_cmd)]
        # canonical scripts of a swapped skill are the harness's to copy in, as at generation
        hs = materialize_canonical_scripts(ws, incumbent, rec=hs)
        hs = prune_unreferenced_scripts(ws, incumbent, hs)
        probs = _check(ws, v, cov)
        outside = _outside(incumbent, ws, harness, hs)
        k = 0
        # an unavailable checker is not something the agent can fix: no fix round for it
        while (probs or outside) and not unavailable(probs) and k < FIX_ROUNDS and not calls[-1]["limited"]:
            k += 1
            calls.append(_claude(ws, fix_prompt(probs, outside, verify_cmd), f"fix{k}", model, effort, verify_cmd))
            hs = materialize_canonical_scripts(ws, incumbent, rec=hs)
            hs = prune_unreferenced_scripts(ws, incumbent, hs)
            probs = _check(ws, v, cov)
            outside = _outside(incumbent, ws, harness, hs)
    finally:
        stop_verifier(v)
        _restore_writable(ws / "graph")  # so the harness can copy and later replace the graph
    final_cov = cov
    if not probs and not outside:  # a candidate rejected anyway (outside the action set) gets no LLM call
        harness, probs, call = harness_checkpoints(ws, incumbent, model, effort, author_checkpoints, harness)
        if call is not None:
            calls.append(call)
        if cov is not None:  # every subgraph now needs its checkpoints
            final_cov = {**cov, "known_subgraphs": None}
    if not probs:
        # the final verdict comes from a fresh process, not from the server the agent's code ran in
        probs = validate_fresh(ws / "graph", coverage=final_cov)
    return {"calls": calls, "invalid": probs,
            "audit": audit_dirs(incumbent, ws / "graph", harness=harness, harness_scripts=hs),
            "harness_checkpoints": harness, "harness_scripts": hs}


# ---------------------------------------------------------------- harness checkpoints (R10)
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_json_dict(p: Path) -> dict:
    try:
        j = json.loads(p.read_text())
        return j if isinstance(j, dict) else {}
    except (OSError, ValueError):
        return {}


def _load_harness(ws: Path) -> dict:
    return _load_json_dict(ws / HARNESS_RECORD)


def _load_harness_scripts(ws: Path) -> dict:
    return _load_json_dict(ws / HARNESS_SCRIPTS_RECORD)


# ---------------------------------------------------------------- harness canonical scripts (SWAP_SKILL)
def _skill_name(s) -> str:
    return str(s.get("skill") or s.get("agent") or "") if isinstance(s, dict) else ""


def _script_refs(wf: dict) -> set[str]:
    return {nd["script"] for nd in _node_index(wf).values() if isinstance(nd, dict) and isinstance(nd.get("script"), str)}


def _inside_scripts(g: Path, rel: str) -> bool:
    """rel is a plain scripts/**.py path that stays inside g/scripts/ (no '..', no symlink out)."""
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] != "scripts" or p.suffix != ".py":
        return False
    try:
        return (g / p).resolve().is_relative_to((g / "scripts").resolve())
    except (OSError, RuntimeError):
        return False


def materialize_canonical_scripts(ws: Path, incumbent: Path, skills: Path | None = None,
                                  rec: dict | None = None) -> dict:
    """Copy canonical skill scripts into ws/graph the way gap generate does
    (multi_agent._materialize_canonical_scripts: a script/router node of a subgraph whose
    script stem is a canonical script of that subgraph's skill runs the bundle's file), so a
    SWAP_SKILL to a script-based skill only has to point the node at scripts/<sg>/<stem>.py.
    Only for nodes of a subgraph whose skill differs from the incumbent's (swapped or added
    subgraph: the canonical file wins over whatever is there, as in gap generate) or whose
    script file is missing; a canonical copy of an unchanged subgraph is never touched, so an
    edit of it stays an edit (R11). A file materialized in an earlier round that no node runs
    any more (and the incumbent does not have) is removed again.
    Returns the record {"materialized": {path: sha256}}, also written to
    ws/.harness_scripts.json and audited as HARNESS_SCRIPTS. Never raises."""
    rec = {**(rec or {}), "materialized": dict((rec or {}).get("materialized") or {})}
    g = ws / "graph"
    try:
        wn = json.loads((g / "workflow.json").read_text())
        so, sn = _subgraphs(incumbent), wn.get("subgraphs")
        sn = sn if isinstance(sn, dict) else {}
        canon = _Canon(skills)
        want: dict[str, Path] = {}
        for sg, s in sn.items():
            idx = canon.by_skill.get(_skill_name(s), {})
            if not idx:
                continue
            swapped = _skill_name(s) != _skill_name(so.get(sg))
            for nd in (s.get("nodes") or {}).values() if isinstance(s.get("nodes"), dict) else ():
                rel = nd.get("script") if isinstance(nd, dict) and nd.get("type") in ("script", "router") else None
                if (isinstance(rel, str) and Path(rel).stem in idx and _inside_scripts(g, rel)
                        and (swapped or not (g / rel).exists())):
                    want.setdefault(rel, idx[Path(rel).stem])
        refs = _script_refs(wn)
        for rel, sha in list(rec["materialized"].items()):
            t = g / rel
            if not t.is_file():
                del rec["materialized"][rel]
            elif rel not in refs and rel not in want and not (incumbent / rel).exists() and _sha(t) == sha:
                t.unlink()
                del rec["materialized"][rel]
        for rel, p in sorted(want.items()):
            t, src = g / rel, p.read_bytes()
            if t.is_file() and not t.is_symlink() and t.read_bytes() == src:
                continue
            t.parent.mkdir(parents=True, exist_ok=True)
            if t.is_symlink():
                t.unlink()
            t.write_bytes(src)
            rec["materialized"][rel] = hashlib.sha256(src).hexdigest()
    except Exception as e:  # noqa: BLE001
        print(f"[update] warning: canonical scripts not materialized: {type(e).__name__}: {e}", file=sys.stderr)
    try:
        (ws / HARNESS_SCRIPTS_RECORD).write_text(json.dumps(rec, indent=1))
    except OSError as e:
        print(f"[update] warning: {HARNESS_SCRIPTS_RECORD} not written: {e}", file=sys.stderr)
    return rec


def prune_unreferenced_scripts(ws: Path, incumbent: Path, rec: dict | None = None) -> dict:
    """Delete the scripts/**.py files of ws/graph that the update added (the incumbent has no
    file at that path) and that nothing uses: no node's `script`, and the file's stem appears in
    no other graph script and not in workflow.json (so no import or reference either). The agent
    has no tool to delete a file (Read/Edit/Write only), so after it rewires a node away from a
    script it wrote, the dead file would otherwise stay and be audited like a live edit (e.g. a
    modified copy of a canonical script -> OUTSIDE_ACTION_SET for a file nothing runs). Dead
    code does not change the policy, so removing it is not an action. Recorded under
    "pruned" in ws/.harness_scripts.json. Never raises."""
    rec = dict(rec or {})
    pruned = set(rec.get("pruned") or [])
    g = ws / "graph"
    try:
        wtext = (g / "workflow.json").read_text()
        refs = _script_refs(json.loads(wtext))
        pys = sorted(q for q in (g / "scripts").rglob("*.py") if q.is_file() and not q.is_symlink()) \
            if (g / "scripts").is_dir() else []
        texts = {q: q.read_text(errors="replace") for q in pys}
        for q in pys:
            rel = q.relative_to(g).as_posix()
            if rel in refs or (incumbent / rel).exists() or not _inside_scripts(g, rel):
                continue
            used = re.compile(rf"\b{re.escape(q.stem)}\b")
            if used.search(wtext) or any(o != q and used.search(s) for o, s in texts.items()):
                continue
            q.unlink()
            pruned.add(rel)
            (rec.get("materialized") or {}).pop(rel, None)
    except Exception as e:  # noqa: BLE001
        print(f"[update] warning: unreferenced scripts not pruned: {type(e).__name__}: {e}", file=sys.stderr)
    if pruned:  # the record keeps its earlier shape when nothing was pruned
        rec["pruned"] = sorted(pruned)
    try:
        (ws / HARNESS_SCRIPTS_RECORD).write_text(json.dumps(rec, indent=1))
    except OSError as e:
        print(f"[update] warning: {HARNESS_SCRIPTS_RECORD} not written: {e}", file=sys.stderr)
    return rec


_LIMIT_RE = re.compile(r"session limit|usage limit|rate limit", re.I)


def _author(ws: Path, names: list[str], model: str, effort: str | None,
            timeout_s: float = AUTHOR_TIMEOUT_S) -> tuple[dict | None, str | None, dict]:
    """GaP's checkpoint agent for `names` (author_checkpoints.py in the GaP env). Returns
    ({sg: sidecar source} or None, error or None, the call record)."""
    out, log = ws / ".agent_checkpoints.json", ws / ".harness_checkpoints.log"
    out.unlink(missing_ok=True)
    task = ws / "docs" / "TASK.md"
    if not task.is_file():
        task = ws / ".harness_task.txt"
        task.write_text(str((json.loads((ws / "graph" / "workflow.json").read_text()).get("meta") or {}).get("description") or ""))
    q = lambda x: shlex.quote(str(x))  # noqa: E731
    cmd = _env_prefix() + (f"exec {_python()} {q(HERE / 'author_checkpoints.py')} {q(ws / 'graph')} "
                           f"--subgraphs {q(','.join(names))} --task {q(task)} --out {q(out)} --model {q(model)} "
                           f"--trace-dir {q(ws / '.harness_checkpoint_traces')}"
                           + (f" --effort {q(effort)}" if effort else ""))
    t0, err, side = time.time(), None, None
    with open(log, "w") as lf:
        p = subprocess.Popen(["bash", "-c", cmd], stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        try:
            code = p.wait(timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
            code = p.wait()
            err = f"did not finish within {timeout_s:.0f} s"
    if err is None:
        try:
            j = json.loads(out.read_text())
            side, err = j.get("sidecars"), j.get("error")
        except (OSError, ValueError):
            err = f"exited with code {code} without a result: {_tail(log)}"
    if err is None and not (isinstance(side, dict) and all(isinstance(side.get(n), str) and side.get(n) for n in names)):
        err, side = f"no sidecar for every subgraph in its result ({sorted(side or {})})", None
    call = {"role": "checkpoints", "exit": code, "wall_s": round(time.time() - t0, 1), "model": model, "effort": effort,
            "subgraphs": names, "result": (err or "ok")[:2000],
            "limited": bool(err and (_LIMIT_RE.search(err) or _LIMIT_RE.search(_tail(log, 40))))}
    return side, err, call


def harness_checkpoints(ws: Path, incumbent: Path, model: str = MODEL, effort: str | None = None, author: bool = True,
                        rec: dict | None = None) -> tuple[dict, list[str], dict | None]:
    """The harness's own edits of ws/graph/checkpoints/ after the agent (R10):
      - a sidecar of a subgraph the update removed (or renamed) is deleted: it would still be
        loaded under the old name and counted as a validated subgraph;
      - with `author`, GaP's checkpoint agent writes checkpoints/<sg>.py for every subgraph
        the update added (not in the incumbent) that has none.
    Returns (the record, also written to ws/.harness_checkpoints.json: {"authored": {path:
    sha256}, "removed": {path: sha256}}, problems that make the candidate invalid, the
    checkpoint-agent call or None). Never raises."""
    rec = {"authored": dict((rec or {}).get("authored") or {}), "removed": dict((rec or {}).get("removed") or {})}
    probs: list[str] = []
    call = None
    g = ws / "graph"
    cp = g / "checkpoints"
    try:
        new, old = _subgraphs(g), _subgraphs(incumbent)
        for f in sorted(cp.glob("*.py")) if cp.is_dir() else []:
            orig = incumbent / "checkpoints" / f.name
            if f.stem not in new and f.stem in old and orig.is_file() and orig.read_bytes() == f.read_bytes():
                rec["removed"][f"checkpoints/{f.name}"] = _sha(f)
                f.unlink()
        added = [sg for sg in new if sg not in old and not (cp / f"{sg}.py").is_file()]
        if added and author:
            side, err, call = _author(ws, added, model, effort)
            if err:
                probs.append(f"checkpoint authoring failed for the subgraph(s) this update adds {added}: GaP's "
                             f"checkpoint agent: {err}")
            else:
                cp.mkdir(exist_ok=True)
                for sg in added:
                    (cp / f"{sg}.py").write_text(side[sg])
                    rec["authored"][f"checkpoints/{sg}.py"] = _sha(cp / f"{sg}.py")
            rec["call"] = call
    except Exception as e:  # noqa: BLE001
        probs.append(f"checkpoint authoring failed: {type(e).__name__}: {e}")
    try:
        (ws / HARNESS_RECORD).write_text(json.dumps(rec, indent=1))
    except OSError as e:
        print(f"[update] warning: {HARNESS_RECORD} not written: {e}", file=sys.stderr)
    return rec, probs, call


# ---------------------------------------------------------------- typed-action audit
TOP = "<top>"   # node-index prefix of the top-level graph's nodes


def _node_index(wf: dict) -> dict:
    """Every node of the workflow: top-level nodes as '<top>.name', subgraph nodes as 'sg.name'."""
    out = {f"{TOP}.{nm}": nd for nm, nd in (wf.get("nodes") or {}).items()}
    for sg, s in (wf.get("subgraphs") or {}).items():
        for nm, nd in ((s or {}).get("nodes") or {}).items():
            out[f"{sg}.{nm}"] = nd
    return out


def _has_ref(v) -> bool:
    """True if a value is or contains a data reference ($ref / Ref / "$..." string)."""
    if isinstance(v, dict):
        return "$ref" in v or "ref" in v or any(_has_ref(x) for x in v.values())
    if isinstance(v, list):
        return any(_has_ref(x) for x in v)
    return isinstance(v, str) and v.startswith("$")


# workflow.json fields (GaP workflow v3, gap/runtime/workflow.py: _WORKFLOW_KEYS, _SUBGRAPH_KEYS,
# _NODE_KEYS), by the typed action that may change them (paper §4.2):
#   (1) SET_INPUT       a node's declared literal inputs (prompts, thresholds, offsets), also
#                       the literal inputs of an end node's recovery tool calls
#   (2) REWIRE          node inputs/outputs that are references, edges, conditional edges, exits,
#                       subgraph inputs/outputs, adding/removing nodes and subgraphs (topology),
#                       an end node's status, the recovery steps of an end node, streaming
#   (3) REWRITE_SCRIPT  an inline Python script (scripts/), which script a script/router node
#                       runs, and the top-level `requires.tools` (the tools scripts call). Not a
#                       canonical skill script copied from the skill library (_script_action)
#   (4) SWAP_SKILL      a subgraph's skill (alias: agent), a node's tool or type (tool <-> script),
#                       the tool of an end node's recovery step
# Top-level nodes are classified like subgraph nodes. Anything else (checkpoints/, the
# workflow's version/meta, a subgraph's stage, unknown fields, other files) is outside the
# action set: (5) VERIFY is a check the update must pass, not an edit. The harness's own
# checkpoint sidecars (harness_checkpoints) are listed as HARNESS_CHECKPOINTS, the canonical
# scripts it copied in (materialize_canonical_scripts) as HARNESS_SCRIPTS.
TOP_REWIRE = ("edges", "conditional_edges")
TOP_SCRIPT = ("requires",)
SG_REWIRE = ("inputs", "outputs", "edges", "conditional_edges", "exit", "on_error")
SG_SKILL = ("skill", "agent")
NODE_FIELDS = ("type", "inputs", "streaming", "script", "tool", "ref", "status", "recovery")


def _tools(req) -> set:
    t = req.get("tools") if isinstance(req, dict) else None
    return {x for x in t if isinstance(x, str)} if isinstance(t, list) else set()


def _inputs_diff(acts: dict, where: str, ia, ib) -> None:
    ia, ib = ia if isinstance(ia, dict) else {}, ib if isinstance(ib, dict) else {}
    for key in sorted(set(ia) | set(ib)):
        va, vb = ia.get(key), ib.get(key)
        if va == vb:
            continue
        if _has_ref(va) or _has_ref(vb) or key not in ib:
            acts["REWIRE"].append(f"{where} input {key}")
        else:
            acts["SET_INPUT"].append(f"{where} input {key}: {json.dumps(va)[:60]} -> {json.dumps(vb)[:60]}")


class _Canon:
    """The skill library's canonical scripts (R11): skills/<skill>/scripts/*.py of the registry
    the graph was generated with (update.SKILLS; Path.glob follows robotwin-skills' symlinks).
    The glob is a superset of the SKILL.md `gap.canonical_scripts` lists, read without yaml."""

    # near_copy: an added script is a (modified) copy of a canonical one when, on meaningful
    # lines only (meaningful_lines: no blank lines, comments, docstrings, imports, TypedDict
    # headers or `def run(...)` signatures - the boilerplate every script shares), both have
    # at least NEAR_MIN_LINES, they share at least NEAR_MIN_MATCH and the similarity is at least
    # NEAR_RATIO. Short helpers (the arithmetic and format scripts of action 3) never qualify.
    NEAR_RATIO = 0.8
    NEAR_MIN_LINES = 10
    NEAR_MIN_MATCH = 10

    def __init__(self, skills: Path | None = None):
        self.root = Path(skills or SKILLS)
        self.by_skill: dict[str, dict[str, Path]] = {}
        self._by_hash: dict[str, Path] | None = None
        self._lines: dict[Path, list[str]] = {}
        self._paths = sorted(self.root.glob("skills/*/scripts/*.py"))
        for p in self._paths:
            self.by_skill.setdefault(p.parent.parent.name, {})[p.stem] = p

    @property
    def by_hash(self) -> dict[str, Path]:
        """{sha256: canonical script}, computed on first use (reads every library file)."""
        if self._by_hash is None:
            self._by_hash = {}
            for p in self._paths:
                try:
                    self._by_hash.setdefault(_sha(p), p)
                except OSError:
                    pass
        return self._by_hash

    @staticmethod
    def skill_of(p: Path) -> str:
        return p.parent.parent.name

    def wired(self, *wfs: dict) -> dict[str, Path]:
        """{graph script path: canonical original} for every script/router node of a subgraph
        whose script stem is a canonical script of that subgraph's skill: the rule by which
        gap generate copies them (multi_agent._materialize_canonical_scripts)."""
        out: dict[str, Path] = {}
        for wf in wfs:
            for s in ((wf or {}).get("subgraphs") or {}).values():
                s = s if isinstance(s, dict) else {}
                idx = self.by_skill.get(s.get("skill") or s.get("agent") or "", {})
                for nd in (s.get("nodes") or {}).values():
                    rel = nd.get("script") if isinstance(nd, dict) and nd.get("type") in ("script", "router") else None
                    if isinstance(rel, str) and Path(rel).stem in idx:
                        out.setdefault(rel, idx[Path(rel).stem])
        return out

    @staticmethod
    def meaningful_lines(text: str) -> list[str]:
        """The stripped lines of a script that carry its logic: no blank lines, comments,
        docstrings, import statements, `class X(TypedDict):` headers or `def run(...)`
        signatures (all multi-line forms, found with ast; a file that does not parse keeps
        everything but blank and comment lines)."""
        import ast
        skip: set[int] = set()
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            tree = None
        for nd in ast.walk(tree) if tree is not None else ():
            if isinstance(nd, (ast.Import, ast.ImportFrom)):
                skip.update(range(nd.lineno, (nd.end_lineno or nd.lineno) + 1))
            if isinstance(nd, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and nd.body:
                d = nd.body[0]
                if isinstance(d, ast.Expr) and isinstance(d.value, ast.Constant) and isinstance(d.value.value, str):
                    skip.update(range(d.lineno, (d.end_lineno or d.lineno) + 1))
            header = ((isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)) and nd.name == "run")
                      or (isinstance(nd, ast.ClassDef)
                          and any(getattr(b, "id", None) == "TypedDict" or getattr(b, "attr", None) == "TypedDict"
                                  for b in nd.bases)))
            if header and nd.body:
                skip.update(range(nd.lineno, nd.body[0].lineno))
        out = []
        for i, ln in enumerate(text.splitlines(), 1):
            s = ln.strip()
            if i not in skip and s and not s.startswith("#"):
                out.append(s)
        return out

    def lines(self, p: Path) -> list[str]:
        """meaningful_lines of a canonical script (cached)."""
        if p not in self._lines:
            self._lines[p] = self.meaningful_lines(p.read_text(errors="replace"))
        return self._lines[p]

    def near_copy(self, text: str) -> tuple[float, Path] | None:
        """The canonical script an added file is a (modified) copy of, if any (see NEAR_RATIO)."""
        import difflib
        bl = self.meaningful_lines(text)
        if len(bl) < self.NEAR_MIN_LINES:
            return None
        best = None
        for p in self.by_hash.values():
            cl = self.lines(p)
            if len(cl) < self.NEAR_MIN_LINES:
                continue
            sm = difflib.SequenceMatcher(None, cl, bl, autojunk=False)
            if sm.real_quick_ratio() < self.NEAR_RATIO or sm.quick_ratio() < self.NEAR_RATIO:
                continue
            r = sm.ratio()
            if r < self.NEAR_RATIO or sum(m.size for m in sm.get_matching_blocks()) < self.NEAR_MIN_MATCH:
                continue
            if best is None or r > best[0]:
                best = (r, p)
        return best

    def doc_path(self, p: Path) -> str:
        return f"docs/skills/{self.skill_of(p)}/scripts/{p.name}"


def canonical_scripts(graph: Path, skills: Path | None = None, canon: _Canon | None = None,
                      wf: dict | None = None) -> dict[str, tuple[str, Path]]:
    """{scripts/... path: (skill, canonical original)} of a graph: wired by (skill, stem) as gap
    generate does, else identical in content to a canonical script."""
    c = canon or _Canon(skills)
    wf = wf if wf is not None else json.loads((graph / "workflow.json").read_text())
    out = {rel: (c.skill_of(p), p) for rel, p in c.wired(wf).items()}
    for f in sorted((graph / "scripts").rglob("*.py")) if (graph / "scripts").is_dir() else []:
        rel = f.relative_to(graph).as_posix()
        p = out.get(rel, (None, None))[1] or c.by_hash.get(_sha(f))
        if p is not None:
            out[rel] = (c.skill_of(p), p)
    return {k: v for k, v in out.items() if (graph / k).is_file()}


def _script_action(f: str, a: Path, b: Path, what: str, canon: _Canon, wired: dict,
                   inc: dict[str, Path] | None = None) -> tuple[str, str]:
    """The typed action of a changed graph/scripts/*.py (R11). An inline script (a helper or
    router the graph owns) is REWRITE_SCRIPT (paper §4.2 action 3); a canonical skill script
    is the skill's implementation, so changing it, or adding a modified copy of one, is
    outside the action set. A verbatim canonical copy is fine: byte-identical to the canonical
    script it is wired to (REWRITE_SCRIPT, e.g. an outdated copy replaced by the current
    library file), or to any other canonical script - another skill's, or the incumbent's own
    (possibly outdated) copy of one - which is using that skill's implementation (SWAP_SKILL),
    never an edit. `inc`: {sha256: canonical original} of the incumbent's canonical copies.
    Unchanged files never get here."""
    if what == "removed":
        return "REWRITE_SCRIPT", f"{f} removed"
    inc = inc or {}
    orig = wired.get(f)
    if orig is None and a.exists():  # a canonical copy not wired by stem (e.g. a top-level node)
        ha = _sha(a)
        orig = canon.by_hash.get(ha) or inc.get(ha)
    nb = b.read_bytes()
    hb = hashlib.sha256(nb).hexdigest()
    if orig is not None and (nb == orig.read_bytes() or inc.get(hb) == orig):
        whose = "" if nb == orig.read_bytes() else "the incumbent's copy of "
        return "REWRITE_SCRIPT", f"{f} {what} (verbatim copy of {whose}the canonical script of skill {canon.skill_of(orig)})"
    same = canon.by_hash.get(hb) or inc.get(hb)
    if same is not None:
        whose = "" if canon.by_hash.get(hb) else "the incumbent's copy of "
        return "SWAP_SKILL", (f"{f} {what} (verbatim copy of {whose}the canonical script {canon.doc_path(same)}: "
                              f"uses skill {canon.skill_of(same)}'s implementation)")
    if orig is not None:
        sk = canon.skill_of(orig)
        return "OUTSIDE_ACTION_SET", (f"{f} {what}: edits the canonical script of skill {sk} (original: "
                                      f"{canon.doc_path(orig)}); canonical skill scripts are skill implementations, "
                                      f"not inline scripts (paper §4.2 action 3)")
    if what == "added":
        near = canon.near_copy(nb.decode(errors="replace"))
        if near is not None:
            return "OUTSIDE_ACTION_SET", (f"{f} added: a modified copy ({near[0]:.0%} similar) of the canonical script "
                                          f"{canon.doc_path(near[1])} of skill {canon.skill_of(near[1])}; canonical "
                                          f"skill scripts are skill implementations, not inline scripts (paper §4.2 "
                                          f"action 3)")
    return "REWRITE_SCRIPT", f"{f} {what}"


def audit_dirs(old: Path, new: Path, skills: Path | None = None, harness: dict | None = None,
               harness_scripts: dict | None = None) -> dict:
    """Classify every difference between two graph dirs into the paper's typed actions.

    skills: the skill registry the graph was generated with (default update.SKILLS), for the
    canonical skill scripts (R11). harness: the record of harness_checkpoints(); the sidecars
    it lists (same content) are HARNESS_CHECKPOINTS, not actions of the agent.
    harness_scripts: the record of materialize_canonical_scripts(); the canonical scripts it
    copied in (same content) are HARNESS_SCRIPTS (the node change that needs them is listed
    as its own action)."""
    acts: dict[str, list[str]] = {"SET_INPUT": [], "REWIRE": [], "REWRITE_SCRIPT": [], "SWAP_SKILL": [],
                                  "OUTSIDE_ACTION_SET": [], HARNESS_KEY: [], HARNESS_SCRIPTS_KEY: []}
    files = lambda d: {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts}  # noqa: E731
    fo, fn = files(old), files(new)
    wo = json.loads((old / "workflow.json").read_text())
    wn = json.loads((new / "workflow.json").read_text())
    h_auth, h_rem = (harness or {}).get("authored") or {}, (harness or {}).get("removed") or {}
    h_mat = (harness_scripts or {}).get("materialized") or {}
    canon = wired = inc = None
    for f in sorted(fo | fn):
        a, b = old / f, new / f
        same = a.exists() and b.exists() and a.read_bytes() == b.read_bytes()
        if same or f in ("workflow.json", "UPDATE.md"):
            continue
        what = "added" if not a.exists() else "removed" if not b.exists() else "changed"
        if f.startswith("checkpoints/") and f in h_auth and b.exists() and _sha(b) == h_auth[f]:
            acts[HARNESS_KEY].append(f"{f} {what}: authored by GaP's checkpoint agent for the added subgraph {Path(f).stem}")
        elif f.startswith("checkpoints/") and f in h_rem and what == "removed":
            acts[HARNESS_KEY].append(f"{f} removed: its subgraph {Path(f).stem} was removed")
        elif f.startswith("scripts/") and f.endswith(".py"):
            if canon is None:
                canon = _Canon(skills)
                wired = canon.wired(wo, wn)
                inc = {}
                for rel, (_sk, p) in canonical_scripts(old, canon=canon, wf=wo).items():
                    try:
                        inc.setdefault(_sha(old / rel), p)
                    except OSError:
                        pass
            if f in h_mat and b.exists() and _sha(b) == h_mat[f]:
                src = canon.by_hash.get(h_mat[f])
                acts[HARNESS_SCRIPTS_KEY].append(
                    f"{f} {what}: canonical script "
                    + (f"{canon.doc_path(src)} of skill {canon.skill_of(src)} " if src is not None else "")
                    + "copied in by the harness for the node that runs it")
                continue
            k, msg = _script_action(f, a, b, what, canon, wired, inc)
            acts[k].append(msg)
        else:  # checkpoints/ (the validation library), multi_agent_meta.json, anything else
            acts["OUTSIDE_ACTION_SET"].append(f"{f} {what}")
    for key in sorted(set(wo) | set(wn)):
        if key in ("subgraphs", "nodes") or wo.get(key) == wn.get(key):
            continue
        if key in TOP_REWIRE:
            acts["REWIRE"].append(f"top-level {key}")
        elif key in TOP_SCRIPT:
            ta, tb = _tools(wo.get(key)), _tools(wn.get(key))
            acts["REWRITE_SCRIPT"].append(f"top-level requires.tools (tools the scripts call): "
                                          f"+{sorted(tb - ta)} -{sorted(ta - tb)}")
        else:
            acts["OUTSIDE_ACTION_SET"].append(f"top-level {key}")
    so, sn = wo.get("subgraphs") or {}, wn.get("subgraphs") or {}
    for sg in sorted(set(so) | set(sn)):
        if sg not in so or sg not in sn:
            acts["REWIRE"].append(f"subgraph {sg} {'added' if sg not in so else 'removed'}")
            continue
        a, b = so[sg] or {}, sn[sg] or {}
        for key in sorted(set(a) | set(b)):
            if key == "nodes" or a.get(key) == b.get(key):
                continue
            if key in SG_SKILL:
                acts["SWAP_SKILL"].append(f"subgraph {sg} {key} {a.get(key)} -> {b.get(key)}")
            elif key in SG_REWIRE:
                acts["REWIRE"].append(f"{sg} {key}")
            else:
                acts["OUTSIDE_ACTION_SET"].append(f"{sg} field {key}")
    no, nn = _node_index(wo), _node_index(wn)
    for k in sorted(set(no) | set(nn)):
        if k not in no or k not in nn:
            acts["REWIRE"].append(f"node {k} {'added' if k not in no else 'removed'}")
            continue
        a, b = no[k] or {}, nn[k] or {}
        if a == b:
            continue
        if a.get("tool") != b.get("tool") or a.get("type") != b.get("type"):
            acts["SWAP_SKILL"].append(f"node {k}: {a.get('type')}:{a.get('tool') or a.get('script')} -> {b.get('type')}:{b.get('tool') or b.get('script')}")
        elif a.get("script") != b.get("script"):
            acts["REWRITE_SCRIPT"].append(f"node {k} runs {a.get('script')} -> {b.get('script')}")
        if a.get("ref") != b.get("ref"):
            acts["REWIRE"].append(f"node {k} ref")
        _inputs_diff(acts, f"node {k}", a.get("inputs"), b.get("inputs"))
        if a.get("status") != b.get("status"):
            acts["REWIRE"].append(f"node {k} status {a.get('status')} -> {b.get('status')}")
        if a.get("streaming") != b.get("streaming"):
            acts["REWIRE"].append(f"node {k} streaming")
        ra, rb = a.get("recovery") or [], b.get("recovery") or []
        if ra != rb:
            if not (isinstance(ra, list) and isinstance(rb, list)) or len(ra) != len(rb):
                acts["REWIRE"].append(f"node {k} recovery steps")
            else:
                for i, (x, y) in enumerate(zip(ra, rb, strict=True)):
                    x, y = x if isinstance(x, dict) else {}, y if isinstance(y, dict) else {}
                    if x.get("tool") != y.get("tool"):
                        acts["SWAP_SKILL"].append(f"node {k} recovery[{i}] tool {x.get('tool')} -> {y.get('tool')}")
                    _inputs_diff(acts, f"node {k} recovery[{i}]", x.get("inputs"), y.get("inputs"))
                    for extra in sorted((set(x) | set(y)) - {"tool", "inputs"}):
                        if x.get(extra) != y.get(extra):
                            acts["OUTSIDE_ACTION_SET"].append(f"node {k} recovery[{i}] field {extra}")
        for key in sorted((set(a) | set(b)) - set(NODE_FIELDS)):
            if a.get(key) != b.get(key):
                acts["OUTSIDE_ACTION_SET"].append(f"node {k} field {key} (not a GaP v3 node field)")
    acts = {k: v for k, v in acts.items() if v}
    return {"actions": acts, "counts": {k: len(v) for k, v in acts.items()},
            "changed": bool(set(acts) - {HARNESS_KEY, HARNESS_SCRIPTS_KEY}),
            "within_action_set": "OUTSIDE_ACTION_SET" not in acts}


if __name__ == "__main__":  # python update.py OLD NEW: the audit (NEW/../.harness_{checkpoints,scripts}.json if present)
    _new = Path(sys.argv[2])
    print(json.dumps(audit_dirs(Path(sys.argv[1]), _new, harness=_load_harness(_new.parent),
                                harness_scripts=_load_harness_scripts(_new.parent)), indent=1))
