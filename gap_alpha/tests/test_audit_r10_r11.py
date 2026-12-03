"""R10 (checkpoint coverage in the static VERIFY, harness-authored checkpoints for added
subgraphs) and R11 (canonical skill scripts are not inline scripts) on temporary graphs.
Stdlib only; the two GaP-backed checks are skipped when `gap` is not importable.

    python gap_alpha/tests/test_audit_r10_r11.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import author_checkpoints as AC  # noqa: E402
import update as U  # noqa: E402
import validate as VAL  # noqa: E402

# generated graphs to regression-test against (layout <root>/v2/gen/t<k>/graph/task_00); unset: those tests skip
SANITY = Path(os.environ.get("GAP_ALPHA_TEST_GRAPHS") or "/nonexistent/gap_alpha_test_graphs")
RUN1 = HERE / "experiments" / "robodojo_insert_tubes" / "run1"
SIDECAR = """from gap.builder import Subgraph
sg = Subgraph(name='{sg}', skill='sk')
sg.add_checkpoint('c', predicate=lambda w, o: o['p'] > 0, rationale='r', validate={v})
"""
CANON = "".join(f"def f{i}(x):\n    return x + {i}\n" for i in range(12))   # 24 lines


def _registry(name: str) -> Path:
    """A skill registry checkout: $GAP_SKILLS_PATH when it is that one, else next to the workspace."""
    for p in (U.SKILLS, U.GAPTEST / name, HERE.parent.parent / name):
        # a checkout whose skills/ links dangle (GaP-alpha/robotwin-skills links ../../open-robot-skills,
        # which exists only next to the workspace) is not that registry
        if p.name == name and (p / "skills").is_dir() and all(d.exists() for d in (p / "skills").iterdir()):
            return p
    return U.GAPTEST / name


def _tmp() -> Path:
    return Path(tempfile.mkdtemp(prefix="gapr10-"))


def _wf(subgraphs: dict) -> dict:
    nodes = {**{s: {"type": "subgraph", "ref": s} for s in subgraphs}, "done": {"type": "end", "status": "success"}}
    chain = ["__start__", *subgraphs, "done"]
    return {"version": 3, "meta": {}, "nodes": nodes, "edges": [list(e) for e in zip(chain, chain[1:], strict=False)],
            "subgraphs": subgraphs}


def _sg(outputs=("p",), script="scripts/sg/canon.py", skill="sk") -> dict:
    return {"skill": skill, "inputs": {}, "outputs": {o: {"$ref": f"n.{o}"} for o in outputs},
            "nodes": {"n": {"type": "script", "script": script, "inputs": {}}}}


def _graph(d: Path, subgraphs: dict, sidecars: dict | None = None, scripts: dict | None = None) -> Path:
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    (d / "scripts").mkdir(parents=True, exist_ok=True)
    (d / "workflow.json").write_text(json.dumps(_wf(subgraphs)))
    for sg, src in (sidecars if sidecars is not None else {s: SIDECAR.format(sg=s, v=True) for s in subgraphs}).items():
        (d / "checkpoints" / f"{sg}.py").write_text(src)
    for rel, txt in (scripts or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(txt)
    return d


def _skills(root: Path) -> Path:
    reg = root / "reg"
    (reg / "skills" / "sk" / "scripts").mkdir(parents=True)
    (reg / "skills" / "sk" / "scripts" / "canon.py").write_text(CANON)
    (reg / "skills" / "other" / "scripts").mkdir(parents=True)
    (reg / "skills" / "other" / "scripts" / "canon.py").write_text("x = 'same stem, other skill'\n")
    (reg / "skills" / "mover" / "scripts").mkdir(parents=True)
    (reg / "skills" / "mover" / "scripts" / "move.py").write_text(MOVE)
    (reg / "skills" / "mover" / "scripts" / "view.py").write_text(VIEW)
    return reg


MOVE = "".join(f"def g{i}(y):\n    return y * {i + 2}\n" for i in range(12))   # 24 lines, another skill's script
# a short canonical script that is mostly the boilerplate every script shares (cf. exterior_view.py)
VIEW = '''"""Keep only the exterior camera frame.

The wrist view adds clutter.
"""

from typing import TypedDict

from gap import NodeContext
from gap_core.types import CameraFrame


class Output(TypedDict):
    cameras: list[CameraFrame]


def run(ctx: NodeContext, cameras: list[CameraFrame]) -> Output:
    ext = [c for c in cameras if "eye_in_hand" not in (c.get("name") or "")]
    return {"cameras": ext or list(cameras)}
'''
HELPER_CAMS = '''"""Keep only the agentview camera frame.

The wrist view adds clutter; use the exterior view only.
"""

from typing import TypedDict

from gap import NodeContext
from gap_core.types import CameraFrame


class Output(TypedDict):
    cameras: list[CameraFrame]


def run(ctx: NodeContext, cameras: list[CameraFrame]) -> Output:
    keep = [c for c in cameras if (c.get("name") or "") == "agentview"]
    return {"cameras": keep or list(cameras)}
'''
HELPER_DZ = '''"""Shift the grasp pose down by a fixed offset in z.

Agent-written helper: the default grasp is too high on short cans.
"""

from typing import TypedDict

from gap import NodeContext
from gap_core.types import Se3Pose


class Output(TypedDict):
    grasp_pose: Se3Pose


def run(ctx: NodeContext, grasp_pose: Se3Pose, dz: float = -0.01) -> Output:
    p = dict(grasp_pose["position"])
    p["z"] = float(p["z"]) + float(dz)
    return {"grasp_pose": {"position": p, "rotation": grasp_pose["rotation"]}}
'''


# ---------------------------------------------------------------- R10: checkpoint coverage
def test_coverage_ok_and_renamed_output():
    g = _graph(_tmp() / "g", {"sg": _sg()})
    assert VAL.checkpoint_coverage(g) == []
    g2 = _graph(_tmp() / "g", {"sg": _sg(outputs=("q",))})
    p = VAL.checkpoint_coverage(g2)
    assert len(p) == 1 and "o['p']" in p[0] and "sg.c" in p[0] and "keep that output name" in p[0], p


def test_coverage_missing_sidecar_and_known_subgraphs():
    g = _graph(_tmp() / "g", {"sg": _sg(), "sg2": _sg()}, {"sg": SIDECAR.format(sg="sg", v=True)})
    p = VAL.checkpoint_coverage(g)
    assert len(p) == 1 and "no checkpoints/sg2.py" in p[0], p
    assert VAL.checkpoint_coverage(g, known_subgraphs=["sg"]) == []            # the harness authors sg2's
    assert len(VAL.checkpoint_coverage(g, known_subgraphs=["sg", "sg2"])) == 1  # sg2 was the incumbent's


def test_coverage_needs_a_validate_true_checkpoint():
    g = _graph(_tmp() / "g", {"sg": _sg()}, {"sg": SIDECAR.format(sg="sg", v=False)})
    p = VAL.checkpoint_coverage(g)
    assert len(p) == 1 and "no validate=True" in p[0], p


def test_coverage_reads_get_nested_positional_and_diagnostics():
    src = ("sg.add_checkpoint('a', lambda w, out: out.get('p') and out['q']['x'][0] > 0, validate=True)\n"
           "sg.add_checkpoint('b', predicate=lambda w: True, diagnostics=lambda w, o: {'r': o['r']})\n"
           "sg.add_checkpoint('c', predicate=check_fn, validate=True)\n"
           "sg.add_checkpoint('d', predicate=lambda w, o: o[k] > 0, validate=False)\n")
    g = _graph(_tmp() / "g", {"sg": _sg(outputs=("p",))}, {"sg": src})
    warn: list = []
    p = VAL.checkpoint_coverage(g, warnings=warn)
    assert sorted(x.split(" reads ")[1].split(" but")[0] for x in p) == ["o['q']", "o['r']"], p
    assert any("not a lambda" in w for w in warn) and any("dynamic key" in w for w in warn), warn


def test_coverage_orphan_is_a_warning_and_syntax_error_is_reported():
    g = _graph(_tmp() / "g", {"sg": _sg()}, {"sg": SIDECAR.format(sg="sg", v=True), "gone": "x = 1\n"})
    warn: list = []
    assert VAL.checkpoint_coverage(g, warnings=warn) == [] and any("gone.py" in w for w in warn)
    g2 = _graph(_tmp() / "g", {"sg": _sg()}, {"sg": "sg.add_checkpoint(\n"})
    assert "does not parse" in VAL.checkpoint_coverage(g2)[0]


def test_coverage_config_from_env():
    old = os.environ.pop(VAL.COVERAGE_ENV, None)
    try:
        assert VAL.coverage_config() is None
        os.environ[VAL.COVERAGE_ENV] = "1"
        assert VAL.coverage_config() == {}
        cov = {"ignore": ["x"], "known_subgraphs": ["sg"]}
        os.environ[VAL.COVERAGE_ENV] = json.dumps(cov)
        assert VAL.coverage_config() == cov
        assert U.COVERAGE_ENV == VAL.COVERAGE_ENV and json.dumps(cov) in U._coverage_export(cov).replace("'", "")
        assert U._coverage_export(None) == ""
    finally:
        os.environ.pop(VAL.COVERAGE_ENV, None)
        if old is not None:
            os.environ[VAL.COVERAGE_ENV] = old


def test_check_reports_coverage_minus_the_incumbents_problems():
    try:
        import gap.runtime.workflow  # noqa: F401
    except Exception:  # noqa: BLE001
        return  # needs the GaP env
    src = SANITY / "v2/gen/t0/graph/task_00"
    if not src.exists():
        return
    g = _tmp() / "g"
    shutil.copytree(src, g, ignore=shutil.ignore_patterns("agent_traces"))
    _edit_wf(g, lambda wf: wf["subgraphs"]["grasp_sg"]["outputs"].update(gp=wf["subgraphs"]["grasp_sg"]["outputs"].pop("grasp_pose")))
    old_reg, old_env = VAL._registries, os.environ.pop(VAL.COVERAGE_ENV, None)
    VAL._registries = lambda: (_ for _ in ()).throw(RuntimeError("no registry here"))
    try:
        p = VAL.check(g)
        assert not any("checkpoint coverage" in x for x in p), p   # off without the env var (older update.py)
        os.environ[VAL.COVERAGE_ENV] = "1"
        p = VAL.check(g)
        cov = [x for x in p if x.startswith(VAL.CP_PREFIX)]
        assert len(cov) == 1 and "o['grasp_pose']" in cov[0] and any("registries" in x for x in p), p
        os.environ[VAL.COVERAGE_ENV] = json.dumps({"ignore": cov})  # the incumbent had it already
        assert not any(x.startswith(VAL.CP_PREFIX) for x in VAL.check(g))
    finally:
        VAL._registries = old_reg
        os.environ.pop(VAL.COVERAGE_ENV, None)
        if old_env is not None:
            os.environ[VAL.COVERAGE_ENV] = old_env


def test_update_coverage_baseline_is_the_incumbents():
    inc = _graph(_tmp() / "inc", {"sg": _sg(outputs=("q",)), "sg2": _sg()}, {"sg": SIDECAR.format(sg="sg", v=True)})
    cov = U._coverage(inc, True)
    assert len(cov["ignore"]) == 2 and cov["known_subgraphs"] == ["sg", "sg2"]
    assert U._coverage(inc, False)["known_subgraphs"] is None
    assert U._coverage(_tmp(), True) is None  # unreadable incumbent: check off, no exception


def test_regression_benchmark_graphs_have_full_coverage():
    gs = sorted(SANITY.glob("v2/gen/t*/graph/task_00")) + sorted(SANITY.glob("benchI_haiku/gen/t*/graph/task_00"))
    for g in gs:
        assert VAL.checkpoint_coverage(g) == [], (g, VAL.checkpoint_coverage(g))


# ---------------------------------------------------------------- R10: harness-authored checkpoints
class _FakeV:
    sock, client, proc, paths = "s", Path("/abs/verify"), None, {"log": Path("/nonexistent")}


def _run(ws: Path, inc: Path, agent, fresh=lambda g, **k: [], author=None, **kw):
    """update.run with the agent, the checker and the checkpoint agent replaced."""
    seen = {"prompts": [], "fresh": [], "author": []}
    names = ("start_verifier", "stop_verifier", "_claude", "validate", "validate_fresh", "_author")
    old = {n: getattr(U, n) for n in names}

    def claude(ws_, prompt, role, *a, **k):
        seen["prompts"].append(prompt)
        agent(ws_ / "graph", role)
        return {"role": role, "limited": False, "exit": 0, "wall_s": 0}

    def fake_author(ws_, sgs, model, effort, *a):
        seen["author"].append((sgs, model, effort))
        if author is None:
            return {s: SIDECAR.format(sg=s, v=True) for s in sgs}, None, {"role": "checkpoints", "limited": False}
        return None, author, {"role": "checkpoints", "limited": False}

    def fresh_(g, **k):
        seen["fresh"].append(k.get("coverage"))
        return fresh(g, **k)
    try:
        U.start_verifier, U.stop_verifier = (lambda ws_, **k: _FakeV()), (lambda v: None)
        U._claude, U.validate, U.validate_fresh, U._author = claude, (lambda *a, **k: []), fresh_, fake_author
        return U.run(ws, 3, inc, model="m", effort="low", **kw), seen
    finally:
        for n, f in old.items():
            setattr(U, n, f)


def _ws_from(inc: Path) -> Path:
    ws = _tmp() / "alpha_ws" / "r-0" / "iter_00"
    U._copy_graph(inc, ws / "graph")
    U._protect_checkpoints(ws / "graph")
    return ws


def _edit_wf(g: Path, fn) -> None:
    wf = json.loads((g / "workflow.json").read_text())
    fn(wf)
    (g / "workflow.json").write_text(json.dumps(wf))


def test_run_authors_checkpoints_for_an_added_subgraph():
    inc = _graph(_tmp() / "inc", {"sg": _sg()})
    ws = _ws_from(inc)
    r, seen = _run(ws, inc, lambda g, role: role == "update" and _edit_wf(g, lambda wf: wf["subgraphs"].update(new=_sg())))
    assert seen["author"] == [(["new"], "m", "low")] and r["invalid"] == [], r
    assert (ws / "graph" / "checkpoints" / "new.py").exists()
    rec = json.loads((ws / U.HARNESS_RECORD).read_text())
    assert list(rec["authored"]) == ["checkpoints/new.py"]
    a = r["audit"]
    assert a["within_action_set"] and a["changed"] and a["counts"].get(U.HARNESS_KEY) == 1, a
    assert seen["fresh"][-1]["known_subgraphs"] is None  # the final check requires every subgraph's checkpoints
    assert r["calls"][-1]["role"] == "checkpoints"


def test_run_authoring_failure_is_an_invalid_candidate():
    inc = _graph(_tmp() / "inc", {"sg": _sg()})
    ws = _ws_from(inc)
    r, _ = _run(ws, inc, lambda g, role: _edit_wf(g, lambda wf: wf["subgraphs"].update(new=_sg())),
                author="CodegenError: checkpoint_agent failed after 3 attempts")
    assert len(r["invalid"]) == 1 and "checkpoint authoring failed" in r["invalid"][0] and "['new']" in r["invalid"][0]
    assert not U.unavailable(r["invalid"])


def test_run_without_authoring_tells_the_agent_and_leaves_the_error():
    inc = _graph(_tmp() / "inc", {"sg": _sg()})
    ws = _ws_from(inc)
    fresh = lambda g, **k: VAL.checkpoint_coverage(g, (k.get("coverage") or {}).get("known_subgraphs"))  # noqa: E731
    r, seen = _run(ws, inc, lambda g, role: _edit_wf(g, lambda wf: wf["subgraphs"].update(new=_sg())),
                   fresh=fresh, author_checkpoints=False)
    assert seen["author"] == [] and U._NOT_AUTHORED in seen["prompts"][0] and U._AUTHORED not in seen["prompts"][0]
    assert any("no checkpoints/new.py" in x for x in r["invalid"]), r["invalid"]
    assert U._AUTHORED in U.prompt_text(3, ws, False)  # the rule text update.py swaps exists in the prompt


def test_run_removes_the_sidecar_of_a_renamed_subgraph():
    inc = _graph(_tmp() / "inc", {"sg": _sg(), "old": _sg()})
    ws = _ws_from(inc)

    def rename(wf):
        wf["subgraphs"]["new"] = wf["subgraphs"].pop("old")
    r, seen = _run(ws, inc, lambda g, role: _edit_wf(g, rename))
    assert not (ws / "graph" / "checkpoints" / "old.py").exists() and (ws / "graph" / "checkpoints" / "new.py").exists()
    h = r["audit"]["actions"][U.HARNESS_KEY]
    assert len(h) == 2 and any("old.py removed" in x for x in h) and r["audit"]["within_action_set"], r["audit"]


def test_harness_record_only_excuses_the_recorded_content():
    inc = _graph(_tmp() / "inc", {"sg": _sg()})
    new = _graph(_tmp() / "new", {"sg": _sg(), "x": _sg()})
    rec = {"authored": {"checkpoints/x.py": "0" * 64}, "removed": {}}
    a = U.audit_dirs(inc, new, harness=rec)
    assert not a["within_action_set"] and any("checkpoints/x.py" in x for x in a["actions"]["OUTSIDE_ACTION_SET"])
    rec["authored"]["checkpoints/x.py"] = U._sha(new / "checkpoints" / "x.py")
    assert U.audit_dirs(inc, new, harness=rec)["within_action_set"]


def test_builder_source_is_a_literal_and_rejects_bad_names():
    src = AC.builder_source("sg", {"skill": "sk", "outputs": {"p": {"$ref": "n.p"}}, "x": True})
    assert "Subgraph.load({'name': 'sg'" in src and "'x': True" in src
    compile(src, "<b>", "exec")
    try:
        AC.builder_source("a; import os", {})
        raise AssertionError("bad name accepted")
    except ValueError:
        pass


def test_builder_source_renders_a_sidecar_gap_loads():
    """GaP's checkpoint-agent pipeline without the LLM: the synthesized builder block,
    a checkpoint block, GaP's validators and sidecar renderer; then R10's check accepts it."""
    try:
        from gap.agent import subgraph_runner as R
        from gap.runtime.verify import load_checkpoints
    except Exception:  # noqa: BLE001
        return
    g = SANITY / "v2/gen/t0/graph/task_00"
    if not g.exists():
        return
    d = _tmp() / "g"
    shutil.copytree(g, d, ignore=shutil.ignore_patterns("agent_traces"))
    _edit_wf(d, lambda wf: wf["subgraphs"].update(lift_sg=wf["subgraphs"]["grasp_sg"]))
    wf = json.loads((d / "workflow.json").read_text())
    src = AC.builder_source("lift_sg", wf["subgraphs"]["lift_sg"])
    assert R._exec_subgraph_builder(src)[0] is not None
    box = R._new_checkpoint_sandbox()
    exec(compile(src, "<lift_sg>", "exec"), box)
    sg = box["sg"]
    block = R._parse_checkpoint_block("```python\nsubgraphs['lift_sg'].add_checkpoint('up', predicate=lambda w, o: "
                                      "o['grasp_pose']['position']['z'] > 0.01, rationale='r', validate=True)\n```")
    R._validate_checkpoint_block_static(block, {"lift_sg": sg})
    sg._checkpoints = []
    R._exec_checkpoint_block(block, {"lift_sg": sg})
    sg._set_source_block(src + "\n" + R._split_block_by_subgraph(block, {"lift_sg"})["lift_sg"])
    (d / "checkpoints" / "lift_sg.py").write_text(sg._render_checkpoints_module())
    cps = load_checkpoints(d / "checkpoints" / "lift_sg.py")
    assert [c.name for c in cps] == ["up"] and cps[0].subgraph == "lift_sg"
    assert VAL.checkpoint_coverage(d) == []


# ---------------------------------------------------------------- R11: canonical skill scripts
def _r11(mut, old_scripts=None, skill="sk") -> dict:
    root = _tmp()
    reg = _skills(root)
    old = _graph(root / "a", {"sg": _sg(skill=skill)}, scripts=old_scripts or {"scripts/sg/canon.py": CANON})
    new = root / "b"
    shutil.copytree(old, new)
    mut(new)
    return U.audit_dirs(old, new, skills=reg)


def test_r11_edited_canonical_script_is_outside():
    a = _r11(lambda g: (g / "scripts/sg/canon.py").write_text(CANON + "x = 1\n"))
    out = a["actions"].get("OUTSIDE_ACTION_SET", [])
    assert not a["within_action_set"] and len(out) == 1 and "canonical script of skill sk" in out[0], a
    assert "docs/skills/sk/scripts/canon.py" in out[0]


def test_r11_unchanged_or_reverted_is_fine():
    a = _r11(lambda g: None)
    assert not a["changed"] and a["within_action_set"]
    a = _r11(lambda g: (g / "scripts/sg/canon.py").write_text(CANON))
    assert not a["changed"]


def test_r11_helper_is_rewrite_script_and_near_copy_is_outside():
    a = _r11(lambda g: (g / "scripts/sg/helper.py").write_text("def run(x):\n    return x\n"))
    assert a["within_action_set"] and a["actions"]["REWRITE_SCRIPT"] == ["scripts/sg/helper.py added"], a
    a = _r11(lambda g: (g / "scripts/sg/canon_v2.py").write_text(CANON + "y = 2\n"))
    out = a["actions"].get("OUTSIDE_ACTION_SET", [])
    assert len(out) == 1 and "canon_v2.py added: a modified copy" in out[0], a


def test_r11_outdated_copy_never_flagged_unless_edited():
    """The skill library was patched after the incumbent was generated: its copy differs from
    the current bundle. Untouched, it is not a finding; replaced by the current bundle file
    verbatim it is fine; edited it is outside."""
    stale = {"scripts/sg/canon.py": CANON.replace("+ 3", "- 3")}
    assert not _r11(lambda g: None, stale)["changed"]
    a = _r11(lambda g: (g / "scripts/sg/canon.py").write_text(CANON), stale)
    assert a["within_action_set"] and "verbatim copy" in a["actions"]["REWRITE_SCRIPT"][0], a
    a = _r11(lambda g: (g / "scripts/sg/canon.py").write_text(CANON.replace("+ 3", "* 3")), stale)
    assert not a["within_action_set"]


def test_r11_keyed_by_skill_and_by_content():
    # same stem, but the subgraph's skill has no such canonical script and the content is not one: inline
    a = _r11(lambda g: (g / "scripts/sg/canon.py").write_text("x = 3\n"), {"scripts/sg/canon.py": "x = 2\n"},
             skill="nothing")
    assert a["within_action_set"] and a["counts"] == {"REWRITE_SCRIPT": 1}, a
    a = _r11(lambda g: (g / "scripts/sg/canon.py").write_text("x = 3\n"), {"scripts/sg/canon.py": "x = 2\n"},
             skill="other")  # `other` has a canon.py too: the (skill, stem) original is that one
    assert not a["within_action_set"] and "skill other" in a["actions"]["OUTSIDE_ACTION_SET"][0], a
    # a canonical copy not wired by stem (other file name, top-level use) is found by its content
    a = _r11(lambda g: (g / "scripts/top.py").write_text(CANON + "z = 0\n"),
             {"scripts/sg/canon.py": CANON, "scripts/top.py": CANON})
    assert not a["within_action_set"] and "scripts/top.py changed" in a["actions"]["OUTSIDE_ACTION_SET"][0], a


def test_r11_outside_findings_go_back_to_the_agent():
    root = _tmp()
    old_skills = U.SKILLS
    U.SKILLS = _skills(root)
    try:
        inc = _graph(root / "inc", {"sg": _sg()}, scripts={"scripts/sg/canon.py": CANON})
        ws = _ws_from(inc)

        def agent(g, role):
            (g / "scripts/sg/canon.py").write_text(CANON + ("x = 1\n" if role == "update" else ""))
        r, seen = _run(ws, inc, agent)
        assert len(seen["prompts"]) == 2 and "outside the typed action set" in seen["prompts"][1]
        assert "scripts/sg/canon.py changed" in seen["prompts"][1]
        assert r["invalid"] == [] and r["audit"]["within_action_set"] and not r["audit"]["changed"]
    finally:
        U.SKILLS = old_skills


def test_r11_rewired_away_copy_is_pruned_not_outside():
    """R14 iter 0 (2026-11-12): the agent added a modified copy of a canonical script, then in a fix
    round pointed the node back at the canonical one; it cannot delete files, so the dead copy
    stayed and was audited OUTSIDE. The harness now removes added scripts nothing references."""
    root = _tmp()
    old_skills = U.SKILLS
    U.SKILLS = _skills(root)
    try:
        inc = _graph(root / "inc", {"sg": _sg()}, scripts={"scripts/sg/canon.py": CANON})
        ws = _ws_from(inc)

        def agent(g, role):
            wf = json.loads((g / "workflow.json").read_text())
            if role == "update":  # a modified copy, wired in
                (g / "scripts/sg/canon_slow.py").write_text(CANON.replace("2", "3") + "y = 9\n")
                wf["subgraphs"]["sg"]["nodes"]["n"]["script"] = "scripts/sg/canon_slow.py"
            else:  # fix round: back to the canonical script; the copy stays on disk
                wf["subgraphs"]["sg"]["nodes"]["n"]["script"] = "scripts/sg/canon.py"
                (g / "scripts/sg/helper.py").write_text("def f():\n    return 1\n")  # dead too
                (g / "scripts/sg/canon.py").chmod(0o644)
            (g / "workflow.json").write_text(json.dumps(wf))
        r, seen = _run(ws, inc, agent)
        assert len(seen["prompts"]) == 2 and "canon_slow.py" in seen["prompts"][1], seen["prompts"]
        assert "cannot delete" in seen["prompts"][1]
        g = ws / "graph"
        assert not (g / "scripts/sg/canon_slow.py").exists() and not (g / "scripts/sg/helper.py").exists()
        assert r["harness_scripts"]["pruned"] == ["scripts/sg/canon_slow.py", "scripts/sg/helper.py"], r["harness_scripts"]
        assert r["audit"]["within_action_set"] and r["invalid"] == [], r
        # a script another script imports, or one the incumbent has, is never pruned
        (g / "scripts/sg/used.py").write_text("V = 1\n")
        (g / "scripts/sg/user.py").write_text("from used import V\n")
        wf = json.loads((g / "workflow.json").read_text())
        wf["subgraphs"]["sg"]["nodes"]["n"]["script"] = "scripts/sg/user.py"
        (g / "workflow.json").write_text(json.dumps(wf))
        rec = U.prune_unreferenced_scripts(ws, inc, r["harness_scripts"])
        assert (g / "scripts/sg/used.py").exists() and (g / "scripts/sg/canon.py").exists(), rec
        assert rec["pruned"] == ["scripts/sg/canon_slow.py", "scripts/sg/helper.py"] and "materialized" in rec
    finally:
        U.SKILLS = old_skills


def test_agent_verify_command_is_a_workspace_link():
    ws = _tmp() / "w"
    ws.mkdir()
    cl = _tmp() / "bin" / "verify"
    cl.parent.mkdir(parents=True)
    cl.write_text("#!/bin/sh\necho VALID\n")
    cl.chmod(0o555)
    cmd = U.agent_verify_command(ws, cl)
    assert cmd == "./verify" and (ws / "verify").resolve() == cl.resolve()
    assert U.agent_verify_command(ws, cl) == "./verify"  # idempotent (resumed workspace)
    argv = U.claude_argv("p", verify_cmd=cmd)
    assert "Bash(./verify)" in argv and "Bash" in argv[argv.index("--tools") + 1]
    p = U.prompt_text(3, ws, True, cmd)
    assert "Run `./verify`" in p and "a denial means the command differed" in p and "cannot delete" in p
    assert "use Read, Glob and Grep" in p
    # fix rounds (R14 iter 1, 2026-11-13): an exploratory `ls` was denied and the agent took Bash as
    # off for the whole session, never running ./verify; the fix prompt carries the same guidance
    f = U.fix_prompt(["SK2: x"], [], cmd)
    assert "`./verify`" in f and "a denial means the command differed" in f and "use Read, Glob and Grep" in f
    assert "./verify" not in U.fix_prompt(["SK2: x"], [], None)


def test_r11_canonical_scripts_doc():
    root = _tmp()
    reg = _skills(root)
    g = _graph(root / "g", {"sg": _sg()}, scripts={"scripts/sg/canon.py": CANON, "scripts/sg/h.py": "x = 1\n"})
    assert set(U.canonical_scripts(g, reg)) == {"scripts/sg/canon.py"}
    U._canonical_doc(root / "docs" / "CANONICAL_SCRIPTS.md", g, reg)
    t = (root / "docs" / "CANONICAL_SCRIPTS.md").read_text()
    assert "`graph/scripts/sg/canon.py` | `sk` | `docs/skills/sk/scripts/canon.py`" in t and "h.py" not in t


def test_r11_run1_perception_edit_is_outside():
    reg = _registry("robotwin-skills")
    if not (RUN1 / "G0").exists() or not reg.is_dir():
        return
    a = U.audit_dirs(RUN1 / "G0", RUN1 / "iter_01" / "candidate_graph", skills=reg)
    out = " ".join(a["actions"].get("OUTSIDE_ACTION_SET", []))
    assert "scripts/next_tube_sg/perceive_dino_vlm.py" in out, a
    assert any("plan_insert.py" in x for x in a["actions"]["REWRITE_SCRIPT"])


def test_r11_benchmark_g0s_are_canonical_copies():
    reg = _registry("open-robot-skills")
    g = SANITY / "v2/gen/t0/graph/task_00"
    if not g.exists() or not reg.is_dir():
        return
    c = U.canonical_scripts(g, reg)
    assert "scripts/transport_sg/transport_descend_linear.py" in c
    assert U.audit_dirs(g, g, skills=reg)["changed"] is False


def _add_node(sg: str, name: str, script: str):
    return lambda wf: wf["subgraphs"][sg]["nodes"].update({name: {"type": "script", "script": script, "inputs": {}}})


def test_r11_verbatim_copy_of_any_canonical_script_is_never_outside():
    """A byte-identical copy of another skill's canonical script, run by a node whose subgraph's
    skill does not own that stem, uses that skill's implementation: SWAP_SKILL, not an edit."""
    def m(g):
        _edit_wf(g, _add_node("sg", "lift", "scripts/sg/lift.py"))
        (g / "scripts/sg/lift.py").write_text(MOVE)
    a = _r11(m)
    sw = a["actions"].get("SWAP_SKILL", [])
    assert a["within_action_set"] and len(sw) == 1, a
    assert "scripts/sg/lift.py added (verbatim copy" in sw[0] and "skill mover" in sw[0], a
    # one changed line: a modified copy again
    a = _r11(lambda g: (g / "scripts/sg/lift.py").write_text(MOVE.replace("* 5", "* 50")))
    assert not a["within_action_set"] and "modified copy" in a["actions"]["OUTSIDE_ACTION_SET"][0], a
    # a top-level script that is a verbatim canonical copy, added
    a = _r11(lambda g: (g / "scripts/top.py").write_text(CANON))
    assert a["within_action_set"] and a["counts"] == {"SWAP_SKILL": 1} and "skill sk" in a["actions"]["SWAP_SKILL"][0], a
    # the core rule stands: an edit of an existing canonical copy is outside
    a = _r11(lambda g: (g / "scripts/sg/canon.py").write_text(CANON.replace("+ 7", "+ 8")))
    assert not a["within_action_set"] and "edits the canonical script of skill sk" in a["actions"]["OUTSIDE_ACTION_SET"][0]


def test_r11_verbatim_copy_of_the_incumbents_outdated_copy():
    """The incumbent carries an outdated canonical copy (library patched since): copying it
    verbatim to a new subgraph is not an edit; editing that copy is."""
    stale = CANON.replace("+ 3", "- 3")

    def m(text):
        def f(g):
            _edit_wf(g, lambda wf: wf["subgraphs"].update(sg2=_sg(script="scripts/sg2/canon.py")))
            (g / "scripts/sg2").mkdir()
            (g / "scripts/sg2/canon.py").write_text(text)
        return f
    a = _r11(m(stale), {"scripts/sg/canon.py": stale})
    assert a["within_action_set"], a
    assert any("sg2/canon.py added (verbatim copy of the incumbent's copy" in x for x in a["actions"]["REWRITE_SCRIPT"]), a
    a = _r11(m(stale.replace("+ 5", "+ 6")), {"scripts/sg/canon.py": stale})
    assert not a["within_action_set"] and "edits the canonical script" in a["actions"]["OUTSIDE_ACTION_SET"][0], a


def test_r11_unrelated_short_helpers_are_not_near_copies():
    c = U._Canon(_skills(_tmp()))
    # the boilerplate every script shares (docstring, imports, Output(TypedDict), def run) is not compared
    assert c.meaningful_lines(VIEW) == ["cameras: list[CameraFrame]", c.meaningful_lines(VIEW)[1],
                                        'return {"cameras": ext or list(cameras)}']
    assert c.near_copy(HELPER_CAMS) is None and c.near_copy(HELPER_DZ) is None
    a = _r11(lambda g: (g / "scripts/sg/cams.py").write_text(HELPER_CAMS))
    assert a["within_action_set"] and a["counts"] == {"REWRITE_SCRIPT": 1}, a
    # a modified copy is still found when re-indented, commented and re-docstringed
    mod = '"""My own mover."""\n# tweaked\n' + MOVE.replace("    return", "        return").replace("* 5", "* 6")
    r = c.near_copy(mod)
    assert r is not None and r[1].name == "move.py" and r[0] >= c.NEAR_RATIO, r
    reg = _registry("open-robot-skills")
    if not reg.is_dir():
        return
    c = U._Canon(reg)
    for h in (HELPER_CAMS, HELPER_DZ):
        assert c.near_copy(h) is None, (h[:40], c.near_copy(h))
    for p in c.by_hash.values():  # a copy of a real implementation with one line added is still flagged
        if len(c.lines(p)) >= 2 * c.NEAR_MIN_LINES:
            assert c.near_copy(p.read_text() + "\n_tweak = 1\n") is not None, p


def _swap(sg: str, skill: str, script: str):
    def f(wf):
        s = wf["subgraphs"][sg]
        s["skill"] = skill
        s["nodes"]["n"]["script"] = script
    return f


def test_run_materializes_the_canonical_script_of_a_swapped_skill():
    """SWAP_SKILL to a script-based skill: the agent only points the node at the canonical
    stem; the harness copies the file in, records it and the audit lists it as HARNESS_SCRIPTS."""
    root = _tmp()
    old_skills = U.SKILLS
    U.SKILLS = _skills(root)
    try:
        inc = _graph(root / "inc", {"sg": _sg()}, scripts={"scripts/sg/canon.py": CANON})
        ws = _ws_from(inc)
        r, seen = _run(ws, inc, lambda g, role: role == "update" and _edit_wf(g, _swap("sg", "mover", "scripts/sg/move.py")))
        f = ws / "graph/scripts/sg/move.py"
        assert f.read_text() == MOVE and len(seen["prompts"]) == 1, seen["prompts"]
        rec = json.loads((ws / U.HARNESS_SCRIPTS_RECORD).read_text())
        assert rec == {"materialized": {"scripts/sg/move.py": U._sha(f)}} and r["harness_scripts"] == rec, rec
        a = r["audit"]
        h = a["actions"][U.HARNESS_SCRIPTS_KEY]
        assert a["within_action_set"] and a["changed"] and len(h) == 1 and "skill mover" in h[0], a
        assert any("skill sk -> mover" in x for x in a["actions"]["SWAP_SKILL"]), a
        assert "OUTSIDE_ACTION_SET" not in a["actions"] and r["invalid"] == []

        # the agent retyped it with a whitespace difference: the canonical file wins, as in gap generate
        ws = _ws_from(inc)

        def typed(g, role):
            _edit_wf(g, _swap("sg", "mover", "scripts/sg/move.py"))
            (g / "scripts/sg/move.py").write_text(MOVE.rstrip("\n"))
        r, _ = _run(ws, inc, typed)
        assert (ws / "graph/scripts/sg/move.py").read_text() == MOVE and r["audit"]["within_action_set"], r["audit"]
        assert list(r["harness_scripts"]["materialized"]) == ["scripts/sg/move.py"]

        # a canonical copy of an unchanged subgraph is never touched: an edit of it stays an edit
        ws = _ws_from(inc)
        hs = U.materialize_canonical_scripts(ws, inc)
        assert hs == {"materialized": {}}
        (ws / "graph/scripts/sg/canon.py").write_text(CANON + "x = 1\n")
        assert U.materialize_canonical_scripts(ws, inc) == {"materialized": {}}
        assert (ws / "graph/scripts/sg/canon.py").read_text() == CANON + "x = 1\n"
        # ... but a missing one (a new node of the same skill) is copied in
        _edit_wf(ws / "graph", _add_node("sg", "n2", "scripts/sg/more/canon.py"))
        hs = U.materialize_canonical_scripts(ws, inc)
        assert list(hs["materialized"]) == ["scripts/sg/more/canon.py"]
        assert (ws / "graph/scripts/sg/more/canon.py").read_text() == CANON
        # a materialized file no node runs any more is removed again
        _edit_wf(ws / "graph", lambda wf: wf["subgraphs"]["sg"]["nodes"].pop("n2"))
        assert U.materialize_canonical_scripts(ws, inc, rec=hs) == {"materialized": {}}
        assert not (ws / "graph/scripts/sg/more/canon.py").exists()
    finally:
        U.SKILLS = old_skills


def test_materialize_stays_inside_scripts_and_record_excuses_only_its_content():
    root = _tmp()
    reg = _skills(root)
    inc = _graph(root / "inc", {"sg": _sg()}, scripts={"scripts/sg/canon.py": CANON})
    for bad in ("scripts/../../evil/move.py", "/tmp/move.py", "other/move.py"):
        ws = _ws_from(inc)
        _edit_wf(ws / "graph", _swap("sg", "mover", bad))
        assert U.materialize_canonical_scripts(ws, inc, skills=reg) == {"materialized": {}}, bad
    assert not (ws.parent.parent / "evil").exists()
    ws = _ws_from(inc)
    _edit_wf(ws / "graph", _swap("sg", "mover", "scripts/sg/move.py"))
    hs = U.materialize_canonical_scripts(ws, inc, skills=reg)
    (ws / "graph/scripts/sg/move.py").write_text(MOVE.replace("* 5", "* 50"))  # the agent edits it afterwards
    a = U.audit_dirs(inc, ws / "graph", skills=reg, harness_scripts=hs)
    assert not a["within_action_set"] and U.HARNESS_SCRIPTS_KEY not in a["actions"], a
    assert "edits the canonical script of skill mover" in a["actions"]["OUTSIDE_ACTION_SET"][0], a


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
