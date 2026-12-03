"""Checkpoints for the subgraphs a Graph Update adds, authored by GaP's own checkpoint agent.

    python gap_alpha/author_checkpoints.py GRAPH_DIR --subgraphs SG[,SG...] --task TASK.md --out OUT.json
                                           [--model M] [--effort E] [--trace-dir D]

In GaP a subgraph's postcondition checkpoints are not written by the agent that builds
it: a separate `checkpoint_agent` pass authors them after the structure is final (paper
App. F.3: "a separate `checkpoint_agent` in a follow-on pass"; gap generate:
multi_agent.generate_workflow -> SubgraphRunner.run_checkpoint_agent). The Graph Update
agent cannot write graph/checkpoints/ (it is the validation the feedback is computed
with), so a subgraph it adds would have no validate=True postcondition and no signal in
the next feedback (App. E.2). update.run therefore runs this script, as the harness and
with the update agent's model and effort, for the added subgraphs only.

GaP's checkpoint agent takes each subgraph's builder source; an added subgraph has none,
so its source is synthesized from the updated workflow.json:
    sg = Subgraph.load({"name": <sg>, **workflow["subgraphs"][<sg>]})
The rendered sidecar re-runs that line plus the agent's add_checkpoint(...) calls, the
same sidecar format gap generate writes. run_checkpoint_agent validates the result
(o[...] keys against the subgraph's outputs, >= 1 validate=True checkpoint, the
grasp/transport z rules) and retries like at generation.

Writes OUT.json: {"sidecars": {sg: source}} or {"error": "..."}; exit 0 / 1.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pprint
import re
import sys
import tempfile
import traceback
from dataclasses import replace
from pathlib import Path

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def builder_source(name: str, sg_def: dict) -> str:
    """A builder block binding `sg` to the subgraph as declared in workflow.json."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"subgraph name {name!r} is not an identifier")
    body = pprint.pformat({"name": name, **sg_def}, width=110, sort_dicts=False)
    return ("from gap.builder import Subgraph, Ref, START, END\n"
            "# synthesized by the GaP-alpha harness: this subgraph was added by a Graph Update\n"
            f"sg = Subgraph.load({body})\n")


async def author(graph: Path, names: list[str], task_prompt: str, model: str | None, effort: str | None,
                 trace_dir: Path | None = None) -> dict[str, str]:
    """{sg: sidecar source} for `names` from GaP's checkpoint agent (claude_code provider)."""
    from gap.agent.config import PipelineConfig
    from gap.agent.multi_agent import _make_runner_and_ctx
    from gap.skills import resolve_registries

    wf = json.loads((graph / "workflow.json").read_text())
    sgs = wf.get("subgraphs") or {}
    missing = [n for n in names if n not in sgs]
    if missing:
        raise ValueError(f"not subgraphs of {graph}/workflow.json: {missing}")
    sources = {n: builder_source(n, sgs[n]) for n in names}
    cfg = PipelineConfig(skills=resolve_registries(required=True).paths())
    cfg.llm = replace(cfg.llm, provider="claude_code", model=model or cfg.llm.model, effort=effort)
    with tempfile.TemporaryDirectory(prefix="gap-ckpt-") as wd:  # the codegen ctx's scratch workflow dir
        runner, ctx = _make_runner_and_ctx(cfg, Path(wd), trace_dir)
        out = await runner.run_checkpoint_agent(workflow_dict=wf, sg_sources=sources, task_prompt=task_prompt, ctx=ctx)
    empty = [n for n in names if not out.get(n)]
    if empty:
        raise RuntimeError(f"checkpoint agent declared no checkpoint for {empty}")
    return {n: out[n] for n in names}


def _main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("graph")
    ap.add_argument("--subgraphs", required=True, help="comma-separated subgraph names")
    ap.add_argument("--task", required=True, help="the task text L")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--trace-dir", default=None)
    a = ap.parse_args(argv)
    names = [n for n in a.subgraphs.split(",") if n]
    try:
        task = Path(a.task).read_text()
        side = asyncio.run(author(Path(a.graph), names, task, a.model, a.effort,
                                  Path(a.trace_dir) if a.trace_dir else None))
        res, code = {"sidecars": side}, 0
    except BaseException as e:  # noqa: BLE001  (also SystemExit/KeyboardInterrupt from deep inside the SDK)
        traceback.print_exc()
        res, code = {"error": f"{type(e).__name__}: {e}"[:4000]}, 1
    Path(a.out).write_text(json.dumps(res))
    return code


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
