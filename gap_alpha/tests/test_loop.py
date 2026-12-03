"""Run selflearn.main() end to end with a fake simulator and a fake Graph Update agent.

The fake task: an instance succeeds iff instance % 10 < graph quality q, where q is written in
the graph's workflow.json meta; every agent call raises q by the scripted amount. Checks the
paper protocol in the loop: fresh instances, paired acceptance, rejection of a worse update,
plateau stop, and resume.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import adapters  # noqa: E402
import selflearn as S  # noqa: E402
import update as U  # noqa: E402


def q_of(graph: Path) -> int:
    return json.loads((graph / "workflow.json").read_text())["subgraphs"]["sg"]["nodes"]["n"]["inputs"]["q"]


class Fake:
    name, unit, per = "fake", "s", 3600.0

    def pool(self, spec):
        return list(range(1000))

    def classify(self, ep):
        return ("ok", "", 0) if (ep / "result.json").exists() else ("retry", "no result", 0)

    def analyze(self, rdir, title, iteration, graph=None, cycle="control"):
        res = [json.loads((d / "result.json").read_text()) for d in sorted(rdir.glob("ep*"))]
        return {"results": res}, [], f"# {title}\n{len(res)} episodes\n"

    def evidence(self, ws, rdir, diags):
        pass


def fake_submit(ad, graph, inst, ep):
    ep.mkdir(parents=True, exist_ok=True)
    q = q_of(graph)
    (ep / "result.json").write_text(json.dumps({"instance": inst, "valid": True, "success": inst % 10 < q,
                                                "cycle_time": 100.0, "score": None}))
    (ep / "DONE").write_text("1")
    return "0"


def make_graph(d: Path, q: int, r: int = 0) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "workflow.json").write_text(json.dumps({"version": 3, "meta": {}, "nodes": {}, "edges": [], "conditional_edges": {},
                                                 "subgraphs": {"sg": {"skill": "x", "nodes": {"n": {"type": "tool", "tool": "t",
                                                                                                    "inputs": {"q": q, "r": r}}}}}}))
    (d / "scripts").mkdir(exist_ok=True)
    return d


def run_loop(tmp: Path, deltas: list[int], extra: list[str], submit=fake_submit) -> list[dict]:
    calls = iter(deltas)
    k = [0]

    def fake_run(ws, n, incumbent, model=None, effort=None, agent_verify=True, stamp=None, **kw):
        g = ws / "graph"
        k[0] += 1
        make_graph(g, q_of(incumbent) + next(calls), k[0])  # r changes every call: a valid, neutral SET_INPUT
        (g / "UPDATE.md").write_text("fake")
        return {"calls": [{"role": "update", "exit": 0, "wall_s": 0, "limited": False}], "invalid": [],
                "audit": U.audit_dirs(incumbent, g)}

    S._submit, S._alive = submit, (lambda j: False)
    S.time.sleep = lambda s: None
    U.run, U.prepare, U.done_before = fake_run, (lambda ws, *a, **k: ws.mkdir(parents=True, exist_ok=True)), (lambda ws, stamp=None: False)
    adapters.get = lambda name: Fake()
    S.WS_ROOT = tmp / "ws"
    g0 = make_graph(tmp / "g0", 2)
    task = tmp / "task.txt"
    task.write_text("fake task")
    sys.argv = ["selflearn", "--run", str(tmp / "run"), "--adapter", "fake", "--g0", str(g0), "--task", str(task)] + extra
    S.main()
    return json.loads((tmp / "run" / "history.json").read_text())


def test_loop_accepts_rejects_and_plateaus():
    tmp = Path(tempfile.mkdtemp())
    # +3 (accept), -1 (reject: lower success rate), 0 (accept: equal), 0, 0, ... -> plateau after 3 non-improving
    h = run_loop(tmp, [3, -1, 0, 0, 0, 0, 0, 0, 0, 0], ["--n", "20", "--accept-n", "100", "--patience", "3"])
    acc = [x["accepted"] for x in h]
    assert acc[:3] == [True, False, True], acc
    # plateau stop: no accepted update with a paired gain dJ > 0 in the last 3 measured iterations
    assert len(h) < 10 and not any(x["accepted"] and x["dJ"] > 0 for x in h[-3:]), [(x["accepted"], x["dJ"]) for x in h]
    assert q_of(tmp / "run" / "G_star") == 5
    # fresh instances every iteration, rehearsal and acceptance sets disjoint
    s0, s1 = h[0]["instances"], h[1]["instances"]
    assert s0["rehearsal"] != s1["rehearsal"] and not set(s0["rehearsal"]) & set(s0["accept"])
    assert len(s0["accept"]) == 100 and len(s0["rehearsal"]) == 20
    # paired: both graphs were rehearsed on the same acceptance instances
    run = tmp / "run" / "iter_00" / "accept"
    assert {p.name for p in (run / "incumbent").glob("ep*")} == {p.name for p in (run / "candidate").glob("ep*")}


def test_loop_resume_refuses_other_protocol():
    tmp = Path(tempfile.mkdtemp())
    run_loop(tmp, [1, 1], ["--iters", "2", "--n", "5", "--accept-n", "10"])
    try:
        run_loop(tmp, [1], ["--iters", "2", "--n", "6", "--accept-n", "10"])
    except SystemExit as e:
        assert "other protocol arguments" in str(e)
    else:
        raise AssertionError("a resume with a different N must be refused")


def test_loop_amend_iters_makes_the_iteration_in_flight_the_last():
    """'Iteration 2 is the last' (R14, 11-17: the user's 'iter 4 is the last'), said while iteration 2's
    acceptance runs: a resume with --iters 3 --amend iters lets it reach its decision and stops there, although
    every update improves J (no plateau); a cap that would drop it is refused."""
    tmp = Path(tempfile.mkdtemp())
    proto = ["--n", "5", "--accept-n", "10", "--patience", "3"]

    def killed_in_iter2_acceptance(ad, graph, inst, ep):
        if "iter_02" in str(ep) and "accept" in str(ep):
            raise SystemExit("killed")  # the loop process stops while iteration 2's candidate is judged
        return fake_submit(ad, graph, inst, ep)

    try:
        run_loop(tmp, [1, 1, 1], ["--iters", "10"] + proto, submit=killed_in_iter2_acceptance)
    except SystemExit as e:
        assert str(e) == "killed", e
    run = tmp / "run"
    assert (run / "iter_02" / "CANDIDATE.json").exists() and not (run / "iter_02" / "DECISION.json").exists()
    assert len(json.loads((run / "history.json").read_text())) == 2
    for bad in ("1", "2"):  # below the decided iterations, or abandoning iteration 2 in flight
        try:
            run_loop(tmp, [], ["--iters", bad, "--amend", "iters"] + proto)
        except SystemExit as e:
            assert "--amend iters" in str(e), e
        else:
            raise AssertionError(f"--iters {bad} accepted with iteration 2 in flight")
    try:  # a rule change cannot ride along while iteration 2 is judged
        run_loop(tmp, [], ["--iters", "3", "--amend", "iters", "--cycle-rule", "mean", "--amend", "cycle_rule"] + proto)
    except SystemExit as e:
        assert "already has a candidate" in str(e), e
    else:
        raise AssertionError("cycle_rule amended with iteration 2 in flight")
    assert json.loads((run / "config.json").read_text())["iters"] == 10   # the refusals changed nothing
    h = run_loop(tmp, [], ["--iters", "3", "--amend", "iters"] + proto)  # [] : the candidate is resumed, no agent call
    # the last update improved J: only the cap, not the plateau rule, can have stopped the loop
    assert [x["iter"] for x in h] == [0, 1, 2] and h[-1]["accepted"] and h[-1]["dJ"] > 0, [(x["iter"], x["dJ"]) for x in h]
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["iters"] == 3 and [(m["key"], m["old"], m["new"], m["from_iter"]) for m in cfg["amendments"]] == \
        [("iters", 10, 3, 2)], cfg
    log = (run / "loop.log").read_text()
    assert "protocol amendment: iters 10 -> 3 from iteration 2 on" in log, log
    assert "stop: the maximum of 3 iterations (--iters) is reached" in log, log
    assert not (run / "iter_03").exists() and q_of(run / "G_star") == 5
    h = run_loop(tmp, [], ["--iters", "3"] + proto)  # a later resume: the amended M, nothing more runs
    assert len(h) == 3 and log.count("stop: the maximum") + 1 == (run / "loop.log").read_text().count("stop: the maximum")


def test_amend_iters_to_the_decided_count_with_nothing_in_flight():
    """With no candidate in flight, --iters may equal the decided iterations: the run stops at once (the
    case `new == first and in_flight` refuses only when an acceptance would be abandoned)."""
    tmp = Path(tempfile.mkdtemp())
    run = tmp / "run"
    (run / "iter_00").mkdir(parents=True)
    (run / "iter_00" / "DECISION.json").write_text("{}")
    (run / "iter_01").mkdir()  # its rehearsal may have started; no candidate yet
    S._amend(run, {"iters": 10}, {"iters": (10, 1)})
    got = json.loads((run / "config.json").read_text())
    assert got["iters"] == 1 and got["amendments"][0]["from_iter"] == 1, got


if __name__ == "__main__":
    test_amend_iters_to_the_decided_count_with_nothing_in_flight()
    test_loop_accepts_rejects_and_plateaus()
    test_loop_resume_refuses_other_protocol()
    test_loop_amend_iters_makes_the_iteration_in_flight_the_last()
    print("ok")


def test_loop_accept_on_rehearsal_total_rule_and_reject_streak():
    """--accept-on rehearsal --accept-rule total --stop-after-rejects 3 (the RoboDojo insert_tubes protocol):
    only the candidate runs on the rehearsal instances, the incumbent's rehearsal episodes are its baseline,
    a higher total score accepts, a tie with equal time rejects, and 3 rejects in a row stop the loop."""
    def scored_submit(ad, graph, inst, ep):
        ep.mkdir(parents=True, exist_ok=True)
        q = q_of(graph)
        (ep / "result.json").write_text(json.dumps({"instance": inst, "valid": True, "success": q >= 5,
                                                    "cycle_time": 100.0, "score": min(100, 20 * q)}))
        (ep / "DONE").write_text("1")
        return "0"

    tmp = Path(tempfile.mkdtemp())
    h = run_loop(tmp, [3, 0, -1, 0, 1, 1], ["--n", "5", "--accept-n", "1", "--iters", "20", "--patience", "0",
                                           "--accept-on", "rehearsal", "--accept-rule", "total",
                                           "--stop-after-rejects", "3"], submit=scored_submit)
    assert [x["accepted"] for x in h] == [True, False, False, False], [(x["accepted"], x["verdict"]) for x in h]
    assert h[0]["verdict"].startswith("better: total score 200 -> 500"), h[0]["verdict"]
    assert h[0]["instances"]["accept"] == h[0]["instances"]["rehearsal"] and len(h[0]["instances"]["rehearsal"]) == 5
    it0 = tmp / "run" / "iter_00"
    assert not (it0 / "accept" / "incumbent").exists()
    assert {p.name for p in (it0 / "accept" / "candidate").glob("ep*")} == {p.name for p in (it0 / "rehearsal").glob("ep*")}
    assert q_of(tmp / "run" / "G_star") == 5
    log = (tmp / "run" / "loop.log").read_text()
    assert "stop: no update was accepted in the last 3 iterations" in log, log[-500:]
