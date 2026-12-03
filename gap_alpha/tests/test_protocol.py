"""Simulator-free tests of the loop's paper protocol and the typed-action audit.

    python -m pytest gap_alpha/tests -q        (or: python gap_alpha/tests/test_protocol.py)
"""
from __future__ import annotations

import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import protocol as P  # noqa: E402
import update as U  # noqa: E402

RUN1 = HERE / "experiments" / "robodojo_insert_tubes" / "run1"


def R(i, ok=True, succ=False, ct=None):
    return {"instance": i, "valid": ok, "success": succ, "cycle_time": ct, "score": None}


def test_sampling_fresh_and_disjoint():
    rng = random.Random("0:0")
    reh, s1 = P.sample_instances(list(range(1000)), 30, rng)
    acc, s2 = P.sample_instances(list(range(1000)), 100, rng, exclude=set(reh))
    assert len(reh) == 30 and len(acc) == 100 and not (set(reh) & set(acc)) and s1 == s2 == 0
    other, _ = P.sample_instances(list(range(1000)), 30, random.Random("0:1"))
    assert other != reh  # every iteration draws new instances


def test_sampling_shortfall_reported():
    got, short = P.sample_instances(list(range(35)), 100, random.Random(1), exclude=set(range(5)))
    assert len(got) == 30 and short == 70


def test_degrades_success_rate():
    inc = [R(i, succ=i < 5, ct=100) for i in range(10)]
    cand = [R(i, succ=i < 4, ct=50) for i in range(10)]
    bad, why = P.degrades(cand, inc)
    assert bad and "success rate" in why


def test_degrades_cycle_time_without_tolerance():
    inc = [R(i, succ=i < 5, ct=100) for i in range(10)]
    cand = [R(i, succ=i < 5, ct=101) for i in range(10)]
    assert P.degrades(cand, inc)[0]
    assert not P.degrades(cand, inc, cycle_tol=0.05)[0]


def test_equal_or_better_is_accepted():
    inc = [R(i, succ=i < 5, ct=100) for i in range(10)]
    assert not P.degrades(inc, inc)[0]
    better = [R(i, succ=i < 6, ct=90) for i in range(10)]
    assert not P.degrades(better, inc)[0]


def test_invalid_episodes_are_paired_out():
    # an INCUMBENT episode lost to infrastructure: that instance is left out of the comparison
    inc = [R(i, ok=i != 3, succ=i != 3, ct=100) for i in range(10)]
    cand = [R(i, succ=True, ct=100) for i in range(10)]
    bad, why = P.degrades(cand, inc)
    assert not bad and "9 common" in why
    # a CANDIDATE episode still without a result where the incumbent's is valid counts as a failure
    inc = [R(i, succ=True, ct=100) for i in range(10)]
    cand = [R(i, ok=i != 3, succ=i != 3, ct=100) for i in range(10)]
    bad, why = P.degrades(cand, inc)
    assert bad and "10 common" in why and "counted as failures" in why


def test_metrics_and_J():
    m = P.metrics([R(i, succ=i < 3, ct=180) for i in range(4)], w_s=1.0, w_t=1.0, per=3600)
    assert m.success_rate == 0.75 and m.cycle_time == 180 and abs(m.throughput - 15.0) < 1e-6
    assert abs(m.J - (0.75 + 15.0)) < 1e-6


def test_plateau_and_failing():
    # plateau is judged on the paired gain dJ of accepted updates (not on unpaired J estimates)
    S = lambda acc, dJ: {"accepted": acc, "dJ": dJ, "dscore": None}  # noqa: E731
    assert not P.plateau([S(True, 0.1), S(False, 0.0)], 3, 0.0)
    assert P.plateau([S(True, 0.2), S(False, 0.1), S(True, 0.0), S(True, 0.0)], 3, 0.0)
    assert not P.plateau([S(True, 0.2), S(False, 0.1), S(True, 0.0), S(True, 0.1)], 3, 0.0)
    assert P.failing(["ok", "INVALID: a", "INVALID: b", "INVALID: c"], 3)
    assert not P.failing(["INVALID: a", "ok", "INVALID: c"], 3)


def _tmp_copy(src: Path) -> Path:
    d = Path(tempfile.mkdtemp()) / "g"
    shutil.copytree(src, d)
    return d


def test_audit_classifies_run1_candidates():
    if not (RUN1 / "G0").exists():
        return
    for it in ("iter_01", "iter_02"):
        a = U.audit_dirs(RUN1 / "G0", RUN1 / it / "candidate_graph")
        assert a["changed"] and a["counts"].get("REWRITE_SCRIPT")
    # run1's iteration 2 edited a checkpoint: under the paper's action set that is outside it
    a = U.audit_dirs(RUN1 / "G0", RUN1 / "iter_02" / "candidate_graph")
    assert not a["within_action_set"] and any("checkpoints/" in x for x in a["actions"]["OUTSIDE_ACTION_SET"])


def test_audit_catches_unclassified_fields():
    if not (RUN1 / "G0").exists():
        return
    g = _tmp_copy(RUN1 / "G0")
    wf = json.loads((g / "workflow.json").read_text())
    sg = next(iter(wf["subgraphs"]))
    wf["subgraphs"][sg]["stage"] = "grasp"        # a subgraph field outside the action set
    wf["meta"] = {**wf.get("meta", {}), "x": 1}   # workflow meta
    (g / "workflow.json").write_text(json.dumps(wf))
    a = U.audit_dirs(RUN1 / "G0", g)
    out = a["actions"]["OUTSIDE_ACTION_SET"]
    assert not a["within_action_set"] and any("stage" in x for x in out) and any("meta" in x for x in out)


def test_audit_set_input_vs_rewire():
    if not (RUN1 / "G0").exists():
        return
    g = _tmp_copy(RUN1 / "G0")
    wf = json.loads((g / "workflow.json").read_text())
    done_lit = done_ref = False
    for s in wf["subgraphs"].values():
        for nd in s["nodes"].values():
            for k, v in (nd.get("inputs") or {}).items():
                if not done_lit and isinstance(v, (int, float)) and not isinstance(v, bool):
                    nd["inputs"][k] = v + 1
                    done_lit = True
                elif not done_ref and isinstance(v, dict) and "$ref" in v:
                    nd["inputs"][k] = {"$ref": v["$ref"] + "_x"}
                    done_ref = True
    (g / "workflow.json").write_text(json.dumps(wf))
    a = U.audit_dirs(RUN1 / "G0", g)
    assert a["within_action_set"] and a["counts"].get("SET_INPUT") == 1 and a["counts"].get("REWIRE") == 1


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
    sys.exit(1 if fails else 0)


def S(i, score, ct, ok=True):
    return {"instance": i, "valid": ok, "success": score == 100, "cycle_time": ct, "score": score}


def test_compare_total_rule():
    inc = [S(0, 20, 100), S(1, 0, 90), S(2, 40, 120)]
    # higher total score: accepted even if slower
    r = P.compare_total([S(0, 40, 200), S(1, 0, 90), S(2, 40, 120)], inc)
    assert not r.bad and r.why.startswith("better: total score 60 -> 80") and "rule total" in r.why, r.why
    # equal total score, fewer total actions: accepted
    r = P.compare_total([S(0, 0, 80), S(1, 20, 90), S(2, 40, 120)], inc)
    assert not r.bad and "total time 310 -> 290" in r.why, r.why
    # equal score and equal time: rejected
    assert P.compare_total(list(inc), inc).bad
    # lower total score: rejected
    assert P.compare_total([S(0, 0, 50), S(1, 0, 50), S(2, 40, 50)], inc).bad
    # an invalid incumbent episode drops the pair; a candidate without a result counts as score 0
    r = P.compare_total([S(0, 20, 100), S(1, 0, 90, ok=False), S(2, 60, 120)], [S(0, 20, 100), S(1, 0, 90), S(2, 40, 120, ok=False)])
    assert r.n_common == 2 and r.bad and "counted as score 0" in r.why, r.why   # 20+0 vs 20+0, time unknown
    r = P.compare_total([S(0, 40, 100), S(1, 0, 90, ok=False)], [S(0, 20, 100), S(1, 0, 90)])
    assert not r.bad and r.n_common == 2, r.why


def test_rejected_streak():
    assert not P.rejected_streak([True, False, False], 3)
    assert P.rejected_streak([True, False, False, False], 3)
    assert not P.rejected_streak([False, False], 3) and not P.rejected_streak([False] * 9, 0)
