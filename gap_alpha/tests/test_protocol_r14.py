"""R14 protocol pieces: Table 3's cycles/hr, and the w_t > 0 guard against learning to drop the object.

    python gap_alpha/tests/test_protocol_r14.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import protocol as P  # noqa: E402


def R(i, succ=True, ct=50.0, ok=True):
    return {"instance": i, "valid": True, "success": succ, "cycle_time": ct, "score": None, "graph_ok": ok}


def test_cycles_per_hour_is_without_success_rate():
    m = P.metrics([R(0, ct=72.0), R(1, succ=False, ct=None)], per=3600.0)
    assert m.cycles_per == 50.0 and m.throughput == 25.0 and m.completed == 1, m   # Table 3: 3600 / cycle time
    assert P.metrics([{"instance": 0, "valid": True, "success": True, "cycle_time": 10.0, "score": None}]).completed is None


def test_wt_guard_rejects_trading_completed_cycles_for_drops():
    inc = [R(i, ct=50.0) for i in range(20)]
    cand = [R(i, ct=31.0, ok=False) for i in range(10)] + [R(i, ct=50.0) for i in range(10, 20)]   # half now drop
    c = P.compare(cand, inc, w_t=0.01, per=3600.0, cycle_rule="paired", quantum=0.05)
    assert c.bad and "completed successes 10 < 20" in c.why, c.why
    # with w_t = 0 (success-only J) the paper's rule alone decides: same success rate, mixed pairs left out
    assert not P.compare(cand, inc, w_t=0.0, cycle_rule="paired", quantum=0.05).bad
    # a genuinely faster candidate that still completes is accepted, and Phi rises
    fast = [R(i, ct=45.0 + 0.05 * (i % 3)) for i in range(20)]
    inc2 = [R(i, ct=50.0 + 0.05 * (i % 2)) for i in range(20)]
    c2 = P.compare(fast, inc2, w_t=0.01, per=3600.0, cycle_rule="paired", quantum=0.05)
    assert not c2.bad and c2.dJ > 0 and c2.candidate.cycles_per > c2.incumbent.cycles_per, (c2.why, c2.dJ)


def test_robust_exec_cycle_ignores_a_stall():
    import random
    rng = random.Random(1)
    inc = [R(i, ct=120 + rng.gauss(0, 8)) for i in range(40)]
    cand = [R(i, ct=r["cycle_time"] + rng.gauss(0, 8)) for i, r in enumerate(inc)]   # same speed
    cand[3]["cycle_time"] += 3000.0                     # one stalled candidate episode
    inc[5]["cycle_time"] += 3000.0                      # and one stalled incumbent episode
    plain = P.cycle_check(cand, inc, "paired", quantum=1.0)
    rob = P.cycle_check(cand, inc, "paired", quantum=1.0, robust=True)
    assert plain["se"] > 50 and rob["se"] < 5 and not rob["bad"], (plain, rob)
    slower = [R(i, ct=r["cycle_time"] + 15.0 + rng.gauss(0, 8)) for i, r in enumerate(inc)]
    slower[7]["cycle_time"] -= 3000.0 if slower[7]["cycle_time"] > 3000 else 0
    assert P.cycle_check(slower, inc, "paired", quantum=1.0, robust=True)["bad"]
    m = P.metrics(inc, per=3600.0, robust=True)
    assert 110 < m.cycle_time < 130, m.cycle_time    # the 3120 s stall does not move the trimmed mean


def test_acceptance_jobs_are_paired_in_time():
    import selflearn as SL
    from pathlib import Path as Pa
    spec = SL._paired_spec(Pa("I"), Pa("C"), Pa("a"), list(range(8)), 4, 0)
    graphs = [str(g) for g, _, _ in spec]
    assert sorted(graphs) == ["C"] * 8 + ["I"] * 8
    for k in range(0, 16, 8):   # each chunk: one graph's 4 then the other's same 4 instances
        a, b = spec[k:k + 4], spec[k + 4:k + 8]
        assert {g for g, _, _ in a} != {g for g, _, _ in b} and [i for _, i, _ in a] == [i for _, i, _ in b]


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
