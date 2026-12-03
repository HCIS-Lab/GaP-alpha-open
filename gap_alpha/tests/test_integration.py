"""Integration checks across selflearn.py and update.py (no simulator, no jobs, no agent).

    python3 gap_alpha/tests/test_integration.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import selflearn as S  # noqa: E402
import update as U  # noqa: E402
from test_loop_fixes import World, exit_code, loop  # noqa: E402

# the real update.py functions, before the loop tests replace them with fakes
REAL = {"prepare": U.prepare, "done_before": U.done_before, "run": U.run, "configure": U.configure}


def test_unavailable_type_checker_is_not_an_invalid_update():
    """A checker that cannot run says nothing about the candidate: no history entry, no
    candidate marker (so it cannot feed --fail-patience), and a rerun re-checks it."""
    w = World(Path(tempfile.mkdtemp()), [3, 3])
    real_run = w.run

    def unavailable_run(*a, **k):
        r = real_run(*a, **k)
        r["invalid"] = [f"{U.UNAVAILABLE}: the verify server exited with code 127: python: not found"]
        return r

    w.run = unavailable_run
    args = ["--n", "10", "--accept-n", "20", "--iters", "1"]
    assert exit_code(lambda: loop(w, args)) == 3
    itd = w.tmp / "run" / "iter_00"
    assert not (w.tmp / "run" / "history.json").exists()
    assert not (itd / "CANDIDATE.json").exists() and not (itd / "DECISION.json").exists()
    assert "type checker" in (w.tmp / "run" / "loop.log").read_text().split("stop:")[-1]
    w.run = real_run
    h = loop(w, args)
    assert len(h) == 1 and h[0]["accepted"], [x["verdict"] for x in h]


def test_stale_unavailable_marker_is_rechecked():
    """A CANDIDATE.json from an older build that recorded an unavailable checker as the verdict
    is not trusted on resume."""
    w = World(Path(tempfile.mkdtemp()), [3, 3])
    args = ["--n", "10", "--accept-n", "20", "--iters", "1"]
    w.outage = lambda g, i: g.name == "candidate_graph"
    assert exit_code(lambda: loop(w, args)) == 3
    mpath = w.tmp / "run" / "iter_00" / "CANDIDATE.json"
    rec = json.loads(mpath.read_text())
    rec["invalid"] = [f"{U.UNAVAILABLE}: validate.py did not finish within 3600 s"]
    mpath.write_text(json.dumps(rec))
    w.outage = lambda g, i: False
    h = loop(w, args)
    assert w.agent_calls == 2 and h[0]["accepted"] and not h[0]["candidate"]["invalid"]


def test_adapter_evidence_dirname_reaches_update():
    w = World(Path(tempfile.mkdtemp()), [3])
    w.evidence_dirname = "layout"
    old = U.EVIDENCE_DIRNAME
    try:
        loop(w, ["--n", "10", "--accept-n", "20", "--iters", "1"])
        assert U.EVIDENCE_DIRNAME == "layout"
    finally:
        U.EVIDENCE_DIRNAME = old


def test_selflearn_calls_match_update_signatures():
    """The keyword interface selflearn uses must exist on the real update.py functions."""
    import inspect
    for name, kws in (("prepare", ("stamp",)), ("done_before", ("stamp",)),
                      ("run", ("model", "effort", "agent_verify", "stamp")), ("configure", ("evidence_dirname",))):
        params = inspect.signature(REAL[name]).parameters
        assert all(k in params for k in kws), (name, list(params))
    # selflearn passes 8 positional arguments to prepare
    assert len([p for p in inspect.signature(REAL["prepare"]).parameters.values()
                if p.default is inspect.Parameter.empty]) <= 6
    assert callable(U.unavailable) and U.UNAVAILABLE and S.U is U


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
