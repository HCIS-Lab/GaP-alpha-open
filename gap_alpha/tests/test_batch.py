"""Batch rehearsal (several episodes per job on one GPU): same results as one job per episode,
batches never mix graphs, max_jobs counts jobs, and the adapters' episode / batch argv and manifest."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import test_loop as TL  # noqa: E402
import selflearn as S  # noqa: E402

BATCHES: list[list[str]] = []


class FakeBatch(TL.Fake):
    def batch_size(self):
        return 4


def fake_submit_batch(ad, items, manifest):
    graphs = {str(g) for g, _, _ in items}
    assert len(graphs) == 1, f"a batch mixed graphs: {graphs}"
    assert len(items) <= 4
    BATCHES.append([str(ep) for _, _, ep in items])
    for g, inst, ep in items:
        TL.fake_submit(ad, g, inst, ep)
    return str(len(BATCHES))


def test_batched_loop_matches_unbatched():
    tmp = Path(tempfile.mkdtemp())
    h1 = TL.run_loop(tmp / "a", [3, -1], ["--iters", "2", "--n", "10", "--accept-n", "20"])
    BATCHES.clear()
    S._submit_batch = fake_submit_batch
    old_fake = TL.Fake  # run_loop installs adapters.get = lambda name: Fake(), resolved at call time
    TL.Fake = FakeBatch
    try:
        h2 = TL.run_loop(tmp / "b", [3, -1], ["--iters", "2", "--n", "10", "--accept-n", "20"])
    finally:
        TL.Fake = old_fake
    assert [x["accepted"] for x in h1] == [x["accepted"] for x in h2] == [True, False]
    assert [x["instances"] for x in h1] == [x["instances"] for x in h2]
    # 10 rehearsal + 2 x 20 acceptance episodes per iteration in batches of <= 4 of one graph
    assert BATCHES and all(len(b) <= 4 for b in BATCHES)
    assert sum(len(b) for b in BATCHES) == 2 * (10 + 40)


def test_libero_batch_argv_and_slots():
    os.environ["GAP_ALPHA_SLOTS"] = "2"
    os.environ["GAP_ALPHA_BATCH"] = "4"
    os.environ.setdefault("GAP_ALPHA_LIBERO_INITS", "50")
    from adapters.libero import Libero  # not adapters.get: test_loop monkeypatches it
    ad = Libero()
    tmp = Path(tempfile.mkdtemp())
    items = [(tmp / "g", s, tmp / f"ep{s}") for s in (1, 2, 3)]
    a1 = ad.batch_argv(items, tmp / "m1.tsv")
    assert ad.batch_size() == 4
    assert a1[0] == "bash" and a1[1].endswith("jobs/batch.sh") and a1[2].endswith("jobs/episode_libero.sh"), a1
    assert a1[3] == str(tmp / "m1.tsv") and a1[-1] == "2", a1
    rows = [l.split("\t") for l in (tmp / "m1.tsv").read_text().splitlines()]
    assert rows[0][1] == "libero_object_all_variance/0" and rows[2][2] == "3" and rows[1][3] == str(tmp / "ep2")
    os.environ.pop("GAP_ALPHA_SLOTS")
    assert ad.batch_argv(items[:1], tmp / "m2.tsv")[-1] == "1"  # default: one at a time
    a3 = ad.episode_argv(tmp / "g", 5, tmp / "ep5")
    assert a3 == ["bash", str(HERE / "jobs" / "episode_libero.sh"), str(tmp / "g"), "libero_object_all_variance/0",
                  "5", str(tmp / "ep5")], a3
    os.environ.pop("GAP_ALPHA_BATCH")


def test_robodojo_episode_and_batch_argv():
    from adapters.robodojo_tubes import RoboDojoTubes
    tmp = Path(tempfile.mkdtemp())
    ad = RoboDojoTubes()
    assert ad.episode_argv(tmp / "g", 3, tmp / "ep3") == ["bash", str(HERE / "jobs" / "episode_robodojo.sh"),
                                                          str(tmp / "g"), "3", str(tmp / "ep3")]
    os.environ["GAP_ALPHA_SLOTS"] = "3"
    try:
        argv = ad.batch_argv([(tmp / "g", 3, tmp / "ep3"), (tmp / "g", 4, tmp / "ep4")], tmp / "m.tsv")
    finally:
        os.environ.pop("GAP_ALPHA_SLOTS")
    assert argv[1].endswith("jobs/batch.sh") and argv[2].endswith("jobs/episode_robodojo.sh") and argv[-1] == "3", argv
    assert (tmp / "m.tsv").read_text() == f"{tmp / 'g'}\t3\t{tmp / 'ep3'}\n{tmp / 'g'}\t4\t{tmp / 'ep4'}\n"
    assert ad.skills.name == "robotwin-skills"


def test_robodojo_vlm_down_is_infrastructure():
    """A real held-out episode: the claude CLI never finished its start-up, the VLM tool gave up, the episode ran
    out of wall clock with 0 actions and printed a 0 reward. That is the machine's infrastructure: rerun it (under
    the startup-hang / VLM-outage cap) and keep it out of every score."""
    import analyze as A
    import selflearn as SL
    from adapters.robodojo_tubes import RoboDojoTubes
    ad = RoboDojoTubes()
    down = ("2026-11-25 15:30:23,743 [WARNING] _gap_script_next_tube_sg_decide: VLM all-packed check failed: : "
            "ToolError: vlm: claude_code backend unavailable after 3 attempts: model=claude-sonnet-5-5, error\n"
            "2026-11-25 15:37:51,897 [INFO] gap.envs.robodojo_env: robodojo: score check ok=False score=0.0 actions_used=0\n"
            "reward: 0.0000  success=False\n")
    ok = "2026-11-25 15:37:51,897 [INFO] gap.envs.robodojo_env: robodojo: score check ok=False score=0.4 actions_used=264\nreward: 0.4000  success=False\n"
    tmp = Path(tempfile.mkdtemp())
    for name, log in (("ep14", down), ("ep15", ok)):
        (tmp / name).mkdir()
        (tmp / name / "gap_run.log").write_text(log)
    verdict, why, hold = ad.classify(tmp / "ep14")
    assert verdict == "retry" and hold == 0 and SL.VLM_DOWN in why and any(m in why for m in SL.INFRA), why
    assert ad.classify(tmp / "ep15")[0] == "ok"
    assert A.VLM_DOWN_MARK in down and A.load_episode(tmp / "ep14")["vlm_down"]
    assert not A.load_episode(tmp / "ep15")["vlm_down"]


if __name__ == "__main__":
    fails = 0
    for name, fn in [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]:
        try:
            fn()
            print("ok  ", name)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
