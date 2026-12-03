"""An episode that hit episode_libero.sh's timeout before the graph's first node ran is
infrastructure (retried, excluded), one that hung inside the graph is a failed episode."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import snapshots as S  # noqa: E402
from adapters.libero import Libero  # noqa: E402

BOOT = ("host=node3 job=1 graph=g task=libero_object_all_variance/0 seed=28\n"
        "2026-11-11 14:51:24,538 [INFO] gap.envs.libero_env: Creating env\n"
        "2026-11-11 15:32:10,521 [INFO] gap.runtime.tool_bundle_manager: [tool-bundle:curobo] booting\n")
STARTED = "2026-11-11 13:02:04,196 [INFO] gap.runtime.executor: --- Subgraph 'target_sg' ---\n"
TMO = "reward: 0.0000  success=False  (killed by episode timeout)\n"


def _ep(root: Path, name: str, log: str) -> Path:
    d = root / name
    d.mkdir()
    (d / "gap_run.log").write_text(log)
    (d / "DONE").write_text("rc=124\n")
    return d


def test_classify_and_diagnose():
    ad = Libero.__new__(Libero)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        hang = _ep(t, "eplibero_object_all_variance:0:28", BOOT + TMO)
        inside = _ep(t, "eplibero_object_all_variance:0:7", BOOT + STARTED + TMO)
        assert ad.classify(hang)[0] == "retry" and "before the graph started" in ad.classify(hang)[1]
        assert ad.classify(inside)[0] == "ok"
        dh = S.diagnose(S.load_episode(hang))
        di = S.diagnose(S.load_episode(inside))
        assert dh["invalid"] and "before the graph started" in dh["cause"]
        assert not di["invalid"] and not di["success"]


def test_cuda_oom_and_vlm_outage_are_infrastructure():
    """An OOM caused by a co-runner or another user's process on the same GPU, or a VLM backend outage, is
    retried by classify() (also when the episode succeeded) and invalid in the analysis, so neither is
    scored as the graph's behaviour when the retries run out."""
    ad = Libero.__new__(Libero)
    win = "SUCCESS (exit=success, 99.0s)\nreward: 1.0000  success=True\n"
    oom = ("2026-11-17 01:58:58,474 [ERROR] gap_tool_server[curobo]: plan_to_grasp_poses failed: CUDA out of memory. "
           "Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 23.52 GiB\n")
    vlm = ("2026-11-17 00:58:28,119 [WARNING] gap.runtime.executor: ToolError: vlm: claude_code backend unavailable "
           "after 3 attempts: model=claude-haiku-5-5\n")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for name, extra, why in (("ep:9:1", oom, "CUDA out of memory"), ("ep:9:2", vlm, "VLM backend unavailable")):
            d = _ep(t, f"eplibero_object_all_variance{name[2:]}", BOOT + STARTED + extra + win)
            st, reason, wait = ad.classify(d)
            assert st == "retry" and why in reason and wait == 0, (st, reason)
            dg = S.diagnose(S.load_episode(d))
            assert dg["invalid"] and why in dg["cause"], dg["cause"]
        clean = _ep(t, "eplibero_object_all_variance:9:3", BOOT + STARTED + win)
        assert ad.classify(clean)[0] == "ok" and not S.diagnose(S.load_episode(clean))["invalid"]
    import selflearn
    assert any(m in "CUDA out of memory on a shared GPU (infrastructure)" for m in selflearn.INFRA)


def test_disk_full_holds_and_is_invalid():
    """The disk or quota ran full. An episode whose log shows ENOSPC is retried after a
    10 min hold (not a try), also when it has no reward line or still succeeded, and is invalid in the
    analysis."""
    ad = Libero.__new__(Libero)
    win = "SUCCESS (exit=success, 99.0s)\nreward: 1.0000  success=True\n"
    enospc = ("2026-11-17 10:19:53,436 [WARNING] gap.runtime.warmup: [warmup] curobo.plan_to_grasp_poses failed "
              "after 1.44 s: ToolRemoteError: : PlanningFailed: plan_to_grasp_poses failed: [Errno 28] No space "
              "left on device\n")
    logging_err = "--- Logging error ---\nOSError: [Errno 28] No space left on device\n"
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for i, log in enumerate((BOOT + STARTED + enospc + win, BOOT + STARTED + logging_err)):
            d = _ep(t, f"eplibero_object_all_variance:9:{10 + i}", log)
            st, reason, wait = ad.classify(d)
            assert st == "retry" and "disk full" in reason and wait == 600, (st, reason, wait)
        dg = S.diagnose(S.load_episode(t / "eplibero_object_all_variance:9:10"))
        assert dg["invalid"] and "disk full" in dg["cause"], dg["cause"]


def test_log_survives_a_full_disk():
    """selflearn.log() must not crash the loop when the disk refuses the write (an ENOSPC inside log() would kill
    the loop before the disk-full hold could run): the line goes to a local file."""
    import builtins
    import selflearn
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        run = t / "sr_t0" / "run"
        run.mkdir(parents=True)
        real_open = builtins.open

        def full(f, *a, **k):
            if str(f).endswith("loop.log"):
                raise OSError(28, "No space left on device")
            return real_open(f, *a, **k)
        old = os.environ.get("GAP_ALPHA_TMP")
        os.environ["GAP_ALPHA_TMP"] = str(t / "local")
        builtins.open = full
        try:
            selflearn.log(run, "rehearsal/ep:0:1 disk full (infrastructure); holding new submissions 10 min")
        finally:
            builtins.open = real_open
            os.environ.pop("GAP_ALPHA_TMP") if old is None else os.environ.__setitem__("GAP_ALPHA_TMP", old)
            selflearn._nas_full_at = None  # log() marked the disk full (module state): not for later tests
        fb = (t / "local" / "loop_log_fallback_sr_t0_run.log").read_text()
        assert "holding new submissions" in fb and "loop.log write failed" in fb
        assert selflearn.DISK_FULL in "disk full (infrastructure)"


def test_run_episode_rc137_at_limit_is_timeout():
    """The shell rule: 137 counts as a timeout only once the time limit has passed."""
    sb = (HERE / "jobs" / "episode_libero.sh").read_text()
    rule = sb[sb.index("TIMED_OUT=0"):sb.index('grep -q \'^reward:\'')]
    for rc, t0, t1, want in [(124, 0, 10, "1"), (137, 0, 4900, "1"), (137, 0, 100, "0"), (1, 0, 9999, "0")]:
        out = subprocess.run(["bash", "-c", f"RC={rc}; T0={t0}; T1={t1}; EP_TIMEOUT_S=4800\n{rule}\necho $TIMED_OUT"],
                             capture_output=True, text=True).stdout.strip()
        assert out == want, (rc, t1, out)


if __name__ == "__main__":
    test_classify_and_diagnose()
    test_cuda_oom_and_vlm_outage_are_infrastructure()
    test_disk_full_holds_and_is_invalid()
    test_log_survives_a_full_disk()
    test_run_episode_rc137_at_limit_is_timeout()
    print("ok")
