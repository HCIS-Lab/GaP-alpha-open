"""RoboDojo insert_tubes (Isaac Sim) adapter.

Belief space B: RoboDojo ships 55 fixed layouts. Layouts 5-24 are held out as the test set and are never
rehearsed; the default pool is the other 35 (0-4 and 25-54).
Because B is finite, "fresh instances" are drawn without replacement from this pool; a
request for more than the pool holds is reported as a shortfall (protocol.sample_instances).
Cycle time = official actions used (the 500-action budget is RoboDojo's time limit).
Episodes: jobs/episode_robodojo.sh (GAP_ROBODOJO_TASK, default insert_tubes; the feedback analysis in
analyze.py reads insert_tubes' tubes and rack, so another task needs its own analysis).
"""
from __future__ import annotations

import os
from pathlib import Path

import analyze as A

HERE = Path(__file__).resolve().parent.parent
TEST_LAYOUTS = set(range(5, 25))


class RoboDojoTubes:
    name = "robodojo_tubes"
    unit = "actions"
    per = 100.0          # throughput reported as successes per 100 actions
    cycle_quantum = 1.0  # one official action (protocol.cycle_check)
    default_pool = "0-4,25-54"
    evidence_dirname = "layout"   # evidence() writes ws/evidence/layout<k>/ (update._evidence)

    def pool(self, spec: str | None) -> list[int]:
        from adapters import parse_ranges
        p = parse_ranges(spec or self.default_pool)
        leak = sorted(set(p) & TEST_LAYOUTS)
        if leak:
            raise SystemExit(f"pool contains held-out test layouts {leak}")
        return p

    # skill registry for this platform's codegen and static checks (update.configure): robotwin-skills/ in this
    # repo, which offers only the tools the ARX-X5 bridge can run (no Franka-configured curobo bundle)
    skills = Path(os.environ.get("GAP_ROBODOJO_SKILLS_PATH") or HERE.parent / "robotwin-skills")

    def episode_argv(self, graph: Path, inst: int, out: Path) -> list[str]:
        """One episode as a local job (launcher.py): jobs/episode_robodojo.sh <graph> <layout> <out>."""
        return ["bash", str(HERE / "jobs" / "episode_robodojo.sh"), str(graph), str(inst), str(out)]

    def batch_size(self) -> int:
        """Episodes per job (GAP_ALPHA_BATCH, default 1 = one episode_robodojo.sh job per episode)."""
        return max(1, int(os.environ.get("GAP_ALPHA_BATCH", "1") or 1))

    def batch_argv(self, items: list, manifest: Path) -> list[str]:
        """One jobs/batch.sh job for several episodes ("graph layout out" per manifest line) on one GPU, run
        GAP_ALPHA_SLOTS (default 1) at a time, each with episode_robodojo.sh's own timeout and DONE file; with
        GAP_SHARED_TOOLS=1 they share one sam3 + grounding-dino server."""
        slots = max(1, int(os.environ.get("GAP_ALPHA_SLOTS", "1") or 1))
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text("".join(f"{g}\t{i}\t{o}\n" for g, i, o in items))
        return ["bash", str(HERE / "jobs" / "batch.sh"), str(HERE / "jobs" / "episode_robodojo.sh"),
                str(manifest), str(slots)]

    @staticmethod
    def _log(ep: Path) -> str:
        f = ep / "gap_run.log"
        return f.read_text(errors="replace") if f.exists() else ""

    def classify(self, ep: Path) -> tuple[str, str, int]:
        t = self._log(ep)
        if "session limit" in t.lower() or "usage limit" in t.lower():
            return "retry", "VLM session limit", 1800
        if A.SHARED_LOST_MARK in t:  # the batch job's shared sam3 / grounding-dino server was lost while this
            # episode was attached (jobs/batch.sh, GAP_SHARED_TOOLS=1): the job's infrastructure, decided
            # on the event (also when the episode still scored), before the reward check
            return "retry", "shared tool server lost (infrastructure)", 0
        if A.CUDA_OOM.search(t):  # a tool ran out of GPU memory (several episodes share one card in a batch job):
            # the job's packing, not the graph; decided on the event, like the LIBERO adapter (snapshots.cuda_oom)
            return "retry", "CUDA out of memory (infrastructure)", 0
        if A.VLM_DOWN_MARK in t:  # a VLM request found the backend down after all its retries (the claude CLI
            # did not start, e.g. a slow or hung file system): infrastructure, decided on the event like the LIBERO
            # adapter (snapshots.vlm_unavailable), so a rerun does not bias the score
            return "retry", "VLM backend unavailable (infrastructure)", 0
        # episode_robodojo.sh: `gap run` exited with no reward line and NOT by the episode timeout
        # (Isaac crash, server death, OOM, import error, ...): an infrastructure loss, rerun it
        m = next((line for line in t.splitlines() if line.startswith(A.NO_RESULT_MARK)), None)
        if m is not None:
            return "retry", m.strip()[:120] + " (infra)", 0
        if "killed by episode timeout" in t and "robotwin.save_video:" in t:  # logs from before the rc check
            return "retry", "crash after the graph lost the reward (infra)", 0
        if not any(line.startswith("reward:") for line in t.splitlines()):
            return "retry", "no result (job died)", 0
        return "ok", "", 0

    def analyze(self, rdir: Path, title: str, iteration: int, graph: Path | None = None, cycle: str = "control"):
        if cycle != "control":
            raise ValueError("robodojo_tubes counts official actions; only --cycle-time control applies")
        return A.analyze(rdir, title=title, iteration=iteration, graph=graph)

    def evidence(self, ws: Path, rdir: Path, diags: list[dict]) -> None:
        import update as U
        U._evidence(ws, rdir, diags)
