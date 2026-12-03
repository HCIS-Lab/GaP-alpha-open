"""LIBERO / VAB (variational-automation-benchmark) adapter, single- or multi-task.

Belief space B (paper §2 / App. E.1 "scene variational sampling"), two modes (selflearn.py
--belief):

baked (default; runs started before the option): a VAB task ships a list of baked initial
scenes; `gap run --seed s` resets to init (s - 1) % n_inits, so the seeds 1..n_inits
enumerate the task's scenes exactly once (seeds above n_inits repeat them).  B = (configured
task ids) x (seeds 1..n_inits), minus the held-out test seeds, which are never rehearsed
(they are excluded by init index, so an aliasing seed such as n_inits + 1 cannot leak a
test scene either).  pool() lists it; with 50 inits B holds 40 scenes per (suite, task),
so the "fresh" instances of later iterations (paper §4.2) repeat earlier ones.

fresh: a seed >= FRESH_MIN (100_000) makes `gap run` sample a new scene of the suite's
variation axes, deterministic per (suite, task, seed) (gap/envs/vab_fresh.py, paper §5.1:
X-Y 20x20 cm, basket swap, permutation, mixed all; Minkowski-sum singulation).
draw(loop_seed, it, role, n) gives every iteration and role its own seed block above
TRAIN_BASE (1_000_000), with the suite and task of each instance drawn uniformly from the
configured ones, so no instance is ever rehearsed twice; test_set(n) is the held-out
TEST_BASE + 1..n block (100_001.., stratified over the suites), and is_test() tells the
two apart by range.

Instance ids (episode dirs are named ep<instance>, so ids never contain "/"):
  - baked mode, one suite and one task configured: the int seed (like RoboDojo's layout ids);
  - otherwise (and always in fresh mode) the string "<suite>:<task_id>:<seed>".

Configuration (environment variables, read when the adapter is created):
  GAP_ALPHA_LIBERO_SUITE       VAB suite name(s), comma separated
                               (default libero_object_all_variance)
  GAP_ALPHA_LIBERO_TASKS       task ids, ranges allowed, e.g. "0" or "0-9" (default 0)
  GAP_ALPHA_LIBERO_INITS       n_inits override; default read from the suite's task YAMLs
                               ("n_inits:" metadata, else the length of "inits:"), else 50
  GAP_ALPHA_LIBERO_TEST_SEEDS  held-out test seeds (by init index), default "41-50"
                               (the last 10 of 50 baked scenes); "" = none held out.
                               Baked mode only: fresh test seeds are TEST_BASE < s < TRAIN_BASE
  GAP_ALPHA_BATCH              episodes per job (default 1); > 1 runs them through jobs/batch.sh
  GAP_ALPHA_SLOTS              episodes a batch job runs at once on its GPU (default 1)
  GAP_SHARED_TOOLS             1 = jobs/batch.sh starts one sam3 + one grounding-dino server per job,
                               shared by the job's episodes (default off; README §0)
  GAP_VAB_ROOT                 VAB checkout (default this repo's third_party/
                               Variational-Automation-Benchmark submodule)
`--pool SPEC` of selflearn.py overrides the seeds of the baked pool (still minus the test seeds).

Rehearsal of one instance: gap_alpha/jobs/episode_libero.sh <graph> <suite>/<task> <seed> <out>,
which runs `gap run --sim <suite>/<task> --seed <seed>` with $GAP_REHEARSAL_TIMELINE =
<out>/rehearsal.jsonl and stdout in <out>/gap_run.log.
Analysis: gap_alpha/snapshots.py.  Cycle time = control time of the episode in seconds
(control steps / control frequency), unit "s", throughput per hour (per = 3600).
"""
from __future__ import annotations

import os
import random
import re
import sys
from pathlib import Path

import snapshots as S

HERE = Path(__file__).resolve().parent.parent          # gap_alpha/
EPISODE = HERE / "jobs" / "episode_libero.sh"
DEFAULT_INITS = 50


def _vab_root() -> Path:
    env = os.environ.get("GAP_VAB_ROOT")
    if env:
        return Path(env)
    return HERE.parent / "third_party" / "Variational-Automation-Benchmark"


def suite_inits(suite: str) -> int:
    """Number of baked inits of a suite's tasks (the minimum over its YAMLs)."""
    if os.environ.get("GAP_ALPHA_LIBERO_INITS"):
        return int(os.environ["GAP_ALPHA_LIBERO_INITS"])
    d = _vab_root() / "tasks" / suite
    counts = []
    for f in sorted(d.glob("*.yaml")) if d.is_dir() else []:
        t = f.read_text(errors="replace")
        m = re.search(r"n_inits:\s*(\d+)", t)
        if m:
            counts.append(int(m.group(1)))
            continue
        m = re.search(r"^inits:\s*\n((?:[ \t]+.*\n|\s*\n)*)", t, re.M)
        if m:
            counts.append(len(re.findall(r"^\s{0,4}- ", m.group(1), re.M)))
    counts = [c for c in counts if c > 0]
    return min(counts) if counts else DEFAULT_INITS


def _fresh():
    """gap.envs.vab_fresh (pure python: seed ranges and the scene sampler)."""
    try:
        from gap.envs import vab_fresh
    except ImportError:  # env.sh puts the repo root on PYTHONPATH; do it here otherwise
        sys.path.insert(0, str(HERE.parent))
        from gap.envs import vab_fresh
    return vab_fresh


class Libero:
    name = "libero"
    unit = "s"
    per = 3600.0        # throughput reported as successes per hour of control time
    cycle_quantum = 0.05  # one control step at 20 Hz: the resolution of the control time (protocol.cycle_check)
    cycle_quantum_exec = 1.0  # execution time (control + compute, s): wall-clock noise is far above one step
    evidence_dirname = "env"   # evidence() writes ws/evidence/env<instance>/
    # skill registry for the Graph Update agent's static type check (update.py): the full open-robot-skills
    # checkout (update.SKILLS: $GAP_SKILLS_PATH, else <workspace>/open-robot-skills); the interpreter and
    # PYTHONPATH come from the machine's env.sh (update.ENV_SCRIPT)

    def __init__(self) -> None:
        from adapters import parse_ranges
        self.suites = [s.strip() for s in os.environ.get("GAP_ALPHA_LIBERO_SUITE", "libero_object_all_variance").split(",") if s.strip()]
        self.tasks = parse_ranges(os.environ.get("GAP_ALPHA_LIBERO_TASKS", "0"))
        self.test_seeds = set(parse_ranges(os.environ.get("GAP_ALPHA_LIBERO_TEST_SEEDS", "41-50")))
        self.n_inits = {s: suite_inits(s) for s in self.suites}
        self.single = len(self.suites) == 1 and len(self.tasks) == 1

    # ------------------------------------------------------------ instances
    def _test_index(self, suite: str) -> set[int]:
        n = self.n_inits[suite]
        return {(s - 1) % n for s in self.test_seeds}

    def split(self, inst) -> tuple[str, int, int]:
        """instance id -> (suite, task_id, seed)."""
        if isinstance(inst, int) or (isinstance(inst, str) and inst.isdigit()):
            return self.suites[0], self.tasks[0], int(inst)
        suite, task, seed = str(inst).split(":")
        return suite, int(task), int(seed)

    def is_test(self, inst) -> bool:
        suite, _, seed = self.split(inst)
        F = _fresh() if seed >= 100_000 else None  # 100_000 == vab_fresh.FRESH_MIN
        if F is not None and F.is_fresh(seed):
            # a fresh seed is a test scene by range, never by init index: (1_000_041 - 1) % 50 = 40
            return F.is_test_seed(seed)
        return (seed - 1) % self.n_inits.get(suite, DEFAULT_INITS) in self._test_index(suite)

    # fresh belief space: seed blocks per (loop seed, iteration, role); see the module doc
    ROLE_OFFSET = {"rehearsal": 0, "accept": 5_000}
    ITER_STRIDE = 10_000

    def draw(self, loop_seed: int, it: int, role: str, n: int) -> list[str]:
        """n fresh instances "<suite>:<task>:<seed>" for iteration `it` and `role` (rehearsal | accept).

        seed = TRAIN_BASE * (1 + loop_seed) + it * 10_000 + {rehearsal: 0, accept: 5_000} + j, so the
        blocks of different iterations, roles and loop seeds never share a seed (n < 5_000,
        it < 100); suite and task of instance j are uniform over the configured ones, drawn with
        Random("loop_seed:it:role:j") (no bookkeeping: the same call returns the same list)."""
        F = _fresh()
        if role not in self.ROLE_OFFSET:
            raise ValueError(f"role must be one of {sorted(self.ROLE_OFFSET)}, not {role!r}")
        if not (0 <= n <= self.ROLE_OFFSET["accept"] and 0 <= it < F.TRAIN_BASE // self.ITER_STRIDE
                and loop_seed >= 0):
            raise ValueError(f"fresh draw out of range: loop_seed {loop_seed} (>= 0), it {it} (< 100), n {n} (<= 5000)")
        base = F.TRAIN_BASE * (1 + loop_seed) + it * self.ITER_STRIDE + self.ROLE_OFFSET[role]
        out = []
        for j in range(n):
            rng = random.Random(f"{loop_seed}:{it}:{role}:{j}")
            suite = self.suites[rng.randrange(len(self.suites))]
            task = self.tasks[rng.randrange(len(self.tasks))]
            out.append(f"{suite}:{task}:{base + j}")
        return out

    def fresh_unsupported(self) -> list[str]:
        """The configured suites whose fresh seeds would fall back to a baked init."""
        F = _fresh()
        return [s for s in self.suites if not F.supported(s)]

    def test_set(self, n: int = 100, task: int | None = None) -> list[str]:
        """The held-out fresh test instances: seeds TEST_BASE + 1..n, stratified over the configured
        suites (instance k on suite k mod S: 25 per suite for n = 100 and the 4 variance suites),
        all on `task` (default the first configured task id, 0 by default)."""
        F = _fresh()
        if not 0 < n < F.TRAIN_BASE - F.TEST_BASE:
            raise ValueError(f"test set size {n} out of range")
        t = self.tasks[0] if task is None else int(task)
        return [f"{self.suites[k % len(self.suites)]}:{t}:{F.TEST_BASE + 1 + k}" for k in range(n)]

    def pool(self, spec: str | None) -> list:
        from adapters import parse_ranges
        out: list = []
        for suite in self.suites:
            n = self.n_inits[suite]
            seeds = parse_ranges(spec) if spec else list(range(1, n + 1))
            test = self._test_index(suite)
            leak = sorted(s for s in seeds if (s - 1) % n in test)
            if spec and leak:
                raise SystemExit(f"pool contains held-out test seeds {leak} of {suite}")
            seen: set[int] = set()
            for s in seeds:  # one instance per baked scene: seeds that alias an earlier one add nothing
                k = (s - 1) % n
                if k in test or k in seen:
                    continue
                seen.add(k)
                for t in self.tasks:
                    out.append(s if self.single else f"{suite}:{t}:{s}")
        if not out:
            raise SystemExit(f"empty belief-space pool: the held-out test seeds {sorted(self.test_seeds)} cover every "
                             f"baked init of {self.suites} ({self.n_inits}); set GAP_ALPHA_LIBERO_TEST_SEEDS")
        return out

    # ------------------------------------------------------------ rehearsal
    def episode_argv(self, graph: Path, inst, out: Path) -> list[str]:
        """One episode as a local job (launcher.py): jobs/episode_libero.sh <graph> <suite>/<task> <seed> <out>."""
        suite, task, seed = self.split(inst)
        return ["bash", str(EPISODE), str(graph), f"{suite}/{task}", str(seed), str(out)]

    # ------------------------------------------------------------ batch rehearsal (selflearn.rehearse)
    def batch_size(self) -> int:
        """Episodes per job (GAP_ALPHA_BATCH, default 1 = one job per episode)."""
        return max(1, int(os.environ.get("GAP_ALPHA_BATCH", "1") or 1))

    def batch_argv(self, items: list, manifest: Path) -> list[str]:
        """One job (jobs/batch.sh) for several episodes on one GPU: a manifest line per episode (graph,
        suite/task, seed, out dir), run GAP_ALPHA_SLOTS (default 1) at a time, each with episode_libero.sh's own
        timeout, DONE file and rehearsal recording."""
        slots = max(1, int(os.environ.get("GAP_ALPHA_SLOTS", "1") or 1))
        manifest.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for graph, inst, out in items:
            suite, task, seed = self.split(inst)
            lines.append(f"{graph}\t{suite}/{task}\t{seed}\t{out}")
        manifest.write_text("\n".join(lines) + "\n")
        return ["bash", str(HERE / "jobs" / "batch.sh"), str(EPISODE), str(manifest), str(slots)]

    @staticmethod
    def _log(ep: Path) -> str:
        f = ep / "gap_run.log"
        return f.read_text(errors="replace") if f.exists() else ""

    def classify(self, ep: Path) -> tuple[str, str, int]:
        t = self._log(ep)
        low = t.lower()
        if "session limit" in low or "usage limit" in low:
            return "retry", "VLM session limit", 1800
        if S.disk_full(t):  # the disk returned ENOSPC (snapshots.disk_full), before the reward check: a full
            # disk often loses the reward line too. A global condition, so hold new submissions 10 min like
            # an account limit (not counted as a try; selflearn exits for a rerun after MAX_LIMIT_HOLDS
            # consecutive holds without a good episode)
            return "retry", "disk full (infrastructure)", 600
        if S.shared_lost(t):  # the job's shared sam3 / grounding-dino server was lost (snapshots.shared_lost),
            # before the reward check: a marked episode often dies without a reward line, and must not use a
            # regular "no result" try for it
            return "retry", "shared tool server lost (infrastructure)", 0
        reward = [line for line in t.splitlines() if line.startswith("reward:")]
        if not reward:
            # no reward line: the job or `gap run` died (crash, OOM, killed job) -> infrastructure, rerun
            return "retry", "no result (job died)", 0
        # A reward line is a result, including jobs/episode_libero.sh's synthetic
        # "reward: 0.0000  success=False  (killed by episode timeout)": a graph that hangs is a
        # valid FAILED episode (snapshots scores it 0), not a retry - unless the timeout hit before
        # the graph's first node ran (a tool server stuck loading models): infrastructure, rerun.
        if S.startup_hang(t):
            return "retry", "timed out before the graph started (infrastructure)", 0
        if S.vlm_unavailable(t):
            return "retry", "VLM backend unavailable (infrastructure)", 0
        if S.cuda_oom(t):  # a co-runner or another user's process on the same GPU (snapshots.cuda_oom)
            return "retry", "CUDA out of memory on a shared GPU (infrastructure)", 0
        if self._fresh_not_applied(ep, t):
            return "retry", "fresh scene was not applied (fell back to a baked init)", 0
        return "ok", "", 0

    # gap/envs/loader.py VABHandle._reset_fresh: the stdout marker of an applied fresh scene and
    # the stderr warning of a fallback to the baked init (seed - 1) % n_inits
    FRESH_MARK = re.compile(r"^fresh VAB scene: \S+ seed (\d+)\s*$", re.M)
    FRESH_FALLBACK = "warning: fresh VAB scene for "
    _HEADER_SEED = re.compile(r"^host=\S+ .*\bseed=(\d+)\s*$", re.M)  # episode_libero.sh's first line

    def _episode_seed(self, ep: Path, log: str) -> int | None:
        """The episode's seed: episode_libero.sh's "host=... seed=N" line, else the ep<instance> dir name."""
        m = self._HEADER_SEED.search(log)
        if m:
            return int(m.group(1))
        name = Path(ep).name
        try:
            return self.split(name[2:])[2] if name.startswith("ep") else None
        except (ValueError, IndexError):
            return None

    def _fresh_not_applied(self, ep: Path, log: str) -> bool:
        """A fresh seed (>= FRESH_MIN) whose episode ran a baked init instead: the loader logged its
        fallback warning, or the graph ran to a result without the "fresh VAB scene: ... seed N"
        marker. Such an episode is a repeated (possibly held-out) baked scene scored as a fresh
        instance, so it is retried, never scored. The marker goes to block-buffered stdout and
        is lost when the episode timeout kills `gap run`, so a timed-out episode is judged by the
        (unbuffered stderr) warning alone."""
        seed = self._episode_seed(ep, log)
        if seed is None or seed < 100_000:  # 100_000 == vab_fresh.FRESH_MIN
            return False
        if self.FRESH_FALLBACK in log:
            return True
        if S.GRAPH_STARTED not in log or S.TIMEOUT_MARK in log:
            return False
        return str(seed) not in self.FRESH_MARK.findall(log)

    def analyze(self, rdir: Path, title: str, iteration: int, graph: Path | None = None, cycle: str = "control"):
        return S.analyze(rdir, title=title, iteration=iteration, graph=graph, cycle=cycle)

    def evidence(self, ws: Path, rdir: Path, diags: list[dict]) -> None:
        """--evidence full: per environment, every node run's pre/post difference and the run log tail."""
        for d in diags:
            out = ws / "evidence" / f"env{d['instance']}"
            out.mkdir(parents=True, exist_ok=True)
            L = [f"# env {d['instance']}: reward {d['reward']} - {d['cause']}", f"control time {d['control_s']} s", ""]
            if d["first"]:
                L += ["Initial state:"] + [f"  {x}" for x in S.state_text(d["first"])] + [""]
            for r in d["runs"]:
                dd = r["diff"] or {}
                line = f"- `{r['node']}` {r['status']}" + (f" {dd['t_sim']:.2f} s control" if dd.get("t_sim") is not None else "")
                line += ": " + (S.diff_text(dd) if dd else "-")
                if r.get("error"):
                    line += f"\n    ERROR: {r['error']}"
                L.append(line)
            (out / "trace.md").write_text("\n".join(L) + "\n")
            log = rdir / d["id"] / "gap_run.log"
            if log.exists():
                (out / "gap_run_tail.log").write_text("\n".join(log.read_text(errors="replace").splitlines()[-150:]) + "\n")
