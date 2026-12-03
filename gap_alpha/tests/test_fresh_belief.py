"""Simulator-free tests of the fresh LIBERO/VAB belief space (paper §4.2 "100 fresh task
instances", §5.1 variation axes): gap/envs/vab_fresh.py, the VABHandle.reset branch of
gap/envs/loader.py, and draw / test_set / is_test of gap_alpha/adapters/libero.py.

    source gap_alpha/env.sh; $GAP_PY gap_alpha/tests/test_fresh_belief.py
"""
from __future__ import annotations

import functools
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
_UP = HERE.parent / "third_party"  # the submodules env.example.sh points at
os.environ.setdefault("GAP_VAB_ROOT", str(_UP / "Variational-Automation-Benchmark"))
os.environ.setdefault("GAP_LIBERO_PRO_ROOT", str(_UP / "LIBERO-PRO"))

if not (Path(os.environ["GAP_VAB_ROOT"]) / "tasks").is_dir():  # the submodule is not checked out
    import pytest
    pytest.skip(f"no VAB checkout at {os.environ['GAP_VAB_ROOT']} (git submodule update --init, or set GAP_VAB_ROOT)",
                allow_module_level=True)

from gap.envs import loader as L  # noqa: E402
from gap.envs import vab_fresh as F  # noqa: E402

SUITES = ["libero_object_target_pos_var20x20", "libero_object_target_basket_swap_variance",
          "libero_object_target_permutation_variance", "libero_object_all_variance"]
STEMS = list(L._CLASSIC_LIBERO_OBJECT_TASK_ORDER)
EPS = 1e-6


@functools.lru_cache(maxsize=None)
def _yaml(suite, stem):
    return F._load_yaml(L._VAB_ROOT / "tasks" / suite / f"{stem}.yaml")


def _adapter(**env):
    from adapters.libero import Libero
    keys = ("GAP_ALPHA_LIBERO_SUITE", "GAP_ALPHA_LIBERO_TASKS", "GAP_ALPHA_LIBERO_INITS", "GAP_ALPHA_LIBERO_TEST_SEEDS")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update({"GAP_ALPHA_LIBERO_SUITE": ",".join(SUITES), "GAP_ALPHA_LIBERO_TASKS": "0",
                       "GAP_ALPHA_LIBERO_INITS": "50", "GAP_ALPHA_LIBERO_TEST_SEEDS": "41-50", **env})
    try:
        return Libero()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ------------------------------------------------------------------ vab_fresh.scene
def test_scene_deterministic_distinct_singulated():
    for suite in SUITES:
        for stem in (STEMS[0], STEMS[5]):
            seeds = range(F.TRAIN_BASE + 1, F.TRAIN_BASE + (1001 if suite == SUITES[-1] and stem == STEMS[0] else 201))
            P = [F.scene(suite, stem, s) for s in seeds]
            keys = {tuple(round(v, 4) for o in sorted(p) for v in p[o][:2]) for p in P}
            assert len(keys) == len(P), (suite, stem, len(keys), len(P))
            assert F.scene(suite, stem, seeds[0]) == P[0] and F.scene(suite, stem, seeds[0] + 1) != P[0]
            for p in P:
                gb, gi = F.clearance(suite, stem, p)
                assert gb >= F.BASKET_MARGIN and gi >= F.MARGIN, (suite, stem, gb, gi)


def test_scene_objects_and_settled_pose():
    """Every (suite, task): the YAML's objects, z + quat of the settled suite (upright, on the table)."""
    for suite in SUITES:
        for stem in STEMS:
            p = F.scene(suite, stem, F.TEST_BASE + 1)
            assert list(p) == [o["id"] for o in _yaml(suite, stem)["objects"]], (suite, stem)
            settled = _yaml(F.SETTLED_SUITE, stem)["inits"][0]
            for o, v in p.items():
                assert len(v) == 7 and v[2:] == settled[o][2:], (suite, stem, o)
            assert F._model(suite, stem)["target"] == _yaml(suite, stem)["success"]["args"]["obj"]


def _slot_of(M, xy, half):
    """The slot whose centre is within `half` of xy (box distance), else None."""
    for r, c in M["centre"].items():
        if abs(xy[0] - c[0]) <= half + EPS and abs(xy[1] - c[1]) <= half + EPS:
            return r
    return None


def test_scene_axes_match_baked_suites():
    """The per-suite variation of brief/§5.1: which object moves where, and how far."""
    for stem in (STEMS[0], STEMS[1], STEMS[7]):
        for seed in range(F.TRAIN_BASE + 1, F.TRAIN_BASE + 101):
            for suite in SUITES:
                M, p = F._model(suite, stem), F.scene(suite, stem, seed)
                tgt, C = M["target"], M["centre"]
                others = [o for o in p if o not in (tgt, "basket")]
                d = {o: (abs(p[o][0] - C[M["home"][o]][0]), abs(p[o][1] - C[M["home"][o]][1])) for o in p}
                if F.kind(suite) == "pos_var":
                    assert max(d[tgt]) <= F.WINDOW + EPS and max(d["basket"]) <= F.BIN_JITTER["basket"] + EPS
                    assert all(max(d[o]) <= F.SLOT_JITTER + EPS for o in others)
                elif F.kind(suite) == "basket_swap":
                    b = tuple(_yaml(suite, stem)["inits"][0]["basket"][:2])
                    assert tuple(p["basket"][:2]) == b and _slot_of(M, p[tgt], F.BIN_JITTER["item"]) == F.BIN
                    assert all(max(d[o]) <= F.SLOT_JITTER + EPS for o in others)
                elif F.kind(suite) == "permutation":
                    assert max(d["basket"]) <= F.BIN_JITTER["basket"] + EPS
                    slots = [_slot_of(M, p[o], F.SLOT_JITTER) for o in [tgt] + others]
                    assert None not in slots and len(set(slots)) == 6 and F.BIN not in slots, slots
                else:  # all_variance
                    assert _slot_of(M, p[tgt], F.BIN_JITTER["item"]) == F.BIN
                    movers = ["basket"] + others
                    slots = [_slot_of(M, p[o], F.SLOT_JITTER) for o in movers]
                    win = [o for o, s in zip(movers, slots) if s is None]
                    assert len(win) <= 1, win  # the one on the target slot may leave the +-1 cm box
                    w = win[0] if win else movers[slots.index(F.TARGET_SLOT)]
                    c = C[F.TARGET_SLOT]
                    assert max(abs(p[w][0] - c[0]), abs(p[w][1] - c[1])) <= F.WINDOW + EPS
                    assert sorted([s for s in slots if s] + ([F.TARGET_SLOT] if win else [])) == \
                        sorted(r for r in C if r != F.BIN)


def test_scene_permutations_cover_all_slots_uniformly():
    M = F._model(SUITES[2], STEMS[0])
    cnt = Counter(_slot_of(M, F.scene(SUITES[2], STEMS[0], s)[M["target"]], F.SLOT_JITTER)
                  for s in range(F.TRAIN_BASE, F.TRAIN_BASE + 1200))
    assert len(cnt) == 6 and min(cnt.values()) > 150, cnt  # 200 expected per slot


def _slot_positions(M, scenes) -> dict:
    """xy (n, 2) of the object on each 5x5 cm slot, per scene: the slot's own object in pos_var /
    basket_swap; else the nearest object to the BDDL slot centre (basket excluded in permutation,
    the target, which sits on the bin, in all_variance). Same rule for baked and fresh scenes."""
    k, B = M["kind"], M["bddl_centre"]
    occupant = {r: o for o, r in M["home"].items()}
    regs = [r for r in B if r.startswith("other_object_region") or (k == "permutation" and r == F.TARGET_SLOT)]
    skip = {"basket"} if k == "permutation" else {M["target"]}
    out = {}
    for r in regs:
        c = np.array(B[r])
        if k in ("pos_var", "basket_swap"):
            out[r] = np.array([p[occupant[r]][:2] for p in scenes])
        else:
            out[r] = np.array([min((np.array(p[o][:2]) for o in p if o not in skip),
                                   key=lambda q: float(np.abs(q - c).max())) for p in scenes])
    return out


# The one slot whose fresh median is > 0.5 cm off the baked one: the baked basket_swap task 5 keeps
# chocolate_pudding fixed on its slot centre, 0.1 cm into the pinned basket's footprint; the sampler
# (BASKET_MARGIN = 0) keeps it off the basket, which moves the fresh median 0.58 cm in x.
SLOT_TOL = {("libero_object_target_basket_swap_variance", 5, "other_object_region_3"): 0.007}


def test_scene_slot_positions_match_baked():
    """Review finding 1: per (suite, task, slot) the fresh slot occupants sit where the baked ones do
    (median within 0.5 cm). In the 5 tasks with other_object_region_0 at (0.05, -0.10) the
    pos_var / basket_swap / all_variance baked scenes put the other_object_region_2 occupant
    (+1.7, -3.4) cm from its BDDL centre; the BDDL centre missed it by 3.8 cm. A slot the baked
    generator pushes its occupant off (< 75% of baked positions within 1.2 cm of their median:
    the other_object_region_2 slot under the window, review finding 2) is compared on its baked
    cluster instead: >= 35% of the baked positions lie within 1.2 cm of the fresh median and their
    median is within 0.5 cm of it."""
    shifted = set()
    for t, stem in enumerate(STEMS):
        for suite in SUITES:
            M = F._model(suite, stem)
            if M["centre"]["other_object_region_2"] != M["bddl_centre"]["other_object_region_2"]:
                shifted.add((F.kind(suite), t))
            baked = _slot_positions(M, _yaml(suite, stem)["inits"])
            fresh = _slot_positions(M, [F.scene(suite, stem, F.TRAIN_BASE + i) for i in range(200)])
            for r, P in baked.items():
                tol = SLOT_TOL.get((suite, t, r), 0.005)
                mb, mf = np.median(P, 0), np.median(fresh[r], 0)
                if (np.abs(P - mb).max(1) <= 0.012).mean() >= 0.75:
                    err = float(np.hypot(*(mf - mb)))
                else:
                    near = np.abs(P - mf).max(1) <= 0.012
                    assert near.mean() >= 0.35, (suite, t, r, near.mean())
                    err = float(np.hypot(*(np.median(P[near], 0) - mf)))
                assert err < tol, (suite, t, r, round(err * 100, 2), mb.tolist(), mf.tolist())
    layout_a = {t for t, s in enumerate(STEMS)
                if F._model(SUITES[2], s)["bddl_centre"]["other_object_region_0"] == (0.05, -0.1)}
    assert len(layout_a) == 5 and shifted == {(k, t) for k in ("pos_var", "basket_swap", "all_variance")
                                              for t in layout_a}, (layout_a, sorted(shifted))


def test_all_variance_basket_slots_match_baked():
    """Review finding 1: the all_variance basket is permuted uniformly over the 6 non-bin slots, as
    in the baked scenes (it was on other_object_region_0 / _2 in ~8% of the fresh scenes of the 5
    tasks above instead of the baked 26-40%, and on the window / other_object_region_2 of the other
    5 in ~22% instead of 1/3). Per task, the TV distance of the fresh slot distribution (600 scenes)
    from the baked one (50 inits) stays < 0.22: 50 multinomial draws from a uniform 6-slot
    distribution are already 0.12 (median) / 0.20 (95th percentile) away from it, so the 0.15 of
    the review is inside the baked sample's own noise; before the fix 7 of the 10 tasks were at
    0.19-0.32. And every fresh slot holds 12-22% of the baskets (1/6 expected)."""
    suite = SUITES[3]
    for t, stem in enumerate(STEMS):
        M = F._model(suite, stem)
        B = M["bddl_centre"]
        slots = [r for r in B if r != F.BIN]

        def slot(p):
            return min(slots, key=lambda r: (p[0] - B[r][0]) ** 2 + (p[1] - B[r][1]) ** 2)
        inits = _yaml(suite, stem)["inits"]
        baked = Counter(slot(b["basket"]) for b in inits)
        fresh = Counter(slot(F.scene(suite, stem, F.TRAIN_BASE + i)["basket"]) for i in range(600))
        tv = sum(abs(baked[r] / len(inits) - fresh[r] / 600) for r in slots) / 2
        assert tv < 0.22, (t, round(tv, 3), dict(baked), dict(fresh))
        assert all(0.12 <= fresh[r] / 600 <= 0.22 for r in slots), (t, dict(fresh))


def test_supported():
    for suite in SUITES:
        assert F.supported(suite) and F.supported(suite, [STEMS[0]])
    for suite in ("libero_object_packing", "permutation_packing", "libero_10", "libero_object_crate_washing_xyz"):
        assert not F.supported(suite), suite
    assert not F.supported(SUITES[0], ["no_such_task"])


def test_scene_rejects_unknown_suite():
    try:
        F.scene("libero_10", STEMS[0], F.TRAIN_BASE)
        raise AssertionError("no error")
    except ValueError:
        pass


# ------------------------------------------------------------------ loader.VABHandle.reset
class _Sim:
    def __init__(self):
        self.qpos, self.forwards = {}, 0
        self.data = SimpleNamespace(set_joint_qpos=lambda j, q: self.qpos.__setitem__(j, list(q)))

    def forward(self):
        self.forwards += 1


class _Raw:
    def __init__(self, ids):
        self.sim = _Sim()
        self._obj_joint_name = {o: f"{o}_joint0" for o in ids}

    def _get_observations(self, force_update=False):
        return {"obs": "fresh"}

    def _filter_obs(self, raw):
        return raw


class _Ctl:
    def __init__(self, ids):
        self.env, self.calls = _Raw(ids), []

    def reset(self, init_index=None):
        self.calls.append(init_index)
        return {"obs": init_index}


def _handle(suite, stem=STEMS[0], n=50):
    ids = [o["id"] for o in _yaml("libero_object_all_variance", stem)["objects"]]
    task = SimpleNamespace(default_init_index=0, _source_path=L._VAB_ROOT / "tasks" / suite / f"{stem}.yaml")
    return L.VABHandle(env=_Ctl(ids), suite_name=suite, task_id=0, task_language="x",
                       init_states=[{}] * n, task=task)


def test_loader_baked_seeds_unchanged():
    """Seeds < FRESH_MIN take the original code path: same init index, same (obs, {}), no fresh call."""
    h = _handle(SUITES[3])
    h._reset_fresh = lambda seed: (_ for _ in ()).throw(AssertionError(f"fresh path for baked seed {seed}"))
    for seed in [None, 1, 7, 41, 50, 51, 91, 99_999]:
        obs, info = h.reset(seed)
        want = 0 if seed is None else (seed - 1) % 50
        assert h.env.calls[-1] == want and obs == {"obs": want} and info == {}, (seed, h.env.calls[-1], info)
    assert h.env.env.sim.qpos == {}


def test_loader_fresh_seed_applies_scene():
    h = _handle(SUITES[3])
    obs, info = h.reset(1_000_001)
    pose = F.scene(SUITES[3], STEMS[0], 1_000_001)
    assert h.env.calls == [0] and obs == {"obs": "fresh"} and info["fresh_scene"] == pose
    for o, (x, y, z, qx, qy, qz, qw) in pose.items():  # mujoco free joint: xyz + wxyz
        assert h.env.env.sim.qpos[f"{o}_joint0"] == [x, y, z, qw, qx, qy, qz]
    assert h.env.env.sim.forwards == 1


def test_loader_fresh_failure_falls_back_to_baked():
    """A suite without a sampler never raises into the episode: baked init, as before the change."""
    h = _handle("libero_object_crate_washing_xyz")  # not a libero_object*variance suite
    obs, info = h.reset(1_000_041)
    assert h.env.calls == [(1_000_041 - 1) % 50] and info == {} and h.env.env.sim.qpos == {}


# ------------------------------------------------------------------ adapters.libero
def test_draw_disjoint_deterministic_not_test():
    ad = _adapter()
    seen: set = set()
    suites = Counter()
    for it in range(10):
        for role, n in (("rehearsal", 30), ("accept", 100)):
            ids = ad.draw(0, it, role, n)
            assert ids == ad.draw(0, it, role, n) and len(set(ids)) == n
            assert not seen & set(ids), (it, role)
            assert not any(ad.is_test(i) for i in ids)
            seen |= set(ids)
            suites.update(ad.split(i)[0] for i in ids)
            assert all(ad.split(i)[1] == 0 and ad.split(i)[2] >= F.TRAIN_BASE for i in ids)
    assert set(suites) == set(SUITES) and min(suites.values()) > 250, suites  # 325 expected each
    assert not seen & set(ad.draw(1, 0, "rehearsal", 30) + ad.draw(1, 0, "accept", 100))  # other loop seed
    assert ad.draw(0, 0, "rehearsal", 30) != ad.draw(1, 0, "rehearsal", 30)
    for bad in (dict(role="test"), dict(n=5001), dict(it=100), dict(loop_seed=-1)):
        args = {"loop_seed": 0, "it": 0, "role": "accept", "n": 1, **bad}
        try:
            ad.draw(**args)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass


def test_draw_multi_task():
    ad = _adapter(GAP_ALPHA_LIBERO_TASKS="0-9")
    ids = ad.draw(0, 0, "accept", 400)
    tasks = Counter(ad.split(i)[1] for i in ids)
    assert set(tasks) == set(range(10)) and min(tasks.values()) > 20, tasks


def test_test_set_stratified_and_held_out():
    ad = _adapter()
    T = ad.test_set()
    assert len(T) == len(set(T)) == 100 and all(ad.is_test(i) for i in T)
    assert Counter(ad.split(i)[0] for i in T) == {s: 25 for s in SUITES}
    assert {ad.split(i)[1] for i in T} == {0} and min(ad.split(i)[2] for i in T) == F.TEST_BASE + 1
    assert not set(T) & {i for it in range(10) for r in ("rehearsal", "accept") for i in ad.draw(0, it, r, 100)}


def test_is_test_fresh_by_range_baked_by_index():
    ad = _adapter()
    assert not ad.is_test("libero_object_all_variance:0:1000041")  # (1000041 - 1) % 50 = 40 is a test INDEX
    assert ad.is_test("libero_object_all_variance:0:100001") and ad.is_test("libero_object_all_variance:0:999999")
    assert not ad.is_test("libero_object_all_variance:0:100000")
    assert ad.is_test("libero_object_all_variance:0:41") and ad.is_test("libero_object_all_variance:0:91")
    assert not ad.is_test("libero_object_all_variance:0:1")
    assert ad.pool(None)[:3] == ["libero_object_target_pos_var20x20:0:1", "libero_object_target_pos_var20x20:0:2",
                                 "libero_object_target_pos_var20x20:0:3"]  # baked pool unchanged
    assert len(ad.pool(None)) == 160


def test_classify_fresh_scene_not_applied_is_retried():
    """Review findings 0/17: a fresh-seed episode that ran a baked init (loader fallback) is retried,
    never scored as a fresh instance; baked seeds and applied fresh scenes are unaffected."""
    import snapshots as S
    ad = _adapter()
    stem = STEMS[0]

    def log(seed, *, marker=True, warn=False, started=True, timeout=False, header=True, vlm_down=False):
        lines = [f"host=node1 job=1 graph=/g task={SUITES[3]}/0 seed={seed}"] if header else []
        lines.append("2026-11-11 21:20:23,473 [INFO] gap.envs.libero_env: Creating env")
        if warn:
            lines.append(f"warning: fresh VAB scene for {SUITES[3]} seed {seed} failed (RuntimeError: x); "
                         f"using baked init (seed-1) % n_inits")
        if started:
            lines.append("2026-11-11 21:21:35,283 [INFO] gap.runtime.executor: --- Subgraph 'target_sg' ---")
        if vlm_down:
            lines.append("WARNING ... ToolError: vlm: claude_code backend unavailable after 3 attempts: "
                         "model=claude-haiku-5-5, error=Control request timeout: initialize")
        if marker:
            lines.append(f"fresh VAB scene: {SUITES[3]}/{stem} seed {seed}")
        lines.append("reward: 0.0000  success=False" + ("  (killed by episode timeout)" if timeout else ""))
        return "\n".join(lines) + "\n"

    fresh, baked = 1_000_041, 41
    cases = [  # (seed, log kwargs, ep dir instance, expected status)
        (fresh, {}, f"{SUITES[3]}:0:{fresh}", "ok"),
        (fresh, dict(marker=False), f"{SUITES[3]}:0:{fresh}", "retry"),
        (fresh, dict(marker=False, header=False), f"{SUITES[3]}:0:{fresh}", "retry"),  # seed from the dir name
        (fresh, dict(marker=False, warn=True), f"{SUITES[3]}:0:{fresh}", "retry"),
        (fresh, dict(marker=False, warn=True, timeout=True), f"{SUITES[3]}:0:{fresh}", "retry"),
        (fresh, dict(marker=False, timeout=True), f"{SUITES[3]}:0:{fresh}", "ok"),  # stdout lost at the kill
        (fresh, dict(marker=False, started=False, timeout=True), f"{SUITES[3]}:0:{fresh}", "retry"),  # startup hang
        (F.TEST_BASE + 7, dict(marker=False), f"{SUITES[3]}:0:{F.TEST_BASE + 7}", "retry"),
        (baked, dict(marker=False), f"{SUITES[3]}:0:{baked}", "ok"),
        (fresh, dict(vlm_down=True), f"{SUITES[3]}:0:{fresh}", "retry"),  # VLM outage, even if it succeeded
        (baked, dict(vlm_down=True), f"{SUITES[3]}:0:{baked}", "retry"),
        (baked, dict(marker=False, header=False), "41", "ok"),
    ]
    with tempfile.TemporaryDirectory() as td:
        for k, (seed, kw, inst, want) in enumerate(cases):
            ep = Path(td) / str(k) / f"ep{inst}"
            ep.mkdir(parents=True)
            (ep / "gap_run.log").write_text(log(seed, **kw))
            got = ad.classify(ep)
            assert got[0] == want, (seed, kw, got)
            if kw.get("vlm_down"):
                assert got == ("retry", "VLM backend unavailable (infrastructure)", 0), got
            elif want == "retry" and kw.get("started", True):
                assert got == ("retry", "fresh scene was not applied (fell back to a baked init)", 0), got
    assert S.GRAPH_STARTED in log(fresh) and S.TIMEOUT_MARK in log(fresh, timeout=True)
    # another seed's marker does not count
    with tempfile.TemporaryDirectory() as td:
        ep = Path(td) / f"ep{SUITES[3]}:0:{fresh}"
        ep.mkdir()
        (ep / "gap_run.log").write_text(log(fresh).replace(f"seed {fresh}", f"seed {fresh + 1}"))
        assert ad.classify(ep)[0] == "retry"


# ------------------------------------------------------------------ the selflearn.py glue (fresh mode)
def _instances_fresh(a, itd: Path, it: int, ad) -> dict:
    """The fresh branch the coordinator adds to selflearn._instances (kept in sync with the report)."""
    ipath = itd / "instances.json"
    if ipath.exists():
        return json.loads(ipath.read_text())
    reh, acc = ad.draw(a.seed, it, "rehearsal", a.n), ad.draw(a.seed, it, "accept", a.accept_n)
    earlier = {i for p in itd.parent.glob("iter_*/instances.json") if p != ipath
               for v in json.loads(p.read_text()).values() if isinstance(v, list) for i in v}
    assert not earlier & set(reh + acc), sorted(earlier & set(reh + acc))[:5]
    inst = {"rehearsal": reh, "accept": acc, "shortfall": {"rehearsal": False, "accept": False}}
    itd.mkdir(parents=True, exist_ok=True)
    ipath.write_text(json.dumps(inst, indent=1))
    return inst


def test_fresh_instances_resume_and_never_repeat():
    ad = _adapter()
    a = SimpleNamespace(seed=0, n=30, accept_n=100)
    with tempfile.TemporaryDirectory() as td:
        run = Path(td)
        first = [_instances_fresh(a, run / f"iter_{it:02d}", it, ad) for it in range(5)]
        again = [_instances_fresh(a, run / f"iter_{it:02d}", it, ad) for it in range(5)]
        assert first == again
        allids = [i for x in first for i in x["rehearsal"] + x["accept"]]
        assert len(allids) == len(set(allids)) == 5 * 130
        (run / "iter_09").mkdir()  # an id of an earlier iteration is refused
        (run / "iter_09" / "instances.json").write_text(json.dumps({"rehearsal": ad.draw(0, 5, "accept", 1)}))
        try:
            _instances_fresh(a, run / "iter_05", 5, ad)
            raise AssertionError("repeat not caught")
        except AssertionError as e:
            assert "repeat not caught" not in str(e)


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
