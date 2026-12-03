"""Fresh belief-space scenes for the LIBERO-Object VAB variance suites.

Paper §4.2 / §5.1: every self-learning iteration rehearses N *fresh* task instances
sampled from the belief space B, and judges an update on 100 more; the VA benchmark
(I-a) varies the grocery scene by "X-Y 20x20 cm2", "basket swap", "permutation" and
"mixed all", with item singulation by Minkowski sums. The VAB task YAMLs only bake
50 such scenes per (suite, task) (``inits:``, ported from LIBERO-PosVar
``.pruned_init``; the generators that made them are not shipped), so a seed s
selects baked init ``(s - 1) % 50`` and B is capped at 50 scenes. This module
samples new scenes along the same variation axes instead, fitted to the baked scenes
(slot centres, jitter, clearances; known deviations below), deterministically per
``(suite, stem, seed)``, for seeds ``>= FRESH_MIN``; smaller seeds keep the baked
inits (gap/envs/loader.py ``VABHandle.reset``).

Seed ranges (the instance id stays ``suite:task:seed``, so every script, manifest and
episode dir that carries an int seed works unchanged):

  1 .. 99_999                 baked inits, (s - 1) % n_inits (unchanged)
  TEST_BASE < s < TRAIN_BASE  fresh, held-out test scenes (never rehearsed)
  s >= TRAIN_BASE             fresh, belief-space draws of the self-learning loop

Variation axes, matched to what the baked suites actually vary (slots = the regions of
LIBERO-PRO ``bddl_files/libero_object/<stem>.bddl``: the basket's ``bin_region``, the
target's ``target_object_region`` and 5 distractor regions ``other_object_region_*``):

  target_pos_var20x20     target uniform in a 20x20 cm square on its slot; basket on
                          the bin, distractors on their own slots
  target_basket_swap_*    target on the bin; basket fixed at the baked suite's basket
                          pose (the target slot centre, nudged off a neighbour by the
                          baked generator in the second BDDL layout); distractors on
                          their own slots
  target_permutation_*    basket on the bin; target + 5 distractors permuted uniformly
                          over the 6 slots (6! = 720 assignments)
  all_variance            basket swap, then basket + 5 distractors permuted over the
                          6 slots, and whichever lands on the target slot is uniform in
                          the 20x20 cm square there (exactly one object per baked scene)

Slot centres. ``bin_region`` and ``target_object_region`` (the centre of the 20x20 cm
window; the baked window spans +-10 cm around it) are the BDDL box centres. The
``other_object_region_*`` centres are derived per (suite, stem) from the baked YAML
``inits`` (``_slot_centres``): the centre of the densest +-1.2 cm box of the baked
positions on that slot (pos_var / basket_swap: the object that stays on it; all_variance:
the non-target object nearest to it), used when it is more than 0.5 cm from the BDDL
centre. That matters in one place: in the 5 tasks whose BDDL puts other_object_region_0
at (0.05, -0.10), the pos_var / basket_swap / all_variance generators placed the
other_object_region_2 occupant at (+1.7, -3.4) cm from its BDDL centre in 92-100% of the
inits, while the permutation suite uses the BDDL centres, which it keeps here.

Jitter around a slot centre, also from the baked data: +-1 cm on a 5x5 cm slot (the
baked permutation scenes sit within 1.0 cm of the BDDL slot centres, and an occupant the
other suites do not push off its slot stays within about 1 cm of the centres above; some
never move at all, which this sampler does not copy), so the BDDL box's +-2.5 cm is NOT
used; +-1.5 cm for the basket and +-2 cm for an item on the bin.

Known deviations from the baked distribution:
  - paper §5.1 varies "each object" in X-Y 20x20 cm2; the baked target_pos_var20x20
    suite varies only the target, and this sampler follows the baked suite.
  - the baked pos_var / all_variance generators push a neighbour off its slot when the
    window object lands on it (the other_object_region_2 occupant of the 5 tasks whose
    window overlaps that slot: only 36-62% of their baked inits keep it within 1.2 cm of
    the slot centre); this sampler keeps every neighbour on its slot and redraws the scene
    instead, so the window object never lands on that neighbour (~15-25% of the window is
    unreachable there) while the neighbour itself is never displaced.

z and orientation come from the settled ``target_permutation_variance`` YAML (inits[0],
same task): they are constant per object within a suite, and all_variance's baked z
is in another frame (items sunk 2-4 cm into the table, basket floating 4 cm). Footprints
are the axis-aligned xy boxes of each asset's collision geoms (``group="0"``) rotated
by that orientation; two objects are singulated when the Minkowski sum of their
footprints leaves at least ``MARGIN`` (1 cm) of clearance between two items and does not
overlap (``BASKET_MARGIN`` = 0) for the basket: the baked scenes keep items >= 3.4 cm
apart but pack the 16x17 cm basket against items down to -0.8 cm (all_variance) and
-0.1 cm (basket_swap, e.g. chocolate pudding in task 5, whose baked pose is fixed on its
slot centre; the fresh one sits up to 1 cm off the basket instead). A draw that violates
it is rejected: the positions are redrawn under the same slot assignment (up to
``POS_TRIES`` times, then the assignment too), so the assignment stays uniform like the
baked suites' (whole-scene redraws had put the all_variance basket on the window /
other_object_region_2 slots of the 5 tasks whose window overlaps other_object_region_2
in ~22% of the scenes instead of 1/3).

Pure python (re, yaml, numpy, xml): importable on a machine without MuJoCo.
"""
from __future__ import annotations

import functools
import glob
import hashlib
import itertools
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

FRESH_MIN = 100_000     # seeds >= this are freshly sampled scenes
TEST_BASE = 100_000     # held-out test scenes: TEST_BASE + 1, TEST_BASE + 2, ... (< TRAIN_BASE)
TRAIN_BASE = 1_000_000  # belief-space draws of the self-learning loop

MARGIN = 0.01         # m, item-item clearance on top of the Minkowski sum of two footprints
BASKET_MARGIN = 0.0   # m, basket-item clearance (non-overlap; see module doc)
WINDOW = 0.10         # m, half side of the 20x20 cm variation square
SLOT_JITTER = 0.01    # m, half range around a 5x5 cm slot centre
BIN_JITTER = {"basket": 0.015, "item": 0.02}  # m, half range around the bin centre
MAX_TRIES = 2000      # position draws per scene, in all
POS_TRIES = 200       # position draws per slot assignment before the assignment itself is redrawn
CENTRE_BOX = 0.012    # m, half side of the box in which _slot_centres counts baked positions
CENTRE_TOL = 0.005    # m, a derived slot centre at most this far from the BDDL centre keeps the BDDL centre

KINDS = ("pos_var", "basket_swap", "permutation", "all_variance")
SETTLED_SUITE = "libero_object_target_permutation_variance"  # z / quat source (see module doc)
BIN, TARGET_SLOT = "bin_region", "target_object_region"

_REG = re.compile(r"\((\w+)\s*\(:target floor\)\s*\(:ranges \(\s*\(([^)]*)\)")
_ON = re.compile(r"\(On (\w+?)_1 floor_(\w+)\)")


def kind(suite: str) -> str:
    """The variation axes of a suite (one of KINDS); ValueError for suites without a sampler."""
    if "all_variance" in suite:
        return "all_variance"
    for k in ("pos_var", "basket_swap", "permutation"):
        if k in suite:
            return k
    raise ValueError(f"no fresh-scene sampler for VAB suite {suite!r} (supported: libero_object_*{KINDS})")


def supported(suite: str, stems=None) -> bool:
    """Whether fresh seeds of `suite` get a sampled scene: the suite has a sampler (kind()) and
    every task of it (`stems`, default every task YAML of the suite) loads (_model). A fresh seed
    on any other suite falls back to a baked init in gap/envs/loader.py, so selflearn
    --belief fresh checks its suites with this before drawing."""
    try:
        kind(suite)
        if not suite.startswith("libero_object"):
            return False
        if stems is None:
            stems = sorted(p.stem for p in (_roots()[0] / "tasks" / suite).glob("*.yaml"))
        stems = list(stems)
        for stem in stems:
            _model(suite, stem)
    except Exception:  # noqa: BLE001 - any failure means the loader would fall back
        return False
    return bool(stems)


def is_fresh(seed: int) -> bool:
    return int(seed) >= FRESH_MIN


def is_test_seed(seed: int) -> bool:
    """A fresh held-out test seed (TEST_BASE < seed < TRAIN_BASE)."""
    return TEST_BASE < int(seed) < TRAIN_BASE


def _roots() -> tuple[Path, Path]:
    from gap.envs import loader  # lazy: same root resolution as the env (GAP_VAB_ROOT, ...)
    return Path(loader._VAB_ROOT), Path(loader._LIBERO_PRO_PKG_ROOT)


def _q2m(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


@functools.lru_cache(maxsize=None)
def _corners(asset: str) -> np.ndarray:
    """Corners (k, 3) of an asset's collision boxes (group 0) in its body frame."""
    vab, _ = _roots()
    files = sorted(glob.glob(str(vab / "libero" / "libero" / "assets" / "*" / asset / f"{asset}.xml")))
    if not files:
        raise FileNotFoundError(f"no asset xml for {asset!r} under {vab}/libero/libero/assets")
    pts: list[np.ndarray] = []

    def walk(body, R, p):
        bp = np.array([float(v) for v in body.get("pos", "0 0 0").split()])
        R2, p2 = R @ _q2m(*[float(v) for v in body.get("quat", "1 0 0 0").split()]), p + R @ bp
        for g in body.findall("geom"):
            if g.get("group") != "0" or g.get("type") != "box":
                continue
            s = np.array([float(v) for v in g.get("size").split()])
            gp = np.array([float(v) for v in g.get("pos", "0 0 0").split()])
            Rg = R2 @ _q2m(*[float(v) for v in g.get("quat", "1 0 0 0").split()])
            for sg in itertools.product((-1, 1), repeat=3):
                pts.append(p2 + R2 @ gp + Rg @ (np.array(sg) * s))
        for b in body.findall("body"):
            walk(b, R2, p2)

    for b in ET.parse(files[0]).getroot().find("worldbody").findall("body"):
        walk(b, np.eye(3), np.zeros(3))
    if not pts:
        raise ValueError(f"{files[0]}: no collision boxes (group 0)")
    return np.array(pts)


def _load_yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text())


def _densest(P: np.ndarray, half: float = CENTRE_BOX) -> np.ndarray:
    """Median of the points in the densest box of half side `half` centred on one of the points
    (the slot's own cluster, robust to occupants pushed off it or a window object nearby)."""
    inside = np.abs(P[:, None, :] - P[None, :, :]).max(-1) <= half
    best = int(np.argmax(inside.sum(1)))
    return np.median(P[inside[best]], 0)


def _slot_centres(k: str, inits: list, home: dict, bddl: dict, target: str) -> dict:
    """Slot centres of a (suite, stem): the BDDL centres, with each other_object_region_* centre
    replaced by the centre of its baked positions (``_densest``) when that is more than
    CENTRE_TOL away (see the module doc). permutation keeps the BDDL centres (its baked
    scenes sit on them); pos_var / basket_swap use the object that stays on the slot;
    all_variance, where the basket and the distractors are permuted, the non-target object
    nearest to the BDDL centre in each init."""
    out = dict(bddl)
    if k == "permutation" or not inits:
        return out
    occupant = {r: o for o, r in home.items()}
    for r, c in bddl.items():
        if not r.startswith("other_object_region"):
            continue
        c = np.array(c)
        if k == "all_variance":
            pts = [min((np.array(b[o][:2], float) for o in b if o != target),
                       key=lambda p: float(np.abs(p - c).max())) for b in inits]
        else:
            pts = [np.array(b[occupant[r]][:2], float) for b in inits if occupant.get(r) in b]
        if not pts:
            continue
        m = _densest(np.array(pts))
        if float(np.hypot(*(m - c))) > CENTRE_TOL:
            out[r] = (round(float(m[0]), 4), round(float(m[1]), 4))
    return out


@functools.lru_cache(maxsize=None)
def _model(suite: str, stem: str) -> dict:
    """Slots, footprints and settled z/quat of one task (cached per process)."""
    k = kind(suite)
    vab, pro = _roots()
    text = (pro / "bddl_files" / "libero_object" / f"{stem}.bddl").read_text()
    boxes = {r: [float(v) for v in rng.split()] for r, rng in _REG.findall(text)}
    bddl_centre = {r: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for r, b in boxes.items()}
    home = dict(_ON.findall(text))                 # object id -> canonical region
    task = _load_yaml(vab / "tasks" / suite / f"{stem}.yaml")
    settled_path = vab / "tasks" / SETTLED_SUITE / f"{stem}.yaml"
    settled = _load_yaml(settled_path) if settled_path.exists() else task
    ids = [o["id"] for o in task["objects"]]
    target = task["success"]["args"]["obj"]
    if set(ids) != set(home) or target not in ids or "basket" not in ids or home.get("basket") != BIN \
            or home.get(target) != TARGET_SLOT:
        raise ValueError(f"{suite}/{stem}: YAML objects {sorted(ids)} (target {target!r}) do not match the BDDL "
                         f"placements {home}")
    zq = {o: [float(v) for v in settled["inits"][0][o][2:]] for o in ids}
    fp = {}  # object -> (dx, dy, hx, hy): footprint centre offset and half extents in world xy
    for o in task["objects"]:
        qx, qy, qz, qw = zq[o["id"]][1:]
        P = _corners(o["asset"]) @ _q2m(qw, qx, qy, qz).T
        lo, hi = P[:, :2].min(0), P[:, :2].max(0)
        fp[o["id"]] = tuple(float(v) for v in ((lo + hi) / 2).tolist() + ((hi - lo) / 2).tolist())
    swap_basket = None
    if k == "basket_swap":                         # the baked suite pins the basket (one pose in all inits)
        swap_basket = tuple(float(v) for v in task["inits"][0]["basket"][:2])
    centre = _slot_centres(k, task.get("inits") or [], home, bddl_centre, target)
    return dict(kind=k, centre=centre, bddl_centre=bddl_centre, home=home, ids=ids, target=target, zq=zq, fp=fp,
                swap_basket=swap_basket)


def clearance(suite: str, stem: str, pose: dict) -> tuple[float, float]:
    """Smallest Minkowski clearance (m) of `pose`: (basket-item pairs, item-item pairs)."""
    fp = _model(suite, stem)["fp"]
    gb = gi = float("inf")
    for a, b in itertools.combinations(pose, 2):
        (ox, oy, hx, hy), (px, py, kx, ky) = fp[a], fp[b]
        g = max(abs((pose[a][0] + ox) - (pose[b][0] + px)) - hx - kx,
                abs((pose[a][1] + oy) - (pose[b][1] + py)) - hy - ky)
        if "basket" in (a, b):
            gb = min(gb, g)
        else:
            gi = min(gi, g)
    return gb, gi


def singulated(suite: str, stem: str, pose: dict) -> bool:
    gb, gi = clearance(suite, stem, pose)
    return gb >= BASKET_MARGIN and gi >= MARGIN


def scene(suite: str, stem: str, seed: int, max_tries: int = MAX_TRIES) -> dict[str, list[float]]:
    """A fresh scene: object id -> [x, y, z, qx, qy, qz, qw] (the YAML ``inits`` format).

    Deterministic in (suite, stem, seed); `stem` is the task YAML/BDDL file stem
    (e.g. ``pick_up_the_alphabet_soup_and_place_it_in_the_basket``).
    """
    M = _model(suite, stem)
    k, C, tgt = M["kind"], M["centre"], M["target"]
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{suite}:{stem}:{int(seed)}".encode()).digest()[:8], "big"))

    def near(c, half):
        return rng.uniform(c[0] - half, c[0] + half), rng.uniform(c[1] - half, c[1] + half)

    tries = 0
    while tries < max_tries:
        # one uniform slot assignment, kept while its positions are redrawn: redrawing the
        # assignment on every rejection would under-sample the crowded ones (e.g. the basket
        # on the 20x20 cm window next to a neighbour), which the baked suites hold uniformly
        slot = dict(M["home"])
        if k in ("basket_swap", "all_variance"):   # target item <-> basket
            slot[tgt], slot["basket"] = slot["basket"], slot[tgt]
        movers = ([o for o in M["ids"] if o != "basket"] if k == "permutation"
                  else [o for o in M["ids"] if o != tgt] if k == "all_variance" else [])
        regs = [slot[o] for o in movers]
        rng.shuffle(regs)
        slot.update(zip(movers, regs))
        for _ in range(min(POS_TRIES, max_tries - tries)):
            tries += 1
            xy = {}
            for o in M["ids"]:
                r = slot[o]
                if r == BIN:
                    xy[o] = near(C[BIN], BIN_JITTER["basket" if o == "basket" else "item"])
                elif k == "basket_swap" and o == "basket":
                    xy[o] = M["swap_basket"]
                elif r == TARGET_SLOT and (k == "all_variance" or (k == "pos_var" and o == tgt)):
                    xy[o] = near(C[r], WINDOW)
                else:
                    xy[o] = near(C[r], SLOT_JITTER)
            pose = {o: [round(xy[o][0], 6), round(xy[o][1], 6)] + list(M["zq"][o]) for o in M["ids"]}
            if singulated(suite, stem, pose):
                return pose
    raise RuntimeError(f"no singulated scene for {suite}/{stem} seed {seed} in {max_tries} draws")
