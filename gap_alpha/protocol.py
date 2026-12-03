"""Paper protocol pieces of the self-learning loop that do not depend on the simulator.

Paper (arXiv 2607.05369):
- §2  J = w_s * I(success) + w_t * Phi, Phi = throughput = success rate / cycle time.
- §4.2 "Proposed updates that degrade success rate or cycle time on 100 fresh task
  instances are rejected, and the loop iterates until performance reaches a plateau or
  terminates with failure reasons."
- Alg. 1 / App. E.1: every iteration samples N fresh instances from the belief space B.

An episode result (one rehearsal of one graph on one instance), as every adapter returns it:
    {"instance": <id>, "valid": bool, "success": bool, "cycle_time": float | None, "score": float | None}
`cycle_time` is the time of the episode in the adapter's unit (seconds of simulated time
for LIBERO, official actions for RoboDojo); it is only read for successful episodes,
like the paper's "average cycle duration" of completed cycles (Table 5).

Choices the paper leaves open, made here:
- Acceptance is paired: incumbent and candidate run on the same fresh instances and are
  compared on the instances valid for both. Cycle time is compared on the instances BOTH
  graphs solved (a candidate that newly solves a slower instance is not a cycle-time regression).
- Plateau is judged on the paired gain dJ = J(candidate) - J(incumbent) of accepted updates,
  not on J estimates from a different fresh sample every iteration (those move with sampling
  noise even when the graph does not change).
- Off-paper, opt-in (`tiebreak="score"`): when the success rate is tied, a drop in the mean
  partial score rejects, and a mean-score gain counts as progress for the plateau rule. Meant
  for tasks where full success is rare and the paper's rule cannot discriminate.
- What "degrade cycle time" means (§4.2 does not say). `cycle_rule`:
    "mean"    the literal reading: the candidate's mean cycle time on the instances both graphs
              solved is above the incumbent's (times 1 + cycle_tol). With control time quantized
              to one control step and ~1 % per-instance noise, this lets sampling noise decide
              (iter 0 of the LIBERO sanity run: -0.025 s paired difference, SE 0.024 s).
    "paired"  (default) a slowdown that is real: the paired per-instance difference
              (candidate - incumbent) is significantly > 0 (one-sided paired t-test, alpha 0.05),
              larger than one time quantum (one control step) and above cycle_tol of the
              incumbent's mean; fewer than 2 pairs = no test, no veto. Pairs are instances both
              graphs solved whose cycles are of the same kind: both completed (the graph ended at a
              success end node, `graph_ok`) or both truncated (task success only through a failure
              end node's recovery: the LIBERO abort recovery opens the gripper over the basket). A
              mixed pair is left out: comparing a truncated cycle with a completed one would reject
              a candidate for learning to place properly.
  The veto stays on with w_t = 0: §4.2 does not tie it to the throughput term.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field

TIEBREAKS = ("score",)
CYCLE_RULES = ("mean", "paired")
ALPHA = 0.05   # one-sided level of the paired cycle-time test


# ---------------------------------------------------------------- instances (Step 1: Scene Variational Sampling)
def sample_instances(pool: list, n: int, rng: random.Random, exclude: set = frozenset()) -> tuple[list, int]:
    """n distinct instances from `pool` minus `exclude`. Returns (instances, shortfall).

    A finite pool (RoboDojo's fixed layouts) may hold fewer than n unused instances; then
    every available one is returned and the shortfall is reported (never a silent cap)."""
    avail = [x for x in pool if x not in exclude]
    if len(avail) <= n:
        rng.shuffle(avail)
        return avail, n - len(avail)
    return rng.sample(avail, n), 0


# ---------------------------------------------------------------- metrics
@dataclass
class Metrics:
    n: int                      # valid episodes
    successes: int
    success_rate: float
    cycle_time: float | None    # mean over successful episodes
    throughput: float | None    # success_rate / cycle_time (per unit time)
    J: float
    mean_score: float | None = None
    instances: list = field(default_factory=list)
    cycles_per: float | None = None   # per / cycle_time: paper Table 3's "cycles/hr" (per = 3600 s), without SR
    completed: int | None = None      # successes whose graph reached a success end node (None: not recorded)

    def as_dict(self) -> dict:
        return asdict(self)


TRIM = 0.2   # trimming fraction of the robust statistics used with heavy-tailed (wall-clock) cycle times


def _trimmed_mean(x: list[float], g: float = TRIM) -> float:
    x = sorted(x)
    k = int(g * len(x))
    core = x[k:len(x) - k] or x
    return sum(core) / len(core)


def metrics(results: list[dict], w_s: float = 1.0, w_t: float = 0.0, per: float = 1.0,
            robust: bool = False) -> Metrics:
    """Success rate, cycle time, throughput and J over the valid episodes.

    `per` scales throughput to a readable unit (3600 -> successes per hour when cycle_time is
    in seconds). J = w_s * SR + w_t * Phi is the paper's reward averaged over instances
    (E[I(success)] = SR)."""
    v = [r for r in results if r.get("valid")]
    n = len(v)
    succ = [r for r in v if r.get("success")]
    sr = len(succ) / n if n else 0.0
    ct = [r["cycle_time"] for r in succ if r.get("cycle_time") is not None]
    # robust=True (execution time, which has infrastructure stalls of minutes in a ~100 s cycle): the
    # 20 % trimmed mean; otherwise the paper's average cycle duration
    cycle = (_trimmed_mean(ct) if robust else sum(ct) / len(ct)) if ct else None
    phi = (sr / cycle * per) if cycle else None
    scores = [r["score"] for r in v if r.get("score") is not None]
    rec = any("graph_ok" in r for r in v)
    return Metrics(n=n, successes=len(succ), success_rate=round(sr, 4),
                   cycles_per=round(per / cycle, 4) if cycle else None,
                   completed=sum(_completed(r) for r in succ) if rec else None,
                   cycle_time=round(cycle, 3) if cycle is not None else None,
                   throughput=round(phi, 4) if phi is not None else None,
                   J=round(w_s * sr + w_t * (phi or 0.0), 6),
                   mean_score=round(sum(scores) / len(scores), 2) if scores else None,
                   instances=sorted((r["instance"] for r in v), key=str))


def _mean_cycle(results: list[dict], instances: set) -> float | None:
    ct = [r["cycle_time"] for r in results if r["instance"] in instances and r.get("cycle_time") is not None]
    return sum(ct) / len(ct) if ct else None


def t_crit(df: int, alpha: float = ALPHA) -> float:
    """One-sided Student-t critical value t_{1-alpha, df} (exact for df 1-2 at alpha 0.05, else the
    Cornish-Fisher expansion around the normal quantile; error < 0.01 for df >= 3)."""
    if df < 1:
        return math.inf
    if alpha == 0.05 and df <= 2:
        return (6.3138, 2.9200)[df - 1]
    # normal quantile by Acklam's rational approximation (|error| < 1e-8 is far below what matters here)
    p = 1 - alpha
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01)
    q, r = p - 0.5, (p - 0.5) ** 2
    if 0.02425 <= p <= 0.97575:
        z = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
             4.374664141464968e+00, 2.938163982698783e+00)
        d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
        u = math.sqrt(-2 * math.log(1 - p))
        z = (((((c[0] * u + c[1]) * u + c[2]) * u + c[3]) * u + c[4]) * u + c[5]) / \
            ((((d[0] * u + d[1]) * u + d[2]) * u + d[3]) * u + 1)
    v = float(df)
    return (z + (z ** 3 + z) / (4 * v) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * v ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * v ** 3))


def _completed(r: dict) -> bool:
    """A successful episode whose graph reached a success end node (a result without the
    `graph_ok` field, from an adapter that does not record it, counts as completed)."""
    return bool(r.get("success")) and r.get("graph_ok", True) is not False


MIN_PAIRS = 2   # rule "paired": fewer pairs than this is no evidence of a slowdown, so no veto


def _yuen(d: list[float], g: float = TRIM) -> tuple[float, float | None, int]:
    """Trimmed mean of paired differences, its standard error (Yuen / Tukey-McLaughlin: winsorized
    variance) and degrees of freedom. Robust to a few huge differences (a stalled episode)."""
    n = len(d)
    x = sorted(d)
    k = int(g * n)
    h = n - 2 * k
    tm = sum(x[k:n - k]) / h
    w = [min(max(v, x[k]), x[n - k - 1]) for v in x]
    mw = sum(w) / n
    if h < 2:
        return tm, None, 0
    sw2 = sum((v - mw) ** 2 for v in w) / (n - 1)
    return tm, math.sqrt(sw2) / ((1 - 2 * k / n) * math.sqrt(n)), h - 1


def cycle_check(cand: list[dict], inc: list[dict], rule: str = "mean", cycle_tol: float = 0.0,
                quantum: float = 0.0, robust: bool = False) -> dict | None:
    """The cycle-time half of the acceptance rule; None when the graphs share no solved instance.

    Rule "paired": instances both graphs solved, paired only when both cycles are of the same
    kind: both completed (graph ended at a success end node) or both truncated (task success only
    through a failure end node's recovery). A mixed pair compares a truncated cycle with a full
    one and is left out (`excluded`). Differences (candidate - incumbent) are snapped to the time
    quantum (control time is a whole number of control steps), then the one-sided paired t-test:
    reject when mean_diff > max(quantum, cycle_tol * incumbent mean, t_{0.95,n-1} * SE). With fewer
    than MIN_PAIRS pairs there is no test and no veto (`note` says so).
    Rule "mean": the literal reading, all instances both solved, reject when the candidate's mean
    is above the incumbent's times (1 + cycle_tol).

    Returns {"rule", "n", "n_completed", "n_truncated", "incumbent", "candidate", "mean_diff", "se",
    "threshold", "excluded", "bad", "note"}."""
    if rule not in CYCLE_RULES:
        raise ValueError(f"unknown cycle_rule {rule!r}")
    sc = {r["instance"]: r for r in cand if r.get("success") and r.get("cycle_time") is not None}
    si = {r["instance"]: r for r in inc if r.get("success") and r.get("cycle_time") is not None}
    shared = sorted(set(sc) & set(si), key=str)
    if not shared:
        return None
    both = [k for k in shared if _completed(sc[k]) == _completed(si[k])] if rule == "paired" else shared
    excluded = len(shared) - len(both)
    n_comp = sum(_completed(sc[k]) for k in both) if rule == "paired" else None
    base = {"rule": rule, "n": len(both), "n_completed": n_comp,
            "n_truncated": (len(both) - n_comp) if n_comp is not None else None, "excluded": excluded}
    if not both:
        return {**base, "incumbent": None, "candidate": None, "mean_diff": None, "se": None, "threshold": None,
                "bad": False, "note": f"not compared: none of the {excluded} instances both solved had cycles of the same kind"}
    n = len(both)
    mc = sum(sc[k]["cycle_time"] for k in both) / n
    mi = sum(si[k]["cycle_time"] for k in both) / n
    d = [sc[k]["cycle_time"] - si[k]["cycle_time"] for k in both]
    if rule == "paired" and quantum > 0:
        d = [round(x / quantum) * quantum for x in d]
    df = n - 1
    if robust and rule == "paired" and n >= MIN_PAIRS:
        md, se, df = _yuen(d)   # 20 % trimmed paired difference (execution time has stall outliers)
    else:
        md = sum(d) / n
        se = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1) / n) if n > 1 else None
    note = "robust: 20% trimmed paired difference (Yuen)" if robust and rule == "paired" and n >= MIN_PAIRS else None
    if rule == "mean":
        thr = mi * cycle_tol
        bad = mc > mi * (1 + cycle_tol)
    elif n < MIN_PAIRS:
        thr, bad = None, False
        note = f"no test: {n} pair(s), fewer than {MIN_PAIRS}; no veto"
    else:
        thr = max(quantum, mi * cycle_tol, t_crit(max(df, 1)) * (se or 0.0))
        bad = md > thr + 1e-9 * max(1.0, thr)
    return {**base, "incumbent": round(mi, 4), "candidate": round(mc, 4), "mean_diff": round(md, 4),
            "se": round(se, 4) if se is not None else None, "threshold": round(thr, 4) if thr is not None else None,
            "bad": bool(bad), "note": note}


def _cycle_text(cc: dict) -> str:
    ex = f"; {cc['excluded']} mixed pair(s) (one completed, one truncated) left out" if cc["excluded"] else ""
    if cc["n"] == 0:
        return f"cycle time {cc['note']}"
    kinds = f"{cc['n_completed']} completed and {cc['n_truncated']} truncated by both graphs"
    se = f", SE {cc['se']:.3f}" if cc["se"] is not None else ""
    test = (f"reject above {cc['threshold']:.3f}" + (f"; {cc['note']}" if cc.get("note") else "")
            if cc["threshold"] is not None else cc["note"])
    return (f"cycle time {cc['incumbent']:.2f} -> {cc['candidate']:.2f} on {cc['n']} paired instances ({kinds}) "
            f"(paired diff {cc['mean_diff']:+.3f}{se}; {test}{ex})")


# ---------------------------------------------------------------- acceptance
@dataclass
class Comparison:
    """Paired acceptance result of one candidate against the incumbent."""
    bad: bool                   # True = reject
    why: str
    n_common: int               # instances valid for both graphs
    incumbent: Metrics | None   # metrics on the common instances
    candidate: Metrics | None
    dJ: float | None            # candidate.J - incumbent.J on the common instances
    dscore: float | None        # same for the mean partial score (None if a graph has no scores)
    cycle: dict | None = None   # cycle_check() on the common instances (None: no instance qualified)


def compare(cand: list[dict], inc: list[dict], cycle_tol: float = 0.0, w_s: float = 1.0, w_t: float = 0.0,
            per: float = 1.0, tiebreak: str | None = None, cycle_rule: str = "mean",
            quantum: float = 0.0, robust: bool = False) -> Comparison:
    """Paper §4.2: reject an update that degrades success rate or cycle time.

    Both graphs were rehearsed on the same fresh instances; the comparison uses the
    instances valid for both (an episode lost to infrastructure is not a measurement),
    except that a candidate episode without a result where the incumbent's is valid counts
    as a candidate failure.
    Success rate: any decrease rejects. Cycle time: cycle_check() with `cycle_rule` (see the
    module docstring), skipped when no instance qualifies; `cycle_tol` is a relative tolerance
    and `quantum` the time resolution (one control step). tiebreak="score" (off-paper): with
    the success rate tied, a lower mean score rejects."""
    if tiebreak not in (None, *TIEBREAKS):
        raise ValueError(f"unknown tiebreak {tiebreak!r}")
    if cycle_rule not in CYCLE_RULES:
        raise ValueError(f"unknown cycle_rule {cycle_rule!r}")
    ok_c = {r["instance"] for r in cand if r.get("valid")}
    ok_i = {r["instance"] for r in inc if r.get("valid")}
    # A candidate episode that still has no result after the retries while the incumbent's
    # episode on the same instance is valid counts as a candidate FAILURE, not as a lost
    # measurement: otherwise a candidate that crashes the simulator would be compared only on
    # the instances where it did not crash.
    crashed = {r["instance"] for r in cand if not r.get("valid")} & (ok_i - ok_c)
    if crashed:
        cand = [r for r in cand if r["instance"] not in crashed] + [
            {"instance": k, "valid": True, "success": False, "cycle_time": None,
             "score": 0.0 if any(r.get("score") is not None for r in inc) else None, "crashed": True}
            for k in sorted(crashed, key=str)]
        ok_c = ok_c | crashed
    common = ok_c & ok_i
    if not common:
        return Comparison(True, "no instance has a valid episode for both graphs", 0, None, None, None, None)
    cand = [r for r in cand if r["instance"] in common and r.get("valid")]
    inc = [r for r in inc if r["instance"] in common and r.get("valid")]
    c, i = metrics(cand, w_s, w_t, per, robust), metrics(inc, w_s, w_t, per, robust)
    dJ = round(c.J - i.J, 6)
    dscore = round(c.mean_score - i.mean_score, 2) if c.mean_score is not None and i.mean_score is not None else None
    head = f"on {len(common)} common fresh instances" + (f" ({len(crashed)} candidate episode(s) without a result counted as failures)" if crashed else "")

    cc = cycle_check(cand, inc, cycle_rule, cycle_tol, quantum, robust)

    def out(bad: bool, why: str) -> Comparison:
        return Comparison(bad, f"{why} {head}", len(common), i, c, dJ, dscore, cc)

    if c.success_rate < i.success_rate:
        return out(True, f"success rate {c.success_rate:.3f} < {i.success_rate:.3f}")
    # Off-paper guard for the throughput run (w_t > 0): Phi rewards a shorter cycle, and a success
    # reached only through a failure end node's recovery (the abort drop) is a truncated cycle. A
    # candidate that turns completed cycles into drops keeps the success rate, its pairs become
    # mixed and leave the cycle comparison, and Phi rises: the loop would learn to drop the object.
    # So with w_t > 0, fewer completed successes than the incumbent rejects, like the success rate.
    if w_t > 0 and c.completed is not None and i.completed is not None and c.completed < i.completed:
        return out(True, f"completed successes {c.completed} < {i.completed} (successes through a failure end node's "
                         f"recovery are truncated cycles; guard for w_t > 0, not in the paper)")
    ct = ""
    if cc is not None:
        if cycle_rule == "mean":  # the wording of the earlier runs, kept so their logs stay comparable
            ct = f", cycle time {cc['incumbent']:.2f} -> {cc['candidate']:.2f} on the {cc['n']} instances both solved"
            if cc["bad"]:
                return out(True, f"cycle time {cc['candidate']:.2f} > {cc['incumbent']:.2f} on the {cc['n']} instances both solved,")
        else:
            ct = ", " + _cycle_text(cc)
            if cc["bad"]:
                return out(True, f"slower: {_cycle_text(cc)},")
    sc = ""
    if tiebreak == "score" and dscore is not None:
        sc = f", mean score {i.mean_score} -> {c.mean_score}"
        if c.success_rate == i.success_rate and dscore < 0:
            return out(True, f"success rate tied at {c.success_rate:.3f} and mean score {c.mean_score} < "
                             f"{i.mean_score} (tiebreak=score, not in the paper)")
    return out(False, f"success rate {i.success_rate:.3f} -> {c.success_rate:.3f}{ct}{sc}")


ACCEPT_RULES = ("paper", "total")


def compare_total(cand: list[dict], inc: list[dict], w_s: float = 1.0, w_t: float = 0.0, per: float = 1.0) -> Comparison:
    """Off-paper acceptance rule "total" (for tasks such as RoboDojo insert_tubes, where full success is rare):
    on the instances valid for both graphs, accept only when the candidate's total score is higher, or
    the totals are equal and its total time (sum of every common episode's cycle_time: official actions
    for RoboDojo) is lower. Equal score and equal time rejects. A candidate episode without a result where
    the incumbent's is valid counts as a failure with score 0, as in compare(); its time is unknown, so
    a score tie with such an episode rejects. dscore is the paired mean-score gain."""
    ok_c = {r["instance"] for r in cand if r.get("valid")}
    ok_i = {r["instance"] for r in inc if r.get("valid")}
    crashed = {r["instance"] for r in cand if not r.get("valid")} & (ok_i - ok_c)
    if crashed:
        cand = [r for r in cand if r["instance"] not in crashed] + [
            {"instance": k, "valid": True, "success": False, "cycle_time": None, "score": 0.0, "crashed": True}
            for k in sorted(crashed, key=str)]
        ok_c = ok_c | crashed
    common = ok_c & ok_i
    if not common:
        return Comparison(True, "no instance has a valid episode for both graphs", 0, None, None, None, None)
    cand = [r for r in cand if r["instance"] in common and r.get("valid")]
    inc = [r for r in inc if r["instance"] in common and r.get("valid")]
    if any(r.get("score") is None for r in cand + inc):
        raise ValueError("accept rule 'total' needs a score for every episode")
    c, i = metrics(cand, w_s, w_t, per), metrics(inc, w_s, w_t, per)
    dJ = round(c.J - i.J, 6)
    dscore = round(c.mean_score - i.mean_score, 2) if c.mean_score is not None and i.mean_score is not None else None
    s_c, s_i = sum(r["score"] for r in cand), sum(r["score"] for r in inc)

    def _t(rs: list[dict]):
        ts = [r.get("cycle_time") for r in rs]
        return None if any(t is None for t in ts) else sum(ts)

    t_c, t_i = _t(cand), _t(inc)
    fmt = lambda t: "unknown" if t is None else f"{t:g}"  # noqa: E731
    head = (f"total score {s_i:g} -> {s_c:g}, total time {fmt(t_i)} -> {fmt(t_c)} (rule total, not in the paper) "
            f"on {len(common)} common instances"
            + (f" ({len(crashed)} candidate episode(s) without a result counted as score 0)" if crashed else ""))
    if s_c > s_i:
        better = True
    elif s_c == s_i and t_c is not None and t_i is not None and t_c < t_i:
        better = True
    else:
        better = False
    return Comparison(not better, f"{'better' if better else 'not better'}: {head}", len(common), i, c, dJ, dscore, None)


def rejected_streak(accepted: list[bool], k: int) -> bool:
    """True when the last k iterations (measured or invalid) all ended without an accepted update."""
    return k > 0 and len(accepted) >= k and not any(accepted[-k:])


def degrades(cand: list[dict], inc: list[dict], cycle_tol: float = 0.0, tiebreak: str | None = None,
             cycle_rule: str = "mean", quantum: float = 0.0) -> tuple[bool, str]:
    """(reject?, reason) of compare()."""
    r = compare(cand, inc, cycle_tol, tiebreak=tiebreak, cycle_rule=cycle_rule, quantum=quantum)
    return r.bad, r.why


# ---------------------------------------------------------------- termination
def progressed(step: dict, eps: float, tiebreak: str | None = None) -> bool:
    """Did a measured iteration move the incumbent forward?

    step = {"accepted": bool, "dJ": float | None, "dscore": float | None}, dJ/dscore paired
    on that iteration's acceptance instances. Only an accepted update with dJ > eps counts;
    with tiebreak="score", so does an accepted update with dJ within eps and a higher mean score."""
    if not step.get("accepted") or step.get("dJ") is None:
        return False
    if step["dJ"] > eps:
        return True
    return tiebreak == "score" and step["dJ"] >= -eps and (step.get("dscore") or 0) > 0


def plateau(steps: list[dict], patience: int, eps: float, tiebreak: str | None = None) -> bool:
    """True when none of the last `patience` measured iterations made progress ("until
    performance reaches a plateau"). `steps` holds only iterations whose candidate was
    measured by acceptance rehearsal; invalid updates are the job of failing()."""
    if patience <= 0 or len(steps) < patience:
        return False
    return not any(progressed(s, eps, tiebreak) for s in steps[-patience:])


def failing(verdicts: list[str], patience: int) -> bool:
    """True when the last `patience` updates all failed before rehearsal (no valid candidate):
    the loop "terminates with failure reasons"."""
    if patience <= 0 or len(verdicts) < patience:
        return False
    return all(v.startswith("INVALID") for v in verdicts[-patience:])
