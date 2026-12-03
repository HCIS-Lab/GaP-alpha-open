"""The rehearsal feedback F given to the Graph Update agent, in the format of the paper's App. E.2.

App. E.2 ("Sample Feedback") has, in this order:
  Summary.                       a short paragraph: what succeeds, where the failures arise
  Iteration j Feedback           the terminal task metric over the N rehearsed environments
  Node | Validation | Feedback   per node: pass rate k/N over the environments, and what the
                                 validation checks
  Representative Failure Cases   per failing environment/node: gripper open fraction, object
                                 height, contact list, what the node returned, elapsed time
  Optimization signal.           what the next graph update should revise

Adapters compute the content (they know the task's objects and success criterion); this
module only fixes the format, so every task produces the same kind of report.

Node validation, per environment: a node (subgraph) passes in an environment when all of its
`validate=True` checkpoints passed every time it exited there; a node that was entered there
but died inside (left through on_error, or still running when the episode ended) failed its
validation (the adapters add a failed check for it flagged `synthetic`, since no checkpoint is
evaluated then); an environment where the node was never reached counts as not passed. The
column keeps E.2's k/N and says how N splits: evaluated e (checkpoints actually run), died
inside d (synthetic failures), not reached r. The Summary calls a node failing only where it
failed in an environment that reached it.
"""
from __future__ import annotations

from collections import Counter, defaultdict


def node_validation(episodes: list[dict], order: list[str] | None = None) -> list[dict]:
    """episodes: [{"id", "checks": [{"node", "name", "passed", "validate"}], ...}] (valid episodes only).

    Returns one row per node: passed (k), total (N), reached, evaluated, died (entered but never
    exited normally: only synthetic checks), not_reached, failed_in (episode ids)."""
    n = len(episodes)
    per: dict[str, dict] = defaultdict(lambda: {"passed": 0, "reached": 0, "died": 0, "failed_in": [], "names": set()})
    for ep in episodes:
        seen: dict[str, bool] = {}
        died: set[str] = set()
        for c in ep.get("checks", []):
            if not c.get("validate", True):
                continue
            seen[c["node"]] = seen.get(c["node"], True) and bool(c["passed"])
            if c.get("synthetic"):
                died.add(c["node"])
            else:
                per[c["node"]]["names"].add(c["name"])
        for node, ok in seen.items():
            per[node]["reached"] += 1
            per[node]["passed"] += ok
            per[node]["died"] += node in died
            if not ok:
                per[node]["failed_in"].append(ep["id"])
    keys = list(order or []) + sorted(k for k in per if k not in (order or []))
    rows = []
    for k in keys:
        if k not in per:
            continue
        p = per[k]
        rows.append({"node": k, "passed": p["passed"], "total": n, "reached": p["reached"], "died": p["died"],
                     "evaluated": p["reached"] - p["died"], "not_reached": n - p["reached"],
                     "failed_in": p["failed_in"], "checks": sorted(p["names"])})
    return rows


def _reached(r: dict) -> int:
    return r.get("reached", r["total"] - r.get("not_reached", 0))


def summary(rows: list[dict], terminal_name: str, terminal: float, causes: Counter, outcome: str | None = None) -> str:
    """Templated Summary paragraph (the paper's is prose about which stages succeed and fail).
    A node is failing only if it failed where it was reached; never-reached is said separately."""
    good = [r["node"] for r in rows if r["total"] and r["passed"] == r["total"]]
    partial = [r for r in rows if r["total"] and r["passed"] == _reached(r) < r["total"] and _reached(r)]
    bad = [r for r in rows if r["total"] and r["passed"] < _reached(r)]
    s = []
    if good:
        s.append(f"{', '.join(good)} {'passes' if len(good) == 1 else 'pass'} validation in every sampled environment")
    if partial:
        s.append(", ".join(f"{r['node']} passes wherever it was reached (not reached in {r['not_reached']})" for r in partial))
    if bad:
        worst = min(bad, key=lambda r: r["passed"] / _reached(r))
        s.append(f"failures arise in {', '.join(r['node'] for r in bad)}; the lowest pass rate where reached is "
                 f"{worst['node']} (passed in {worst['passed']} of the {_reached(worst)} environments that reached it"
                 + (f"; in {worst['died']} it died inside before its exit" if worst.get("died") else "") + ")")
    if outcome:
        s.append(outcome)
    if causes:
        c, m = causes.most_common(1)[0]
        s.append(f"the most common episode ending is: {c} ({m}x)")
    s.append(f"terminal {terminal_name} is {terminal:.2f}")
    return "In this rehearsal, " + "; ".join(s) + "."


def render(*, title: str, iteration: int, n: int, terminal_name: str, terminal: float, extra_metrics: str,
           rows: list[dict], validation_text: dict[str, str], node_feedback: dict[str, str],
           causes: Counter, cases: list[dict], signal: list[str], notes: list[str] | None = None,
           outcome: str | None = None) -> str:
    """cases: [{"env": id, "node": node, "headline": str, "lines": [str]}] (already chosen as representative)."""
    L = [f"# {title}", ""]
    L.append("**Summary.** " + summary(rows, terminal_name, terminal, causes, outcome))
    L.append("")
    L.append(f"## Iteration {iteration} Feedback — terminal {terminal_name}: {terminal:.2f} over {n} environments")
    if extra_metrics:
        L.append(extra_metrics)
    L.append("")
    L.append("| Node | Validation | Feedback |")
    L.append("|---|---|---|")
    for r in rows:
        rate = r["passed"] / r["total"] if r["total"] else 0.0
        if r.get("died"):  # E.2's k/N, then how N splits (only when some failures were never evaluated)
            nr = f"; evaluated {r['evaluated']}, died inside before its exit {r['died']}" + (
                f", not reached {r['not_reached']}" if r["not_reached"] else "")
        else:
            nr = f"; not reached in {r['not_reached']}" if r["not_reached"] else ""
        what = validation_text.get(r["node"], ", ".join(r["checks"]))
        fb = node_feedback.get(r["node"], "")
        L.append(f"| {r['node']} | {rate:.2f} ({r['passed']}/{r['total']}{nr}) | {what}{(' ' + fb) if fb else ''} |")
    for node, fb in node_feedback.items():  # nodes without validate=True checkpoints still get their physical feedback
        if node not in {r["node"] for r in rows}:
            what = "— (end-node recovery actions)" if node.endswith(".recovery") else "— (no validate=True checkpoint)"
            L.append(f"| {node} | {what} | {fb} |")
    L.append("")
    if causes:
        L.append("How the episodes ended: " + "; ".join(f"{m}x {c}" for c, m in causes.most_common()) + ".")
        L.append("")
    L.append("## Representative Failure Cases")
    if not cases:
        L.append("- none: every rehearsed environment succeeded.")
    for c in cases:
        L.append(f"- **env {c['env']}, {c['node']}**: {c['headline']}")
        for x in c["lines"]:
            L.append(f"    {x}")
    L.append("")
    L.append("## Optimization signal")
    L.extend(signal or ["- no dominant node-level failure; reduce cycle time without lowering the success rate."])
    for x in notes or []:
        L.append("")
        L.append(x)
    return "\n".join(L) + "\n"


def _case_key(f: dict) -> tuple:
    return (f["node"], f.get("kind", f["headline"][:40]))


def pick_cases(failed: list[dict], k: int = 6) -> list[dict]:
    """Representative failure cases: one per distinct (node, cause), most frequent failure mode
    first (ties keep episode order), then fill up to k with further cases of the frequent modes."""
    if k <= 0:
        return []
    count = Counter(_case_key(f) for f in failed)
    first_seen: dict[tuple, int] = {}
    for i, f in enumerate(failed):
        first_seen.setdefault(_case_key(f), i)
    # stable: within a key, episodes stay in input order
    ranked = sorted(range(len(failed)), key=lambda i: (-count[_case_key(failed[i])], first_seen[_case_key(failed[i])], i))
    out_idx: list[int] = []
    seen: set[tuple] = set()
    for i in ranked:
        key = _case_key(failed[i])
        if key not in seen:
            seen.add(key)
            out_idx.append(i)
    for i in ranked:
        if len(out_idx) >= k:
            break
        if i not in out_idx:
            out_idx.append(i)
    return [failed[i] for i in out_idx[:k]]
