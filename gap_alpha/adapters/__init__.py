"""Task adapters: everything the self-learning loop needs that depends on the simulator and task.

An adapter provides
  name, unit, per               cycle-time unit ("s", "actions") and the throughput scale
  pool(spec) -> list            the belief space B as a set of instance ids the loop samples from
                                (held-out test instances are never in it)
  episode_argv(graph, inst, out) the local job command that rehearses `graph` on one instance (launcher.py)
  batch_size(), batch_argv(items, manifest)   optional: several episodes in one job on one GPU (jobs/batch.sh)
  skills                        optional: the skill registry its graphs are checked against (update.configure)
  classify(ep_dir)              ("ok", "", 0) | ("retry", why, wait_s) for a finished job
  analyze(rdir, title, it)      -> (stats with stats["results"], diags, report_md)  [App. E.2 feedback]
  evidence(ws, rdir, diags)     optional raw evidence for --evidence full
"""
from __future__ import annotations


def get(name: str):
    if name == "robodojo_tubes":
        from adapters.robodojo_tubes import RoboDojoTubes
        return RoboDojoTubes()
    if name == "libero":
        from adapters.libero import Libero
        return Libero()
    raise ValueError(f"unknown task adapter {name!r} (robodojo_tubes, libero)")


def parse_ranges(spec: str) -> list[int]:
    """'0-4,25-54' -> [0..4, 25..54]."""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out
