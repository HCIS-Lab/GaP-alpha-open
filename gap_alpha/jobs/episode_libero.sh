#!/bin/bash
# Run ONE GaP episode of a LIBERO / VAB task (the self-learning loop's rehearsal unit, adapters/libero.py):
#
#   bash gap_alpha/jobs/episode_libero.sh <graph_dir> <suite>/<task_id> <seed> <out_dir>
#
# The loop starts it through launcher.py, which sets CUDA_VISIBLE_DEVICES; it also runs by hand.
#
# seed: LIBERO/VAB pick baked init (seed-1) % n_inits (gap/cli/run.py, the same mapping `gap benchmark`
# trials use) -> seeds 1..n_inits are distinct. A seed >= 100000 on a libero_object*variance suite is a
# freshly sampled scene instead (gap/envs/vab_fresh.py: 100001.. held-out test, >= 1000000 training).
# Env knobs: VIDEO=1 records run_video.mp4 (off by default: faster); CHECKPOINTS=off|warn|raise (default
# warn); GAP_EXTRA_ARGS appended to gap run; EP_TIMEOUT_S (default 4800), STARTUP_STALL_S, STARTUP_TIMEOUT_S.
#
# Writes into <out_dir>: gap_run.log (full stdout+stderr), trace/ (gap trace dir), result.json (success,
# reward, exit status, wall/control seconds), rehearsal.jsonl (the rehearsal recording), DONE.
set -uo pipefail
if [ $# -lt 4 ]; then
  echo "usage: $0 <graph_dir> <suite>/<task_id> <seed> <out_dir>" >&2; exit 2
fi
GRAPH=$(readlink -f "$1"); TASK=$2; SEED=$3; OUT=$4
mkdir -p "$OUT"; OUT=$(readlink -f "$OUT")
rm -f "$OUT/DONE" "$OUT/rehearsal.jsonl" "$OUT/result.json" "$OUT/STARTUP_WATCHDOG"  # a rerun must not mix with the old episode

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export GAP_ALPHA_REPO=${GAP_ALPHA_REPO:-$(cd "$HERE/../.." && pwd)}
# shellcheck source=/dev/null
source "${GAP_ALPHA_ENV:-$GAP_ALPHA_REPO/gap_alpha/env.sh}"
export GAP_SIM_SEED=$SEED
export GAP_REHEARSAL_TASK=$TASK
export GAP_REHEARSAL_TIMELINE=$OUT/rehearsal.jsonl
# Warm the booted tool bundles + in-process cuRobo before the recorder's start snap (paper 5.2:
# "We warm up the cuTAMP cache before measuring the execution time"); opt-in with GAP_WARMUP=1.
export GAP_WARMUP=${GAP_WARMUP:-0}

VIDEO_FLAG=--no-video
[ "${VIDEO:-0}" = "1" ] && VIDEO_FLAG=
CK=${CHECKPOINTS:-warn}

{
  echo "host=$(hostname) job=local graph=$GRAPH task=$TASK seed=$SEED"
  echo "gpu=${CUDA_VISIBLE_DEVICES:-}"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null
  "$GAP_PY" -c 'import gap; print("gap from", gap.__file__)'
} 2>&1 | tee "$OUT/gap_run.log"

# Episode tag: `gap run` and everything it spawns inherit GAP_EP_TAG, so the tool servers, which start in
# their own sessions (gap_core.rpc.client, start_new_session), can be found and killed.
EP_TAG="gap-ep-$$-$RANDOM$RANDOM"
kill_tagged() {  # SIGKILL every process of ours whose environment carries this episode's tag
  local d
  for d in /proc/[0-9]*; do
    [ -O "$d" ] || continue
    grep -qxzF "GAP_EP_TAG=$EP_TAG" "$d/environ" 2>/dev/null && kill -KILL "${d#/proc/}" 2>/dev/null
  done
}

T0=$(date +%s.%N)
cd "$OUT"
# Startup watchdog: before the graph's first node has run ("gap.runtime.executor:" in the log), kill the
# episode when the log has not grown for STARTUP_STALL_S (default 20 min), or when startup as a whole passes
# STARTUP_TIMEOUT_S (default 60 min). A tool server stuck while loading (e.g. a hung read on a network file
# system) leaves a silent log; a slow but live startup keeps logging (every tool bundle boot, every warm-up
# step), so it is not killed for silence. The adapter retries such an episode as infrastructure
# (selflearn --max-startup-tries).
STARTUP_STALL_S=${STARTUP_STALL_S:-1200}
STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-3600}
(
  t0=$(date +%s); tq=$t0; last=-1; why=""
  while :; do
    sleep 30
    grep -qF 'gap.runtime.executor:' "$OUT/gap_run.log" && exit 0
    now=$(date +%s); waited=$((now - t0))
    size=$(stat -c %s "$OUT/gap_run.log" 2>/dev/null || echo 0)
    if [ "$size" != "$last" ]; then last=$size; tq=$now; fi
    quiet=$((now - tq))
    [ "$quiet" -ge "$STARTUP_STALL_S" ] && { why="no log output for ${quiet} s"; break; }
    [ "$waited" -ge "$STARTUP_TIMEOUT_S" ] && { why="startup took over ${STARTUP_TIMEOUT_S} s"; break; }
  done
  echo "startup watchdog: the graph did not start ($why); killing the episode (infrastructure)" >> "$OUT/gap_run.log"
  touch "$OUT/STARTUP_WATCHDOG"
  kill_tagged
) &
WD=$!
# Episode timeout (EP_TIMEOUT_S, default 80 min; a cold machine may need a long time to load sam3 and
# JIT-compile cuRobo kernels before the first motion): a graph that hangs is a FAILED episode, not a
# missing one, so write a 0-reward line (as episode_robodojo.sh does). Infrastructure deaths without this
# line are retried by the adapter. Output goes straight to the log, not through `| tee`: a tool server left
# behind by a killed `gap run` would keep the tee pipe open and the episode would never finish.
# shellcheck disable=SC2086
GAP_EP_TAG=$EP_TAG timeout -k 60 "${EP_TIMEOUT_S:-4800}" "$GAP" run "$GRAPH" --sim "$TASK" --seed "$SEED" --trace-dir "$OUT/trace" \
  --checkpoints "$CK" $VIDEO_FLAG ${GAP_EXTRA_ARGS:-} >> "$OUT/gap_run.log" 2>&1
RC=$?
kill "$WD" 2>/dev/null; wait "$WD" 2>/dev/null
kill_tagged  # tool servers a killed `gap run` left behind (normally none: gap tears them down itself)
T1=$(date +%s.%N)
# timeout(1) exits 124, or 137 when the TERM was ignored and -k had to KILL; a 137 that came before the
# time limit is something else (OOM killer, ...) and stays a death to retry.
TIMED_OUT=0
[ "$RC" = 124 ] && TIMED_OUT=1
[ "$RC" = 137 ] && awk -v a="$T0" -v b="$T1" -v l="${EP_TIMEOUT_S:-4800}" 'BEGIN{exit !(b - a >= l)}' && TIMED_OUT=1
[ -e "$OUT/STARTUP_WATCHDOG" ] && TIMED_OUT=1  # killed by the startup watchdog: same marker, before the graph started
grep -q '^reward:' "$OUT/gap_run.log" || [ "$TIMED_OUT" != 1 ] || \
  echo "reward: 0.0000  success=False  (killed by episode timeout)" | tee -a "$OUT/gap_run.log"

"$GAP_PY" - "$OUT/gap_run.log" "$RC" "$T0" "$T1" "$TASK" "$SEED" "$GRAPH" > "$OUT/result.json" <<'PY'
import json, re, sys
log, rc, t0, t1, task, seed, graph = sys.argv[1:8]
text = open(log, errors="replace").read()
def last(pat, cast=str):
    m = re.findall(pat, text, re.M)
    return cast(m[-1]) if m else None
out = {
    "task": task, "seed": int(seed), "graph": graph, "rc": int(rc),
    "wall_s": round(float(t1) - float(t0), 1),
    "status": last(r"^(SUCCESS|FAILURE) \(exit="),
    "exit": last(r"^(?:SUCCESS|FAILURE) \(exit=([^,]*),"),
    "graph_duration_s": last(r"^(?:SUCCESS|FAILURE) \(exit=[^,]*, ([0-9.]+)s\)", float),
    "reward": last(r"^reward: ([0-9.]+)", float),
    "env_success": last(r"^reward: [0-9.]+\s+success=(True|False)"),
    "control_s": last(r"control: ([0-9.]+) s @", float),
    "warmup_s": last(r"^warmup: ([0-9.]+) s", float),
    "control_steps": last(r"× (\d+) steps", int),
    "physical_s": last(r"^physical execution: ([0-9.]+) s", float),
    "checkpoints": len(re.findall(r"^checkpoint: ", text, re.M)),
    "checkpoints_failed": len(re.findall(r"^checkpoint: .*passed=False", text, re.M)),
    "vlm_tournaments_ok": len(re.findall(r"VLM tournament selected box", text)),
    "vlm_tournaments_failed": len(re.findall(r"VLM tournament selection failed", text)),
    "vlm_errors": len(re.findall(r"VLM claude_code request failed", text)),
    "error": last(r"^error: (.*)$"),
}
if out["env_success"] is not None:
    out["env_success"] = out["env_success"] == "True"
print(json.dumps(out, indent=1))
PY
cat "$OUT/result.json" | tee -a "$OUT/gap_run.log"
echo "rc=$RC" > "$OUT/DONE"
echo SANITY_EPISODE_DONE
