#!/bin/bash
# GaP-alpha rehearsal: one graph on one RoboDojo layout (adapters/robodojo_tubes.py):
#
#   bash gap_alpha/jobs/episode_robodojo.sh <graph_dir> <layout> <out_dir>
#
# The loop starts it through launcher.py, which sets CUDA_VISIBLE_DEVICES; it also runs by hand.
# Runs `gap run <graph> --sim robodojo_<task>/<layout>` (GAP_ROBODOJO_TASK, default insert_tubes) with the
# official action budget and the privileged per-action timeline the self-learning analysis reads
# (GAP_ROBODOJO_TIMELINE). RoboDojo itself must carry patches/robodojo-gap-bridge.patch (README §0).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export GAP_ALPHA_REPO=${GAP_ALPHA_REPO:-$(cd "$HERE/../.." && pwd)}
# shellcheck source=/dev/null
source "${GAP_ALPHA_ENV:-$GAP_ALPHA_REPO/gap_alpha/env.sh}"
export GAP_SKILLS_PATH=${GAP_ROBODOJO_SKILLS_PATH:-$GAP_ALPHA_REPO/robotwin-skills}
# Optional site file with the RoboDojo runtime (GAP_ROBODOJO_ROOT / _PYTHON / _KIT_ARGS / _XDG_CACHE, ...).
[ -n "${GAP_ROBODOJO_VARS:-}" ] && [ -f "$GAP_ROBODOJO_VARS" ] && source "$GAP_ROBODOJO_VARS"
TASK_NAME=${GAP_ROBODOJO_TASK:-insert_tubes}
# RoboDojo names its eval_result/ dir by start second; two episodes starting in the same second would share
# (and clobber) each other's video stream files. Make it unique per episode.
export ROBODOJO_RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)_p$$"
GRAPH=${1:?graph dir}
L=${2:?layout}
OUT=${3:?out dir}
# Per-graph episode settings: <graph dir>.env next to the graph (e.g. GAP_VLM_MODEL), so two graphs of a
# held-out pair can run in one batch job with their own runtime VLM.
GRAPH_ENV=${GRAPH%/}.env
[ -f "$GRAPH_ENV" ] && source "$GRAPH_ENV"
mkdir -p "$OUT"
rm -f "$OUT/timeline.jsonl" "$OUT/DONE"
{ echo "graph=$GRAPH"; echo "layout=$L"; echo "task=$TASK_NAME"; echo "job=local"; echo "node=$(hostname)";
  echo "gpu=${CUDA_VISIBLE_DEVICES:-}";
  echo "llm=${GAP_LLM_MODEL:-} vlm=${GAP_VLM_MODEL:-${GAP_LLM_MODEL:-}} effort=${GAP_VLM_EFFORT:-${GAP_LLM_EFFORT:-}}";
  echo "shared_tools=${GAP_SHARED_TOOLS_BUNDLES:-}"; echo "perception_cache=${GAP_PERCEPTION_CACHE:-1}";
  echo "robodojo_root=${GAP_ROBODOJO_ROOT:-} python=${GAP_ROBODOJO_PYTHON:-} xdg_cache=${GAP_ROBODOJO_XDG_CACHE:-}";
  echo "planner_joint_limits=${GAP_ROBODOJO_PLANNER_JOINT_LIMITS:-default}";
  [ -f "$GRAPH_ENV" ] && echo "graph_env=$GRAPH_ENV: $(tr '\n' ' ' < "$GRAPH_ENV")"; } > "$OUT/config.txt"
export GAP_ROBODOJO_LOG=$OUT/robodojo_server.log
export GAP_ROBODOJO_TIMELINE=$OUT/timeline.jsonl
cd "$GAP_ALPHA_REPO"
# Episode timeout (EP_TIMEOUT_S, default 2700 s): a graph that hangs is a FAILED episode, so a synthetic
# 0-reward line is written for it. Any other exit without a reward line (Isaac crash or segfault, server
# death, OOM, import error, ...) is NOT a graph failure: it gets the "no result: gap run exited rc=N" marker,
# which the adapter retries (classify) and analyze.load_episode treats as invalid.
EP_TIMEOUT_S=${EP_TIMEOUT_S:-2700}
T0=$(date +%s)
timeout -k 60 "$EP_TIMEOUT_S" "$GAP" run "$GRAPH" --sim "robodojo_$TASK_NAME/$L" --trace-dir "$OUT" 2>&1 | tee "$OUT/gap_run.log"
RC=${PIPESTATUS[0]}
EL=$(( $(date +%s) - T0 ))
if ! grep -q "^reward:" "$OUT/gap_run.log"; then
  # 124: timeout fired (TERM); 137: TERM ignored and the -k KILL followed. A 137 before the timeout
  # elapsed is some other SIGKILL (e.g. the OOM killer), i.e. an infrastructure death.
  if [ "$RC" = 124 ] || { [ "$RC" = 137 ] && [ "$EL" -ge "$EP_TIMEOUT_S" ]; }; then
    echo "reward: 0.0000  success=False  (killed by episode timeout)" | tee -a "$OUT/gap_run.log"
  else
    echo "no result: gap run exited rc=$RC after ${EL}s" | tee -a "$OUT/gap_run.log"
  fi
fi
echo "rc=$RC" > "$OUT/DONE"
