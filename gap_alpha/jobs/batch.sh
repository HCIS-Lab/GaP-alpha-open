#!/bin/bash
# Several episodes in ONE job on one GPU, SLOTS at a time:
#
#   bash gap_alpha/jobs/batch.sh <episode_script> <manifest> [slots]
#
# Each manifest line holds one episode script's arguments, tab separated (episode_libero.sh: graph,
# suite/task, seed, out dir; episode_robodojo.sh: graph, layout, out dir). Every episode is a separate run of
# the episode script, so it keeps its own timeout, DONE file and recording; the self-learning loop tracks
# episodes one by one. The loop starts this through launcher.py when GAP_ALPHA_BATCH > 1 (adapters/*.py).
#
# GAP_SHARED_TOOLS=1: ONE sam3 and ONE grounding-dino server for all of the job's episodes, owned by a broker
# (gap-core/src/gap_core/rpc/broker.py) on Unix sockets in a private dir. They are most of an episode's GPU
# memory, so several episodes then fit one card. Each episode keeps its own simulator, geometry and vlm
# servers. A shared server lost mid-call marks the attached episodes with "[shared-tools] INFRA:", which the
# adapters' classify() reruns as infrastructure. If the broker does not come up, the episodes run with
# private servers, one at a time.
set -uo pipefail
EP=${1:?episode script}; MANIFEST=${2:?manifest}; SLOTS=${3:-1}
[ -f "$EP" ] || { echo "no episode script $EP"; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export GAP_ALPHA_REPO=${GAP_ALPHA_REPO:-$(cd "$HERE/../.." && pwd)}
echo "batch job on $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-?}: $(wc -l < "$MANIFEST") episode(s), $SLOTS slot(s), $(basename "$EP")"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i "${CUDA_VISIBLE_DEVICES%%,*}" 2>/dev/null

unset GAP_SHARED_TOOLS_DIR GAP_SHARED_TOOLS_BUNDLES  # one job's sockets: never inherited from the submitter
BROKER=; SD=; BROKER_RC=
stop_broker() {  # TERM the broker (it closes its servers), KILL after $1 s; BROKER_RC = its exit status
  local i
  kill -TERM "$BROKER" 2>/dev/null
  for ((i = 0; i < 5 * $1; i++)); do kill -0 "$BROKER" 2>/dev/null || break; sleep 0.2; done
  kill -KILL "$BROKER" 2>/dev/null
  wait "$BROKER" 2>/dev/null; BROKER_RC=$?
  rm -rf "$SD"; BROKER=; SD=
}
if [ "${GAP_SHARED_TOOLS:-0}" = 1 ]; then
  why=
  if SD=$(mktemp -d "${GAP_SHARED_TOOLS_SOCKROOT:-/tmp}/gapsh-XXXXXX"); then  # mode 0700
    trap '[ -n "$BROKER" ] && kill -TERM "$BROKER" 2>/dev/null; [ -n "$SD" ] && rm -rf "$SD"' EXIT
    # shellcheck source=/dev/null
    ( source "${GAP_ALPHA_ENV:-$GAP_ALPHA_REPO/gap_alpha/env.sh}"
      exec "$GAP_PY" -m gap_core.rpc.broker serve --dir "$SD" --bundles "${GAP_SHARED_TOOLS_SERVE:-sam3,grounding-dino}" ) &
    BROKER=$!
    # READY (the served bundles, written once every socket listens) takes well under a second: no server boots yet
    t_end=$(( $(date +%s) + ${GAP_SHARED_READY_TIMEOUT_S:-300} ))
    until [ -s "$SD/READY" ]; do
      kill -0 "$BROKER" 2>/dev/null || { why="the broker exited"; break; }
      [ "$(date +%s)" -ge "$t_end" ] && { why="no READY within ${GAP_SHARED_READY_TIMEOUT_S:-300} s"; break; }
      sleep 0.2
    done
  else
    SD=; why="cannot create a socket dir under ${GAP_SHARED_TOOLS_SOCKROOT:-/tmp}"
  fi
  if [ -z "$why" ]; then
    export GAP_SHARED_TOOLS_DIR=$SD GAP_SHARED_TOOLS_BUNDLES=$(cat "$SD/READY")
    echo "shared tools: ready ($GAP_SHARED_TOOLS_BUNDLES in $SD, broker pid $BROKER, $SLOTS slot(s))"
  else
    [ -n "$BROKER" ] && stop_broker 10
    echo "shared tools: broker not ready ($why${BROKER_RC:+, rc $BROKER_RC}); running unshared with 1 slot"
    SLOTS=1
  fi
fi
# Peak GPU memory of this job's processes, for sizing slots.
VRAM_PEAK=$(mktemp "${TMPDIR:-/tmp}/vram-peak-XXXXXX")
(
  peak=0
  while sleep 15; do
    cur=0
    while IFS=', ' read -r pid mem; do
      [ -n "$pid" ] && [ -O "/proc/$pid" ] && cur=$((cur + ${mem%% *}))
    done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -i "${CUDA_VISIBLE_DEVICES%%,*}" 2>/dev/null)
    [ "$cur" -gt "$peak" ] && { peak=$cur; echo "$peak" > "$VRAM_PEAK"; }
  done
) &
VS=$!
tr '\t' ' ' < "$MANIFEST" | xargs -P "$SLOTS" -L 1 bash "$EP"
if [ -n "$BROKER" ]; then  # normally no episode is attached any more; the broker prints its stats per bundle
  stop_broker 60
  echo "shared tools: broker exited rc $BROKER_RC"
fi
kill "$VS" 2>/dev/null
echo "vram_peak_mib: $(cat "$VRAM_PEAK" 2>/dev/null || echo n/a) (this user's processes on the GPU, $SLOTS slot(s))"
rm -f "$VRAM_PEAK"
echo "batch done: $(date)"
