# GaP-alpha environment for this machine. Copy it and edit the copy:
#
#   cp gap_alpha/env.example.sh gap_alpha/env.sh      # gap_alpha/env.sh is git-ignored
#
# or keep your copy elsewhere and point GAP_ALPHA_ENV at it. Every rehearsal job (gap_alpha/jobs/*.sh) and the
# Graph Update agent's static check (update.py) source it. Values already set in the environment win.
#
# Workspace layout this file assumes (README §0):
#   <workspace>/graph-as-policy/     this repo, cloned under that name (open-robot-skills finds GaP at ../graph-as-policy)
#   <workspace>/open-robot-skills/   https://github.com/graph-robots/open-robot-skills
#   <workspace>/RoboDojo/            optional, only for the RoboDojo adapter

_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export GAP_ALPHA_REPO=${GAP_ALPHA_REPO:-$(cd "$_here/.." && pwd)}
export GAP_ALPHA_WORKSPACE=${GAP_ALPHA_WORKSPACE:-$(dirname "$GAP_ALPHA_REPO")}

# Interpreter and CLI: this repo's venv. PYTHONPATH puts this checkout first, so `import gap` / `gap_core`
# resolve here even when the venv was built from another checkout.
export GAP_PY=${GAP_PY:-$GAP_ALPHA_REPO/.venv/bin/python}
export GAP=${GAP:-$GAP_ALPHA_REPO/.venv/bin/gap}
export PYTHONPATH=$GAP_ALPHA_REPO:$GAP_ALPHA_REPO/gap-core/src${PYTHONPATH:+:$PYTHONPATH}
export PATH=$GAP_ALPHA_REPO/.venv/bin:$PATH

# Skill registry: the full open-robot-skills checkout (perception, grasping, the cuRobo bundle, ...).
# The RoboDojo adapter uses robotwin-skills/ in this repo instead (its jobs set that themselves).
export GAP_SKILLS_PATH=${GAP_SKILLS_PATH:-$GAP_ALPHA_WORKSPACE/open-robot-skills}

# LIBERO / VAB simulators: the third_party/ submodules (`git submodule update --init --recursive`).
export GAP_VAB_ROOT=${GAP_VAB_ROOT:-$GAP_ALPHA_REPO/third_party/Variational-Automation-Benchmark}
export GAP_LIBERO_PRO_ROOT=${GAP_LIBERO_PRO_ROOT:-$GAP_ALPHA_REPO/third_party/LIBERO-PRO}

# Headless MuJoCo.
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}

# LLM (graph generation, the Graph Update agent's checkpoint author) and the runtime VLM tool.
#   gap/agent/llm.py         reads GAP_LLM_PROVIDER / GAP_LLM_MODEL / GAP_LLM_EFFORT
#   open-robot-skills vlm    reads GAP_VLM_PROVIDER / GAP_VLM_MODEL / GAP_VLM_EFFORT (falls back to GAP_LLM_*)
# claude_code uses the local `claude` CLI login; openrouter / vertex need their API keys (see docs/).
export GAP_LLM_PROVIDER=${GAP_LLM_PROVIDER:-claude_code}
export GAP_LLM_MODEL=${GAP_LLM_MODEL:-claude-sonnet-5-5}
export GAP_VLM_PROVIDER=${GAP_VLM_PROVIDER:-claude_code}
export GAP_VLM_MODEL=${GAP_VLM_MODEL:-claude-sonnet-5-5}
# The vlm tool's claude_code backend starts the claude CLI per request; give a slow start-up 5 min.
export CLAUDE_CODE_STREAM_CLOSE_TIMEOUT=${CLAUDE_CODE_STREAM_CLOSE_TIMEOUT:-300000}

# Tool bundles are started with `uv run --project <bundle>` and sync their venv on first use. cuRoboV2 needs
# no CUDA toolkit: it compiles its kernels at run time through cuda.core / NVRTC from pip wheels (the first
# plan of a fresh process takes ~20 s for that).

# Model weights (sam3 is gated: accept its licence on Hugging Face and set HF_TOKEN once, or pre-download
# and set HF_HUB_OFFLINE=1).
# export HF_HOME=$HOME/.cache/huggingface
# export HF_TOKEN=...

# Per-call RPC reply timeout for tool bundles (default 600 s): the first sam3 / grounding-dino call loads
# torch and the weights lazily, which can take longer on a cold disk.
export GAP_TOOL_CALL_TIMEOUT_S=${GAP_TOOL_CALL_TIMEOUT_S:-3600}

# The perceiving-objects skill can cache found perceptions per graph dir; a rerun of the same instance would
# then replay the failed attempt's perception. Off, so every attempt perceives from scratch.
export GAP_PERCEPTION_CACHE=${GAP_PERCEPTION_CACHE:-0}

# Rehearsal jobs (launcher.py): GPUs, jobs per GPU, and batch jobs with shared perception servers.
# export GAP_ALPHA_GPUS=0,1
# export GAP_ALPHA_JOBS_PER_GPU=1
# export GAP_ALPHA_BATCH=4 GAP_ALPHA_SLOTS=2 GAP_SHARED_TOOLS=1   # with selflearn.py --shared-tools
# export GAP_ALPHA_TMP=/path/on/local/disk                         # agent workspaces and skill caches

# RoboDojo (only for --adapter robodojo_tubes; RoboDojo must carry patches/robodojo-gap-bridge.patch).
# export GAP_ROBODOJO_ROOT=$GAP_ALPHA_WORKSPACE/RoboDojo
# export GAP_ROBODOJO_PYTHON=/path/to/robodojo/env/bin/python
# export GAP_ROBODOJO_TASK=insert_tubes
# export GAP_ROBODOJO_PLANNER_JOINT_LIMITS=one-turn                 # one-turn (default) | front | urdf | JSON
# export GAP_ROBODOJO_XDG_CACHE=/path/on/local/disk/isaac-cache      # Isaac's shader / kit cache
# export GAP_ROBODOJO_KIT_ARGS="..."                                 # extra Isaac Kit flags
# export GAP_ROBODOJO_STARTUP_TIMEOUT_S=1500                         # cold Isaac start-up
unset _here
