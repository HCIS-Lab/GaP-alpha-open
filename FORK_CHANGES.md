# GaP-alpha：與上游 graph-as-policy 的差異

GaP-alpha fork 自 [graph-robots/graph-as-policy](https://github.com/graph-robots/graph-as-policy)，起點是上游 commit `71549e1`，之後同步到 `e572392`（這段上游只改了 README 和 docs：CoRL 引用、agentic-self-learning 的連結）。上游以 Apache License 2.0 授權，見 `LICENSE`、`NOTICE.md`。依授權第 4(b) 條，以下列出 GaP-alpha 修改或新增的檔案。

## 新增

| 路徑 | 內容 |
|---|---|
| `gap_alpha/` | 論文 §4.2 和附錄 E「rehearsal-based graph optimization」的實作：rehearse、逐節點失敗分析、只用 typed action set 的局部 Graph Update、接受或退回；本機多 GPU 的 job 執行器（`launcher.py`、`jobs/`）。說明和與論文的差異在 `gap_alpha/README.md`。 |
| `gap/runtime/rehearsal.py` | Rehearsal 記錄器（論文 §4.2：每個節點前後的機器人、物體狀態與接觸）。只有設了 `GAP_REHEARSAL_TIMELINE` 才會啟用，沒設時行為和上游完全相同。 |
| `gap/runtime/warmup.py` | 選用的 warm-up（`GAP_WARMUP=1`）：在計時開始前對感知 bundle 和 cuRobo planner 各做一次丟棄式呼叫（論文 §5.2）。 |
| `gap/envs/vab_fresh.py` | LIBERO-Object variance suite 的新場景取樣（seed ≥ 100000），論文 §4.2 的「fresh task instances」。 |
| `gap/envs/robotwin_env.py`、`gap/envs/robotwin_server.py` | RoboTwin 模擬器橋接。 |
| `gap/envs/robodojo_env.py`、`gap/envs/robodojo_server.py` | RoboDojo（Isaac Sim）橋接：官方的 action 預算；`GAP_ROBODOJO_TIMELINE` 開啟時寫出 GaP-alpha 分析用的逐 action ground-truth 時間軸；planner 專用的關節範圍（`GAP_ROBODOJO_PLANNER_JOINT_LIMITS`）。 |
| `gap-core/src/gap_core/rpc/broker.py`、`attach.py` | 共用感知 server（`GAP_SHARED_TOOLS=1`）：同一張 GPU 上的多個 episode 共用一個 sam3 和 grounding-dino server。 |
| `gap-core/tests/_shared_episode.py`、`gap-core/tests/test_rpc_shared.py` | 共用感知 server 的測試。 |
| `robotwin-skills/` | 給 RoboTwin／RoboDojo 雙臂平台用的 skill registry。`grasping-direct-ik`、`transporting-objects` 是我們改寫的版本，其他項目是指向 `../../../open-robot-skills/` 的 symlink，需要把 [open-robot-skills](https://github.com/graph-robots/open-robot-skills) clone 在 repo 的旁邊。 |
| `patches/open-robot-skills-vlm-claude_code.patch` | open-robot-skills 的 `tools/vlm` 加上 claude_code provider。 |
| `patches/open-robot-skills-curobo-build-isolation.patch` | open-robot-skills 根目錄和 `tools/curobo` 的 `pyproject.toml` 拿掉同一個 `no-build-isolation-package` 設定，`gap skills install curobo` 才能在全新環境安裝。 |
| `patches/open-robot-skills-curobo-mesh-collision.patch` | open-robot-skills 的 `tools/curobo/_curobo_impl.py` 修正釘住的 cuRoboV2 `4ea7736` 兩個 mesh 碰撞 bug：mesh 距離查詢上限太小，小物體會和所有碰撞球相撞（上游 curobo PR #682 修的問題）；同名 mesh 換了形狀仍用快取裡的舊形狀。另在 `tests/test_curobo.py` 加回歸測試。 |
| `patches/open-robot-skills-transport-frame-fix.patch` | open-robot-skills `transporting-objects` 的 cuRobo fallback 補上 `tcp_offset`。 |
| `patches/robodojo-gap-bridge.patch` | RoboDojo 的 `CuroboPlanner`：run-time 障礙物、碰撞球、planner 專用關節範圍（RoboDojo bridge 需要）。 |

## 修改

| 路徑 | 修改 |
|---|---|
| `gap/agent/llm.py` | 新增 `claude_code` LLM provider（Claude Agent SDK，透過已登入的 `claude` CLI，不需要 API key）。`LlmConfig.effort`（`GAP_LLM_EFFORT`）設定 claude_code 的 effort，也納入 LLM 快取的 key。 |
| `gap/agent/config.py` | pipeline YAML 的 `llm:` 區塊可以設 `effort`。 |
| `gap/cli/generate.py` | `--provider` 新增 `claude_code` 選項。 |
| `gap/cli/run.py` | `gap run --sim` 依 suite 名稱選 backend：`libero*`、`robotwin*`、`robodojo*`。新增 `--seed`（或 `GAP_SIM_SEED`）：執行前用這個 seed reset，LIBERO/VAB 依此選第 (seed−1) mod n_inits 個預設擺位，和 `gap benchmark` 的 trial 一致。 |
| `gap/envs/loader.py` | VAB 的 seed ≥ 100000 改用 `vab_fresh` 取樣的新場景；較小的 seed 行為不變。 |
| `gap/envs/registry.py` | 註冊 `robotwin_*`、`robodojo_*` 環境。 |
| `gap/connector/sim.py` | 環境可以提供自己的 `connector_class`，讓 RoboTwin／RoboDojo 在模擬器內規劃動作。 |
| `gap/runtime/execute.py` | 設了 `GAP_REHEARSAL_TIMELINE` 時，把 rehearsal 記錄器接到執行器原有的節點 hook 和子圖出口 hook（串接，不取代原本的 hook）；`GAP_WARMUP=1` 時先做 warm-up。 |
| `gap/runtime/context.py`、`gap/runtime/nodes.py`、`gap/runtime/tracing.py` | trace 記錄每次 tool 呼叫本身的耗時（`dt_ms`），供論文 §5.2 的執行時間拆解。 |
| `gap/runtime/tool_bundle_manager.py` | 設了 `GAP_SHARED_TOOLS_DIR`／`GAP_SHARED_TOOLS_BUNDLES` 時，列出的 bundle 接到共用 server。 |
| `gap-core/src/gap_core/rpc/client.py` | `GAP_LOCAL_VENV_ROOT`：可以用預先解開在本機磁碟的 bundle venv 啟動 tool server。 |
| `gap/skills/capability.py` | `gap doctor` 檢查 claude_code provider：SDK 有沒有安裝，`claude` CLI 有沒有登入。 |
| `gap-core/tests/test_rpc_roundtrip.py`、`tests/runtime/test_tool_bundle_manager.py` | 對應上面兩項的測試。 |
| `pyproject.toml`、`uv.lock` | 新增 optional extra `claude`（`claude-agent-sdk`）。拿掉 `[tool.uv] no-build-isolation-package = ["nvidia-curobo"]`：這是 cuRobo v0.7 安裝時要編譯 CUDA 的設定，釘住的 cuRoboV2 安裝時不編譯，設定反而讓全新 venv 的 `uv sync` 失敗（`No module named 'setuptools'`）；`uv.lock` 不受影響。 |
| `README.md` | 開頭加上 GaP-alpha 的說明。 |
| `.gitignore` | 忽略 `tmp/` 和機器自己的 `gap_alpha/env.sh`。 |
