# GaP-alpha：依論文描述重現的 GaP self-learning（rehearsal-based graph optimization）

GaP 論文（Chen et al., CoRL 2026, [arXiv 2607.05369](https://arxiv.org/abs/2607.05369)）§4.2 和附錄 E 描述了「在模擬裡 rehearse、把失敗定位到節點、局部修改圖」的 self-learning 迴圈，graph-as-policy 沒有附上這部分的程式碼（軟體 v1 的 roadmap 把它列為 post-v1）。官方在 2026-11 釋出的 [agentic-self-learning](https://github.com/graph-robots/agentic-self-learning)（[arXiv 2611.09030](https://arxiv.org/abs/2611.09030)）是另一篇對照研究的流程：coding agent 讀模擬回饋後改寫整張 `workflow.json`，跑在 RoboSimStudio 上；它不是 §4.2 這種逐節點定位、只用 typed action 局部修改、用同一批實例比較後才接受的迴圈。這裡參考第三方實作 [Imbernoulli/gap-knot](https://github.com/Imbernoulli/gap-knot) 的 harness **架構**，自己重寫一版，盡量照論文描述，命名為 **GaP-alpha**。

gap-knot 沒有 LICENSE，所以**沒有複製它的任何程式碼或 prompt 文字**，只參考它的流程設計（incumbent／candidate 在同一批實例上比較、HISTORY.md、工作區配置）。

## 0. 安裝與執行

GaP-alpha 是 GaP（[graph-as-policy](https://github.com/graph-robots/graph-as-policy)）的 fork。`gap_alpha/` 是論文 self-learning 迴圈的實作；GaP 本體另外加了 claude_code provider、rehearsal 記錄器和 RoboTwin／RoboDojo 橋接（見 repo 根目錄的 `FORK_CHANGES.md`）。所有 rehearsal 都在**本機**跑：迴圈把每個 episode 當成一個背景 job，分散到這台機器的 GPU 上（`gap_alpha/launcher.py`），不需要叢集排程器。

### 0.1 Workspace

```
<workspace>/
  graph-as-policy/      # 這個 repo（目錄名必須是 graph-as-policy，見下方說明）
  open-robot-skills/    # https://github.com/graph-robots/open-robot-skills（robotwin-skills/ 的 symlink 指向這裡）
  RoboDojo/             # 只有 RoboDojo adapter 需要（§0.5）
```

open-robot-skills 用相對路徑找 GaP：根目錄的 `pyproject.toml` 寫 `../graph-as-policy`，每個 tool bundle 寫 `../../../graph-as-policy/gap-core`。所以這個 repo 要 clone 成 `graph-as-policy` 目錄，和上游的 workspace 結構相同；用別的目錄名，`uv sync` 和 `gap skills install` 會找不到 GaP。

```bash
git clone --recurse-submodules https://github.com/HCIS-Lab/GaP-alpha-open.git graph-as-policy
git clone https://github.com/graph-robots/open-robot-skills.git
(cd open-robot-skills && git apply ../graph-as-policy/patches/open-robot-skills-*.patch)   # §0.2
cd graph-as-policy
uv sync --extra grocery --extra claude    # GaP + LIBERO + open-robot-skills（含 cuRobo）+ claude_code provider
uv run gap skills install --all           # 每個 tool bundle 自己的 venv（sam3、grounding-dino、vlm、curobo ...）
export HF_TOKEN=...                        # sam3 的權重是 gated，先在 Hugging Face 同意授權
uv run gap skills check --download        # 預先下載 sam3 + grounding-dino 權重
cp gap_alpha/env.example.sh gap_alpha/env.sh   # 依這台機器修改（git 不追蹤 env.sh）
```

需要：Linux、NVIDIA GPU（一個 episode 尖峰約 11 GB VRAM，24 GB 的卡可以放兩個）、[uv](https://docs.astral.sh/uv/)，以及已登入的 `claude` CLI（Graph Update agent 用 `claude -p` 執行，生成 G₀ 用 `gap generate --provider claude_code`）。用 OpenRouter 或 Vertex 的話，改 `env.sh` 裡的 `GAP_LLM_PROVIDER`／`GAP_VLM_PROVIDER`。

### 0.2 open-robot-skills 的 patch

`patches/` 有四個要套到 open-robot-skills 的 patch（§0.1 的指令已經套用）：

| patch | 內容 |
|---|---|
| `open-robot-skills-curobo-build-isolation.patch` | 拿掉 `no-build-isolation-package = ["nvidia-curobo"]`。這是 cuRobo v0.7 安裝時要編譯 CUDA extension 留下的設定；釘住的 cuRoboV2 安裝時不編譯，設定反而讓全新的 venv 裝不起來（`No module named 'setuptools'`）。沒有這個 patch，`gap skills install curobo` 會失敗 |
| `open-robot-skills-curobo-mesh-collision.patch` | 修正釘住的 cuRoboV2 `4ea7736` 兩個 mesh 碰撞 bug（§0.3 最後一段）。沒有這個 patch，場景裡只要有小物體，`curobo.plan_to_grasp_poses` 就規劃不出來，LIBERO quickstart 會在 `grasp_sg.plan` 中止 |
| `open-robot-skills-vlm-claude_code.patch` | `tools/vlm` 加上 claude_code provider，runtime VLM 也能用 Claude（`GAP_VLM_MODEL`、`GAP_VLM_EFFORT`） |
| `open-robot-skills-transport-frame-fix.patch` | `transporting-objects` 的 fallback 呼叫 `curobo.plan_to_pose` 時補上 `tcp_offset`（§3.1 最後一段） |


### 0.3 cuRobo

和上游 GaP 一樣，cuRobo 只在 **7 軸 Franka（LIBERO／VAB）**上使用，有兩條路：

1. **Connector 的 IK backend**：`gap/connector/core.py` 預設用 `CuRoboBackend`（`gap/connector/ik.py`），在 `gap run` 的 process 裡 import open-robot-skills 的 `gap_skills.tools.curobo._curobo_impl`，`robot.go_to_pose`、`go_to_pose_cartesian`、`solve_ik` 都走 cuRobo。所以 cuRobo（`nvidia-curobo`，`pyproject.toml` 的核心依賴）和 open-robot-skills 都要裝在 GaP 的 venv 裡，`uv sync --extra grocery` 會處理。
2. **圖裡直接呼叫 `curobo.*` tool bundle**：例如 `geometry.build_world_config` 重建碰撞世界，接 `curobo.plan_to_grasp_poses`、`plan_with_grasped_object`，再用 `robot.execute_trajectory` 執行（`grasping-with-planner`、`transporting-objects` 等 skill）。bundle 有自己的 venv（`gap skills install curobo`），預設的 robot 設定是 `franka.yml`。

LIBERO adapter 的 skill registry 是完整的 open-robot-skills（`env.sh` 的 `GAP_SKILLS_PATH`），所以 codegen 和 Graph Update 都看得到 `curobo.*`。釘住的 cuRoboV2 在執行時才透過 `cuda.core`（NVRTC，pip wheel）編譯 kernel，所以安裝和執行都不需要系統的 CUDA toolkit 或 `CUDA_HOME`；每個 process 第一次規劃約多 20 秒。

**cuRoboV2 的 mesh 碰撞 bug（`open-robot-skills-curobo-mesh-collision.patch`）**：open-robot-skills 釘住的 cuRoboV2 `4ea7736` 有兩個 mesh 碰撞的 bug，上游 graph-as-policy 加上 open-robot-skills 會一模一樣地遇到，和 GaP-alpha 的修改無關。

1. **小物體和所有東西都相撞。** `curobo/_src/geom/data/data_mesh.py` 的 `compute_local_sdf[_with_grad]` 把最近點查詢的距離上限設成 mesh 外框對角線的一半，查不到時直接把這個上限當成距離回傳。所以比 mesh 外框對角線一半還大的機器人碰撞球（Franka 最大 6 cm），不論離多遠都被判成穿透。
   - LIBERO 的小物體（外框對角線一半約 4–6 cm）只要在場景裡，IK 就全部不可行（`plan_pose status=N/A`），quickstart 會在 `grasp_sg.plan` 中止。
   - NVlabs 在 curobo PR #682（`e0b1030`）修了這個 bug，但包含修正的 commit 都已經拿掉 open-robot-skills 用到的 `PoseCostMetric` API，所以沒辦法直接換版本。
2. **舊的幾何留在快取裡。** cuRobo 用 mesh 名稱快取 warp mesh，`clear_scene_cache()` 不會清掉。下一次場景裡同名（`scene_0`、`scene_1`……）但形狀不同的 mesh，會被當成第一次載入的形狀來檢查碰撞，可能規劃出穿過障礙物的路徑。

patch 在 `tools/curobo/_curobo_impl.py` import 時包住 cuRobo 的 `MeshData`：每次載入 mesh 後把外框尺寸的下限拉到 0.3 m，讓查詢範圍夠大，範圍內的距離仍是精確值；同名 mesh 的頂點或面不同時就重新載入。它也在 `tests/test_curobo.py` 加了回歸測試 `test_plan_to_grasp_poses_small_mesh_gpu`。Connector 的 IK backend（§0.3 第 1 點）import 的是同一個檔案，所以一起修到。

驗證：
- 原本失敗的場景全部規劃成功：只放 5 cm 方塊、桌面加物體、LIBERO episode 的完整場景、那次失敗的抓取姿態。
- 方塊擋住手部或手腕時仍然失敗，碰撞檢查沒有被關掉。
- quickstart 的 `libero_object_all_variance` task 0（seed 1、2）原本都在 `grasp_sg.plan` 中止，修正後兩個 episode 都成功（reward 1.0）。

雙臂 ARX-X5 平台（RoboDojo、RoboTwin）**不接** cuRobo bundle：bundle 只有 Franka 的設定，所以這兩個平台用 `robotwin-skills/`（只含 geometry、grounding-dino、sam3、vlm 的 registry），運動由模擬器內的 planner 規劃（RoboDojo 自己的 cuRobo，§0.5）。

### 0.4 跑 self-learning 迴圈

```bash
source gap_alpha/env.sh
# G0：GaP 自己的 multi-agent 生成器
gap generate "$(cat task.txt)" --provider claude_code --out runs/g0
# 迴圈（可中斷，重跑同一個指令就續跑；還在跑的 episode 會被接手）
GAP_ALPHA_LIBERO_SUITE=libero_object_all_variance GAP_ALPHA_LIBERO_TASKS=0 \
python gap_alpha/selflearn.py --run runs/sr --adapter libero --g0 runs/g0/task_00 --task task.txt \
    --iters 10 --n 30 --accept-n 100 --belief fresh
```

Rehearsal job 的設定（環境變數，都有預設值）：

| 變數 | 用途 | 預設 |
|---|---|---|
| `GAP_ALPHA_GPUS` | rehearsal 可以用的 GPU，逗號分隔 | `CUDA_VISIBLE_DEVICES`，否則 `nvidia-smi -L` 列出的全部 |
| `GAP_ALPHA_JOBS_PER_GPU` | 每張 GPU 同時幾個 job（`--max-jobs 0` = GPU 數 × 這個值） | 1 |
| `GAP_ALPHA_BATCH`、`GAP_ALPHA_SLOTS` | 一個 job 跑幾個 episode、其中幾個同時跑（`jobs/batch.sh`） | 1、1 |
| `GAP_SHARED_TOOLS` | `1`：batch job 的 episode 共用一個 sam3 + grounding-dino server（它們佔一個 episode 大部分的 VRAM），一張卡可以同時跑 2–3 個 episode；迴圈要加 `--shared-tools` | 關 |
| `GAP_ALPHA_ENV` | 機器的環境設定檔 | `gap_alpha/env.sh` |
| `GAP_ALPHA_TMP` | agent 工作區和 skill 快取（放本機磁碟） | 系統暫存目錄 |
| `GAP_ALPHA_POLL_S` | 迴圈檢查 job 的間隔（秒） | 10 |

一個 episode 也可以手動跑：`bash gap_alpha/jobs/episode_libero.sh <graph> <suite>/<task> <seed> <out>`。每個 episode 寫出 `gap_run.log`、`rehearsal.jsonl`、`result.json`、`DONE`；job 的 stdout 在 `<ep>/job.log`（batch job 在 `<run>/batches/*.log`）。

### 0.5 RoboDojo（選用）

RoboDojo 的模擬器跑在它自己的 Python 環境（Isaac Sim + IsaacLab），GaP 透過 `gap/envs/robodojo_env.py` 啟動 `gap/envs/robodojo_server.py`。

1. RoboDojo 要套 `patches/robodojo-gap-bridge.patch`（基準 commit 寫在 patch 開頭）：它讓 RoboDojo 的 `CuroboPlanner` 能把另一隻手臂放進碰撞世界、取得手臂的碰撞球，並接受 planner 專用的關節範圍。沒有這個 patch，`robot.go_to_pose` 會失敗。
2. 在 `env.sh` 設 `GAP_ROBODOJO_ROOT`、`GAP_ROBODOJO_PYTHON`（和需要的 `GAP_ROBODOJO_KIT_ARGS`、`GAP_ROBODOJO_XDG_CACHE`）。
3. `--adapter robodojo_tubes`；episode 腳本是 `jobs/episode_robodojo.sh`，任務用 `GAP_ROBODOJO_TASK`（預設 `insert_tubes`）。回饋分析（`analyze.py`）讀的是 insert_tubes 的試管和試管架，換任務要另外寫分析。

這個 bridge 是在 Isaac Sim 6.2 的移植版上開發和測試的；官方的 Isaac Sim 5.1 沒有測過。

**Planner 的關節範圍**（`GAP_ROBODOJO_PLANNER_JOINT_LIMITS`，只影響 cuRobo 規劃，模擬裡的手臂保留 URDF 的範圍）：RoboDojo 的 X5 URDF 在 joint1–5 允許 ±10 rad，cuRobo 會挑到差一整圈的 IK 解，手臂為了同一個姿勢大幅繞圈。

| 值 | 範圍 | 用途 |
|---|---|---|
| `one-turn`（預設） | 每個關節 [−π, π] | 每個姿勢只有一組解，不限制方向 |
| `front` | joint1 [−1.8, 1.8] rad（面向桌面 ±103°），其他 [−π, π] | 目標都在手臂前方、背後有 planner 不知道的場景物件時 |
| `urdf` | 不覆寫（±10 rad） | |
| JSON | 例如 `{"joint1": [-2.6, 3.1]}`（rad） | 自訂，例如實機範圍 |

真實的 ARX X5 在幾個關節上的範圍比 ±π 窄（廠商 SDK：約 −3.14～2.62、−0.05～3.5、−0.1～3.2、±1.57、±1.57、±2 rad），但它的零點和正負方向沒有和這份 URDF 核對過，所以沒有做成預設組。insert_tubes 實際執行時，兩臂的 joint1 都在約 ±50° 以內。

## 1. 檔案

| 檔案 | 對應論文 | 內容 |
|---|---|---|
| `selflearn.py` | Algorithm 1 / App. E.1 | 主迴圈：每輪抽新實例 → rehearse → 分析 → Graph Update → 在新實例上做接受判斷；plateau 或連續失敗就停；可中斷續跑 |
| `launcher.py` | Alg. line 4–5 Parallel Rehearsal | 本機 job：每個 job 一張 GPU（`CUDA_VISIBLE_DEVICES`），用 pid + 啟動時間辨識，迴圈重啟後會接手還在跑的 job |
| `jobs/episode_libero.sh`、`jobs/episode_robodojo.sh`、`jobs/batch.sh` | Alg. line 4–5 | 一個 episode（含 timeout、啟動 watchdog、DONE），或一個 GPU 上的一批 episode（可共用感知 server） |
| `protocol.py` | §3 的 J、§4.2 的接受與終止規則 | 不依賴模擬器的部分：抽樣、成功率／cycle time／throughput／J、「變差就退回」、plateau、失敗終止 |
| `feedback.py` | App. E.2 Sample Feedback | 回饋報告的固定格式：Summary、逐節點 validation k/N、Representative Failure Cases、Optimization signal |
| `adapters/` | — | 和模擬器、任務有關的部分。`libero.py`（LIBERO/VAB 單臂任務）、`robodojo_tubes.py`（RoboDojo insert_tubes） |
| `snapshots.py` | Alg. line 6 Analyze Failure（通用） | 讀 GaP 執行器在節點邊界記錄的快照（`gap/runtime/rehearsal.py`，含 MuJoCo 的真實接觸），輸出 E.2 格式報告 |
| `analyze.py` | Alg. line 6 Analyze Failure（RoboDojo） | 用 RoboDojo 的特權時間軸算每個節點前後的狀態差，輸出 E.2 格式報告 |
| `update.py`、`prompts/graph_update.md` | Alg. line 7 Graph Update、§4.2 typed action set | 沙箱裡的 Claude Code agent 依回饋改圖：只能用 4 種修改動作，加上動作 (5) VERIFY（`./verify` 靜態型別檢查）；harness 再檢查一次、用 diff 稽核每個修改屬於哪一類 |
| `verify_server.py`、`validate.py` | §4.2 動作 (5)「verify the result with static type checking」 | `gap generate` 出圖前用的同一套 validator，做成常駐服務，agent 和 harness 共用 |
| `author_checkpoints.py` | App. F | 替 Graph Update 新增的子圖呼叫 GaP 的 checkpoint agent 補寫 checkpoint |
| `env.example.sh` | — | 機器環境設定的範本 |
| `tests/` | — | 不需要模擬器的測試：`python -m pytest gap_alpha/tests -q` |

## 2. gap-knot 有沒有「照論文描述重現」？逐項檢查

依據：論文（當時對照 v1；接受規則、typed action set 等只在 v2／v3，見第 3 節）§4.2 正文、Algorithm 1、附錄 E.1（pseudo-code）、E.2（回饋範例）；gap-knot `harness/`
（`selflearn.py` 347 行、`analyze.py` 424 行、`strategy.py`、`variants.py`、`rehearse.py`、`prompts/*.md`），2026-11-08 版。

| # | 論文描述 | gap-knot 的做法 | 判定 |
|---|---|---|---|
| 1 | **G₀ ← Graph Init(L)**：GaP 的 multi-agent harness 從語言生成初始圖 | 自己寫的 Codex coordinator + skill agents，直接寫檔，prompt 叫它「參考 GaP 的 coordinator prompt」；有些 run 從手寫的 baseline 圖（`graphs/tighten_v0`）開始 | △ 精神相同，但不是 GaP 的生成器，也不是論文用的 Claude/Gemini |
| 2 | **Build Scene**：用 RoboSimStudio 做 Real2Sim 的內部模擬 | ✓ RoboSimStudio 重建 YouTube 影片場景 | ✓ |
| 3 | **Scene Variational Sampling**：每輪從 belief space B 抽 N 個新實例 | ✓ 每輪抽新的（`variants.train(n, offset=it*n)`，隨機化物理參數和擺放） | ✓ |
| 4 | **Parallel Rehearsal** | ✓ Daytona 沙箱平行跑 | ✓ |
| 5 | **Analyze Failure**：記錄每個節點前後的機器人與物體狀態，加上機器人–物體接觸查詢，算差異推斷動作結果 | 只記任務專用的進度指標（繩結 Gauss code 前綴、交叉點），每 0.5 s 一筆，對齊節點；另外看 tool call 的回傳。**沒有**一般性的物體位姿/接觸登錄 | △ 「逐節點定位」有做到，但訊號不是論文說的物體狀態加接觸 |
| 6 | **回饋格式**（App. E.2）：逐節點 validation 通過率（k/N 加說明）、代表性失敗案例（附開度、高度、接觸）、Optimization signal | 有成功率、失敗原因、逐節點時間、交叉點表、逐集節點時間軸；**沒有**逐節點 validation 通過率表 | △ |
| 7 | **Graph Update**：用 typed action set 改圖：(1) 設節點輸入 (2) 重接輸入輸出 (3) 改 inline script (4) 換 skill 節點 (5) 靜態型別檢查加模擬驗證 | refiner 自由修改整個圖目錄（「parameters and/or topology」），沒有動作分類；有 `validate.sh` 靜態檢查 | △ 有 (5) 的靜態檢查，但沒有 typed action set |
| 8 | **每輪幾個提案**：Algorithm 每輪一次 Graph Update | 每輪 3 個 refiner 平行，各給不同「focus」（`strategy.py`），選最好的 | ✗ 論文沒有這個設計（是 gap-knot 加的） |
| 9 | **接受規則**：在 **100 個新實例**上若**降低**成功率或 cycle time 就退回 | 候選圖要比現任**嚴格更好**才接受（成功數 → 交叉點 → 走多深 → 形狀 → 前綴 → 時間），而且是在**拿來診斷的同一批 12 個實例**上比 | ✗ 規則方向（「不能變差」vs「必須變好」）和實例（100 個新 vs 同一批）都不同 |
| 10 | **終止**：直到表現 plateau 或因失敗原因終止；回傳 G* = G_M | 固定 `--iters`；回傳最後的 best | △ |
| 11 | 回饋只講物理狀態和接觸（文字） | 另外附 12 張關鍵影格圖給 refiner | 額外 |
| 12 | 論文沒提 | `HISTORY.md`（過去每輪改了什麼、結果）、每 3 輪跑 held-out test、帳號額度用完可續跑 | 額外 |

**結論**：gap-knot 重現了論文迴圈的**骨架**：抽樣、平行 rehearsal、逐節點定位、LLM 改圖、在同一批實例上比較後才更新。但有三處和論文描述不同：
1. 失敗分析不是「節點前後的物體狀態加接觸」，而是繩結專用的拓撲指標；
2. 沒有 typed action set；
3. 接受規則和驗證實例都和論文不同，另外每輪多了 3 個 refiner 競爭的設計。

所以它是「受論文啟發的實作」，不是逐字重現。gap-knot 自己的成績是：拉緊繩結 0/10 → 6/10；從直繩開始綁 0 成功。

## 3. 目前的程式碼和論文逐項對照

依據：論文 v3（[arXiv 2607.05369v3](https://arxiv.org/abs/2607.05369v3)）的 §3（任務定義、J）、§4.2、Algorithm 1/2、App. E.1、E.2。第 8 列的接受規則只在 v2、v3；第 4 列「together with contact queries between the robot and objects」這句是 v2 起才寫進 §4.2（v1 的 §4.2 只說模擬器 compute contacts，E.2 範例已有 contact 欄位）；第 6 列的動作 (1)–(4) 在 v2、v3 相同，第 7 列的動作 (5)（靜態型別檢查加模擬）只在 v3（v2 的 (5) 是 implement a node）；v1 沒有 typed action set。

| # | 論文描述 | 目前的 GaP-alpha |
|---|---|---|
| 1 | G₀ ← Graph Init(L)：multi-agent harness 從語言生成 | 同左：用 `gap generate`（claude_code provider，模型和 effort 可設） |
| 2 | Scene Variational Sampling：每輪從 belief space B 抽 N 個實例 | 每輪重新抽 N 個（`--n`，預設 30，同 E.2 範例）；B 由 adapter 定義，永遠不含 held-out test 實例 |
| 3 | Parallel Rehearsal | 同左：每個實例（或一批實例）一個本機 job，分散到這台機器的 GPU（`launcher.py`） |
| 4 | Analyze Failure：記錄每個節點**前後**的機器人和物體狀態，加上機器人–物體**接觸查詢** | LIBERO：GaP 執行器在每個節點開始、結束和子圖出口時取特權快照，接觸是 MuJoCo 的真實接觸對（`gap/runtime/rehearsal.py`）。RoboDojo：每個 action 後的特權時間軸，用時間對齊到節點；接觸是幾何近似（GPU physics 沒開放逐對接觸） |
| 5 | 回饋格式（App. E.2）：Summary、逐節點 validation k/N、代表性失敗案例、Optimization signal | 同左（`feedback.py`）。k/N 以環境數計，後面註明 N 怎麼分：實際評估 e、節點中途死掉 d（checkpoint 沒評估，算失敗）、沒走到 r。環境成功和「圖完成（走到成功的 end node）」分開報告；只靠 abort end node 的 recovery 才成功的集數會寫明，recovery 本身也有前後差異。失敗案例和 signal 依執行順序找**最早**失敗的節點，後面的失敗標成可能的後果；機器人拿著 checkpoint 沒提到的物體時另起一行。沒有 diagnostics 的 checkpoint，報告附上 predicate 提到的物體的特權數值（高度、是否在 AABB 內、xy 距離） |
| 6 | Graph Update 的修改動作：(1) 設節點輸入 (2) 重接輸入輸出 (3) 改 inline script (4) 換 skill 節點 | 同左；diff 稽核涵蓋 `workflow.json` 的每個欄位，沒歸類到 (1)–(4) 的修改（含 `checkpoints/`、`meta`、未知欄位）一律退回 |
| 7 | 動作 (5)：用靜態型別檢查和模擬驗證結果 | agent 可以自己執行 `./verify`（GaP 的靜態型別檢查）；harness 再檢查一次，錯誤丟回去修最多 2 次；之後在新實例上 rehearse |
| 8 | 接受規則：在 **100 個新實例**上，**成功率或 cycle time 變差**就退回 | 每輪另外抽 `--accept-n`（預設 100）個新實例，舊圖和新圖在同一批上都跑一次；成功率下降，或 cycle time 變差就退回。「變差」論文沒有定義，`--cycle-rule` 二選一：`paired`（預設）＝在兩張圖都成功、而且 cycle 種類相同（兩邊都走到成功 end node，或兩邊都只靠 abort recovery 成功）的實例上，逐實例配對差（新 − 舊，先對齊到控制步）單尾 t 檢定顯著 > 0（α = 0.05），而且大於一個控制步（LIBERO 0.05 s）；配對少於 2 個時不檢定、不否決；`mean`＝字面讀法，兩張圖都成功的實例上平均值變大就退回。只排除「一邊走完、一邊靠 abort」的混合配對，是因為 abort 的 cycle 被截短了（在 LIBERO 上明顯比走完的 cycle 短），拿它和走完的 cycle 比，學會正確放置的候選圖會被當成「變慢」。w_t = 0 時否決仍然有效（§4.2 沒有把它和 w_t 綁在一起）；DECISION.json 記錄 n、平均差和 SE；只在兩張圖都有效的實例上配對比較，但舊圖有效、新圖重試到上限仍沒有結果的實例算新圖失敗（避免會讓模擬器崩潰的候選圖只在沒崩潰的實例上被比較）；兩張圖都有效的實例不到一半時視為基礎設施故障，exit 3、不記錄，重跑即重試 |
| 9 | 終止：表現 plateau，或因失敗原因終止；回傳 G* | 最近 `--patience`（預設 3）個有量測的輪次裡，沒有任何一個被接受的更新讓配對的 dJ = J(新圖) − J(舊圖)（同一批接受實例上）大於 `--eps` 就停；被退回的更新和 INVALID 輪次不算進步；連續 `--fail-patience`（預設 3）次更新在 rehearsal 前就失敗也停；`--iters` 是上限（預設 10） |
| 10 | J = w_s·I(success) + w_t·Φ，Φ = 成功率 / cycle time | `protocol.metrics()` 照公式算；預設 w_s = 1、w_t = 0。§5.6 降低 cycle time 時才開 throughput 項，用 `--w-t` |
| 11 | Graph Update 看到的是回饋 | 預設只給 E.2 報告；`--evidence full` 才額外提供逐節點 trace、節點輸入輸出和 run log；`--history` 才提供 HISTORY.md |

仍和論文不同、程式碼改不了或刻意保留的地方：
1. **模擬環境**：論文用 RoboSimStudio 建的內部模擬（Real2Sim）。這裡直接用 benchmark 本身的模擬器（RoboDojo、LIBERO/VAB）rehearse，沒有 Real2Sim。
2. **RoboDojo 的 B 是有限的**：只有 55 個固定 layout，扣掉 test 5–24 剩 35 個。每輪抽不到「100 個新實例」。`--n` + `--accept-n` 超過 pool 時迴圈直接拒絕啟動，要降低參數，或加 `--allow-shortfall` 才會用剩下的實例做接受判斷（log 會寫明短少多少）。
3. **RoboDojo 的接觸是幾何近似**，見第 4 列。
4. **Graph Update 是單一 agent**。論文寫「updated by the agents」，但沒有描述分工，所以沒有自己發明多 agent 的結構。
5. **模型**：論文用 Gemini-3.1-Flash-Lite，temperature 0.1。這裡用 Claude（claude_code provider），CLI 和 Agent SDK 都**無法設定 temperature**。effort 可以設：生成用 `GAP_LLM_EFFORT`，VLM 用 `GAP_VLM_EFFORT`，Graph Update 用 `--effort`。
6. **論文沒有寫死的細節**：舊圖要不要和新圖在同一批實例上重跑、plateau 的判定方式、N 的預設值。「cycle time 變差」怎麼判定。這些都做成參數（`--accept-n`、`--patience`、`--eps`、`--n`、`--cycle-tol`、`--cycle-rule`），上表寫的是我們的預設和理由。protocol 參數在續跑時不能改；例外是 `--amend cycle_rule` 和 `--amend iters`：從第一個還沒有 DECISION.json 的 iteration 起生效，記在 config.json 的 `amendments`，報告時要當成 run 內的 protocol 偏差說明。`cycle_rule` 只在那個 iteration 還沒有 CANDIDATE.json 時能改（否則等於重判進行中的 iteration）；`iters`（最多幾輪 M）不判任何東西，進行中的 iteration 也能改，那一輪照樣跑完、做出決定，迴圈再停（「iter K 是最後一輪」＝ `--iters K+1 --amend iters`）。低於已決定的輪數，或等於已決定的輪數而下一輪的候選圖正在驗收（會丟掉那一輪），都會拒絕。因上限停下時 loop.log 寫 `stop: the maximum of N iterations (--iters) is reached`。
7. **checkpoints 對 agent 唯讀**：論文的 checkpoint 由生成時的 checkpoint agent 撰寫，rehearsal 拿它來算回饋。讓 Graph Update agent 改 checkpoint 等於讓它改自己的評分方式，所以不開放。
8. **`--tiebreak score`（論文沒有，預設關閉）**：成功率打平時，平均部分分數下降也退回，分數上升也算 plateau 的進步。用在完整成功很少見的任務：例如 RoboDojo insert_tubes 若兩張圖的成功率都是 0，論文的規則（只看成功率和成功實例的 cycle time）分不出好壞，任何有效的候選都會被接受、dJ = 0，迴圈會在 `--patience` 輪後因 plateau 停止。開了它就不是論文的 protocol，結果要另外標明。
9. **w_t > 0 的完成數保護（R14，論文沒有）**：候選圖完成的成功集數少於舊圖就退回。只在 w_t > 0 時生效；DECISION.json 的理由會寫明這不是論文的規則。

### 3.1 第二批修改（R5、R7、R8、R10、R11、R14）

| # | 論文描述 | 改動 |
|---|---|---|
| R5 | Analyze Failure 要看節點的**輸出**（§4.2 只寫節點前後的狀態和接觸；看輸出的依據是 E.2 的失敗案例會寫子圖綁定了哪些輸出，例如「only ee pose at grasp was bound」。「wrong output」這個詞論文沒有） | rehearsal 的子圖出口記錄精簡的輸出（OBB 記成 `{t:obb,c,half,yaw}`）；回饋把每個輸出和特權 AABB 中心比對，寫出「輸出落在哪個物體上」，以及 `wrong_hold` 時的上游證據行。舊資料沒有輸出紀錄時，從 trace 的 node_data 重建，標成 from_trace |
| R7 | 每輪的實例是從 belief space B **新抽**的（Algorithm 1 Step 1，「100 fresh instances」） | `--belief fresh`：LIBERO-Object 的 4 個 variance suite 用 `gap/envs/vab_fresh.py` 依 seed 重新取樣場景（seed ≥ 1,000,000 訓練用；100,001.. 是 held-out test）。slot 中心從 baked YAML 推出，籃子 slot 的分布和 baked 一致（測試：中位位置差 ≤ 0.5 cm，籃子 slot TV < 0.22）。新 seed 沒套到場景（loader 退回 baked init）時，`classify` 回 retry；啟動時檢查每個 suite 都有 sampler |
| R8 | §5.2「warm up the cuTAMP cache before measuring the execution time」（論文裡這句是 TiPToP baseline 的設定，這裡借用到 GaP 的執行時間） | `GAP_WARMUP=1`：在 recorder 開始計時前，對 graph 用到的感知 bundle 和 cuRobo planner（`plan_directed_linear`、`plan_to_pose`、`plan_to_grasp_poses`，參數照 skill 腳本的 cache key）各做一次丟棄式呼叫。`exec_s` = 控制時間 + 實際牆鐘 − 物理模擬牆鐘；沒 warm-up 時估 `cold_s`（第一次呼叫多出的時間）並給 `exec_warm_s`。`--cycle-time exec` 用這個量做 cycle 比較，配對 Yuen 檢定（20% 截尾），並把新舊圖的同一批實例交錯排程（同 chunk 內隨機先後），減少節點速度差 |
| R10 | checkpoint 由 checkpoint agent 撰寫，涵蓋每個子圖（App. F） | `validate.checkpoint_coverage`：checkpoint 讀到的輸出不存在、新子圖沒有 checkpoint 檔，都列為錯誤。新子圖由 harness 呼叫 GaP 的 checkpoint agent 補寫（`author_checkpoints.py`），稽核鍵 `HARNESS_CHECKPOINTS`，不算 agent 的修改；`--no-author-checkpoints` 關閉 |
| R11 | 動作 (3) 是改 **inline** script；canonical skill 腳本是 skill 的實作 | 改動 graph 裡 canonical skill 腳本的副本 → `OUTSIDE_ACTION_SET`（退回，並回饋給 fix loop 讓 agent 還原）。逐字複製任何 canonical 腳本是允許的（REWRITE_SCRIPT／SWAP_SKILL）；換 skill 時 harness 照 `gap generate` 的規則補上 canonical 腳本（`HARNESS_SCRIPTS`）。改名後的近似副本：有意義行 ≥ 10、相同行 ≥ 10、相似度 ≥ 0.8 才算。`docs/CANONICAL_SCRIPTS.md` 列出對照 |
| R14 | §5.6／Table 3：w_t > 0 提高 throughput | 照 J 的公式之外加一條保護（論文沒有）：w_t > 0 時，候選圖完成的成功集數少於舊圖就退回，避免「少成功但比較快」靠 Φ 拿到 dJ > 0。`--cycle-time exec` 搭配 `--w-t`；eps 由基線的配對 SE 校正 |

另外一個**不是 GaP-alpha 的問題、而是 skill library 的 bug**：`open-robot-skills/skills/transporting-objects/scripts/transport_descend_linear.py` 的 fallback 用 `curobo.plan_to_pose` 時沒有帶 `tcp_offset`，把 TCP 目標當成手部連桿的目標，放置點因此低了約 10 cm，cuRobo 找不到可達點。修正：fallback 傳 `tcp_offset={"x":0,"y":0,"z":0.1029}`，並檢查到達的手部位置 = TCP − R·(0,0,0.1029)。patch 在 `patches/open-robot-skills-transport-frame-fix.patch`，套到本地的 open-robot-skills（§0.2）；已經複製進生成圖裡的腳本副本也要一起修。

