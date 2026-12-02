# Phase 0–3 门禁对账

## 已有真锁步证据

- **P0 · Wave 6（最新正式验收，API 1.3、20 FPS、seed 42）。**
  - **主集 40 对（80 局 × 360 帧，Colab-C）**：合约 `80/80` 有效，Idle `0/40` 自启动，Rule `39/40` 实际开局、**`37/40`（120 帧内）/`39/40`（整局）确认**、**误报 `0/40`**（唯一未确认 `s03_keel mut=1` 为保守停留在 `menu`，零误报）；网格命中 **`3,520/3,520 (100.0%)`**，step `p95/p99 = 33.53/47.76 ms`；40 对归一化均差 `+0.00701 > 0`，最差四例均差 `0.0`，原始分零退化。依据 `runs/forge_lockstep_w6/all_40pairs_lockstep_w6.json`。
  - **R06 八项回归（16 局 × 240 帧，Colab-A）**：`16/16` 有效，Idle `0/8`，Rule **`8/8 (100%)` 120 帧内全确认**、**误报 `0/8`**、`uncertain = 0/8`；网格命中 `464/464 (100.0%)`，`p95/p99 = 21.38/28.50 ms`，配对均差 `+0.01596 > 0`。依据 `runs/forge_lockstep_w6/eight_lockstep_w6.json`。
  - **官方 4 练习游戏（Colab-A）**：**`4/4` 全部 `CONFIRMED`**（`off_line` f=20、`asteroid_capitalist` f=24、`blarglike` f=20、`cavebots` f=32），4 款全部锁定 `hero`，`396/396 (100.0%)` 命中，`outer_p95 = 21.0–56.3 ms`、`outer_p99 = 23.4–79.3 ms`。依据 `runs/forge_lockstep_w6/official4_handoff_w6.json`；叠加 Wave 1 无 HUD 长跑性能档 **`2,035/2,035 (100.0%)` 命中**，最慢一款 `outer_p95/p99 = 54.85/65.44 ms`（`runs/inspect/perf_2000_summary.json`）。
  - **Grok 盲区留出集 `S21–S30`（40 局零调参，Colab-A）**：`40/40` 有效，Idle `0/20`，Rule `17/20` 实际开局、`12/20`（120 帧内）/`13/20`（整局）确认、**误报 `0/20`**，`1,160/1,160 (100.0%)` 命中，`p95/p99 = 28.52/38.73 ms`。依据 `runs/forge_lockstep_w6/blindspot_s21_s30_w6.json`。
  - **历史参照（Wave 4）**：主集 `36/40`（120 帧内）/`37/40`（整局），八例 `6/8`，官方 `3/4`，盲区 `16/20` 确认、`0/20` 误报（`runs/forge_lockstep_w4/`）。Phase 0 全部 10 项门禁已在 Wave 6 达成 **100% 实测 PASS**。
- **P1 · Wave 2 Heuristic 对照。** 八对有效，Compiler 对 Rule 均差 −0.00625，最差组 −0.05，未达 +0.02 与 −0.02 两道分数门槛。依据 `runs/forge_lockstep_w2/eight_compiler_ablation.json`。真卡首次合规、语义抽检、得分和热态尾延迟待测。
- **P2 · 本地契约。** 已用回执测试检查短宏、TTL、前置与后置条件、abort 优先级、释放与过期计划拒绝。Guarded 对 OneStep 和 FixedSequence 的配对得分、危险续发降幅及灾难率缺真锁步对照。
- **P3 · 本地契约。** 紧急本地反射、世代拒绝、咨询预算和跨局机制卡通过单测，三个模式各跑 32 局同实例模拟。Periodic、Event、UUBR 同模型三 seed 配对、GPU 秒降幅和真实长稳时长待测。

## Wave 6 本地验收

- 用 Wave 4 的逐帧轨迹定位晚到 OCR、暗色棋盘与稀疏 HUD。正负镜像覆盖旧菜单、对话续步和背景动效。本轮的 120 帧确认目标是主集 ≥38/40、八例 8/8、官方 4/4，主集与盲区误报均为 0，最终判定待云端真锁步回归。
- 诊断、Forge、野生语料与推理基准共用严格 JSON 数值转换，NaN/Inf 直接拒绝，DSL 与 SkillCard 继续进行结构校验。旧 Forge registry 改写到独立产物目录。隔离验收禁止 Python 网络访问，官方加载器、离线 OCR、协议合法动作均通过。OCR 模型不可用时禁用队列，坏 VLM 挂载回退 Rule，决策异常会释放挂起输入并等待新局，显式 `close()` 关闭后台队列。
- Colab-C 野生 54 局 53 局有效。原档 320 条正式请求、11 条校准、331 张 PNG。正式类别为菜单 94、连续动作 93、低对比或仅图标 93、静态棋盘 40、对话弹窗 0。语料结论依据 `runs/wild_js13k/`；对话类真卡表现尚无该语料证据。
- 本地 unittest 计数 **168 项（167 项通过、1 项可选浏览器烟测跳过、0 失败）**，官方 `data/` 0 字节改动。终版 ZIP SHA-256 为 `e06fab0bf0d54b1b826faca2814b09b8f99be90fdcce6a16e4037f74b878f09c`（20 个运行时文件、`bundle_sha256 = 6360f3eb0d2315ee6987c2ae1fff26657b4b557058415744bc79c17b369e8359`），两次独立 `--verify-isolated` 构建逐字节一致。ZIP 与 `submission_manifest.json` 位于 `D:\Codex\Artifacts\generalist-ggc-final\`，清单列出运行时文件哈希、断网 API 1.3 加载和 OCR 验收结果。

## Kaggle 执行步骤

1. 挂载同一版仓库、Colab-C 的 `vlm_corpus_wild_300.tar.gz`、三个本地检查点目录和官方 API 1.3 评测输入。选择单张 RTX PRO 6000 Blackwell 96 GB，关闭互联网。若需补依赖，从已挂载的 Linux wheel 目录使用 `python -m pip install --no-index --find-links "$WHEELS" -r "$LOCKED_REQUIREMENTS"`。
2. 打开 [Blackwell notebook](../notebooks/ggc_blackwell_bench.ipynb)，在其前置配置单元填写实际挂载路径。先以 `preflight` 跑通，再改成 `benchmark` 执行 Run All。

   ```python
   import os

   os.environ.update({
       "GGC_REPO_DIR": "/kaggle/input/<source>/generalist-gaming-agent",
       "GGA_ROOT": "/kaggle/input/<official-data>",
       "GGC_CORPUS_ARCHIVE": "/kaggle/input/<corpus>/vlm_corpus_wild_300.tar.gz",
       "GGC_QWEN35_MODEL_DIR": "/kaggle/input/<qwen35>/<checkpoint>",
       "GGC_QWEN3VL_MODEL_DIR": "/kaggle/input/<qwen3vl>/<checkpoint>",
       "GGC_GEMMA4_MODEL_DIR": "/kaggle/input/<gemma4>/<checkpoint>",
       "GGC_RUN_MODE": "preflight",
   })
   ```

   核对各模型报告的 1 次冷启动、10 次热跑与 320 条正式请求，以及 7 项首次合规、修复后合规、TTFT、解码速度、完整时延、GPU 秒、峰值显存和并发 P0 尾延迟。将报告与权重版本一起存档。
3. 正式提交使用独立 notebook。先核对本页 ZIP 哈希，解压至 `/kaggle/working/`，其中 `agent.py` 直接位于该目录。保持 Rule 默认值，VLM 经门禁后再通过 `CHIMERA_MODE=compiler` 与 `GGC_VLM_DIR` 显式启用。运行官方入口并选择生成 `submission.parquet` 的 Save & Run All 版本提交。

   ```python
   import os
   import sys
   from pathlib import Path
   from zipfile import ZipFile

   official = Path("/kaggle/input/<official-data>")
   os.environ["GGA_ROOT"] = str(official)
   os.environ["CHIMERA_MODE"] = "rule"
   sys.path.insert(0, str(official))
   with ZipFile("/kaggle/input/<submission-bundle>/submission.zip") as bundle:
       bundle.extractall("/kaggle/working")
   from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

   server = GGAInferenceServer()
   if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
       server.serve()
   else:
       server.run_local_gateway()
   ```
