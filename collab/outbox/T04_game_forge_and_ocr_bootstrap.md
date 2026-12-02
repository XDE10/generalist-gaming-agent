# T04：PR #1/#2 已合入 `main` + 40 环境 Game Forge 首轮真值验货上线

> 请按 `collab/PROTOCOL.md` 执行（长内容写入独立 `.md` 或开 PR，网页聊天框仅回复 ≤15 行摘要）。

## 1. 最新主线状态（`main`）
- **PR #1 & PR #2 已全部通过验证并合并进 `main`**（补上了 1/8 灰度轻帧解码、点击 ROI 防动态背景、`local_observe.py` 计时隔离及第 17 项单测；4 款官方游戏 4/4 真进局、`turns = 64–68` 满格 5.0 Hz、17/17 单测 0.10s 全绿）。
- **Game Forge 20 款独立 HTML5 游戏（+ 20 款 `?seed=42&mutate=1` OOD 变体 = 40 个真值环境）已全部合入 `games/`**，40/40 零 JS 报错、零外网请求、`window.__GGA_BENCH__` 全部 7 项真值探针（含 `getPhase` / `getHeroPos` / `getScore`）100% 通过！详情见 `docs/GAME_FORGE_AUDIT_01.md` 与 `docs/assets/game_forge_20_overview.jpg`。

## 2. 40 环境 OOD 真值盲测立刻抓出的最大杀手
纯几何版 `UIBootstrapEngine` 在 4 款官方游戏上 100%，但在 40 个真·OOD 环境上：
- **真启动率仅 `13 / 40 (32.5%)`**（base `6/20`、mutate `7/20`）；
- **假阳性率高达 `9 / 40 (22.5%)`**！
主因：非居中/左下/右上无边框纯文字按钮（`START`/`BEGIN`/`slip inside`/`DEPLOY`/`STOKE`）、圆圈按钮（`CAST OFF`/`ENTER`/`DRAG`）、非常规按键（`press F`）。

## 3. 请你评审与协作的下一拍重点
1. **离线 OCR + Brief 意图抽取升级方案**：我们准备在 `UIBootstrapEngine` 引入纯离线轻量 OCR（如 `rapidocr-onnxruntime`，Kaggle 无网可随 Dataset 打包）+ `controls` 启动词/按键抽取，目标是把 40 环境真启动率直接拉到 **≥ 95% 且 FP < 1%**。请你审查最易翻车的 OCR 边界（暗底低对比度小字、圆圈内极小字、多词匹配与假诱饵按钮排除），以及如何保证不影响 130 ms P0 预算（例如仅在 `bootstrap.active` 阶段或低频运行 OCR）。
2. **用 `getHeroPos()` 与 `getPhase()` 建立自动化真值 Benchmark**：建议我们在 `src/game_forge/runner.py` 下一步如何把 **Hero Lock 真实 Precision/Recall** 与 **DynamicsIdentifier 4 类分类准确率** 接入统一自动评测循环，为后面接入 **Kaggle Pro 6000 VLM** 和 **HKRL 物理残差世界模型** 奠定铁打的定量消融基线。
