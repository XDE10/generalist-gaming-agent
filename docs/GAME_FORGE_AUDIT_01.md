# Game Forge 首轮全量验货战报（20 款基础 + 20 款 `mutate=1` OOD = 40 环境）

日期：2026-12-02  
运行器：`src/game_forge/runner.py`（6 进程并发本机 Chrome，零修改游戏代码）  
游戏资产：`games/forge_games.json` + `games/forge_holdout_mutate.json`（20 款纯原生单文件 HTML5，总大小 244 KB）

![Game Forge 20 Games 5x4 Overview](assets/game_forge_20_overview.jpg)

## 1. 工程与接口契约验收（40 / 40 满分 PASS！）

| 验收项 | 基础集 (`?seed=42`) | 规则扭曲 OOD 集 (`?seed=42&mutate=1`) | 结论 |
| :--- | :---: | :---: | :---: |
| JS `pageerror` = 0 & 外部网络请求 = 0 | **20 / 20** | **20 / 20** | ✅ 100% 离线纯净可运行 |
| `window.__GGA_BENCH__` 7 项真值 API 完整 | **20 / 20** | **20 / 20** | ✅ 含 `getPhase / getScore / getHeroPos` 真值 |
| 画风/视口/菜单机制多样性（肉眼 5×4 复核） | 20 种独立美术与布局 | 视口+颜色+规则反转 | ✅ 彻底打破模板同源过拟合 |

## 2. 史上首次真值零样本 `UIBootstrapEngine` 盲测基线（血泪价值百万！）

此前在 4 款官方练习游戏上，纯几何版 `UIBootstrapEngine` 取得了 4/4 (100%) 的启动率；**但一放入这 40 个真·OOD 炼丹环境，立刻暴露出 65% 的私榜致命盲区**：

| 指标 | 基础集 (20 款) | OOD 扭曲集 (20 款) | 合计 (40 环境) |
| :--- | :---: | :---: | :---: |
| 真启动成功（`getPhase() == "playing"`） | **6 / 20 (30%)** | **7 / 20 (35%)** | **13 / 40 (32.5%)** |
| 假阳性误报（声称已进局但真值仍在 `menu`） | **4 / 20 (20%)** | **5 / 20 (25%)** | **9 / 40 (22.5%)** ❌ |

**逐案失败归因（全部可被通用能力根治，绝不写游戏特化！）**：
1. **非矩形/非居中/无边框文字按钮**（占失败 70%）：如 `s03_keel`（圆圈 `CAST OFF`）、`s04_glass_ribbon`（左下角文字 `slip inside`）、`s07_thorn_mile`（左下角 `START`）、`s08_hold_lantern`（小字 `light the wick`）、`s11_shutter_maze`（右下角圆圈 `ENTER`）、`s12_deadend_clock`（右上角 `BEGIN`）、`s13/14/15/16/18`（无边框 `DEPLOY/PLAY/MUSTER/DRAG/STOKE`）。
2. **非常规启动热键**：如 `s17_pend_window` 要求 `After the loading bar, press F to start`。
3. **动态背景+假按钮诱饵导致的假阳性**：如 `s01_cinder_wake`、`s03_keel`、`s10_key_warden`（正中心假诱饵）。

## 3. 下一步必杀升级（瞄准 6 Pro Kill Gate：真启动 ≥ 95%、FP < 1%！）

1. **为 `UIBootstrapEngine` 挂载离线轻量 OCR（如 `rapidocr-onnxruntime`，纯 CPU ~15–25 ms）+ Brief 启动意图解析器**：
   - 自动从 `obs.info["controls"]` 抽取 `Click <TARGET_PHRASE>`（如 `CAST OFF` / `slip inside` / `STOKE` / `BEGIN` / `ENTER`）与 `Press <KEY>`（如 `F` / `Space` / `Enter`）；
   - OCR 扫描全屏文字框做模糊字符串匹配，直接精准点击目标词外接框中心，无视按钮是圆圈、左下角、右上角还是无边框纯文字！
2. **用这 40 个真值环境，顺手跑出第一份全自动 `Hero Lock` 真值 Precision / Recall（对比 `getHeroPos()`）与 `DynamicsIdentifier` 4 类动力学分类准确率**！
