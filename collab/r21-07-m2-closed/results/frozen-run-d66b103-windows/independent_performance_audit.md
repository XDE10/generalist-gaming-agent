# C3 windows 正式性能与真实M2独立复算

**性能裁决：BLOCK。证据复算：PASS_RECALCULATION_CONFIRMS_BLOCK。** 全部48个硬检查中22个通过、26个失败；8个目标组合均未同时达标。真实M2为PASS，候选零输出2/68。未将质量通过或负例检查通过当作性能放行。

- 冻结代码提交：`d66b10315a1610f16fdebcd3db332192d1669385`；候选notebook SHA256：`942decfd853e7b40815190f7ae48605eb8ebb09d722215b40483d71b7817a40c`。
- 环境：Windows-11-10.0.26300-SP0，NumPy 1.26.4，Pillow 13.0.0。
- 原始样本SHA256：`af0e2f6288b39563a0fb34e232d272496b4d1d76219b8e07d6997323ff7c39a3`；注册SHA256：`8ff6c786d2a0376554f66cf4f88388f34043fb16aac240693bc0779f3b7f263c`。
- 独立完成516项证据核算，差异0项。没有重跑benchmark、生产detector、测试或游戏，也没有修改原报告、oracle或历史结果。

## 1. 硬门与逐层结果

以下均是全部260个warm样本的nearest-rank p95，单位ms。实际crop与uncropped detector分别都须严格小于0.80；evidence/UI须严格小于1.50；full须不高于同case、同run的0aca。

| 场景 / 尺寸 / cycle | detector实际view | detector无crop | evidence/UI | C3 full | 0aca full |
|---|---:|---:|---:|---:|---:|
| opening_scene / small / 无cycle | 2.208700 | 2.170900 | 3.228900 | 20.241800 | 21.506100 |
| opening_scene / small / 有cycle | 2.190300 | 2.163700 | 3.300800 | 21.583500 | 20.422500 |
| opening_scene / worst / 无cycle | 1.696600 | 1.566300 | 6.642500 | 134.177600 | 130.157600 |
| opening_scene / worst / 有cycle | 1.776600 | 1.445700 | 6.618500 | 131.830500 | 132.295300 |
| gameplay_scene_skipped / small / 无cycle | 2.123400 | 2.011800 | 2.904300 | 12.321700 | 12.969200 |
| gameplay_scene_skipped / small / 有cycle | 2.119800 | 1.992500 | 2.935200 | 13.144400 | 13.401800 |
| gameplay_scene_skipped / worst / 无cycle | 1.851500 | 1.625600 | 6.915300 | 145.340300 | 146.794600 |
| gameplay_scene_skipped / worst / 有cycle | 1.902100 | 1.634800 | 6.983300 | 133.352100 | 137.032600 |

| 失败硬检查 | 失败case数 |
|---|---:|
| `detector_cache_miss` | 8 / 8 |
| `uncropped_detector_cache_miss` | 8 / 8 |
| `evidence_ui` | 8 / 8 |
| `full_no_regression` | 2 / 8 |

16个逐样本200ms安全上限检查全部通过，不能抵消上述失败。目标`detector<0.35`、`evidence<1.15`、保守WIP加速至少6倍，在8个case中各通过0、0、0个。

完整`layer_table.csv`包含528行：2模式×2尺寸×2cycle×3代码臂×cold/warm×11层。每层保留样本数、p50、p95、最大值、均值；Markdown同时呈现全部三臂。全部原报告profile统计和48/8检查逐项复算一致。

**p95不可相加。** full由每条样本的实际阶段总时间形成分布后求p95；scene子层与Eyes组合层存在包含关系。Detector sidecar是另一次实际cache-miss调用，其p95也不能从主evidence/UI p95直接相减来声称其余开销。

## 2. 可以诚实报告的WIP提速

相同case、同一运行中，以WIP warm p95除以C3 warm p95计算：

- 实际production-view detector的最强case为 **2.032136×**（gameplay_scene_skipped / worst / without_cycle_calls）。
- uncropped sidecar的最强case为 **2.351110×**（opening_scene / worst / with_cycle_calls）。这是特定输入表示及case的结果，不能写成整条生产detector普遍提速。
- 每case取上述两表示的较小比率，范围 **0.993791–2.032136×**。

没有6×或10×证据；没有使用历史2.13ms作为本次分母。这是两组p95之比，不是逐帧配对比率的p95，也不是置信区间。

## 3. 动态输入、0%命中与计量边界

全部1080行按2模式×2尺寸×270保留；每case前10 cold、后260 warm，没有裁剪或挑选。共有540个不同决策JPEG，两模式故意复用同一计划，三臂与两种cycle也使用配对输入。

逐一核对6480个主边界及12960个sidecar detector测量。19440次主/sidecar UI调用的相应命中标记全部为false；每个模式/尺寸/cycle/arm的270个actual-view哈希与270个uncropped-view哈希也都不同。三臂同样本的输入像素哈希相同，sidecar输出与对应生产输出哈希一致。所有阶段、边界、full与Eyes算术一致。

正式small的warm实际view均为120×160；只有首个cold可能保留较小crop。早期97×156等短诊断不能代表本次整个warm样本。所有完整尺寸和唯一性记录保留在JSON。

主边界包括RGB decode/条件Scene、small-motion/key、crop/view/tracker、evidence/UI、CtlState以及可选cycle提案；不包括JPEG生成、sidecar计量、SDK传输、完整Agent.step调度、模型/GPU/网络和动作派发。因此本报告没有宣称已证明端到端20FPS或200ms锁步实时能力。

## 4. 999ms与1.51ms的实际负例

原始样本已经BLOCK，故不能仅靠毒化后仍BLOCK证明有效性。本次独立重算指定case的指定失败项，并绑定实际普通/-O CLI执行回执：

| 注入 | 改动warm行 | 原指定指标ms | 注入后指定指标ms | 指定失败 |
|---|---:|---:|---:|---|
| 单行evidence=999ms | 1 | 36.720100 | 1014.974900 | full单样本最大值≥200ms |
| 全部warm evidence=1.51ms | 260 | 3.228900 | 1.510000 | evidence p95严格小于1.50条件失败 |

999ms新增单样本最大值失败；1.51ms原该指标已经失败，但注入后指标精确为1.510ms，指定边界仍正确拒绝。每次只改evidence阶段并同步重建总时间，未污染原文件。

两条实际命令分别无-O/有-O，记录优化级别0/1；结果文件哈希与回执一致。**wrapper退出0表示预期拒绝检查成功，内部性能decision是BLOCK。** 本审计没有重新执行这些命令。

## 5. 已准入真实68帧与独立棋盘oracle

先验证准入manifest、split、ID、路径和哈希绑定，才读取68个已准入文件做字节复核；没有读取任何封存帧。每臂68个snapshot ID包含48个不同图像SHA256。四个原棋盘oracle及两个补充oracle保持冻结哈希，未按输出改写。

逐帧重算candidate_count、实际Compiler.pix映射和每个格心匹配。各臂零候选数为0aca **26/68**、WIP **2/68**、C3 **2/68**；C3仅两张Cruel Mines为零，并在两帧完全没有候选，满足零标题栏误检。

| 真实棋盘snapshot | 0aca真内格 | WIP真内格 | C3真内格 |
|---|---:|---:|---:|
| `gameworld_19_minesweeper@t15` | 0 | 0 | 14 |
| `gameworld_19_minesweeper@t20` | 0 | 0 | 14 |
| `replicated_fredygames_gomoku@t15` | 0 | 1 | 14 |
| `replicated_fredygames_gomoku@t20` | 0 | 1 | 14 |
| `replicated_fredygames_cellular_automata@t15` | 0 | 1 | 14 |
| `replicated_fredygames_cellular_automata@t20` | 0 | 1 | 14 |

每个正棋盘要求至少3个不同内格；C3六帧均为14。补充的Cellular两帧共享同一图像哈希，只构成一个不同视觉样本。WIP也有2/68零候选，但Mines真内格为0、Gomoku各1，说明仅凭零候选比例不能推出候选质量等价。

### 68帧完整候选数

| snapshot ID | 0aca | WIP137 | C3 |
|---|---:|---:|---:|
| `gameworld_01_2048@t15` | 10 | 10 | 4 |
| `gameworld_01_2048@t20` | 10 | 10 | 4 |
| `gameworld_05_breakout@t15` | 0 | 10 | 3 |
| `gameworld_05_breakout@t20` | 0 | 10 | 5 |
| `gameworld_19_minesweeper@t15` | 0 | 7 | 14 |
| `gameworld_19_minesweeper@t20` | 0 | 7 | 14 |
| `gameworld_23_pacman@t15` | 0 | 10 | 10 |
| `gameworld_23_pacman@t20` | 0 | 10 | 10 |
| `gameworld_29_tetris@t15` | 0 | 10 | 6 |
| `gameworld_29_tetris@t20` | 0 | 10 | 7 |
| `replicated_autopilot_apollo@t15` | 0 | 3 | 1 |
| `replicated_autopilot_apollo@t20` | 3 | 10 | 5 |
| `replicated_autopilot_dank_tomb@t15` | 0 | 10 | 5 |
| `replicated_autopilot_dank_tomb@t20` | 0 | 10 | 5 |
| `replicated_autopilot_debbies_diner_derby@t15` | 10 | 10 | 5 |
| `replicated_autopilot_debbies_diner_derby@t20` | 10 | 10 | 5 |
| `replicated_autopilot_dusk_child@t15` | 5 | 8 | 10 |
| `replicated_autopilot_dusk_child@t20` | 1 | 3 | 10 |
| `replicated_autopilot_give_up@t15` | 1 | 3 | 5 |
| `replicated_autopilot_give_up@t20` | 1 | 3 | 5 |
| `replicated_autopilot_golf_sunday@t15` | 0 | 10 | 3 |
| `replicated_autopilot_golf_sunday@t20` | 0 | 10 | 3 |
| `replicated_autopilot_looper@t15` | 1 | 8 | 3 |
| `replicated_autopilot_looper@t20` | 1 | 8 | 3 |
| `replicated_autopilot_shrubnaut@t15` | 0 | 9 | 4 |
| `replicated_autopilot_shrubnaut@t20` | 5 | 9 | 8 |
| `replicated_autopilot_the_sun_and_moon@t15` | 0 | 10 | 6 |
| `replicated_autopilot_the_sun_and_moon@t20` | 0 | 10 | 6 |
| `replicated_autopilot_ufo_swamp_odyssey@t15` | 1 | 4 | 6 |
| `replicated_autopilot_ufo_swamp_odyssey@t20` | 0 | 6 | 10 |
| `replicated_fredygames_block_coding_games@t15` | 1 | 10 | 10 |
| `replicated_fredygames_block_coding_games@t20` | 1 | 10 | 10 |
| `replicated_fredygames_cellular_automata@t15` | 1 | 2 | 14 |
| `replicated_fredygames_cellular_automata@t20` | 1 | 2 | 14 |
| `replicated_fredygames_cruel_mines@t15` | 0 | 0 | 0 |
| `replicated_fredygames_cruel_mines@t20` | 0 | 0 | 0 |
| `replicated_fredygames_gomoku@t15` | 0 | 10 | 14 |
| `replicated_fredygames_gomoku@t20` | 0 | 10 | 14 |
| `replicated_fredygames_grid_garden@t15` | 4 | 10 | 9 |
| `replicated_fredygames_grid_garden@t20` | 4 | 10 | 9 |
| `replicated_fredygames_hanafuda_koi_koi@t15` | 3 | 10 | 10 |
| `replicated_fredygames_hanafuda_koi_koi@t20` | 3 | 10 | 10 |
| `replicated_fredygames_hexa_battle@t15` | 2 | 9 | 5 |
| `replicated_fredygames_hexa_battle@t20` | 2 | 9 | 5 |
| `replicated_fredygames_signalworks@t15` | 4 | 3 | 3 |
| `replicated_fredygames_signalworks@t20` | 4 | 3 | 3 |
| `replicated_fredygames_tenka_world_conquest@t15` | 3 | 4 | 8 |
| `replicated_fredygames_tenka_world_conquest@t20` | 3 | 4 | 8 |
| `replicated_fredygames_vimmonsters_academy@t15` | 9 | 10 | 5 |
| `replicated_fredygames_vimmonsters_academy@t20` | 9 | 10 | 5 |
| `replicated_fredygames_word_pluck@t15` | 10 | 5 | 7 |
| `replicated_fredygames_word_pluck@t20` | 10 | 3 | 5 |
| `replicated_neighbors_13th_floor@t15` | 9 | 10 | 10 |
| `replicated_neighbors_13th_floor@t20` | 4 | 5 | 9 |
| `replicated_neighbors_a_dance_of_fire_and_ice@t15` | 0 | 10 | 3 |
| `replicated_neighbors_a_dance_of_fire_and_ice@t20` | 0 | 10 | 3 |
| `replicated_neighbors_assemblox@t15` | 1 | 3 | 3 |
| `replicated_neighbors_assemblox@t20` | 1 | 3 | 3 |
| `replicated_neighbors_five_floors_to_victory@t15` | 5 | 10 | 10 |
| `replicated_neighbors_five_floors_to_victory@t20` | 5 | 10 | 10 |
| `replicated_neighbors_typing_is_fishing@t15` | 0 | 10 | 3 |
| `replicated_neighbors_typing_is_fishing@t20` | 0 | 10 | 3 |
| `synthetic_batch2_S36_slingshot_arc@t15` | 4 | 10 | 5 |
| `synthetic_batch2_S36_slingshot_arc@t20` | 4 | 10 | 5 |
| `synthetic_batch2_S38_chrono_rhythm@t15` | 1 | 5 | 2 |
| `synthetic_batch2_S38_chrono_rhythm@t20` | 0 | 4 | 3 |
| `synthetic_batch2_S39_relic_draft@t15` | 7 | 10 | 4 |
| `synthetic_batch2_S39_relic_draft@t20` | 7 | 10 | 4 |

## 6. Windows/cloud交叉核验

解析JSON后比较全部1080行身份、6480个measurement对象的全部非计时字段，以及204个M2 arm-frame完整记录。计时字段明确排除：decode_rgb_ns, detector_cache_miss_ns, eyes_r4_ns, menu_scene_ns, stage_boundaries_ns, stage_ns, total_ns, uncropped_detector_cache_miss_ns。非计时差异0个measurement，行身份差异0个；M2差异0帧。不同平台输出的CRLF/LF和实际延时不要求字节相同。

两个环境分别单独判断门槛，不混合样本、分位数或挑选较好结果。C3 CPU仍为BLOCK；新SHA本地M1 59格与真实G4四局待独立重跑。

## 7. 审计产物与发现

- `independent_performance_audit.json` SHA256：`c38889659ee86ffbd25eed67711c695dea4cdf412c809c668e88135e23346809`。
- `layer_table.csv` SHA256：`8f8810bd8c8ab4387f82b81739c217957aded2c294f88399a9a325085c0a6c08`。
- `layer_table.md` SHA256：`4450019a8e6e7984012594a067d3782edd17c8e1f1c8a5e75111515d074e4e20`。
- 审计发现：未发现原始统计、48/8门槛判定、记录身份、匹配结果或来源哈希不一致；原BLOCK应保留。
