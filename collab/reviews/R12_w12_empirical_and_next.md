# R12 · Wave 12 实测、接线审查与 Kaggle 决策

**暂缓开启两个生产开关和正式首交。首轮 Blackwell 离线 Plain/SoM 诊断在挂载预检后可开始。** W12 Forge 同期对照为 5 胜、23 平、0 负，归一化均分增益 +0.002907，低于 W10 的 +0.006564。28 局 W12 Compiler 均未发出已验证控制证据。W12 Wild-25 文件缺失，12 个历史双零项的破零数未知。

源码审查基于 HEAD 1c427fc，覆盖 Wave 12.1–12.7，并核对后续英雄发现、手势、解算、32 局证书和预检对接线的影响。档案的证据与当前源码分开判定。后续本地验证使用合成观测、模型桩或隔离 Rule loader，未运行浏览器、真卡评测或提交。

## W12 落盘实测

以 `game_id / mutate / viewport_expected / episode_frames / holdout / seed` 逐局对齐，核对四臂 query、browser seed、browser version 与评分规则一致。两份 W12 Forge 共 56/56 成功，28 个配对，seed=42、heuristic 后端、4 worker，两份 W10 配对也完整。两个 wave 的 `normalized_score` 均未填，使用每局 `raw_best` 和各档案内评分规则按 `normalize` 重算。已记录分型均为 maximize、floor=0。W/T/L 依归一化分，绝对差 ≤ 1e-12 为平。GameOver 是进入页面真值 `gameover` 的转移次数。套件 P95 为底层逐步样本合并分位数，逐局表则用单局 P95。 [评分函数](../../data/gga/scoring.py#L56) · [终局采样](../../src/game_forge/lockstep_adapter.py#L394) · [延迟定义](../../src/game_forge/lockstep_adapter.py#L451) · [聚合定义](../../src/game_forge/runner.py#L763)

Forge 档案的 `git_commit` 均为空，`source_sha256` 随套件和 wave 不同。命令只证实试验为 `--compiler-backend heuristic`，未记录 opt-in 环境变量，也没有 VLM / CPG v3 回包。当前 HEAD 的新增路径仍缺实测覆盖。前一轮 `15 → 1`、`15 → 5` 是 W9 到 W10 的 Compiler 横向比较，同批 W10 Rule 分别是 1 与 3。 [W12 Eight](../../runs/forge_lockstep_w12/eight_1200f_w12.json.gz) · [W12 Blindspot](../../runs/forge_lockstep_w12/blindspot_600f_w12.json.gz) · [W10 对照口径](R11_w10_unknown_veto_diagnosis.md#实测结论) · [版本指纹字段](../../src/game_forge/runner.py#L725)

W12 的 28 条 Compiler 记录均缺少 HEAD 的 `v11_perception_mode`、`flow_offers` 和 `hero_discovery_mode`。已有数字可验收档案中的恢复与启发式动作，不能替代当前开关的真机对照。

### Forge 汇总

| 套件 | Wave | 每臂局数 | C 对 R 胜/平/负 | R 均分 | C 均分 | C−R | GameOver R/C | 决策 P95 R/C (ms) | receipt wall P95 R/C (ms) | 最大 step R/C (ms) | Grid R/C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Eight | W10 | 8 | 3/4/1 | 0.022995 | 0.045968 | +0.022973 | 3/5 | 24.692/29.854 | 25.000/30.000 | 152.254/114.988 | 2382/2384；2384/2384 |
| Eight | W12 | 8 | 2/6/0 | 0.018307 | 0.023880 | +0.005572 | 3/3 | 23.947/29.402 | 24.000/29.000 | 56.067/67.338 | 2384/2384；2384/2384 |
| Blindspot | W10 | 20 | 0/20/0 | 0.000333 | 0.000333 | +0.000000 | 1/1 | 34.036/36.891 | 34.000/37.000 | 87.380/164.192 | 2960/2960；2958/2960 |
| Blindspot | W12 | 20 | 3/17/0 | 0.000333 | 0.002175 | +0.001841 | 2/3 | 32.746/36.989 | 33.000/37.000 | 147.597/125.816 | 2960/2960；2960/2960 |
| 合计 | W10 | 28 | 3/24/1 | 0.006808 | 0.013372 | +0.006564 | 4/6 | 30.319/34.108 | 30.000/34.000 | 152.254/164.192 | 5342/5344；5342/5344 |
| 合计 | W12 | 28 | 5/23/0 | 0.005469 | 0.008376 | +0.002907 | 5/6 | 29.429/34.012 | 29.000/34.000 | 147.597/125.816 | 5344/5344；5344/5344 |

- W10 → W12 同主键 Rule 在 15/28 局结果漂移，Eight 3/8，Blindspot 12/20。字段计数 `action_hash` 15, `raw_current` 1, `raw_best` 1, `first_terminal_frame` 3, `norm` 1, `first_playing_frame` 9, `gameovers` 1, `final_phase` 2。两个 wave 各自与 Rule 的差是有效同期对照。跨 wave Compiler 变化无法单独归因给 patch。
- Eight 同主键 W12 Compiler 对 W10 Compiler 直接比较为 **1/5/2，Δ -0.022088**。相较各自 Rule 的均值提升变化为 **-0.017401**。
- Blindspot 同主键 W12 Compiler 对 W10 Compiler 直接比较为 **3/17/0，Δ +0.001841**。相较各自 Rule 的均值提升变化为 **+0.001841**。
- 合计 同主键 W12 Compiler 对 W10 Compiler 直接比较为 **4/22/2，Δ -0.004996**。相较各自 Rule 的均值提升变化为 **-0.003656**。
- W10 rule 有 1 个 `step_ms >= 130` 样本。其中最慢 `s15_late_banner`（mutate=0，预算 1200）f104 为 152.2535 ms。
- W10 compiler 有 1 个 `step_ms >= 130` 样本。其中最慢 `s28_lore_gate`（mutate=0，预算 600）f312 为 164.1921 ms。
- W12 rule 有 1 个 `step_ms >= 130` 样本。其中最慢 `s28_lore_gate`（mutate=1，预算 600）f212 为 147.5972 ms。

### Forge 按局对齐

四元组按 **W10 Rule / W10 Compiler / W12 Rule / W12 Compiler** 排列。E=Eight，B=Blindspot，原/变为 `mutate=false/true`。Veto 三元组按 `unknown/collision/unverified_click` 排列。W12 所有 `first_verified_control_emitted_frame` 和 `first_verified_control_frame` 为 null，W10 仅有旧字段且均为 null，Rule 无此编译器遥测。

新字段在 FrameView 首次发出非空控制证据时记帧。旧字段在 Shield 或 CPG 消费端首次读到有效控制时记帧。两者均独立于派发计数、回执和后续效果。 [发出 src/game_compiler/controller.py:658](../../src/game_compiler/controller.py#L658) · [消费 src/game_compiler/controller.py:1166](../../src/game_compiler/controller.py#L1166)

| 套件 | 游戏 | 原/变 | raw best | 归一化 | GameOver | P95 step ms | W12 escape/launch | W10→W12 Veto U/C/Click |
|---|---|---|---:|---:|---:|---:|---:|---:|
| E | `s03_keel` | 原 | 23/29/17/23 | 0.143750/0.181250/0.106250/0.143750 | 1/2/1/1 | 32.299/39.579/32.283/35.739 | 0/0 | 136/0/0→87/0/0 |
| E | `s03_keel` | 变 | 0/23/0/0 | 0.000000/0.143750/0.000000/0.000000 | 0/1/0/0 | 21.820/21.750/18.422/21.718 | 0/0 | 144/3/0→0/0/0 |
| E | `s06_four_rail` | 变 | 155/201/155/201 | 0.023846/0.030923/0.023846/0.030923 | 1/1/1/1 | 27.462/34.799/28.491/29.703 | 0/0 | 166/0/0→0/0/0 |
| E | `s10_key_warden` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 27.223/29.123/27.058/33.232 | 0/0 | 150/0/0→146/0/0 |
| E | `s11_shutter_maze` | 变 | 18/13/18/18 | 0.016364/0.011818/0.016364/0.016364 | 0/0/0/0 | 8.282/10.404/6.510/12.125 | 0/0 | 146/0/0→146/0/0 |
| E | `s15_late_banner` | 原 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 19.627/25.320/18.299/24.755 | 0/0 | 0/0/0→0/0/0 |
| E | `s15_late_banner` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 17.419/20.839/16.089/19.797 | 0/0 | 35/0/0→28/0/0 |
| E | `s17_pend_window` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 1/1/1/1 | 21.135/28.713/20.975/26.585 | 0/0 | 39/0/0→0/0/0 |
| B | `s21_survivor_draft` | 原 | 6/6/6/26 | 0.003333/0.003333/0.003333/0.014444 | 0/0/0/0 | 26.548/25.433/25.101/32.448 | 2/0 | 0/0/0→0/0/0 |
| B | `s21_survivor_draft` | 变 | 6/6/6/6 | 0.003333/0.003333/0.003333/0.003333 | 0/0/0/0 | 28.606/35.020/29.358/41.994 | 0/0 | 0/0/0→63/0/0 |
| B | `s22_sigil_deck` | 原 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 25.020/31.331/24.557/29.058 | 0/0 | 9/0/0→0/0/1 |
| B | `s22_sigil_deck` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 21.987/23.477/19.943/25.437 | 0/0 | 10/0/0→7/0/1 |
| B | `s23_crate_vault` | 原 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 10.487/13.422/14.002/12.413 | 0/0 | 0/0/0→0/0/0 |
| B | `s23_crate_vault` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 19.050/18.719/14.504/15.521 | 0/0 | 0/0/0→0/0/0 |
| B | `s24_gem_cascade` | 原 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 15.664/17.012/14.926/18.156 | 0/0 | 0/0/0→0/0/0 |
| B | `s24_gem_cascade` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 14.278/14.002/12.512/17.010 | 8/0 | 0/0/0→0/0/0 |
| B | `s25_coil_serpent` | 原 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/1/0 | 8.429/8.913/7.051/7.660 | 8/0 | 0/0/0→0/0/0 |
| B | `s25_coil_serpent` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 8.975/11.629/9.456/9.187 | 0/0 | 66/0/0→66/0/0 |
| B | `s26_prism_paddle` | 原 | 0/0/0/36 | 0.000000/0.000000/0.000000/0.012857 | 0/0/0/1 | 28.156/32.770/22.784/31.056 | 0/3 | 19/105/0→22/0/0 |
| B | `s26_prism_paddle` | 变 | 0/0/0/36 | 0.000000/0.000000/0.000000/0.012857 | 0/0/0/1 | 27.431/29.794/25.494/36.817 | 0/3 | 73/0/0→24/0/0 |
| B | `s27_scroll_bazaar` | 原 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 17.184/22.105/17.659/22.101 | 1/0 | 0/0/0→0/0/0 |
| B | `s27_scroll_bazaar` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 16.931/14.534/13.700/14.484 | 0/0 | 0/0/0→0/0/0 |
| B | `s28_lore_gate` | 原 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 28.653/38.524/23.945/31.783 | 0/0 | 65/0/0→65/0/0 |
| B | `s28_lore_gate` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 16.759/15.825/18.786/23.029 | 0/0 | 0/0/0→0/0/0 |
| B | `s29_pixel_mire` | 原 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 1/1/1/1 | 47.329/50.595/44.949/50.521 | 0/0 | 0/0/0→0/0/0 |
| B | `s29_pixel_mire` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 49.197/47.101/47.000/48.982 | 0/0 | 0/0/0→0/0/0 |
| B | `s30_icon_atelier` | 原 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 15.478/20.464/16.319/21.506 | 0/0 | 67/0/0→70/0/0 |
| B | `s30_icon_atelier` | 变 | 0/0/0/0 | 0.000000/0.000000/0.000000/0.000000 | 0/0/0/0 | 14.877/17.371/16.126/19.334 | 0/0 | 49/0/0→49/0/0 |

### 接线遥测

| 套件 | Wave | emitted 有字段/非空 | 旧 control 非空 | escape proposed/dispatched | launch dispatched | Shield unknown/collision/unverified_click |
|---|---:|---:|---:|---:|---:|---:|
| Eight | W10 | — | 0/8 | —/— | — | 816/3/0 |
| Eight | W12 | 8/0 | 0/8 | 0/0 | 0 | 407/0/0 |
| Blindspot | W10 | — | 0/20 | —/— | — | 358/105/0 |
| Blindspot | W12 | 20/0 | 0/20 | 19/19 | 6 | 366/0/2 |
| 合计 | W10 | — | 0/28 | —/— | — | 1174/108/0 |
| 合计 | W12 | 28/0 | 0/28 | 19/19 | 6 | 773/0/2 |

| W12 `evidence_reject:*` | Eight | Blindspot | 总计 |
|---|---:|---:|---:|
| `no_hero` | 2043 | 1193 | 3236 |
| `no_pending_action` | 1688 | 853 | 2541 |
| `gameplay_unconfirmed` | 348 | 1779 | 2127 |
| `below_baseline` | 351 | 342 | 693 |
| `camera_moving_uncomp` | 4 | 2 | 6 |
| `unstable_scene` | 1 | 4 | 5 |
| `action_expired` | 0 | 0 | 0 |
| `concurrent_buttons` | 0 | 0 | 0 |
| `concurrent_keys` | 0 | 0 | 0 |
| `duplicate_sample` | 0 | 0 | 0 |
| `invalid_receipt` | 0 | 0 | 0 |
| `low_hero_conf` | 0 | 0 | 0 |
| `no_key_exposure` | 0 | 0 | 0 |
| `pointer_no_effect` | 0 | 0 | 0 |
| `pointer_unverified` | 0 | 0 | 0 |
| `single_sample_only` | 0 | 0 | 0 |
| `stale_picture` | 0 | 0 | 0 |
| `unknown_exposure` | 0 | 0 | 0 |
| `unmapped_key` | 0 | 0 | 0 |

这些拒绝计数允许同一帧多计。W10 未埋上述前缀。W12 只有原版 S30 在 9/149 个决策中记录了 hero ID，其他 27/28 局全空，W10 对应 24/28 全空。W12 两套均为 `action_effects=0` 和 `proposals_dispatched=0`。后者为常规策略分支计数，与独立恢复分支的 19/6 次派发并存。两个 dispatched 桶证明分支递交了动作。控制效果仍需要 receipt 与后续实证。 [派发计数](../../src/game_compiler/controller.py#L1375) · [既有 hero 归因](R12_no_hero_root_cause.md)

下表逐局列出非零 W12 拒绝桶。GP=gameplay_unconfirmed，US=unstable_scene，NH=no_hero，CM=camera_moving_uncomp，NP=no_pending_action，BL=below_baseline。余桶均为零。

| 套件 | 游戏 | 原/变 | GP / US / NH / CM / NP / BL |
|---|---|---|---:|
| E | `s03_keel` | 原 | 18/1/280/4/215/61 |
| E | `s03_keel` | 变 | 299/0/0/0/0/0 |
| E | `s06_four_rail` | 变 | 4/0/295/0/295/0 |
| E | `s10_key_warden` | 变 | 5/0/294/0/150/144 |
| E | `s11_shutter_maze` | 变 | 6/0/293/0/147/146 |
| E | `s15_late_banner` | 原 | 5/0/294/0/294/0 |
| E | `s15_late_banner` | 变 | 6/0/293/0/293/0 |
| E | `s17_pend_window` | 变 | 5/0/294/0/294/0 |
| B | `s21_survivor_draft` | 原 | 145/4/0/0/0/0 |
| B | `s21_survivor_draft` | 变 | 21/0/128/1/69/58 |
| B | `s22_sigil_deck` | 原 | 5/0/144/0/144/0 |
| B | `s22_sigil_deck` | 变 | 20/0/129/0/129/0 |
| B | `s23_crate_vault` | 原 | 149/0/0/0/0/0 |
| B | `s23_crate_vault` | 变 | 149/0/0/0/0/0 |
| B | `s24_gem_cascade` | 原 | 149/0/0/0/0/0 |
| B | `s24_gem_cascade` | 变 | 149/0/0/0/0/0 |
| B | `s25_coil_serpent` | 原 | 149/0/0/0/0/0 |
| B | `s25_coil_serpent` | 变 | 15/0/134/0/78/56 |
| B | `s26_prism_paddle` | 原 | 5/0/144/0/122/22 |
| B | `s26_prism_paddle` | 变 | 4/0/145/1/120/24 |
| B | `s27_scroll_bazaar` | 原 | 149/0/0/0/0/0 |
| B | `s27_scroll_bazaar` | 变 | 149/0/0/0/0/0 |
| B | `s28_lore_gate` | 原 | 18/0/131/0/66/65 |
| B | `s28_lore_gate` | 变 | 149/0/0/0/0/0 |
| B | `s29_pixel_mire` | 原 | 149/0/0/0/0/0 |
| B | `s29_pixel_mire` | 变 | 149/0/0/0/0/0 |
| B | `s30_icon_atelier` | 原 | 7/0/138/0/73/69 |
| B | `s30_icon_atelier` | 变 | 49/0/100/0/52/48 |

按 `ui_state:*` 与 `launch_probe:*` 逐条反查派发，25 条均为成功 receipt（`ok=true`，有 run frame）。位置和帧仅表明输入调度完成。

- `s21_survivor_draft`（原）escape 2、launch 0，source→run frame 为 f280→281, f436→438。
- `s24_gem_cascade`（变）escape 8、launch 0，source→run frame 为 f92→93, f100→102, f108→109, f116→118, f572→573, f580→581, f588→589, f596→597。
- `s25_coil_serpent`（原）escape 8、launch 0，source→run frame 为 f68→69, f76→77, f84→85, f92→93, f548→549, f556→557, f564→565, f572→573。
- `s26_prism_paddle`（原）escape 0、launch 3，source→run frame 为 f36→38, f156→157, f276→278。
- `s26_prism_paddle`（变）escape 0、launch 3，source→run frame 为 f32→33, f152→153, f276→277。
- `s27_scroll_bazaar`（原）escape 1、launch 0，source→run frame 为 f92→93。

W12 两版 S26 的 raw best 均为 36，W10 两版均为 0。W12 两版各进入 GameOver 一次，原版 f346、变体 f372。S21 原版 W12 raw best 为 26，同批 Rule 和 W10 两臂均为 6。S27 原版在 f92→93 的 UI 点击后首次进入 playing（f96），raw best 仍为 0。日志支持动作成功送达及终态得分，缺少只切换恢复分支的消融来量化其独立贡献。
### Wild-25

W10 的 25 个正式配对、50 局均为 `status=ok` 且 action error=0。归一化均值 Rule=0.313562，Compiler=0.337550，Δ=+0.023988，胜平负=3/20/2，最差 10%（3 局）平均 Δ=-0.169212。两款 probe 属于试跑。W10 配对 JSON 未记录 GameOver、P95 和上述恢复/证据遥测，终态不足以反推这些量。 [W10 Wild 配对](../../runs/wild_js13k_w10/wild25_w10_paired.json)

本轮未发现 `runs/wild_js13k_w12/wild25_w12_paired.json`。W12 的逐局结果与 12 个历史双零项的破零数均待测。部分归一化零分伴随正 raw 得分，表中同时给出 W10 raw best。

| 游戏 | W10 Rule | W10 Compiler | W10 Δ | W10 raw best R/C | W12 验证 |
|---|---:|---:|---:|---:|---|
| `backspace_figadore` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `boing_kat` | 0.516129 | 0.516129 | +0.000000 | 16/16 | 待测 |
| `bridge_the_gap` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `captain_katamov` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `cat_out` | 0.793103 | 0.793103 | +0.000000 | 23/23 | 待测 |
| `dive_and_pick` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `falling_down` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `far_from_ground_control` | 0.822656 | 0.461719 | -0.360937 | 1053/591 | 待测 |
| `gauntlet_13c` | 0.500000 | 1.000000 | +0.500000 | 5/10 | 待测 |
| `glitched_15` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `hyperspace` | 0.111111 | 0.111111 | +0.000000 | 8/8 | 待测 |
| `junojs` | 0.131566 | 0.131566 | +0.000000 | 273/273 | 待测 |
| `lazer_car` | 0.627976 | 0.627976 | +0.000000 | 422/422 | 待测 |
| `lovely_drive` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `off_line` | 1.000000 | 1.000000 | +0.000000 | 294/294 | 待测 |
| `pulse` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `radius_raid` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `rainbow_dash` | 1.000000 | 1.000000 | +0.000000 | 1600/4400 | 待测 |
| `reverse_ground_battle` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `roads` | 1.000000 | 0.853301 | -0.146699 | 845/698 | 待测 |
| `sopwith_back` | 0.071429 | 0.642857 | +0.571429 | 100/900 | 待测 |
| `starship_toggle` | 0.563165 | 0.599069 | +0.035904 | 1694/1802 | 待测 |
| `stay_off_the_line` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |
| `super_section` | 0.701906 | 0.701906 | +0.000000 | 810/810 | 待测 |
| `terraform` | 0.000000 | 0.000000 | +0.000000 | 0/0 | 待验破零 |

将现有输入送入仓库 ablation reporter 并启用 `--check-rule-drift`，得到 **No-Go**。Forge W12 合并 P95 与 grid 合格，Rule 最大延迟与冻结基线失败。报告器按 benchmark 取最新提供的 wave，其 Wild 项实际仍为 W10，尾部 CVaR 门失败。W12 Wild 尚未进入发布门证据。 [发布门实现](../../scripts/run_v12_ablation_report.py#L307) · [按数据集取 wave](../../scripts/run_v12_ablation_report.py#L379)

仓库报告器的按游戏簇重采样 95% 区间为 Forge W10 [−0.000325, +0.020233]、Forge W12 [+0.000370, +0.006183]、Wild W10 [−0.034743, +0.096856]，最差 10% 的均值依次为 −0.001515、0.000000、−0.169212。Forge 每个配对只有一个种子，区间仅反映该样本游戏簇的变化。


## P0/P1 接线发现

### P0 · 两个匿名新局首包相同时会遗留上一局状态

官方 API 1.3 明列一种新局信号。上一局在第一次观测后结束时，新局可具有相同 elapsed_s 且 last_action 为空。隐藏游戏没有 game_id，正式网关在时间耗尽时跳过最后一帧，因此也可能没有 remaining_s=0 预告。Ledger 只认帧号或时间严格回退。同一 Compiler Agent 输入两个匿名 f4、0.2 s 的空回执首包，第二次复现 duplicate_observation。episode_epoch 保持 1，game memory epoch 保持 0，已结算局数保持 0，前局网格边 819 → 820 仍可读。Rule 共享该 Ledger 路径。 [官方契约 data/submission/agent.py:57](../../data/submission/agent.py#L57) · [网关 data/kaggle_evaluation/gga_gateway.py:579](../../data/kaggle_evaluation/gga_gateway.py#L579) · [Ledger src/action_ledger.py:224](../../src/action_ledger.py#L224) · [Agent src/chimera_agent.py:537](../../src/chimera_agent.py#L537)

按首包语义补上空回执的相等时钟边界，保留带回执的重复帧和同局 reload/relaunch 的现有语义。验收应覆盖连续匿名短局、同局重复观测、换局仍有 OCR/光流/VLM 在途三类。认出边界时，现有 GameMemory、宏、grid、policy、UI、局部 scheduler 以及 OCR 和光流代确有清理路径。 [Agent 重置 src/chimera_agent.py:265](../../src/chimera_agent.py#L265) · [Controller 重置 src/game_compiler/controller.py:514](../../src/game_compiler/controller.py#L514) · [Scheduler 重置 src/game_compiler/competition_orchestrator.py:76](../../src/game_compiler/competition_orchestrator.py#L76)

### P0 · UI 逃逸能执行，内部不确定交接仍会锁住玩法

Wave 12.1 已经接通 brief、UI tracker 与恢复分支。一旦 bootstrap 标记 uncertain，Agent 跳过 gameplay OCR 和 bootstrap 后续步骤，控制授权为 false。匹配的恢复回执只更新 UIStateTracker，缺少持同代回执恢复已确认玩法的路径。Blindspot S27 原版 f92 点击 (644,515)，f93 实际执行，f96 命中且评测真值进入 playing，f96、f100、f104 仍返回 uncertain_observe_only。S21 原版 f72 已进入玩法，f280 升级点击成功后仍 uncertain。S24 变体与 S25 原版分别发出 8 次逃逸，内部始终未确认。 [玩法 OCR src/chimera_agent.py:603](../../src/chimera_agent.py#L603) · [控制授权 src/chimera_agent.py:679](../../src/chimera_agent.py#L679) · [恢复回执 src/game_compiler/controller.py:909](../../src/game_compiler/controller.py#L909) · [UI 状态 src/game_compiler/ui_state.py:478](../../src/game_compiler/ui_state.py#L478)

最小修复是允许匹配同一游戏、同一菜单代的成功回执与新鲜玩法见证共同解除 uncertain。加入标题轮播、演示画面、仍在的模态与无输入自发运动负例。S26 保留额外的发球探针，两版各派发 3 次并升至 raw 36，也各产生一次 GameOver。恢复动作发送、回执生效、控制证据和得分应分别记账。 [控制证据 src/game_compiler/controller.py:658](../../src/game_compiler/controller.py#L658) · [派发计数 src/game_compiler/controller.py:1373](../../src/game_compiler/controller.py#L1373)

### P1 · V11 Active 可误证控制，P2 视觉奖励与光流共用降级开关

Active 给证据层提供允许滞后的背景速度。暴露窗两端若取到近似相同的旧速度，提取器会跳过端点图像核验，把相机残差记为主体位移。只读合成复现保持角色世界坐标固定，相机平时每格移动 (+.004, −.028)，两次 ArrowUp 窗内改为 (+.004, −.052)，f16/f28 均拿到 f−4 的旧光流。OFF 无发出控制，Active 在 f28 发出 move_up。应为流场携带暴露窗覆盖信息，对过期或区间不符的估计重验同期端点。 [流场接受 src/game_compiler/controller.py:275](../../src/game_compiler/controller.py#L275) · [补偿 src/game_compiler/evidence_extractor.py:137](../../src/game_compiler/evidence_extractor.py#L137) · [归因和发出 src/game_compiler/evidence_extractor.py:633](../../src/game_compiler/evidence_extractor.py#L633) · [重复证据 src/game_compiler/evidence_extractor.py:854](../../src/game_compiler/evidence_extractor.py#L854)

P2 的 HUD、闪光和新颖度用于遥测。影响策略的 pickup_vanish 候选可来自普通追踪物体，匹配输入后的遮挡或 TTL 到期也可能误结算并清理退避或结束宏。这是待做负例的源码风险。预算禁止光流时会临时清除整个 _perception，P2 同时暂停，而在途流场和视觉窗口未被废止。上线前拆分权限，先让消失证据只记遥测，加入遮挡、失效、镜头和配对无输入负例。 [候选 src/game_compiler/controller.py:349](../../src/game_compiler/controller.py#L349) · [奖励 src/game_compiler/visual_reward.py:339](../../src/game_compiler/visual_reward.py#L339) · [宏结算 src/game_compiler/controller.py:1085](../../src/game_compiler/controller.py#L1085) · [降级接线 src/chimera_agent.py:510](../../src/chimera_agent.py#L510)

HEAD 的 GGC_HERO_DISCOVERY 是独立默认关闭的开关。像素发现仍依赖玩法确认及确实执行的单键和中性对照，合成角色留在证据层。Shield 的接触模型继续读取原生 state.hero_id。开启 V11 不能解除交接或替代角色发现。 [开关 src/game_compiler/evidence_extractor.py:380](../../src/game_compiler/evidence_extractor.py#L380) · [证据准入 src/game_compiler/evidence_extractor.py:539](../../src/game_compiler/evidence_extractor.py#L539) · [接触模型 src/game_compiler/safety_shield.py:61](../../src/game_compiler/safety_shield.py#L61)

### P1 · Orchestrator 接通预算门，策略臂和主动重试留在计划中

- **策略臂和重试未在线应用。** Agent 启动不传 candidate_arms，未消费 selected_arm、request_restart，也没有提供 hp_ratio。线上实际应用的是允许 VLM、光流和规划的预算。官方网关过滤 obs.info.score，测试却注入了合成分数并发送终局。线上只能用 HUD 和 UI 推断，未看到视觉终局就换局时旧回合按截断处理。当前达不到生产 ABBA 或 bestScore 主动重试的验收口径。 [计划 src/game_compiler/competition_orchestrator.py:93](../../src/game_compiler/competition_orchestrator.py#L93) · [计划返回 src/game_compiler/competition_orchestrator.py:189](../../src/game_compiler/competition_orchestrator.py#L189) · [Agent 接线 src/chimera_agent.py:230](../../src/chimera_agent.py#L230) · [HUD 评分 src/chimera_agent.py:474](../../src/chimera_agent.py#L474) · [白名单 data/kaggle_evaluation/gga_gateway.py:359](../../data/kaggle_evaluation/gga_gateway.py#L359) · [合成观测 scripts/audit_32game_soak.py:180](../../scripts/audit_32game_soak.py#L180)
- **降级会绕过 Compiler Shield。** RULE_SHIELD_ONLY 关闭 CPG 和 planner 后，Agent 跳过整段 compiler.tick，Rule fallback 只经协议验证。Emergency 返回 skip，旧输入维持至替换或 watchdog。分别实现禁规划、保留安全过滤和必要时一次性中性释放，再验证动作合法、旧宏确实终止。 [等级 src/game_compiler/runtime_guard.py:380](../../src/game_compiler/runtime_guard.py#L380) · [抑制 src/chimera_agent.py:583](../../src/chimera_agent.py#L583) · [Compiler 接线 src/chimera_agent.py:687](../../src/chimera_agent.py#L687) · [skip 契约 data/submission/agent.py:68](../../data/submission/agent.py#L68)
- **真实时钟有盲区。** Guard 在 Ledger 和边界清理之后才开始 step，边界中的同步 GC/CUDA 清理不计入这个指标。第 32 局无下一局时也没有同样的结算报告，当前合成证书明确接受 31 份边界报告。要把 Agent 入口、跨局首步与下网格真实回执一起测，并保留第 32 局退出数据。 [边界 src/game_compiler/runtime_guard.py:256](../../src/game_compiler/runtime_guard.py#L256) · [计时 src/game_compiler/runtime_guard.py:331](../../src/game_compiler/runtime_guard.py#L331) · [Agent 入口 src/chimera_agent.py:537](../../src/chimera_agent.py#L537) · [证书口径 scripts/audit_32game_soak.py:255](../../scripts/audit_32game_soak.py#L255)

### P1 · CPG v3 尚无生产调用，接线前有两个可复现的失效门

Wave 12.7 的 adapter 能构造 SoM prompt、确定性修复并装载图。生产 Controller 仍使用 PolicySpec/PolicyExecutor 与旧 VLM schema，运行包包含 v3 的导入 smoke，但没有生产调用 CPGv3VLMAdapter。预测的 roles 留在 artifact，图调度仍依在线证据。适配器的 Shield 也允许省略，首个在线调用必须要求同代 FrameView、Shield 与协议校验同时存在。 [Controller src/game_compiler/controller.py:25](../../src/game_compiler/controller.py#L25) · [图装配 src/game_compiler/cpg_v3_adapter.py:188](../../src/game_compiler/cpg_v3_adapter.py#L188) · [执行 src/game_compiler/cpg_v3_adapter.py:246](../../src/game_compiler/cpg_v3_adapter.py#L246) · [隔离导入 scripts/build_submission_bundle.py:237](../../scripts/build_submission_bundle.py#L237)

- **同代迟到的图可覆盖更新结果。** 在 f20 先装源 f16，再装迟到的源 f12，两次均成功。mount 只验证当前 stamp、TTL 和 session，未比较已装图的源帧。给请求带不可重写的原始 stamp 和 session token，比较 artifact 源帧并拒绝倒退。同一 Agent 正确转发的旧 episode stamp 已由 epoch 阻隔，重新标戳或复用 epoch 则是未来接线风险。 [请求 src/game_compiler/cpg_v3_adapter.py:156](../../src/game_compiler/cpg_v3_adapter.py#L156) · [挂载 src/game_compiler/cpg_v3_adapter.py:228](../../src/game_compiler/cpg_v3_adapter.py#L228) · [重置 src/game_compiler/cpg_v3_adapter.py:282](../../src/game_compiler/cpg_v3_adapter.py#L282)
- **过期控制可经 Adapter 和 Shield 派发。** f12 使用 source=0、valid_until=8 的 Space 证据，标准 current_record 返回空，适配器仍生成 Space sequence。键名匹配未验证证据及 witness 的 episode、scene 和 TTL。编译、装载至派发网格三处都需要现有证据契约，补上守卫开启时仍拒绝过期动作的测试。 [键位抽取 src/game_compiler/cpg_v3_adapter.py:74](../../src/game_compiler/cpg_v3_adapter.py#L74) · [执行 src/game_compiler/cpg_v3_adapter.py:267](../../src/game_compiler/cpg_v3_adapter.py#L267) · [当前证据契约 src/game_compiler/evidence.py:30](../../src/game_compiler/evidence.py#L30)

### P1 · Blackwell 的 completed 与上传包的完整性各有边界

- **v3 benchmark 能跑 Plain/SoM，完成标记缺少质量门。** 48 条是合成配对画面，脚本交替两臂执行顺序，并输出 schema、修复率、F1 和编译耗时。CPU 桩两臂共 96 条均返回非法文本时，仍返回 completed 并写 .complete.json，两臂的 raw、post 和 F1 均为 0。v3 分支还丢弃了视觉 token 和模型加载统计，没有记录峰值 VRAM、TTFT 或模型类型准确率。Plain 在文本内给 mark ID、提示、速度和 bbox。SoM 使用图上标注并移除文本 bbox，因此这是两种输入编码的比较。 [语料生成 scripts/build_cpg_eval_corpus.py:57](../../scripts/build_cpg_eval_corpus.py#L57) · [Prompt src/game_compiler/cpg_v3_prompt.py:401](../../src/game_compiler/cpg_v3_prompt.py#L401) · [评估 scripts/ggc_blackwell_bench.py:1527](../../scripts/ggc_blackwell_bench.py#L1527) · [模型路径 scripts/ggc_blackwell_bench.py:1567](../../scripts/ggc_blackwell_bench.py#L1567) · [完成条件 scripts/ggc_blackwell_bench.py:1664](../../scripts/ggc_blackwell_bench.py#L1664)
- **提交 ZIP 与基准 checkout 需要分别交付。** 白名单已纳入 Controller、Orchestrator、v3、UI、flow、reward、英雄发现和手势。生产源码静态导入闭包未发现缺件。HEAD 中网格解算器还没有生产 import，接通后须纳入同一白名单和 loader smoke。stage-upload 只生成 Notebook、运行 ZIP 和可选语料，未包含 bench 脚本与完整 checkout。Notebook 要另挂载 GGC_REPO_DIR，仅上传这个 staging 数据集不能离线启动基准。stage-upload 生成的 ZIP manifest 为 verification=not_run，正式首交应使用独立离线验证后的 ZIP，更新提交 Notebook 示例里旧的期望 SHA。 [白名单 scripts/build_submission_bundle.py:21](../../scripts/build_submission_bundle.py#L21) · [manifest scripts/build_submission_bundle.py:95](../../scripts/build_submission_bundle.py#L95) · [staging scripts/prepare_kaggle_uploads.py:250](../../scripts/prepare_kaggle_uploads.py#L250) · [Notebook 挂载 notebooks/ggc_blackwell_bench.ipynb:34](../../notebooks/ggc_blackwell_bench.ipynb#L34) · [提交示例 docs/KAGGLE_BLACKWELL_RUNBOOK.md:407](../../docs/KAGGLE_BLACKWELL_RUNBOOK.md#L407)

## 验收与下一步

| 行动 | 当前决策 | 放行证据 |
|---|---|---|
| 默认 GGC_V11_PERCEPTION=1 | **No-Go** | 修 uncertain 交接与镜头移动误证。先确认 OFF 和 shadow 的动作一致，再单独测 Active、P2 和英雄发现。验收经回执和可见效果证实的控制、真实分数、GameOver、尾部和延迟。 |
| 默认 GGC_ORCHESTRATOR=1 | **No-Go** | 修匿名短局边界和降级过滤后，一实例 32 局测无分、迟到回包、reload、最后一局结算、首步与近限额。预算 watchdog 通过后，再验 ABBA/重试能力。 |
| 首次 Blackwell --cpg-v3-eval | **条件 Go，仅诊断** | 固定完整 checkout、48 样本 tar 和单个离线模型的哈希与家族，网络关闭。确认单张 RTX PRO 6000 Blackwell、SM120、BF16、92–97 GiB。先验一对真实模型请求，再跑完整 48 对，并另采峰值 VRAM、视觉 token 与并发 P0 延迟。 |
| 首次正式 submission.zip 提交 | **No-Go** | 当前可做已验 Rule ZIP 的离线保存运行与官方网关 smoke。修边界，按下面的规则完成 32 局与正式提交前验收。首个正式包保持 CHIMERA_MODE=rule，两个实验开关关闭。 |

1. **锁定配对资产与运行身份。** 冻结 Rule、源码 commit 与环境开关、浏览器和依赖版本、游戏资源树、seed、viewport 及计分读数。W10 后本地 Falling Down 增补了玩家图，下一次 Wild 两臂必须使用同一资源版本，单列素材差异。补齐 Wild-25 与 12 个历史双零项的第一分证据。报告器发布门要求逐步 P95 <75 ms、最大决策 <130 ms，最差 10% CVaR ≥−0.10，同时核对 Rule 行为及归一化配对与 next-grid。 [发布门 scripts/run_v12_ablation_report.py:308](../../scripts/run_v12_ablation_report.py#L308)
2. **先用 Blackwell 验加载和两臂质量。** 从固定 checkout 运行下列 CLI，按真实挂载替换模型家族与路径。Notebook 对应模式为 GGC_RUN_MODE=cpg_v3_eval。首次用新报告目录，省略 resume。CLI 没有控制样本数的参数，先行烟测用同格式的一对样本，随后用固定 48 样本 tar。
   
   ```bash
   python -B scripts/ggc_blackwell_bench.py \
     --cpg-v3-eval "/kaggle/input/<dataset>/cpg_eval_48.tar.gz" \
     --model "qwen3_5=/kaggle/input/<model-mount>" \
     --report-dir /kaggle/working/w12-cpg-v3-fresh \
     --quantization nf4 --max-visual-tokens 4096
   ```

   对照既有 CPG 门逐项记录 JSON/schema、修复、角色 F1、hazard recall、非法绑定、SoM 差值、尾延迟与显存。先确认两臂各 48 条、0 生成错误，再用既有门作为 v3 假设的对照，参考 46/48、F1 ≥0.75、hazard recall ≥0.90、非法绑定 0、SoM 增益 ≥0.05、编译 P95 ≤6 s 与峰值 ≤76 GiB。v3 目前未自动输出全部指标。单次基准过门后仍需真实留出画面及带 Shield 的在线对照。 [硬件守卫 scripts/ggc_blackwell_bench.py:557](../../scripts/ggc_blackwell_bench.py#L557) · [旧质量门 scripts/ggc_blackwell_bench.py:1280](../../scripts/ggc_blackwell_bench.py#L1280) · [CLI scripts/ggc_blackwell_bench.py:1723](../../scripts/ggc_blackwell_bench.py#L1723)
3. **用两份 Notebook 独立验收。** 用 build_submission_bundle.py 的 --verify-isolated、--gga-root、--out、--zip 生成最终包，拿这一份 ZIP 进行 stage-bundle，固定旁路清单和成员哈希。官方 loader 从工作目录读取 agent.py。交互 run_local_gateway() 的 placeholder submission.parquet 证明启动路径，真正计分走 serve()。先过匿名短局和逐局资源趋势、跨局/稳态/满负载 130 ms 下网格与 9 小时总墙钟门，再正式提交。 [构建 scripts/build_submission_bundle.py:467](../../scripts/build_submission_bundle.py#L467) · [上传 staging scripts/prepare_kaggle_uploads.py:428](../../scripts/prepare_kaggle_uploads.py#L428) · [提交手册 docs/KAGGLE_BLACKWELL_RUNBOOK.md:407](../../docs/KAGGLE_BLACKWELL_RUNBOOK.md#L407) · [比赛预算 docs/PROTOCOL_FACTS.md:34](../../docs/PROTOCOL_FACTS.md#L34)

### 本轮本地核验

- Controller、V11、英雄发现测试 **33/33** 通过。Orchestrator 核心与 Agent 接线 **18/18** 通过。32 局合成复跑每局 20 个决策，Rule 两遍与 Compiler 一遍均完成 640 个动作、32 次 reload，六门通过，Rule 动作 SHA-256 一致。三组决策 P95 分别为 **8.016、8.961、15.616 ms**。较早同机并行检查中，最慢 Rule P95 为 **27.972 ms**，未过该合成验收的 20 ms 门。通过的复跑与抖动样本均保留解释，真实长跑和黑盒网格验收仍待进行。 [证书口径 scripts/audit_32game_soak.py:358](../../scripts/audit_32game_soak.py#L358)
- v3 bench、adapter、staging 和预检五组测试共 **40/40** 通过，静态预检 **5/5**。本轮生成的已验 ZIP 包含 43 个 Python 文件加一个 manifest，通过真实 API 1.3 隔离 Rule loader 单步、CPU OCR 和 Python 断网验证，SHA-256 为 f9e792dd53fe360f137ab07e6c7b68521faaece162cbe49c53e8982b9033fcb6。stage-upload 另打的未验 ZIP 为 b4c19b217d5109b1fe8f8acfc4f4c15de58f2c8267a78c83ac2af3973739f3e9。48 样本 tar SHA-256 为 56a875fdd92051bfe954ea029051c81d4b66fa7b132d993718db4eda04e5a5a4。 [隔离 loader scripts/build_submission_bundle.py:299](../../scripts/build_submission_bundle.py#L299) · [静态预检 scripts/verify_blackwell_preflight.py:374](../../scripts/verify_blackwell_preflight.py#L374)
