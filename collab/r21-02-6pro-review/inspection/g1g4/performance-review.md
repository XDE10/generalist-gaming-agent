# G1–G4 性能采集与校验器独立只读复核

审阅对象：`review-fixes/benchmark_g1g4.py`、`review-fixes/performance_gate.py`、`review-fixes/tests/test_performance_gate.py`，并对照真实 `coach_reads_menu`、`_needs_menu_scene`、`_small_motion` 与外围菜单路径。未修改这些文件，未执行完整计时或新增性能测试。以下是源码确定性结论，不是性能达标判断。

## 已指出并确认源码修正的两项问题

1. **opening 模式在计时前必然失败。** 原初始化为 `notes='menu: click the start button'`，但真实 `coach_reads_menu` 只读取以 `SCREEN` 开头的行；随后的 `require` 因而失败。root 已改为 `SCREEN: main menu; click the start button`。只读回查确认该输入符合真实解析器及持续 Scene guard 的契约。
2. **实际执行的夹具辅助模块未绑定。** 新 benchmark 从旧 `benchmark_full_perception.py` 导入 `frozen_boxes/sample_obs/LEGACY_SHA`，初版 registration 没有绑定这个模块。root 已增加 `fixture_helper_sha256`，登记完整旧脚本字节，`validate_files` 实际回读核对，unit fixture 同步该字段。旧 benchmark 本身未修改。

同时回查 root 已加入的收紧：raw `sample_id/frame` 必须是 `int`，拒绝 bool 等相等值伪装；`validate_files` 不只检查候选与 gate，还检查新 benchmark、旧 fixture helper 和 loader 的实际字节。

## 分母、阈值与毒化检查

- 固定顺序为 2 种模式 × 2 张原合成图 × 270 个样本，共 **1080 行、2160 个分支测量**；每个模式/图/分支有 10 cold、260 warm。校验器检查完整行数、身份、顺序、温度、两个分支和五阶段，未发现删样本后仍通过的路径。
- p95 保留 `sorted[int(.95*n)-1]`，260 个暖样本取零基 246。Eyes 用每个样本的 `evidence_ui + state_and_cycles` 再取 p95，没有把两个阶段的 p95 相加。
- Eyes `<2.0 ms`、full small `<10 ms`、full worst `<45 ms` 及分阶段限值是显式本轮检查；历史 full `<2.0 ms` 仍单独输出 `historical_full_under_2ms`。`PASS_SCOPED` 不授权生产/B；`release_evidence_eligible=false` 始终保留。
- `fail_999_negative` 毒化所有暖样本、两模式/两图/两分支的 `evidence_ui`，同步重算时钟边界、总时长和 Eyes 总和，再调用真实 `evaluate`。它要求 Eyes 与 full 同时存在失败检查，因此不是只改显示的 p95、也不是独立的假阈值判断。静态审阅未发现该 999 ms 负例绕过真实门的路径。
- gameplay 模式检查的是 **Scene 构造次数为零**；scene 阶段仍含 guard/分支开销，文档没有把它伪写为严格零纳秒。

## 仍必须保留的解释边界

这是一组调用真实方法的组件流水线，不是完整 `Agent.step` 调度。opening 模式固定执行五阶段以测该边界，不代表生产菜单分支一定走到追踪和账本；真实 StartStep 可先返回。Controller.call、SDK 交付、Actor/Coach 和模型均不在区间内。

相同静态 JPEG 对象重复使用是有利的对象缓存与 motion 复用路径；动态帧、低对比补框和冲突回执的功能测试不能被算作它们的性能证据。reduce/draft/index sampling 会改变部分像素，不能称字节等价。上述限制已在 registration 中明确，正式性能是否达标须等待冻结后唯一完整实测结果。
