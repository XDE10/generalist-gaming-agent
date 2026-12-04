# PR #17 绑定缺失时的重新咨询

基线是 PR #17 的 `9aa2cec8223265dbbeef71525d671dacdad777c4`。修复代码是 `5385b73371812641540cf28274f71ed09ebb5589`。审查依据是 [6Pro R20 报告](https://github.com/XDE10/generalist-gaming-agent/blob/a499a191b786c8469891e68e9e2a8d1a871d54a5/collab/reports/r20-6pro-review/outputs/6pro/GGA_R20_Independent_Audit_2026-12-04.md)。

CPU 复现使用真实 controller、router 和异步 worker，输入为固定合成视图，模型由确定性的 CPU backend 替代。基线在策略已挂载、绑定目标均缺失的场景下选择 `REUSE`，worker 收到 0 次请求。修复后开启 `GGC_BINDING_REQUERY=1`，同一场景选择 `REQUEST_COMPILE`，worker 收到并执行 1 次请求。旧策略仍挂载。绑定目标过期时同样重新咨询。绑定目标仍可解析、策略无绑定、目标仍能从当前跟踪器解析时继续复用。旧帧可得到咨询路由，但帧新鲜度校验拦截 worker 请求。默认关闭时行为与基线一致。[修复前回执](before.json) · [修复后回执](after.json)

预判与执行共用当前帧的语义目标解析。对具有几何角色绑定、且没有活动程序的已挂载策略，在所有这些目标均失效时才解除复用门。控制器的路由和入队检查共用同一判断；原有预算、冷却、输入守卫、活动宏和程序的规则继续生效。计数器 `vlm_reuse_binding_unresolved` 记录触发该判断的决策帧。可用性回执的 `roles_resolved` 只观察视图列出的目标，因此 CPU 记录中的跟踪器补回用例可以继续复用，即使该回执仍显示未解析。

## 复现

在修复检出根目录运行以下命令。对基线可从修复分支读取同一份脚本，在基线源码根目录以 `--expect before` 运行。

```powershell
$env:PYTHONPATH='D:\Projects\generalist-gaming-agent\data'
$env:CUDA_VISIBLE_DEVICES=''
$python='D:\Projects\generalist-gaming-agent\.venv\Scripts\python.exe'
& $python -B collab/reports/r20-6pro-review/outputs/codex/pr17-binding-requery/reproduce_binding_requery.py --expect after
```

CPU 回归共检查 96 项。默认设置通过 94 项；两项 R18 生命周期断言在加载原始 PR #17 controller 源码后也出现相同失败，分别是重传急停输出的工具类型和程序安装测试的 `bad_model_class`。开启新开关后，路由、worker、控制器集成、策略事务和 soak 合约八组共 91 项全部通过。

本次验证证明了该场景的咨询链差异。历史 Kaggle 低分局的拒绝原因和实机得分收益仍待验证。
