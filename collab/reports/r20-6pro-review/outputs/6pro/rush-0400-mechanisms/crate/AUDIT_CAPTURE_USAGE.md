# [提案] 接入现有 G4 trace 的最小代码

[提案] 已有 runner 中，Agent构造后只安装一次；这个开关只控制观测记录，两个实验臂必须一致。模块自身不读凭据、不进行网络访问、不改变动作，也不写独立telemetry文件。

~~~python
from coach_trace_extension import CoachTraceExtension

capture = CoachTraceExtension(
    agent.gemma,
    source_sha=run_manifest["evaluated_git_sha"],
    evidence_state="开发对照",
    snapshot_sink=existing_snapshot_writer,  # 可为None；使用runner已有快照出口
) if os.environ.get("GGA_TRACE_CAUSAL_CAPTURE") == "1" else None

# 以下保留原runner的调用、应用、回执及trace结构。
if capture:
    capture.begin_observation(obs)
action = agent.step(obs, tools)
row = existing_trace_row(obs, action, official_receipt, actor_step_ms)
if capture:
    capture.extend_row(row)
trace["decisions"].append(row)
~~~

[提案] existing_trace_row / existing_snapshot_writer 是接线位置的示意名字，不是上游仓库函数名；替换为当前G4 runner原有构造行/快照输出调用。snapshot_sink签名为 (key: str, payload: bytes, metadata: dict)。Coach图片payload为raw-pixels，metadata有size、mode；观测payload是原obs.image字节。不能混用这两种编码。必须把audit_overhead_ms和图片存储耗时计入整步wall耗时。

[提案] 这个适配器使用原QwenAgent方法接口，capture.begin_observation必须在真实obs对应的step之前执行。scene_epoch/document_id若未被宿主记录则保持null；传入的crop_box来自Qwen实际fbox。图像SHA只说明身份，不能替代像素差、更不能代替no-op校准。

[CPU 功能验证] 独立测试命令：

~~~powershell
python test_coach_trace_extension.py
~~~

[CPU 功能验证] 7项测试通过；结果范围是适配器记录/返回值/异常/失效身份语义。尚未给旧历史运行补造任何字段，尚未把服务器未应用的过期回复称为已捕获。
