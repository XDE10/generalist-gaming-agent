# C1 Windows 正式证据独立核算

**独立一致性审计结论：通过；被审计的性能结论：仍为 BLOCK。** 原始数据完整，统计和失败状态均可复算，没有发现报告与原始样本不一致。这里的“审计通过”只说明所列收据内部一致且与冻结源码绑定，不表示C1达到CPU性能门，也不替代C2/C3的任何验收。

本次只读取JSON、冻结源码文本和Git对象元数据，使用Python标准库重算；没有导入或执行runtime/validator，没有重跑测试、性能、图像解码、模型或远端操作。没有改原始结果、AUDIT、源码、阈值或oracle。新增产物仅本文件及[机器可读独立审计](independent_windows_audit.json)。

## 1. 身份和归档范围

| 项目 | 独立核验 |
|---|---|
| 被测代码C1 | `a4e6984d8e0c2589c960d0a452ca667bf5a38ae1` |
| C1 Git tree | `79b4d6109a61c6d0ea5b0b2a5ebc1d979e92f113` |
| 候选notebook SHA256 | `58fb17523eb7db9c0cda078976a44fe90588cc91799a4c5a6187bad67e2d0239` |
| 证据归档提交 | `8ab0ab4e47cd66783ff7221b7c7d9dbcc843cd3c` |
| 归档父提交 | C1 |
| 归档变更 | 恰好19个新增证据文件，全部位于本Windows结果目录；没有源码修改 |
| Windows环境 | Python3.12.4、NumPy1.26.4、Pillow13.0.0、Windows11 |
| 对照cloud环境 | Python3.12.16、NumPy2.3.5、Pillow13.0.0、Linux |

19份当前输入均与归档提交逐字节相同；审计结束前再次检查输入未变化。三个notebook分别直接绑定0aca baseline、C1中的WIP副本和C1候选Git blob。10个注册source_commit_bindings、独立函数/附件/metadata pins、95行detector及114/56行helpers均核对一致；冻结notebook与oracle还与cloud对应副本逐字节相同。[registration.json](registration.json)

`make_boxes`函数哈希采用注册helper定义的AST源片段，并保留原CRLF；完整行切片多出的末尾换行不属于该函数哈希合同。审计中已按该定义校正自身提取方法，预期哈希和全部输入未改，细节保存在机器报告的`source_extraction_note`。

[worktree-byte-identity.json](worktree-byte-identity.json)对三份Windows EOL状态异常文件给出的字节声明，均能回到冻结C1对象；没有把“Git状态显示改动”直接等同于源码内容漂移。完整Windows执行wrapper仍单独保存，未执行或改写。[execution_wrapper.py](execution_wrapper.py)

## 2. Raw分母和全部统计重算

Windows与cloud的registration在JSON解析后**完全相同**，包括三arm源码pins、阈值、动态种子、输入计划、两种场景、两个尺寸和两种cycle分支。

| 核算项 | 结果 |
|---|---:|
| 原始rows | 1080 |
| 每mode/box主序列 | sample_id 0..269完整且顺序正确 |
| 每组合cold / warm | 10 / 260 |
| 实际完整感知测量 | 6480 |
| detector两种view测量 | 12960 |
| 独立decision JPEG | 540，跨mode使用同一字节计划 |
| 三类cache hit | UI / detector / uncropped均0 |
| 每个实际view序列 | 270/270不同输入SHA，全部48组view身份序列满足 |
| profile温度分组 | 48 |
| 统计记录 | 432组，每组samples/p50/p95/max，共1728个数值字段 |
| 硬检查 / 更高目标记录 | 48 / 8，全部与报告相同 |

独立计算直接排序原始整数纳秒。p50为中位数，偶数样本取中间两数均值；p95索引为`(95*n+99)//100-1`，与注册的nearest-rank定义相同。每条测量的5个stage与6个时钟边界、总边界、Eyes边界及decode/Scene拆分均精确成立。没有去尾、重试择优、补样本，亦没有把stage p95求和冒充整条p95。[raw_samples.json](raw_samples.json) [performance_report.json](performance_report.json)

全部432组统计在解析后与reported值精确相等；48项检查的数值、阈值、比较符和布尔结果，以及8项目标判断，也都相等。机器报告保留独立重算的case表、全部检查和完整超限样本索引。本审计约99,509项内部一致性核对**不计入**原26/414或30/462测试分母。

## 3. Windows实际毫秒表与34/48失败

以下均为完整260个warm样本p95，单位ms；最后一列仅为同次baseline比较，并非整项CPU通过。

| mode | box | cycles | detector生产view | detector未裁剪view | evidence_ui | C1 full | baseline full | full无退化 |
|---|---|---|---:|---:|---:|---:|---:|---|
| opening | small | without | 3.5050 | 3.7327 | 4.8332 | 32.4816 | 28.0537 | FAIL |
| opening | small | with | 3.4070 | 3.3330 | 4.9971 | 32.1580 | 28.7569 | FAIL |
| opening | worst | without | 3.5426 | 3.1229 | 10.1329 | 228.1616 | 242.9824 | PASS |
| opening | worst | with | 3.4187 | 2.9499 | 10.5774 | 271.2830 | 228.5610 | FAIL |
| gameplay | small | without | 2.9814 | 2.8520 | 3.9174 | 18.4335 | 16.1749 | FAIL |
| gameplay | small | with | 3.0101 | 2.8301 | 4.0032 | 18.4817 | 16.2458 | FAIL |
| gameplay | worst | without | 5.3680 | 4.9451 | 12.3712 | 250.9346 | 265.1254 | PASS |
| gameplay | worst | with | 3.7776 | 4.7793 | 13.8739 | 275.4075 | 262.4517 | FAIL |

严格硬门分解如下：

| 检查 | 失败 / 总数 |
|---|---:|
| 生产view detector p95 <0.80ms | 8 / 8 |
| 未裁剪view detector p95 <0.80ms | 8 / 8 |
| evidence_ui p95 <1.50ms | 8 / 8 |
| 完整感知p95 ≤ 同次baseline | 6 / 8 |
| 候选所有cold+warm样本full <200ms | 4 / 8 |
| 候选所有detector样本 <200ms | 0 / 8 |
| **合计** | **34 / 48失败，14 / 48通过** |

更高的0.35ms detector、1.15ms evidence_ui以及6倍提速目标均未满足。两个worst/without组合的相对baseline比较通过，不抵消其它硬门失败。

## 4. 超过200ms的样本全部保留

“4项max失败”是四个组合，不是只有四个超限样本。候选实际有**104个**完整感知样本达到或超过200ms；所有104条均保留在原raw，并逐条列入独立JSON，包含sample_id、frame、temperature、total_ns和全部stage_ns。

| mode（均worst） | cycles | 最大full ms | 最大值sample_id | frame | ≥200ms样本数 |
|---|---|---:|---:|---:|---:|
| opening | without | 1189.4175 | 223 | 924 | 19 |
| opening | with | 382.4364 | 222 | 920 | 21 |
| gameplay | without | 580.0802 | 252 | 1040 | 30 |
| gameplay | with | 623.7187 | 25 | 132 | 34 |

候选超限样本的温度分布：`{"cold": 11, "warm": 93}`。同次baseline有113个、WIP有111个≥200ms样本；这些也保持原样，没有因为reference自身较慢而放宽绝对门。最大1189.4175ms样本也没有被当作异常值删去。[raw_samples.json](raw_samples.json)

## 5. 跨NumPy版本的M2与动态语义

Windows和cloud的**整份M2 JSON解析结果完全相同**，并非仅zero_candidates汇总一致：三arm各68行，共204行，包含asset/pack SHA、candidate tuple、crop、actual ctl_view shape、Compiler整数SDK坐标、逐格oracle匹配以及tolerance/error。

独立再算1136个proposal矩形的0..999范围、中心包含关系与实际Compiler公式`int(round(origin + normalized*(crop_size-1)/999))`；所有整数SDK坐标一致。使用冻结evaluation-only oracle从这些坐标重新匹配全部primary和supplemental格心，结果与reported完全相同。没有读取新图像或修改oracle。[m2_report.json](m2_report.json)

| M2结果 | Windows / cloud共同值 |
|---|---:|
| baseline零候选 | 26/68 |
| WIP137零候选 | 2/68 |
| C1零候选 | 2/68，仅Cruel Mines两帧 |
| Minesweeper两帧 | 每帧14个不同真实内部格心 |
| Gomoku两帧 | 每帧14个不同真实内部格心 |
| Cruel Mines两帧 | 每帧0候选 |
| Cellular补充两帧 | 每帧14个不同真实内部格心 |
| Cellular独立视觉样本 | 1，两帧字节相同 |
| cache hit / 封存读取 | 0 / 0 |

除此之外，6480对Windows/cloud动态测量的**全部已记录非计时字段**逐项相同，差异0；这包括输入/输出SHA、crop、tracker对象数、命令、候选数及其它记录字段。只排除了实际计时和时钟边界。这支持本批已测输入上的语义一致，不是对所有可能NumPy输入的普遍定理，也不能把两个平台的速度混成一个结果。

## 6. 实际raw副本负例：normal和-O均确认

[negative-control-execution-receipt.json](negative-control-execution-receipt.json)记录了两个完整Windows命令、returncode均0、同参数解释器optimize分别0/1，并绑定实际Windows raw和冻结gate SHA。对应结果文件字节哈希均与收据一致；两种模式都明确拒绝以下负例：

- 单999ms：只修改第一个warm样本的evidence stage，同步更新边界/total/eyes，指定失败指标为`per_sample_total_max`。
- 1.51ms：修改第一组全部260个warm evidence值，指定失败指标为`evidence_ui`，并保持算术一致。

独立按原raw重算，999ms修改后的该组最大full为**1027.4982ms**，仍必须失败；1.51ms分布的p95严格为**1.51ms**，不满足`<1.50ms`。这是读数据后的代数核算，没有再次调用validator或启动测试。[negative-controls-normal.json](negative-controls-normal.json) [negative-controls-optimized.json](negative-controls-optimized.json)

原Windows数据本来已经BLOCK，因此负例收据证明指定毒化会触发指定失败项，**不能充当正向性能通过证据**。合成200-trial属性与这两种实际raw副本控制也不是同一个分母。

## 7. 执行完整性、范围与结论

[execution.log](execution.log)共39条JSON记录，包含注册、M2完成、四组各9次30..270进度，以及完整34项失败列表。最终列表与独立重算相同。进程观察收据exit code1与完整BLOCK结果一致，不能把它描述成未执行或不完整报告。[execution_process_observation.json](execution_process_observation.json)

报告自身计时wall为849.7650949954987秒；外部进程观察为860.64秒，两者计时范围不同，分别保留。只审计真实CPU helper边界，SDK/model stub和release_evidence_eligible=false限制保持；没有由此推断M1、G4或游戏成绩。

证据归档提交8ab0ab4只追加19份Windows证据，C1代码身份仍是a4e6984。新的独立审计文件是后续说明文件，不冒充原19份归档的一部分。C1的全部失败留存；C2、C3必须绑定各自的新冻结SHA和独立实跑，不能继承此处的功能或性能结果。

**最终核算：数据/身份/分母/坐标/模式收据一致，C1 Windows性能仍为BLOCK，34/48失败，104条candidate超200ms样本全部保留。**

## 8. 主要输入哈希

| 文件 | SHA256 |
|---|---|
| registration.json | `d094dc562d0a71636ade8e17561b8bbf218a05c8190e58d33d5caec4966bbb06` |
| raw_samples.json | `b3a2886993db322c9f4d2b11d6a9acdf84f547112a02de9be29da47b073496ff` |
| performance_report.json | `1374e42cc44c7cd10f98a8b143c541d89fd50a3d62bf0d3c8a8716dea21ef76d` |
| m2_report.json | `ac98a8057f79e29d6506deb63c9e92e53c4b6c2cc97764ed938ce5a19e615005` |
| negative-control-execution-receipt.json | `b50ffb1ebfa170d139a405096834cdce6fb76ac8a11500c6742db020046403df` |
