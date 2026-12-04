# R16 Qwen 离线 smoke v1

- 内核：`xuedinge223/gga-r16-qwen-offline-smoke` 版本 1
- 页面：https://www.kaggle.com/code/xuedinge223/gga-r16-qwen-offline-smoke
- 推送参数：`kernels push --accelerator NvidiaRtxPro6000 -t 3600`
- 结束状态：`KernelWorkerStatus.ERROR`
- 持久 Output 只有 Kaggle 日志接口返回的 `[]`（2 字节）。`smoke-staging.json`、`r16-qwen-smoke.log`、`startup-proof.json` 都没有落盘。

## 死前进度

流式日志在作业仍为 `RUNNING` 时读到权重复制，最后一条是 `Staged model model-00014-of-00017.safetensors`，墙钟 326.5 秒。当时已完成 11 个分片，合计 52,418,928,560 字节（48.82 GiB）：

| 分片 | 字节 | 秒 |
| --- | ---: | ---: |
| model-00001-of-00017 | 2,899,311,784 | 41.8 |
| model-00006-of-00017 | 5,370,205,184 | 130.0 |
| model-00008-of-00017 | 5,344,445,352 | 162.6 |
| model-00009-of-00017 | 5,370,355,648 | 163.7 |
| model-00007-of-00017 | 5,370,927,288 | 163.9 |
| model-00010-of-00017 | 5,370,927,288 | 225.8 |
| model-00011-of-00017 | 5,324,173,744 | 275.5 |
| model-00013-of-00017 | 5,370,927,288 | 275.6 |
| model-00012-of-00017 | 5,370,438,520 | 276.4 |
| model-00017-of-00017 | 1,284,526,608 | 297.1 |
| model-00014-of-00017 | 5,342,689,856 | 326.5 |

尚未打印完成的是 `model-00002`、`00003`、`00004`、`00005`、`00015`、`00016`。约 9 分钟后状态变为 `ERROR`。

## 原因

部署清单要求把模型 181.24 GB（48 个文件）和 drafter 4.16 GB 复制到 `/tmp/r16-g4-assets`，复制完成前不写 `/kaggle/working/smoke-staging.json`。

同一账号的 RTX PRO 6000 探针记录：`disk_free` 20,940,488,704 字节，`MemTotal` 185,472,736 kB（约 176.9 GiB）。工作盘装不下这份副本。已写出的 48.82 GiB 超过工作盘空闲，说明目标在内存盘或另一块会在写满后杀掉 worker 的临时盘上。Worker 被杀掉后，流式日志没有持久化，所以版本页面是空日志。

这不是模型加载失败，也没有三图输出。v1 不再重跑。
