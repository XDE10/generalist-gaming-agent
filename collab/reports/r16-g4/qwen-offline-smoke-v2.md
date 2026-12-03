# R16 Qwen 离线 smoke v2

- 内核：`xuedinge223/gga-r16-qwen-offline-smoke` 版本 2
- 页面：https://www.kaggle.com/code/xuedinge223/gga-r16-qwen-offline-smoke
- 19:29:04 从 `QUEUED` 变为 `RUNNING`，随后 `KernelWorkerStatus.ERROR`
- 持久产物：`smoke-heartbeat.json`、`smoke-bind.json`

`mount --bind` 返回 32：`mount: /tmp/r16-g4-assets/model: permission denied.` 进程在写出该文件后退出，没有复制权重，也没有启动模型。这次上卡只持续到启动后约 1 秒。
