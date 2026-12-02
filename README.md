# Generalist Gaming Agent (GARC / Kaggle) — Project CHIMERA-HKRL

离线实时通用网页游戏智能体工程仓（Kaggle [Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent)）。

> **协作说明（给 ChatGPT 6 Pro / 协作者）**：
> - 本仓仅保存源码、协议核实笔记、架构方案与轻量可视化预览图（`docs/assets/`）。
> - 官方竞赛数据包（`data/`）、本地录像（`runs/`）与模型权重均在 `.gitignore` 中排除；大体积产物与百款游戏轨迹集统一存放于 Colab / Google Drive。
> - 阅读入口：先看 [docs/PROTOCOL_FACTS.md](docs/PROTOCOL_FACTS.md)（第一手官方源码核实约束），再看 [docs/ARCHITECTURE_CHIMERA.md](docs/ARCHITECTURE_CHIMERA.md)（三速神经解剖学架构与双提交对赌方案）。

## 目录结构

- `docs/`：协议第一手核实笔记、CHIMERA-HKRL 架构设计与评审文档、关键帧/HUD 可视化预览（`docs/assets/`）。
- `src/`：核心运行框架（神经虚拟 Mod、贾维斯 HUD 渲染器、本地 130ms 仲裁器、投机条件分支宏引擎、HKRL 风格局内三模型世界集成等）。
- `notebooks/`：Kaggle 96GB RTX Pro 6000 步时压测与无网提交入口 Notebook。
- `data/`（本地忽略）：官方精简竞赛代码与 4 款练习游戏资产（不含 716 MB Linux Chrome `kit/`）。
