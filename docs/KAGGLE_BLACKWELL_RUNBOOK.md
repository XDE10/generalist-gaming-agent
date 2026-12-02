# Kaggle Blackwell 实战操作手册

本手册只描述已核对的产物与入口。仓库 `D:\Projects\generalist-gaming-agent` 保持只读，不在其中打包、解压或改文件。数字来自 2026-12-02 对已发布产物的实测，以及 `_ref/ggc_blackwell_bench.ipynb`、`_ref/ggc_blackwell_bench.py`、`_ref/build_submission_bundle.py`、`_ref/submission_manifest.json`、`_ref/PHASE0_TO_3_FINAL_AUDIT.md`。

两套哈希不要混用：

| 对象 | 实测值 |
| --- | --- |
| `submission.zip` 文件字节 SHA-256 | `e06fab0bf0d54b1b826faca2814b09b8f99be90fdcce6a16e4037f74b878f09c` |
| manifest 内 `bundle_sha256`（20 个运行时文件表的规范 JSON） | `6360f3eb0d2315ee6987c2ae1fff26657b4b557058415744bc79c17b369e8359` |
| 旁路 / ZIP 内 `submission_manifest.json` SHA-256 | `a8f6c5226cb440e51cca0e11c617d4e65e3538387b9e069cbadb959cbe349653` |
| `vlm_corpus_wild_300.tar.gz` 文件字节 SHA-256 | `01220a6bc046e5569ce4ad13b9f76f62405d39f2a9328a4bc0b61f0dae5722bc` |

Blackwell 三模型真卡基准尚未跑出通过率。Wave 6 的 Rule 锁步分数不能填进 VLM 晋级表。

---

## 1. 赛前产物核对清单

### 1.1 `submission.zip`

路径：`D:\Codex\Artifacts\generalist-ggc-final\submission.zip`

| 项 | 实测 |
| --- | --- |
| 文件字节 | 102258 |
| 文件 SHA-256 | `e06fab0bf0d54b1b826faca2814b09b8f99be90fdcce6a16e4037f74b878f09c` |
| ZIP 成员 | 21（20 个运行时文件 + `submission_manifest.json`） |
| `format` | `ggc_submission_bundle_v1` |
| `file_count` | 20 |
| `total_size_bytes` | 356892（未压缩的 20 个运行时文件，不含 manifest） |
| `bundle_sha256` | `6360f3eb0d2315ee6987c2ae1fff26657b4b557058415744bc79c17b369e8359` |
| 旁路 manifest | `D:\Codex\Artifacts\generalist-ggc-final\submission_manifest.json`，4410 字节，与 ZIP 内 manifest 逐字节相同 |

本地复核（Git Bash 里用 Anaconda 解释器，避免 `python` 被 `winpty` 别名拦住）：

```bash
"/d/DevTools/Anaconda3/python.exe" -c "
import hashlib, json, zipfile
from pathlib import Path
zp = Path(r'D:/Codex/Artifacts/generalist-ggc-final/submission.zip')
mp = Path(r'D:/Codex/Artifacts/generalist-ggc-final/submission_manifest.json')
h = hashlib.sha256(zp.read_bytes()).hexdigest()
assert h == 'e06fab0bf0d54b1b826faca2814b09b8f99be90fdcce6a16e4037f74b878f09c', h
assert zp.stat().st_size == 102258
with zipfile.ZipFile(zp) as z:
    emb = json.loads(z.read('submission_manifest.json'))
side = json.loads(mp.read_text(encoding='utf-8'))
assert emb == side
assert emb['bundle_sha256'] == '6360f3eb0d2315ee6987c2ae1fff26657b4b557058415744bc79c17b369e8359'
assert emb['file_count'] == 20 and emb['total_size_bytes'] == 356892
assert emb['verification']['status'] == 'passed'
bad = []
for name, rec in emb['files'].items():
    data = z.read(name)
    if hashlib.sha256(data).hexdigest() != rec['sha256'] or len(data) != rec['size_bytes']:
        bad.append(name)
assert not bad, bad
print('submission.zip ok', h)
"
```

`verification` 必须同时满足：

| 键 | 要求 |
| --- | --- |
| `status` | `passed` |
| `api_version` | `1.3` |
| `entry` | `agent.py` |
| `runtime` | `src/chimera_agent.py` |
| `mode` | `rule` |
| `tool` | `skip` |
| `ocr_backend` | `rapidocr_openvino_v2` |
| `ocr_warmup_ok` | `true` |
| `official_loader` | `true` |
| `external_copy` | `true` |
| `offline_dependencies_ready` | `true` |
| `python_network_blocked` | `true` |
| `compiler_imports_verified` | `true` |
| `python_version` | `3.12.4`（本次隔离验收的解释器） |
| `weights_loaded` | `false` |
| `vlm_mount` | `null` |
| `vlm_dependencies_ready` | `false` |
| `official_files_sha256.gga/protocol.py` | `73cb5a7adfc55544d8d6a1e328858a3adc4719aa09b0631ee1a27f59f40d93a6` |
| `official_files_sha256.kaggle_evaluation/gga/gga_inference_server.py` | `e047cc9acb66c1eaa754abddecd95d4c3a5201cf8ebaf61e037f1b7d4af13ef4` |

依赖探针：`PIL`、`cv2`、`grpc`、`numpy`、`onnxruntime`、`openvino`、`pandas`、`polars`、`rapidocr`、`rapidocr_onnxruntime` 为 `true`。`accelerate`、`bitsandbytes`、`safetensors`、`torch`、`transformers` 为 `false`。Rule 包在这五项缺失时仍可 `status=passed`。

20 个运行时文件（ZIP 内另有 manifest，不计入 `file_count`）：

| 路径 | 字节 | SHA-256 |
| --- | ---: | --- |
| `agent.py` | 5364 | `f4b0808e1b569b4546c2eac657ce447067280739ee7bb27c0ca560a462532230` |
| `src/action_ledger.py` | 21488 | `4af86575a3bb1aaca6bcdb327f6ce898e9967e6bc672ee4500b2c6b241f14575` |
| `src/chimera_agent.py` | 18716 | `b8fee84d9bc2ec0e5739470ed4b4ba9fac874ae892fa5f296662549f5f5f387a` |
| `src/dynamics_identifier.py` | 5494 | `a0ffcb20772522bc59cadbb640d520a32d06f47997067d56e4cc373fd11841e4` |
| `src/game_compiler/__init__.py` | 1497 | `7240a940020c5160ff16e7eea53003d6258b38b9dfeaaa91aae24c9bd743f0ad` |
| `src/game_compiler/compiler.py` | 45846 | `e677f034f10b72940fc63050a34f2b3a31ce894e78514c4b2b313da86785c9aa` |
| `src/game_compiler/contracts.py` | 6704 | `7496a6d3c6b73e879618dbeb407894b141368844e7b908276f718c9d72cc000e` |
| `src/game_compiler/controller.py` | 11027 | `97fac3ab50a990931e34256640e619f09c35790733255a6d337f2ab2317311ac` |
| `src/game_compiler/dsl.py` | 16859 | `3a9100ca77e7f75a133941f3a33d9038b599beff8e2467211d250a6809b0952b` |
| `src/game_compiler/frame_view.py` | 28436 | `4774b984b84b516593a94fc146b07be1ce2e09f5fc38b5f60218f78f9c37bee4` |
| `src/game_compiler/macro.py` | 12455 | `1bcb8ac1c1f4b70c4e23f6f10498c9fa7435aed4ff9e44818d1b17449bff8825` |
| `src/game_compiler/progress.py` | 5388 | `49c1d2100a6d3639eeb32311dcf257d818a1da5905a82a867b7e3ee594cf2b25` |
| `src/game_compiler/router.py` | 6649 | `462035f8efef8b9dce82165598812c25a758af09aac87308f8dbfb9a26145544` |
| `src/game_compiler/skill_cards.py` | 20937 | `63b2c1b9e672f97d3092aed30e42027c4aa2b3b7f3ec2cac40d66bd0ef0e8c33` |
| `src/game_compiler/skills.py` | 30732 | `16aafe697a653b02ddf6ef21ff77e32161ff7539fae3c534acc608092f75475d` |
| `src/game_lifecycle.py` | 2526 | `0ce5089cf3f685189d53d455ace6a4ec32547b461d39e5b3bacd9f7869fa4454` |
| `src/neural_virtual_mod.py` | 35771 | `35b596bfb8c6044f38f8080d6f05d3b51a0718a0890d40421ba4c475fb2ad3b4` |
| `src/ocr_helper.py` | 17666 | `496580d881024388ff71b4ebe9067ae0762b438bfb93ee2087ab9da980b3e508` |
| `src/telemetry_json.py` | 833 | `b6e7b42179b1710a24e77b55012194936c7ac59dbce8ad5bed99769c49972dab` |
| `src/ui_bootstrap.py` | 62504 | `cde3dc0b7f434b2b6f60b2e2679333a04002d000ad96e37121af477003c139c4` |

`_ref/build_submission_bundle.py` 的 `RUNTIME_FILES` 还列出 `src/game_compiler/evidence_extractor.py`。已发布 ZIP 与 manifest 都没有该路径。按当前脚本重打包会改变上面的 SHA-256。在新 ZIP 重新实测之前，继续使用本表。

官方加载器入口是数据集里的 `kaggle_evaluation/gga/gga_inference_server.py`。隔离烟测通过 `official._load_agent(bundle)` 加载，并要求：

- 入口解析到 bundle 内 `agent.py`，运行时解析到 bundle 内 `src/chimera_agent.py`
- `agent.mode == "rule"`，`agent._compiler is None`，环境里没有 `GGC_VLM_DIR`
- `protocol.API_VERSION == "1.3"`
- 出站 `socket.connect` / `getaddrinfo` / `gethostbyname` / `sendto` 被 audit hook 拒绝

### 1.2 当前野生语料 `vlm_corpus_wild_300.tar.gz`

路径：`D:\Projects\generalist-gaming-agent\runs\wild_js13k\vlm_corpus_wild_300.tar.gz`

| 项 | 实测 |
| --- | --- |
| 文件字节 | 48810995 |
| SHA-256 | `01220a6bc046e5569ce4ad13b9f76f62405d39f2a9328a4bc0b61f0dae5722bc` |
| tar 成员 | 335（333 个文件 + 2 个目录） |
| PNG | 331，文件名均为 64 位十六进制 + `.png` |
| 正式清单 | `vlm_corpus/compile_requests_v2_multimodal.jsonl`，320 行，985455 字节 |
| 校准清单 | `vlm_corpus/compile_requests_v2_calibration_11.jsonl`，11 行，37912 字节 |
| `dataset_version` | 全部 `ggc_multimodal_v2` |
| 校准阶段 | 第 1 行 `cold`，随后 10 行 `warmup` |
| 正式 / 校准 | `request_id` 与 `image_sha256` 均无交集 |
| PNG 核对 | 331 行的 SHA-256、PNG 签名、IHDR 尺寸、`image_size == viewport`、两个互异的归一化 `crop_boxes` 全部通过 |

正式分桶条数：

| `category` | 条数 |
| --- | ---: |
| `menu_ambiguity` | 94 |
| `continuous_action` | 93 |
| `low_contrast_icon_only` | 93 |
| `static_board` | 40 |
| `dialog_modal` | 0 |
| `dialogue_modal` | 0 |

320 行都没有 `source_pool` 字段。`scripts/ggc_blackwell_bench.py` 的 `_row_pool()` 在 `dataset_version == ggc_multimodal_v2` 且缺该字段时记入 `WILD_POOL`（`wild_js13k`）。

本地只读复核：

```bash
"/d/DevTools/Anaconda3/python.exe" -c "
import hashlib
from pathlib import Path
p = Path(r'D:/Projects/generalist-gaming-agent/runs/wild_js13k/vlm_corpus_wild_300.tar.gz')
h = hashlib.sha256(p.read_bytes()).hexdigest()
assert h == '01220a6bc046e5569ce4ad13b9f76f62405d39f2a9328a4bc0b61f0dae5722bc', h
assert p.stat().st_size == 48810995
print('corpus ok', h)
"
```

CPU 预检（会把归档解到 `D:/Codex/Artifacts/generalist-ggc-final/corpus-cache/<归档 SHA-256>/`，不会写入仓库 `data/`）：

```bash
"/d/DevTools/Anaconda3/python.exe" scripts/ggc_blackwell_bench.py --check-corpus runs/wild_js13k/vlm_corpus_wild_300.tar.gz
```

在仓库根目录执行。成功时报告至少包含：

- `dataset_version` = `ggc_multimodal_v2`
- `formal_count` = 320，`calibration_count` = 11
- `archive_sha256` = `01220a6bc046e5569ce4ad13b9f76f62405d39f2a9328a4bc0b61f0dae5722bc`
- `scenario_counts` 含上表四桶，并且 `dialog_modal` 为 0（`check_corpus` 会把 `WILD_CATEGORIES` 里的空桶补 0）
- `verified_pngs` = 331
- `visual_inputs` = 993（331 行 × 每行 3 张：整图缩到 384、两个裁剪各缩到 512）

### 1.3 补齐 `dialogue_modal` 之后的 v2

两个字符串都要原样保留：

- 野生池合法类别（`WILD_CATEGORIES`）：`menu_ambiguity`、`dialog_modal`、`static_board`、`continuous_action`、`low_contrast_icon_only`。`WILD_REQUIRED_CATEGORIES` 去掉了 `dialog_modal`，所以当前这份 0 条对话的归档仍能通过 `check_corpus`。
- Forge 补集类别（`DIALOGUE_MODAL`）：`dialogue_modal`。常量定义在 `src/game_forge/wild_corpus.py`：`WILD_POOL = "wild_js13k"`，`FORGE_MODAL_POOL = "forge_modal_augment"`。

新归档仍须是 `dataset_version = ggc_multimodal_v2`，并同时带上：

- `compile_requests_v2_multimodal.jsonl`
- `compile_requests_v2_calibration_11.jsonl`
- `images/<64 位十六进制>.png`
- 可选顶层目录只允许 `vlm_corpus/`

`read_manifest()` 对补集行的要求：

- `source_pool` 为 `forge_modal_augment`
- `category` 为 `dialogue_modal`
- `capture.evaluation_only is True`
- `capture.source_forge_catalog` 为 `main` 或 `blindspot`
- `capture.source_file` 以 `memory://forge_modal_augment/` 开头
- 野生行的 `source_file` 不得使用该前缀
- 全表 `image_sha256`、`capture.pixel_sha256`、`capture.source_sha256` 均为 64 位小写十六进制且互不重复
- 正式野生行至少 300，总行数至少 300
- 校准仍是 1 条 `cold` + 10 条 `warmup`，像素与正式集不相交，且校准行不得属于 Forge 补集

补齐后重新计算 tar.gz SHA-256。本手册的 `01220a6b…` 只代表当前这份 0 条对话的归档。对话桶在补齐前没有通过率。

---

## 2. Kaggle Private Dataset 上传

**禁止把 `kaggle.json`、`~/.kaggle/`、任何 `KGAT_` Token、Kaggle API key 打进数据集、Notebook、日志或聊天。** 单元格禁止 `print(os.environ)`。输出里一旦出现密钥，先删掉该 Notebook 版本再分享。密钥只留在本机 Kaggle 配置或 Kaggle Secret，不写进源码。

建议四个 Private Dataset，都选 Private，不要选 Public：

| Dataset 内容 | 上传物 | Notebook 里怎么指 |
| --- | --- | --- |
| 基准仓库 | 含 `notebooks/ggc_blackwell_bench.ipynb` 与 `scripts/ggc_blackwell_bench.py` 的检出 | `GGC_REPO_DIR=/kaggle/input/<source>/generalist-gaming-agent` |
| 官方评测数据 | 含 `gga/protocol.py` 与 `kaggle_evaluation/gga/gga_inference_server.py` 的 API 1.3 数据 | `GGA_ROOT=/kaggle/input/<official-data>` |
| 语料 | 整个 `vlm_corpus_wild_300.tar.gz` | `GGC_CORPUS_ARCHIVE=/kaggle/input/<corpus>/vlm_corpus_wild_300.tar.gz` |
| 权重 ×3 | 各检查点目录（含 `config.json` 与权重分片） | 见下表 |
| 提交包 | 整个 `submission.zip` | `/kaggle/input/<submission-bundle>/submission.zip` |

权重环境变量与 `model_type`（`verify_model_mount` 把 `model_type` 转成小写并把 `-`、`.` 换成 `_`）：

| 显示名 | 环境变量 | `model_family` | `model_type` 归一化后 |
| --- | --- | --- | --- |
| Qwen 3.5 | `GGC_QWEN35_MODEL_DIR` | `qwen3_5` | `qwen3_5` 或以其加 `_` 为前缀 |
| Qwen 3 VL | `GGC_QWEN3VL_MODEL_DIR` | `qwen3_vl` | `qwen3_vl` 或以其加 `_` 为前缀 |
| Gemma 4 | `GGC_GEMMA4_MODEL_DIR` | `gemma4` | `gemma4` 或以其加 `_` 为前缀 |

每个检查点目录要能被 `verify_model_mount()` 接受：绝对路径、可读 `config.json`、有 `model.safetensors` / `pytorch_model.bin` 或对应 index 的相对分片、以及 tokenizer、processor、chat template。此函数不加载权重，返回里 `weights_loaded` 保持 `false`。

上传步骤：

1. 打开 Kaggle → Datasets → New Dataset。只拖已核对的 zip、tar.gz 或权重目录。
2. Visibility 设为 Private，创建数据集。记下 Kaggle 分配的 slug。
3. 新建 Notebook → Add Input，把上述数据集全部挂上。文件出现在 `/kaggle/input/<slug>/`。
4. Notebook Settings：Internet **Off**。Accelerator 选单卡，且 CUDA 名必须匹配 `RTX PRO 6000` 与 `Blackwell`。
5. slug 若不是代码里的默认值 `ggc-wild-corpus`，必须设置 `GGC_CORPUS_ARCHIVE`，不要指望默认候选路径。

Notebook 未设置语料环境变量时，按顺序采用第一个存在的文件：

1. `/kaggle/input/ggc-wild-corpus/vlm_corpus_wild_300.tar.gz`
2. `/kaggle/input/ggc-wild-corpus/vlm_corpus/compile_requests_v2_multimodal.jsonl`
3. `<repo>/runs/wild_js13k/vlm_corpus_wild_300.tar.gz`
4. `<repo>/runs/wild_js13k/vlm_corpus/compile_requests_v2_multimodal.jsonl`
5. `<repo>/runs/ggc_bench/compile_requests_v2_multimodal.jsonl`

`GGC_FIXTURE_PATH`、`GGC_CORPUS_DIR`、`GGC_CORPUS_ARCHIVE` 三者只能设一个。

缺轮子时只允许离线安装，目录用已挂载的 Linux wheel，不要打开 Internet：

```bash
python -m pip install --no-index --find-links "$WHEELS" -r "$LOCKED_REQUIREMENTS"
```

---

## 3. Blackwell 三模型对比

Notebook：仓库内 `notebooks/ggc_blackwell_bench.ipynb`（单元格 id 依次为 `track-c-intro`、`track-c-config`、`track-c-cpu-smoke`、`track-c-corpus-preflight`、`track-c-blackwell`）。Internet Off。一次只可见一张卡。

`require_blackwell()` 同时要求：

- `torch.cuda.device_count() == 1`
- 设备名匹配 `\bRTX\s+PRO\s+6000\b.*\bBlackwell\b`
- 显存 `92 <= total_memory/1024**3 <= 97`
- 计算能力 `(12, 0)`
- `torch.cuda.is_bf16_supported()` 为真
- `nvidia-smi --query-gpu=name,memory.total,driver_version` 的名称与 CUDA 一致，且显存 MiB/1024 也落在 92–97

提交态另有 `require_kaggle_blackwell()`：同样的单卡、名称、92–97 GiB、SM `(12, 0)`、BF16，但不调用 `nvidia-smi`。

权重由 `_load_offline_vlm()` 以 `local_files_only=True` 加载。检查点自身没有 `quantization_config` 时使用：

```python
BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
```

已有量化配置时，`load_in_4bit` 必须为真，或 `bits == 4`。加载参数还有 `dtype=torch.bfloat16`、`device_map={"": 0}`，随后 `.eval()`。模块名里需要 `4bit`、`quantlinear` 或 `wqlinear`。输入嵌入必须在 `cuda:0`，禁止 CPU offload。

生成参数：`max_new_tokens=384`（`MAX_OUTPUT_TOKENS`），`do_sample=False`。`run_benchmark()` 会设置 `HF_HUB_OFFLINE=1` 与 `TRANSFORMERS_OFFLINE=1`。

### 3.1 先跑 `preflight`

在 `track-c-config` 之前插入或在该单元格开头写入（把尖括号 slug 换成真实挂载名）：

```python
import os

os.environ.update({
    "GGC_REPO_DIR": "/kaggle/input/<source>/generalist-gaming-agent",
    "GGA_ROOT": "/kaggle/input/<official-data>",
    "GGC_CORPUS_ARCHIVE": "/kaggle/input/<corpus>/vlm_corpus_wild_300.tar.gz",
    "GGC_QWEN35_MODEL_DIR": "/kaggle/input/<qwen35>/<checkpoint>",
    "GGC_QWEN3VL_MODEL_DIR": "/kaggle/input/<qwen3vl>/<checkpoint>",
    "GGC_GEMMA4_MODEL_DIR": "/kaggle/input/<gemma4>/<checkpoint>",
    "GGC_RUN_MODE": "preflight",
})
```

然后 Run All。单元格实际做的事：

| 单元格 | 行为 |
| --- | --- |
| `track-c-config` | 解析仓库、语料、校准、三个模型目录、`GGA_ROOT`、报告路径。未设置 `GGC_REPORT_PATH` 时默认 `/kaggle/working/ggc_blackwell_report.json` |
| `track-c-cpu-smoke` | `smoke_test()`。无 GPU。拒绝名称 `NVIDIA RTX A6000`、48 GiB、SM `(8, 6)` 的假卡 |
| `track-c-corpus-preflight` | `check_corpus(...)`，再对每个挂载调用 `verify_model_mount(path, model_family=family)` |
| `track-c-blackwell` | `run_mode == "preflight"` 时跳过 |

`preflight` 通过标准：

- 烟测 JSON 含 `wrong_gpu_rejected: true`、`cpu_buffer_residency_checked: true`、`visual_inputs_per_request: 3`
- 语料 `formal_count=320`、`calibration_count=11`、`archive_sha256` 等于 `01220a6b…`、`dialog_modal=0`
- 三个 `model_mounts` 的 `model_family` 分别为 `qwen3_5`、`qwen3_vl`、`gemma4`，且 `metadata_ready` 为真

Kaggle 上解包目录是 `/kaggle/working/ggc-corpus-cache/<归档 SHA-256>/`。该路径不得落在官方 `data/` 下。

### 3.2 再跑 `benchmark`

把配置里的一行改成 `"GGC_RUN_MODE": "benchmark"`，Restart & Run All。三个目录都设置时，`track-c-blackwell` 按字典顺序逐个调用 `run_benchmark`：`qwen3_5` → `qwen3_vl` → `gemma4`。每个模型结束后 `gc.collect()` 并 `torch.cuda.empty_cache()`。报告路径：

- `/kaggle/working/ggc_blackwell_report_qwen3_5.json`
- `/kaggle/working/ggc_blackwell_report_qwen3_vl.json`
- `/kaggle/working/ggc_blackwell_report_gemma4.json`

只跑一个模型时改用 `GGC_MODEL_DIR` 加可选 `GGC_MODEL_FAMILY`（`auto` / `qwen3_5` / `qwen3_vl` / `gemma4`），并且不要同时设置三个家族变量。单模型报告不带家族后缀。`GGC_MODEL_FAMILY=auto` 时，加载后若仍是 `auto` 会直接失败。

每个模型的计时结构（`FORMAL_PROFILES`）：

| 阶段 | 数据 | seed | 模板 |
| --- | --- | --- | --- |
| `cold` | 校准第 1 条 | 先 `manual_seed(42)` | `three_shot` |
| `warmup` | 校准后 10 条 | 紧接冷启动 | `three_shot` |
| formal 第 1 遍 | 320 条正式 | 42 | `zero_shot` |
| formal 第 2 遍 | 320 条正式 | 43 | `three_shot` |
| formal 第 3 遍 | 320 条正式 | 44 | `three_shot` |

正式三遍共 960 条，与 5 Hz CPU P0 回放并行（`compile_concurrency = 1`）。冷启动和预热不计入 `gates`。P0 在正式段开始前必须 30 秒内完成初始化。观测时钟是 `fps=20`、`grid_frames=4`（4/20 秒 = 200 ms）；回放本身每 0.2 秒调用一次 `agent.step`，报告档案名是 `P0 screenshot replay at 5 Hz`。

### 3.3 晋级 / 淘汰门槛

硬门槛只有 `report["gates"]` 这五项。五项全为 `true` 则该模型晋级；任一项为 `false` 则该模型本轮淘汰。三模型各自判定，源码不挑选冠军。

| `gates` 键 | 晋级条件 | 统计口径 |
| --- | --- | --- |
| `first_pass_at_least_98pct` | `formal.first_pass_rates.total_first_pass_compliance >= 0.98` | 960 条正式结果的首次合规合取 |
| `compile_p95_at_most_3s` | `formal.compile_ms.p95 <= 3000` | 完整编译毫秒，含视觉、生成、校验 |
| `peak_allocated_at_most_76_gib` | `formal.peak_allocated_gib <= 76` | 三遍正式段 `max_memory_allocated` 的最大值 |
| `concurrent_p0_p95_under_100_ms` | `concurrent_p0.step_ms.p95 < 100` | 与正式段重叠的 P0 `step`，严格小于 |
| `concurrent_p0_p99_under_125_ms` | `concurrent_p0.step_ms.p99 < 125` | 同上，严格小于 |

首次合规七项（`FIRST_PASS_METRICS`），门槛只用最后一项合取：

1. `raw_json_parse_pass`
2. `dsl_schema_pass`
3. `skill_parameter_pass`
4. `no_coordinate_violation_pass`
5. `fact_whitelist_pass`
6. `postcondition_completeness`
7. `total_first_pass_compliance`

`formal.schema_valid_rate` 是确定性修复之后的合法率，不在 `gates` 里。JSON 合法率回传时写明是原始解析率还是合取率。

五个分桶没有单独数值门槛。回传时从 `formal.results` 按 `category` 汇总，三遍都计入：

```python
import json
from collections import defaultdict
from pathlib import Path

report = json.loads(Path("/kaggle/working/ggc_blackwell_report_qwen3_5.json").read_text())
buckets = defaultdict(lambda: [0, 0])
for row in report["formal"]["results"]:
    hit, total = buckets[row["category"]]
    buckets[row["category"]] = [hit + int(row["first_pass"]["total_first_pass_compliance"]), total + 1]
print({name: (hit / total if total else None) for name, (hit, total) in sorted(buckets.items())})
print(report["gates"])
```

当前语料下 `dialog_modal` 的 `total` 为 0，打印结果应是 `None`。不要把 94/93/93/40 这些条数写成通过率。

延迟与显存回传时同时带上这些非门槛字段：`ttft_ms`、`decode_tokens_per_s`、`decode_ms`、`generation_cuda_event_seconds`、`peak_reserved_gib`、`concurrent_p0.over_100_ms`、`concurrent_p0.over_125_ms`、`load`。

### 3.4 结果回传清单

每个模型一份完整 JSON（`bench_schema_version` 应为 `ggc_blackwell_v2`），外加 `preflight` 打印的语料与 `model_mounts`。每份报告里至少保留：

- `hardware`（名称、GiB、capability、nvidia-smi）
- `software`（python、torch、transformers）
- `model_family`、`model_dir`、`weight_sha256`
- `manifest_sha256`、`calibration_manifest_sha256`、`dataset_version`
- `cold.count`、`warmup.count`、`formal.unique_requests`、`formal.repeats`
- `formal.first_pass_rates`、`formal.schema_valid_rate`
- `formal.compile_ms`、`formal.ttft_ms`、`formal.decode_tokens_per_s`
- `formal.peak_allocated_gib`、`formal.peak_reserved_gib`
- `formal.by_source_pool`
- 上一节算出的五桶通过率
- `concurrent_p0` 与 `gates`
- `code_sha256`、`runtime_probes`

---

## 4. 首版 Rule 提交，以及通过门禁后的 Compiler

基准 Notebook 与提交 Notebook 分开。首版提交保持 Rule。`submission/agent.py` 的 `Agent._runtime()` 默认 `CHIMERA_MODE` 为 `rule`；显式 `rule` 时不加载 VLM。隔离验收也会清掉 `GGC_VLM_DIR`。

### 4.1 最小提交单元格

Internet Off。先核对 ZIP，再解到 `/kaggle/working`，使 `agent.py` 直接位于该目录。官方入口：

```python
import hashlib
import os
import sys
from pathlib import Path
from zipfile import ZipFile

zip_path = Path("/kaggle/input/<submission-bundle>/submission.zip")
digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
if digest != "e06fab0bf0d54b1b826faca2814b09b8f99be90fdcce6a16e4037f74b878f09c":
    raise SystemExit(f"submission.zip SHA-256 mismatch: {digest}")

official = Path("/kaggle/input/<official-data>")
os.environ["GGA_ROOT"] = str(official)
os.environ["CHIMERA_MODE"] = "rule"
os.environ.pop("GGC_VLM_DIR", None)
sys.path.insert(0, str(official))

with ZipFile(zip_path) as bundle:
    bundle.extractall("/kaggle/working")

from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer

server = GGAInferenceServer()
if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    server.serve()
else:
    server.run_local_gateway()
```

用会生成 `submission.parquet` 的 Save & Run All 版本提交。竞赛重跑走 `serve()`，交互式走 `run_local_gateway()`。整个重跑只构造一个 `Agent`，局与局之间不要重新 import、不要新建进程。

### 4.2 Compiler 启用条件

仅当所选检查点的五项 `gates` 全为 `true`，并且对话桶已按第 1.3 节补齐并重新预检之后，才在另一版提交里改为：

```python
os.environ["CHIMERA_MODE"] = "compiler"
os.environ["GGC_VLM_DIR"] = "/kaggle/input/<winning-checkpoint>"
```

`GGC_VLM_DIR` 必须是绝对本地目录，目录内有 `config.json`。下列 `fallback_reason` 都会退回 `rule`（`telemetry_summary()["submission"]`）：

| `fallback_reason` | 含义 |
| --- | --- |
| `invalid_mode` | `CHIMERA_MODE` 不是 `rule` / `shadow` / `compiler` |
| `vlm_mount_missing` | 未设置目录，或目录不存在 |
| `vlm_mount_not_local` | 非绝对路径，或含 `://`、UNC |
| `vlm_mount_incomplete` | 没有 `config.json` |
| `vlm_mount_unreadable` | 目录不可读 |
| `vlm_dependencies_unavailable` | `torch` 或 `VLMCompilerBackend` 导入失败 |
| `hardware_unsupported` | `require_kaggle_blackwell` 失败 |
| `vlm_load_failed` | 4-bit 离线加载失败 |

提交前看 `effective_mode`。目标是 `compiler` 时，该字段必须是 `compiler`，`compiler_backend` 必须是 `vlm`。

`shadow` 且未挂载权重时保持 `shadow`，后端为 heuristic。首版不要用 `shadow` 代替 Rule 基线。

### 4.3 比赛硬约束核对

| 约束 | 提交时怎么核对 |
| --- | --- |
| Internet OFF | Notebook Settings 关闭网络。基准进程还有 `HF_HUB_OFFLINE`、`TRANSFORMERS_OFFLINE`；隔离验收另设 `HF_DATASETS_OFFLINE=1` 并用 audit hook 拒绝出站 socket |
| 单次 `Agent` 连跑 32 局 | 只启动一个 `GGAInferenceServer` / 一个 `Agent`。Phase 3 已用三模式各 32 局同实例模拟通过单测；真卡长稳时长仍待测 |
| 9 小时内结束 | 源码没有 9 小时常数。Save & Run All 的竞赛重跑墙钟按比赛上限自行留余量 |
| RapidOCR OpenVINO 预热 | `Agent(..., enable_ocr=True)`。验收值 `ocr_backend=rapidocr_openvino_v2` 且 `ocr_warmup_ok=true`。预热失败时 `ocr_helper` 把后端打回 `none`，隔离验收变成 `dependency_incomplete` 并以退出码 1 结束。预热识别不到 `play` 时错误串是 `warmup_empty_recognition` |
| 20 FPS / 200 ms grid | 观测 `info` 为 `fps=20`、`grid_frames=4`、`watchdog_frames=200`、`max_keys=8`、`max_steps=200`。决策格 200 ms。并发 P0 的晋级线仍是 step p95 `< 100` ms、p99 `< 125` ms |
| 零 `data/` 修改 | 解压只写 `/kaggle/working`。语料缓存只写 `/kaggle/working/ggc-corpus-cache`。`build_submission_bundle._safe_output()` 与 `_unpack_corpus()` 都拒绝官方 `data/` 目录。Wave 6 记录官方 `data/` 为 0 字节改动 |
| 零硬编码 | 动作来自 `Agent.step`，并经 `protocol.validate(action.tool, action.params, width, height)`。不要在 Notebook 写死游戏 id、种子或按键序列。隔离加载会拒绝 bundle 以外的 `src.*` |

Wave 6 Rule 基线（API 1.3、20 FPS、seed 42，供对照，不是 VLM 门槛）：主集 40 对合约 `80/80`，120 帧内确认 `37/40`、整局 `39/40`、误报 `0/40`，网格 `3520/3520`，step p95/p99 `33.53/47.76` ms。官方 4 款练习均为 `CONFIRMED`。

---

## 5. 离线故障排查

| 现象 | 源码抛出的含义 | 处理 |
| --- | --- | --- |
| `Track C requires exactly one visible NVIDIA RTX PRO 6000 Blackwell 96 GB` | 无 CUDA，或可见 GPU 不是恰好 1 张 | 关掉多余 GPU，确认 Accelerator 只暴露一张卡 |
| `Track C hardware mismatch` / `Visible CUDA device is outside the supported Blackwell profile` | 名称、92–97 GiB、SM `(12, 0)`、BF16 有一项不符 | 换到 RTX PRO 6000 Blackwell 96 GB。48 GB 的 RTX A6000 会被烟测拒绝 |
| `CUDA and nvidia-smi disagree on the required Blackwell device` | CUDA 与 `nvidia-smi` 不一致 | 重启内核后再跑；不要在同一会话里改 `CUDA_VISIBLE_DEVICES` |
| `The candidate runtime requires BF16` / `Offline VLM backend requires a CUDA GPU with BF16 support` | 无 BF16 | 停止该模型，不要改成 fp16 配置后继续 |
| `Set one of GGC_FIXTURE_PATH, GGC_CORPUS_DIR, or GGC_CORPUS_ARCHIVE` | 语料变量设了多个 | 只留 `GGC_CORPUS_ARCHIVE` |
| `Could not locate compile_requests_v2_multimodal.jsonl` | 归档或目录结构不对 | 确认成员是 `vlm_corpus/` 下的 v2 双 JSONL 与 `images/*.png` |
| `Unsafe corpus archive path` / `Unexpected corpus archive member` | 路径含 `..`、绝对路径、反斜杠，或多余文件 | 不要整仓打包进语料 tar |
| `The corpus archive must contain both v2 JSONL manifests` | 缺正式或校准清单 | 两个文件名必须精确匹配 |
| `Extract the benchmark corpus outside the official dataset directory` | 缓存落进官方 `data/` | 使用默认的 `/kaggle/working/ggc-corpus-cache` |
| `Fixture image SHA-256 mismatch` | PNG 与 `image_sha256` 不符 | 停止使用该归档，按第 1.2 节重算哈希 |
| `Unknown or mixed corpus version` | 行内 `dataset_version` 混杂 | 全部保持 `ggc_multimodal_v2` |
| `Unexpected Forge source pool or provenance` | 补集行不满足第 1.3 节 | `dialogue_modal` 只能作为 `forge_modal_augment` 补集；野生池里的未知类别会被拒绝 |
| `Missing screenshot identity` / `Duplicate screenshot in augmented corpus` | 补集后三种 SHA 缺失或重复 | 重新导出，保持 64 位十六进制且唯一 |
| `Calibration manifest must specify one cold row followed by ten warmup rows` | 校准不是 1+10 | 使用 `compile_requests_v2_calibration_11.jsonl` |
| `GGA_ROOT must contain the official gga/protocol.py` / `Attach the official GGA API 1.3 package` | 官方数据没挂上 | 设置 `GGA_ROOT`，并核对两个官方文件的 SHA-256 |
| `The benchmark requires GGA API 1.3` | `protocol.API_VERSION` 不是 `1.3` | 换挂 API 1.3 数据 |
| `A different GGA package was already imported` | 内核里已有另一个 `gga` | Restart kernel |
| `The VLM mount must point to an existing absolute local directory` / `Local VLM mount unavailable` | 路径不是绝对目录 | 使用 `/kaggle/input/...` 全路径 |
| `Unsupported or mismatched VLM model family` | `model_type` 对不上三个家族 | 核对 `config.json`，不要用显示名当 `model_family` |
| `No offline VLM weight shards found` / `No local weight shards found to fingerprint` | 没有 `.safetensors` 或 `.bin` | 把分片放进同一检查点目录 |
| `Offline VLM backend requires a 4-bit quantization profile` | 量化配置不是 4-bit | 去掉非 4-bit 的 `quantization_config`，让加载器走 NF4 |
| `The loaded model has no supported 4-bit weight modules` | 加载后没有 4-bit 模块 | 确认镜像里有 `bitsandbytes`，且 Internet 关闭后仍能 import |
| `Unexpected model offload` | 权重不在 `cuda:0` | 保持 `device_map={"": 0}`，不要启用 CPU/磁盘 offload |
| `AutoProcessor did not produce visual tensors` / `VLM processor did not return visual tensors` | 处理器没有图像张量 | 检查 `preprocessor_config.json` 与三张 RGB 输入 |
| `Model did not stream any generated tokens` | `streamer` 没有生成 token | 该次运行作废，不要手填延迟 |
| `The mounted checkpoint must declare qwen3_5, qwen3_vl, or gemma4` | 家族仍是 `auto` | 显式设置 `GGC_MODEL_FAMILY` |
| `P0 replay did not finish offline initialization` | 30 秒内 P0 未就绪 | 看 OCR 预热是否把后端打成 `none` |
| `P0 replay stopped during formal compilation` | 正式编译期间 P0 线程异常 | 保留该模型报告为失败，不要只看已打印的前几条 |
| `No P0 decisions overlapped the formal benchmark` | 正式窗口内没有 P0 样本 | `gates` 里两项 P0 不能算通过 |
| `Official isolated loader failed` / `python_network_blocked` 失败 | 隔离进程访问了网络或导入了仓库外的 `src` | 提交目录只用 ZIP 解压结果 |
| `The isolated smoke test must use the CPU rule backend` | 提交环境残留 `GGC_VLM_DIR`，或 mode 不是 `rule` | 首版按第 4.1 节弹出 `GGC_VLM_DIR` |
| `ocr_warmup_ok` 不是 `true`，或 `ocr_backend` 为 `none` | OpenVINO 预热失败 | 确认 `rapidocr`、`openvino`、`onnxruntime` 已在镜像内。`warmup_empty_recognition` 表示预热图没有识别出 `play` |
| 第二个模型 CUDA OOM | 循环只 `empty_cache()`，不保证上一模型已释放 | 用单独的 `GGC_MODEL_DIR` 重跑该家族 |
| `Set a single GGC_MODEL_DIR or family-specific model paths` | 单模型变量和三家族变量同时存在 | 三模型对比只留三个 `GGC_*_MODEL_DIR` |

门禁未全部为真时，继续交 Rule 包 `e06fab0b…`。不要把未晋级的检查点写进 `GGC_VLM_DIR`。
