# R16 C0: pinned Qwen offline serving profile

This document covers asset preparation, provenance, installation and service startup. For the paired G4 experiment and its frozen tasks, use [R16_QWEN_C0_G4.md](R16_QWEN_C0_G4.md). No GPU experiment or real-weight validation was performed when adding this profile.

## 1. What is frozen

Profile ID: `qwen38_flash_next_w4a16_pennyroyal253`.

| Component | Required identity |
| --- | --- |
| Main checkpoint | `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`; Qwen4Exp multimodal architecture; symmetric INT4, group 128, AutoRound/AutoGPTQ packing |
| Main PLE embeddings | BF16 checkpoint storage, with CPU embedding offload enabled |
| Draft checkpoint | Compact `runtime/mtp-int4-g32` from `albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE`; compressed-tensors, symmetric INT4, group 32, MTP routed experts only |
| Speculation | `NEXTN`, 3 steps, top-k 1, 4 draft tokens; both acceptance thresholds exactly 1.0 |
| FR-Spec | SHA256 `becfa41d394b86c26c632bea8f3c6ea64bbb76d7b238d8673c06afae21269f25` |
| Target tokenizer | SHA256 `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| Serving source | `jpezzulli/sglang-rtxpro6000`, commit `d00d88efc8d6281b12be4f4073126aec95038c55`, Pennyroyal release v2.5.3 |
| SGLang wheel distribution version | `0.5.19+gd00d88efc8d6`, including the five reviewed da-fr patches |
| Runtime | An explicitly mounted CPython 3.12 interpreter and matching headers; isolated venv; x86_64 and compatible glibc |
| Torch / CUDA toolkit | `torch==2.13.0+cu130`; bundled CUDA 13.0 compiler, headers and libraries |
| Offline FlashInfer assets | `flashinfer-jit-cache==0.6.17+cu130` and `flashinfer-cubin==0.6.17` must be in the pinned wheelhouse |
| C0 serving limits | 8,192-token context; one running request; graph decode batch 1; Mamba cache 8; at most 3 images, no video or audio |
| C0 generation | Thinking disabled. Existing production prompt, current images, DSL/PolicyV2 validation and action policy stay on their established path. |

This reuses the reviewed model/runtime recipe from the public stateful-coach notebook. Its 0.388 label is a public single-submission claim; this implementation does not establish that score, reproduce its controller, or transfer its result to our agent. The reviewed notebook uses 64K context, two concurrent requests, graph batch 2 and Mamba cache 16. C0's 8K/single-request limits are an explicit controlled configuration change. No coach, generated Python controller or temporal-image feature is introduced here.

The SGLang *release*, wheel distribution version and Python module `__version__` are different identifiers. The launcher records the actual installed module version after checking the installed wheel payload. `/get_server_info` must report that module version; it is not required to print the wheel's local-version suffix.

Primary sources:

- [Intel checkpoint and model card](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)
- [Draft source and runtime assets](https://huggingface.co/albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE)
- [Pennyroyal pinned source](https://github.com/jpezzulli/sglang-rtxpro6000/tree/d00d88efc8d6281b12be4f4073126aec95038c55)
- [da-fr bundle builder](https://github.com/da-fr/arc-agi-3-solution/blob/main/serving/build_bundle_pennyroyal.sh), audited Git blob `8c8e3a835d2804c3f5b1d2b97a93d153bcb8d742`
- [da-fr serving instructions](https://github.com/da-fr/arc-agi-3-solution/tree/main/serving)
- [Public stateful coach notebook](https://www.kaggle.com/code/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor)

The five bundle patches are low-M BF16 GEMM; intermediate SSM/KV budget correction; GPTQ Marlin scale allocation using the selected parameter dtype; sparse prefill v2.2 plus refresh on final device unlock; and one-shard checkpoint prefetch lookahead. The verifier has the final SHA256 of all 13 affected source files. An arbitrary wheel with the same version string does not pass. The profile explicitly enables the reviewed prefill/refresh/lookahead defaults and does not apply patches a second time.

## 2. Required local inputs

Prepare these outside the offline competition execution. The CLI neither fetches assets nor resolves online repositories.

1. A materialized main model directory, including every indexed safetensors shard and the target config, tokenizer, processor and chat-template files. Preserve BF16 PLE; the full FP8PLE main checkpoint is not this profile.
2. The compact MTP draft directory, including its index and all indexed shards. It is not a second full main checkpoint. Its original tokenizer can differ from the target tokenizer.
3. The complete reviewed `bundle-pennyroyal` directory, with its original `manifest.json`, `packages.json`, `requirements.lock`, `wheels/`, FR-Spec map and other files listed in the bundle manifest. Use the five-patch builder output, or independently verify an attached prebuilt bundle against that output.
4. A local CPython 3.12 executable and its matching `Python.h`. The interpreter must actually report the recorded patch version, SOABI and header hash. The host glibc must be at least as new as the bundle's build glibc.
5. Writable space for a private venv and JIT caches, separate from the three immutable source directories.

Source revisions must be full immutable commit IDs obtained from the actual model exports or reviewed upstream metadata. Record the main and draft separately. For a Kaggle repack, retain the original repository/revision/checksum provenance; a dataset title alone is insufficient.

The verifier rejects a shard or metadata symlink escaping its asset root. When packaging from an HF cache whose snapshot links point into a separate blobs directory, materialize those links into the exported asset directory. It also rejects unindexed safetensors shards, unpinned discoverable config/code files, unsafe index paths, mismatching tensor headers, and main PLE tensors stored in FP8.

The wheelhouse must contain the complete lock, including native extensions, SGLang JIT sources, FlashInfer cubins/cache packages and CUDA headers/compiler. An installer cannot repair an incomplete wheelhouse through the network. No prebuilt venv tarball or existing SM120 cache is silently trusted by this implementation.

## 3. Deployment manifest and external trust root

`verify_qwen_manifest(path, expected_sha256)` requires a SHA256 supplied independently of the asset directory. The manifest format is `ggc_qwen_assets_v1`. These are its exact fields:

| Field | Required value |
| --- | --- |
| `schema_version` | `ggc_qwen_assets_v1` |
| `profile_id` | `qwen38_flash_next_w4a16_pennyroyal253` |
| `model.path`, `draft.path` | Absolute local asset directory paths |
| `model.repo_id`, `draft.repo_id` | The exact repository identities in section 1 |
| `model.revision`, `draft.revision` | Reviewed 40-character source commit IDs |
| `model.files`, `draft.files` | Object mapping each relative path to `{"size": integer_bytes, "sha256": lowercase_hex}`; no absolute paths or `..` |
| `wheelhouse.path` | Absolute path to the bundle root, not its `wheels` subdirectory |
| `wheelhouse.manifest_sha256` | Independently reviewed hash of that bundle's original `manifest.json` |
| `python.executable` | Absolute local CPython executable path |
| `python.sha256` | SHA256 of that executable's bytes |
| `python.version` | Exact `3.12.x` patch version |
| `python.source` | Nonempty provenance description for the interpreter export |
| `python.header`, `python.header_sha256` | Absolute matching `Python.h` path and its hash |

The model file inventories must include at least `config.json`, `model.safetensors.index.json` and every indexed shard. The main inventory additionally includes `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `preprocessor_config.json` and `generation_config.json`. Any other discoverable `.json`, `.py`, `.jinja`, `.safetensors` or `.model` file is also pinned. Extra manifest schema fields are rejected.

The following standard-library snippet can create a **candidate inventory** once the mounted exports and source metadata are available. It produces real hashes of local bytes; those hashes are not independent proof of origin. Review them against the source exports before approving the final deployment-manifest hash. The snippet is not part of the production launcher and performs no network access.

```python
import hashlib, json
from pathlib import Path

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def model_inventory(root, repo_id, reviewed_revision):
    root = Path(root).resolve()
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".py", ".jinja", ".safetensors", ".model"}:
            files[str(path.relative_to(root))] = {"size": path.stat().st_size, "sha256": sha(path)}
    return {"path": str(root), "repo_id": repo_id, "revision": reviewed_revision, "files": files}

# Bind these variables to the actual reviewed local export and source metadata.
# Do not invent revisions, hashes, package versions or interpreter provenance.
manifest = {
    "schema_version": "ggc_qwen_assets_v1",
    "profile_id": "qwen38_flash_next_w4a16_pennyroyal253",
    "model": model_inventory(main_dir, "Intel/Qwen3.8-Flash-Next-W4A16-AutoRound", main_revision),
    "draft": model_inventory(draft_dir, "albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE", draft_revision),
    "wheelhouse": {"path": str(Path(bundle_dir).resolve()),
                   "manifest_sha256": reviewed_bundle_manifest_sha256},
    "python": {"executable": str(Path(python312).absolute()), "sha256": sha(python312),
               "version": reviewed_python_patch_version, "source": reviewed_python_source,
               "header": str(Path(python_header).absolute()), "header_sha256": sha(python_header)},
}
Path(output_manifest).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
```

After source/checksum review, retain the approved deployment-manifest SHA256 outside the asset bundle, such as the reviewed run configuration. Do not make the launcher compute a fresh hash and immediately accept it as its own trust root. This repository does not contain a fabricated production manifest or claim to have validated weights that are not mounted here.

## 4. Verify, prepare, install, launch

Run from the repository root. Supply actual absolute paths and the externally approved hash in `GGC_PROFILE_MANIFEST`, `GGC_REVIEWED_MANIFEST_SHA256`, and `GGC_PROFILE_WORK`. The work directory must neither contain nor be inside the model, draft or wheelhouse directories.

```bash
python scripts/prepare_qwen_profile.py verify \
  --manifest "$GGC_PROFILE_MANIFEST" \
  --expected-manifest-sha256 "$GGC_REVIEWED_MANIFEST_SHA256"

python scripts/prepare_qwen_profile.py prepare \
  --manifest "$GGC_PROFILE_MANIFEST" \
  --expected-manifest-sha256 "$GGC_REVIEWED_MANIFEST_SHA256" \
  --work-dir "$GGC_PROFILE_WORK"

python scripts/prepare_qwen_profile.py install \
  --manifest "$GGC_PROFILE_MANIFEST" \
  --expected-manifest-sha256 "$GGC_REVIEWED_MANIFEST_SHA256" \
  --work-dir "$GGC_PROFILE_WORK" --startup-budget-s 840

python scripts/prepare_qwen_profile.py launch \
  --manifest "$GGC_PROFILE_MANIFEST" \
  --expected-manifest-sha256 "$GGC_REVIEWED_MANIFEST_SHA256" \
  --work-dir "$GGC_PROFILE_WORK" --port 8001 --startup-budget-s 840
```

`launch` includes verification, preparation and installation/reuse, so preceding commands are optional operator checks. `verify`, `prepare` and `install` do not initialize CUDA. `launch` checks exactly one visible SM120 GPU of the expected memory class, the pinned Torch/CUDA build, and starts the model. It must only be run where GPU execution is authorized. Normal verification/help uses the standard-library profile module directly, without importing the agent's OpenCV/controller dependencies; launching reuses the existing local HTTP backend.

`prepare` creates a small validated view named `draft-view-<manifest-prefix>`. It changes only the copied draft quantization metadata to the reviewed routed-expert regex/ignore rules, links to the target processor/tokenizer files, and links to source draft shards. It never rewrites the source checkpoints. Reuse validates the exact copied config, entry set and symlink targets. A modified view is rejected.

`install` extracts the pinned `uv` executable from its wheel, creates `venv-<manifest-prefix>` with the explicit CPython interpreter, and installs the complete pinned package set with `--no-index --no-deps --find-links`. Python downloads and UV configuration are disabled. The installed SGLang source/native payload is checked against the wheel, not only distribution metadata. An existing venv without matching provenance is rejected. An interrupted unmarked install requires inspection and a new work directory; the CLI does not delete an arbitrary previous environment.

The launcher scrubs inherited SGLang, Torch, FlashInfer, HF, Python, CUDA and loader configuration, then sets the reviewed environment. `CUDA_VISIBLE_DEVICES` is recorded explicitly, defaulting to `0`; preserve the same intended visibility when validating the service later. The proof includes only public configured environment keys, never a dump of unrelated environment credentials.

`--no-mtp` is an explicit diagnostic control. Its recipe is labeled `diagnostic_mtp_off` and `c0=False`. The production frozen C0 route requires NEXTN and rejects that control's proof.

## 5. Readiness proof and existing service integration

Successful launch returns JSON containing the numeric-loopback endpoint, process ID, alias, proof path, manifest hash, launch fingerprint and elapsed startup time. Detailed process output goes to `serve.log`; readiness is written atomically to `startup-proof.json` only after all checks succeed.

The served alias is exactly `qwen38_flash_next_w4a16_pennyroyal253-<first 12 manifest SHA256 characters>`. Do not substitute an HF repository name or an arbitrary requested alias in the route configuration.

The proof binds the manifest and effective flags to the launch argv/environment, Linux PID and process start ticks. The verifier checks `/proc` to reject a stale or different process and compares the actual initial process environment with the public recipe keys. An occupied port is rejected before launch. Failure cleanup terminates only the new process group created by this launcher.

The existing backend reads `/v1/models`, `/get_server_info` and `/get_model_info` through its numeric-loopback transport. The first must expose the actual expected alias. The latter two check resolved startup settings, startup identity, module version, and the currently served model path, tokenizer path, architecture and weight version. SGLang's server-info endpoint is a startup snapshot; live model-info is required to detect a later weight-path change. The profile module performs no HTTP itself.

Use these APIs for integration:

```python
assets = verify_qwen_manifest(manifest_path, approved_manifest_sha256)
proof = verify_runtime_proof(proof_path, assets, endpoint=endpoint, served_model=assets.served_model)
verify_live_server_info(server_info, assets, proof, model_info=model_info)
```

`assets.verified_metadata` is an independent JSON-serializable copy. Verification records asset/runtime provenance; it is not an inference-quality claim. The paired runner uses the shared `BackendRouteSpec` path and checks the same profile identity; see its document for arm configuration and the evaluation contract.

## 6. Startup budget, disk/RAM and G4 gates

The CLI budget starts before full asset hashing and includes preparation, installation, hardware checks, server startup and readiness checks. Its default is 840 seconds and maximum is 900 seconds. The official 15-minute startup window also includes the surrounding installation/entrypoint and `Agent.__init__`; running several CLI commands does not reset that competition window. The 840-second default is a configured ceiling, not evidence of a 60-second margin in practice.

Full model/draft/bundle hashes are deliberately checked, including large checkpoint files. The production route performs another manifest verification and revalidates the installed runtime/proof. Repeated full reads, Python startup, first JIT compilation and model loading all count in the actual end-to-end startup measurement. No cached attestation currently skips those reads. Individual verification subprocesses have bounded timeouts, but the CLI does not preempt an in-progress filesystem hash at exactly its global deadline; it checks the elapsed budget before proceeding to installation/launch. Measure the external wall-clock bound on G4.

Budget local disk for the mounted exports, the complete wheelhouse, unpacked private venv, temporary installation files, logs and growing CUDA/Triton/FlashInfer/SGLang caches. The draft view does not duplicate weight shards. UV's cache is disabled; that does not remove the disk cost of unpacking the installed packages or JIT output. No verified disk estimate, cold-cache timing or reusable prebuilt-cache artifact is supplied by this change.

BF16 PLE is offloaded to host memory; GPU memory alone is not sufficient to establish fit. Hardware preflight records GPU capacity and `/proc/meminfo`, but does not establish that all host allocations and peak model-loading/JIT allocations will fit. The following remain G4 gates:

- Actual approved model/draft/bundle/interpreter verification on the mounted exports.
- Cold startup, including both CLI and production-route checks, within the official total startup window.
- Host RAM, GPU peak memory, free disk and first-request/JIT behavior with the complete offline runtime.
- Successful current-image/PolicyV2 generation through the real production prompt and backend.
- Request wall time, throughput, malformed outputs and token accounting; NEXTN is not a measured speedup until its control is run.
- Paired gameplay results under the shared task/seed/ZIP contract. CPU fixture tests do not establish a Kaggle score or equivalence to the public 0.388 submission.

The focused CPU suite is `tests/test_r16_qwen_profile.py`. It uses deliberately tiny synthetic files and replaces public expected-content hashes only inside tests. Production has no fixture or hash-bypass switch. It exercises external trust, semantic asset rejection, patched-wheel identity, safe draft views, offline commands, frozen launch settings, live service identity, and real CPU-process environment matching without downloading weights or using a GPU.
