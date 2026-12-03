"""CPU identity checks for the frozen native Gemma C0 control arm.

The config pin identifies the 26B-A4B architecture. The paired evaluator must
also freeze and verify the full local weight/processor inventory; a config
hash alone is not proof of weight provenance. Source links are in the G4 guide.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

GEMMA_PROFILE_ID = "gemma4_26b_a4b_bf16_native"
MODEL_ID = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CANONICAL_CONFIG_SHA256 = "b3d81b6e5f4a74a3d998482156873a5cae07f389083f2496ba7e8de5449bea4e"

_STRUCTURE = {
    "model_type": "gemma4",
    "architectures": ["Gemma4ForConditionalGeneration"],
    "audio_config": None,
    "vision_soft_tokens_per_image": 280,
    "text_config": {
        "model_type": "gemma4_text", "enable_moe_block": True,
        "hidden_size": 2816, "num_hidden_layers": 30, "num_experts": 128,
        "top_k_experts": 8, "intermediate_size": 2112, "moe_intermediate_size": 704,
        "num_attention_heads": 16, "num_key_value_heads": 8,
        "num_global_key_value_heads": 2, "head_dim": 256, "global_head_dim": 512,
        "vocab_size": 262144,
    },
    "vision_config": {
        "model_type": "gemma4_vision", "hidden_size": 1152,
        "intermediate_size": 4304, "num_hidden_layers": 27,
        "num_attention_heads": 16, "num_key_value_heads": 16,
        "head_dim": 72, "patch_size": 16,
    },
}


def _check_structure(actual: Any, expected: dict, path: str = "config") -> None:
    if not isinstance(actual, dict):
        raise ValueError(f"Frozen Gemma {path} must be an object")
    if actual.get("quantization_config"):
        raise ValueError("Frozen Gemma must not declare quantized weights")
    for key, value in expected.items():
        if key not in actual:
            raise ValueError(f"Frozen Gemma is missing {path}.{key}")
        if isinstance(value, dict):
            _check_structure(actual[key], value, f"{path}.{key}")
        elif actual[key] != value or type(actual[key]) is not type(value):
            raise ValueError(f"Frozen Gemma structure mismatch: {path}.{key}")


def verify_frozen_gemma_config(model_dir: str | Path) -> dict[str, str]:
    """Reject another Gemma size/quantization before loading GPU weights."""
    root = Path(model_dir).resolve(strict=True)
    raw = (root / "config.json").read_bytes()
    config = json.loads(raw)
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    if digest != CANONICAL_CONFIG_SHA256:
        raise ValueError("Frozen Gemma config differs from the pinned 26B-A4B revision")
    _check_structure(config, _STRUCTURE)
    return {
        "profile_id": GEMMA_PROFILE_ID, "served_model": MODEL_ID,
        "model_revision": MODEL_REVISION, "model_dir": str(root),
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "canonical_config_sha256": digest,
        "quantization": "bf16", "engine": "transformers",
    }


def verify_loaded_gemma(model: Any) -> None:
    """Check the actual loaded architecture as well as its requested directory."""
    config = getattr(model, "config", None)
    if config is None or not callable(getattr(config, "to_dict", None)):
        raise ValueError("Frozen Gemma has no inspectable loaded model config")
    _check_structure(config.to_dict(), _STRUCTURE)
    embedding_dtype = str(model.get_input_embeddings().weight.dtype)
    if embedding_dtype not in {"torch.bfloat16", "bfloat16"}:
        raise ValueError("Frozen Gemma did not load BF16 embeddings")
