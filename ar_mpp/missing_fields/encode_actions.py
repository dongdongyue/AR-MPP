"""Encode masked actions and validate the resulting embedding cache."""

from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from ar_mpp.data.preprocessing import sha256_path


def sha256_tree(path: Path) -> str:
    digest = hashlib.sha256()
    children = (
        item
        for item in path.rglob("*")
        if item.is_file() and item.name != "training_summary.json"
    )
    for child in sorted(children):
        digest.update(child.relative_to(path).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(sha256_path(child)))
    return digest.hexdigest()


def last_token_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Identical pooling rule used by the existing Qwen cache scripts."""
    if bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item()):
        return hidden[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return hidden[
        torch.arange(hidden.shape[0], device=hidden.device),
        lengths,
    ]


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_encoder(
    variant: str,
    config: dict[str, Any],
    adapter_dir: Path,
    device: torch.device,
) -> tuple[Any, nn.Module, str | None]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(config["base_model_id"]),
        revision=str(config["base_model_revision"]),
        local_files_only=True,
        padding_side="left",
    )
    dtype = (
        torch.bfloat16
        if str(config["torch_dtype"]) == "bfloat16" and device.type == "cuda"
        else torch.float32
    )
    model = AutoModel.from_pretrained(
        str(config["base_model_id"]),
        revision=str(config["base_model_revision"]),
        local_files_only=True,
        dtype=dtype,
        attn_implementation=str(config["attention_backend"]),
    )
    adapter_sha: str | None = None
    if variant != "generic":
        from peft import PeftModel

        path = adapter_dir / variant
        if not path.is_dir():
            raise FileNotFoundError(f"Missing trained adapter: {path}")
        model = PeftModel.from_pretrained(model, path, is_trainable=False)
        adapter_sha = sha256_tree(path)
    model.to(device).eval()
    model.config.use_cache = False
    return tokenizer, model, adapter_sha


def encode_texts(
    texts: Sequence[str],
    tokenizer: Any,
    model: nn.Module,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    max_length = int(config["task3_embedding_max_length"])
    token_lengths: list[int] = []
    for start in range(0, len(texts), 256):
        untruncated = tokenizer(
            list(texts[start : start + 256]),
            padding=False,
            truncation=False,
        )
        token_lengths.extend(len(ids) for ids in untruncated["input_ids"])
    # Existing LAMPP cache uses 16; keep that interface without adding a new
    # unfrozen tuning choice.
    batch_size = 16
    dimension = int(config["embedding_dimension"])
    matrix = np.empty((len(texts), dimension), dtype=np.float32)
    order = sorted(range(len(texts)), key=token_lengths.__getitem__)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        encoded = tokenizer(
            [texts[index] for index in indices],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = model(**encoded, use_cache=False)
            pooled = last_token_pool(
                output.last_hidden_state, encoded["attention_mask"]
            )
            pooled = F.normalize(pooled[:, :dimension], p=2, dim=1)
        matrix[indices] = pooled.float().cpu().numpy()
    return matrix, {
        "token_length_quantiles": {
            "p50": float(np.quantile(token_lengths, 0.50)),
            "p90": float(np.quantile(token_lengths, 0.90)),
            "p99": float(np.quantile(token_lengths, 0.99)),
            "max": int(max(token_lengths)),
        },
        "tokenizer_truncated_texts": sum(
            length > max_length for length in token_lengths
        ),
        "tokenizer_truncated_rate": (
            sum(length > max_length for length in token_lengths) / len(token_lengths)
        ),
    }


def save_cache(path: Path, texts: Sequence[str], matrix: np.ndarray) -> dict[str, Any]:
    hashes = np.asarray([text_hash(text) for text in texts])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        text_hashes=hashes,
        embeddings=matrix.astype(np.float16),
    )
    payload = np.load(path)
    reloaded = payload["embeddings"].astype(np.float32)
    if payload["text_hashes"].tolist() != hashes.tolist():
        raise AssertionError("Embedding cache text hashes changed on reload")
    if reloaded.shape != matrix.shape or not np.isfinite(reloaded).all():
        raise AssertionError("Embedding cache failed save/reload validation")
    norms = np.linalg.norm(reloaded, axis=1)
    return {
        "cache_sha256": sha256_path(path),
        "cache_shape": list(reloaded.shape),
        "cache_dtype": "float16",
        "save_reload_all_finite": True,
        "max_l2_norm_error_after_float16_reload": float(np.max(np.abs(norms - 1.0))),
        "cache_contains_raw_text": False,
    }
