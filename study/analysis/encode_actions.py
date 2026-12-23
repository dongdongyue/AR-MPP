"""Build generic or domain-adapted Qwen embeddings for LAMPP actions.

Task-3 confirmatory rows are skipped by manifest assignment before either
``history_trajectory`` or ``current_time`` is parsed.  The output cache stores
only text hashes and 64-dimensional normalized embeddings.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import mobility_data as source
import nested_cv as lampp
import semantic_adapter as adapter


VARIANTS = ("generic", "mii", "cci", "joint", "permuted")


def parse_args() -> argparse.Namespace:
    study = Path(__file__).resolve().parents[1]
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project
        / "LBS-IntentBench"
        / "data"
        / "task3_gmt"
        / "next_step_mobility_prediction.csv",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "v4_p0"
        / "user_split_manifest.csv",
    )
    parser.add_argument(
        "--lampp-config",
        type=Path,
        default=study / "experiments" / "configs" / "lampp_v1_primary_frozen.json",
    )
    parser.add_argument(
        "--adapter-config",
        type=Path,
        default=study
        / "experiments"
        / "configs"
        / "lampp_domain_adapter_v1.json",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=study / "experiments" / "LAMPP_DOMAIN_ADAPTER_V1_PROTOCOL.md",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_domain_adapter_v1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_domain_adapter_v1"
        / "embedding_caches",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=VARIANTS,
        default=list(VARIANTS),
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def unique_texts(components: Sequence[lampp.ActionComponent]) -> list[str]:
    return sorted({component.semantic_text for component in components})


def verify_task3_manifest(path: Path, config: dict[str, Any]) -> dict[str, str]:
    allowed = set(config["task3_allowed_splits"])
    forbidden = str(config["task3_forbidden_split"])
    manifest = source.read_manifest(path)
    counts: dict[str, int] = {}
    for split in manifest.values():
        counts[split] = counts.get(split, 0) + 1
    if allowed != {"development", "validation"} or forbidden != "confirmatory":
        raise ValueError("Frozen Task-3 split boundary changed")
    if counts != {"confirmatory": 200, "development": 600, "validation": 200}:
        raise ValueError(f"Frozen Task-3 manifest counts changed: {counts}")
    return manifest


def load_open_components(
    input_path: Path,
    manifest_path: Path,
    lampp_config: dict[str, Any],
    adapter_config: dict[str, Any],
) -> tuple[list[lampp.ActionComponent], dict[str, Any]]:
    manifest = verify_task3_manifest(manifest_path, adapter_config)
    timelines = source.read_timelines(
        input_path,
        manifest,
        source.timedelta(
            minutes=int(lampp_config["merge_same_poi_gap_minutes"])
        ),
        include_confirmatory=False,
    )
    if any(timeline.split == "confirmatory" for timeline in timelines):
        raise AssertionError("A Task-3 confirmatory payload was parsed")
    intervals, components, _ = lampp.build_sequences(
        timelines, int(adapter_config["warmup_completed_stays"])
    )
    eligible_users = {
        interval.user_id for interval in intervals
    }
    if len(eligible_users) != 781:
        raise ValueError(
            f"Expected 781 eligible open Task-3 sequences, got {len(eligible_users)}"
        )
    return components, {
        "manifest_counts": {
            split: sum(value == split for value in manifest.values())
            for split in ("development", "validation", "confirmatory")
        },
        "parsed_open_timelines": len(timelines),
        "eligible_open_sequences": len(eligible_users),
        "risk_intervals": len(intervals),
        "action_components": len(components),
        "unique_action_texts": len(unique_texts(components)),
        "confirmatory_payloads_parsed": 0,
    }


def load_encoder(
    variant: str,
    config: dict[str, Any],
    adapter_dir: Path,
    device: torch.device,
) -> tuple[Any, nn.Module, str | None]:
    from peft import PeftModel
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
        path = adapter_dir / variant
        if not path.is_dir():
            raise FileNotFoundError(f"Missing trained adapter: {path}")
        model = PeftModel.from_pretrained(model, path, is_trainable=False)
        adapter_sha = adapter.sha256_tree(path)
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
            pooled = adapter.last_token_pool(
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
            sum(length > max_length for length in token_lengths)
            / len(token_lengths)
        ),
    }


def save_cache(
    path: Path, texts: Sequence[str], matrix: np.ndarray
) -> dict[str, Any]:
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
        "cache_sha256": adapter.sha256_path(path),
        "cache_shape": list(reloaded.shape),
        "cache_dtype": "float16",
        "save_reload_all_finite": True,
        "max_l2_norm_error_after_float16_reload": float(
            np.max(np.abs(norms - 1.0))
        ),
        "cache_contains_raw_text": False,
    }


def package_versions() -> dict[str, str]:
    values = {"python": platform.python_version(), "torch": torch.__version__}
    for name in ("transformers", "peft", "numpy"):
        try:
            values[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            values[name] = "not-installed"
    return values


def self_check() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        manifest = root / "manifest.csv"
        data = root / "task3.csv"
        manifest.write_text(
            "user_id,split\n"
            "user_open,development\n"
            "user_locked,confirmatory\n",
            encoding="utf-8",
        )
        data.write_text(
            "id,history_trajectory,current_time\n"
            'user_open,[],2026-01-01 00:00:00\n'
            "user_locked,THIS_IS_NOT_JSON,THIS_IS_NOT_A_TIME\n",
            encoding="utf-8",
        )
        parsed = source.read_timelines(
            data,
            source.read_manifest(manifest),
            source.timedelta(minutes=15),
            include_confirmatory=False,
        )
        if len(parsed) != 1 or parsed[0].user_id != "user_open":
            raise AssertionError("Confirmatory row was not skipped before JSON")
        texts = ["alpha", "beta"]
        rng = np.random.default_rng(7)
        matrix = rng.normal(size=(2, 64)).astype(np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        cache = save_cache(root / "cache.npz", texts, matrix)
    return {
        "status": "passed",
        "confirmatory_skip_before_json": True,
        "cache_save_reload": True,
        "small_batch_shape": cache["cache_shape"],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.self_check:
        return self_check()
    config = adapter.load_config(args.adapter_config)
    lampp_config = json.loads(args.lampp_config.read_text(encoding="utf-8"))
    if not args.protocol.is_file():
        raise FileNotFoundError("Frozen adapter protocol is missing")
    if (
        args.smoke
        and args.output_dir.name == "embedding_caches"
        and args.output_dir.parent.name == "lampp_domain_adapter_v1"
    ):
        args.output_dir = (
            args.output_dir.parent.with_name("lampp_domain_adapter_v1_smoke")
            / "embedding_caches"
        )
    if args.smoke and args.adapter_dir.name == "lampp_domain_adapter_v1":
        args.adapter_dir = args.adapter_dir.with_name(
            "lampp_domain_adapter_v1_smoke"
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    components, task3_audit = load_open_components(
        args.input, args.manifest, lampp_config, config
    )
    texts = unique_texts(components)
    if args.smoke:
        texts = texts[:2]
    variants: list[dict[str, Any]] = []
    for variant in args.variants:
        tokenizer, model, adapter_sha = load_encoder(
            variant, config, args.adapter_dir, device
        )
        matrix, token_audit = encode_texts(
            texts, tokenizer, model, config, device
        )
        cache_path = args.output_dir / f"{variant}.npz"
        cache_audit = save_cache(cache_path, texts, matrix)
        metadata = {
            "variant": variant,
            "status": "engineering_smoke" if args.smoke else "complete",
            "model_id": config["base_model_id"],
            "model_revision": config["base_model_revision"],
            "adapter_sha256": adapter_sha,
            "embedding_dimension": int(config["embedding_dimension"]),
            "embedding_max_length": int(config["task3_embedding_max_length"]),
            "pooling": config["pooling"],
            "embedding_normalization": config["embedding_normalization"],
            "unique_texts": len(texts),
            "unique_text_hashes_sha256": text_hash(
                "\n".join(text_hash(text) for text in texts)
            ),
            "confirmatory_payloads_parsed": 0,
            **token_audit,
            **cache_audit,
        }
        write_json(
            args.output_dir / f"{variant}.metadata.json",
            metadata,
        )
        variants.append(metadata)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = {
        "status": "engineering_smoke" if args.smoke else "complete",
        "task3_audit": task3_audit,
        "variants": variants,
        "confirmatory_payloads_parsed": 0,
        "input_sha256": adapter.sha256_path(args.input),
        "manifest_sha256": adapter.sha256_path(args.manifest),
        "lampp_config_sha256": adapter.sha256_path(args.lampp_config),
        "adapter_config_sha256": adapter.sha256_path(args.adapter_config),
        "protocol_sha256": adapter.sha256_path(args.protocol),
        "script_sha256": adapter.sha256_path(Path(__file__).resolve()),
        "base_model_artifact_audit": adapter.base_model_artifact_audit(config),
        "device": str(device),
        "seed": int(config["seed"]),
        "package_versions": package_versions(),
    }
    write_json(args.output_dir / "embedding_build_summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
