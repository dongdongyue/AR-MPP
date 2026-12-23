"""Post-formal robustness of missing-field recovery across embedding models.

The frozen AR-MPP experiment is not refitted or overwritten. Each additional
encoder observes the same masked action text, produces a 64-dimensional frozen
embedding, and uses the existing nested user-grouped posterior estimator. The
resulting out-of-fold posteriors can be passed to the unchanged AR-MPP
marginalisation analysis as extra, explicitly post-formal variants.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import encode_actions as embedding_support
import field_recovery as recovery


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_4b": {
        "model_id": "Qwen/Qwen3-Embedding-4B",
        "revision": "5cf2132abc99cad020ac570b19d031efec650f2b",
        "trust_remote_code": False,
        "label": "Qwen3 4B",
        "encode_kwargs": {},
        "batch_size": 8,
        "inference_dtype": "bfloat16",
        "max_length": 512,
        "weight_sha256": {
            "model-00001-of-00002.safetensors": "e70bfe3c970523fb7ef4eddffed2254ce3f1e7150c3de2af4342de129dd756f8",
            "model-00002-of-00002.safetensors": "ed1b87c8e9eb7e535a1a155e4fd00d9f4dba80e58a6db48a4c9f82cede7079c1",
        },
    },
    "jina_v3": {
        "model_id": "jinaai/jina-embeddings-v3",
        "revision": "ab036b023d30b4d1138c4c3bfa9f0c445ab455d6",
        "trust_remote_code": True,
        "label": "Jina v3",
        "encode_kwargs": {"task": "classification"},
        "legacy_transformers_compat": True,
        "batch_size": 32,
        "inference_dtype": "bfloat16",
        "max_length": 704,
        "weight_sha256": {
            "model.safetensors": "17ca06efd886a065d0081912b04c9e27ef5086a9dd09659cce32aa9c84587f23"
        },
    },
}
EMBEDDING_DIMENSION = 64
DEFAULT_MAX_LENGTH = 512
BATCH_SIZE = 64
CHECKPOINT_TEXTS = 64


def parse_args() -> argparse.Namespace:
    study = Path(__file__).resolve().parents[1]
    project = Path(__file__).resolve().parents[2]
    base_results = (
        study / "experiments" / "results" / "lampp_information_substitution_v1"
    )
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
        "--base-probabilities",
        type=Path,
        default=base_results / "recovery_probabilities_all.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_embedding_model_robustness_v1",
    )
    parser.add_argument(
        "--model",
        action="append",
        choices=tuple(MODEL_SPECS),
        default=None,
        help="Model variant to run; repeat to select more than one.",
    )
    parser.add_argument(
        "--local-model",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Load a selected model from a verified local snapshot.",
    )
    parser.add_argument("--smoke-fold", type=int, default=None)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def parse_local_models(values: Sequence[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        name, separator, raw_path = value.partition("=")
        if not separator or name not in MODEL_SPECS or not raw_path:
            raise ValueError("--local-model must be NAME=PATH for a known model")
        path = Path(raw_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(path)
        parsed[name] = path
    return parsed


def verify_local_weights(path: Path, spec: dict[str, Any]) -> dict[str, str]:
    verified: dict[str, str] = {}
    for name, expected in spec.get("weight_sha256", {}).items():
        weight_path = path / name
        if not weight_path.is_file():
            raise FileNotFoundError(weight_path)
        actual = recovery.sha256(weight_path)
        if actual != expected:
            raise ValueError(f"Weight hash mismatch for {weight_path}")
        verified[name] = actual
    return verified


def text_set_hash(texts: Sequence[str]) -> str:
    hashes = [embedding_support.text_hash(text) for text in texts]
    return hashlib.sha256("\n".join(hashes).encode("ascii")).hexdigest()


def embedding_paths(output_dir: Path, model_name: str) -> tuple[Path, Path]:
    root = output_dir / "embeddings"
    return root / f"{model_name}.npz", root / f"{model_name}.metadata.json"


def embedding_checkpoint_paths(
    output_dir: Path, model_name: str
) -> tuple[Path, Path]:
    root = output_dir / "embeddings"
    return root / f"{model_name}.checkpoint.npy", root / f"{model_name}.checkpoint.json"


def summarise_token_lengths(
    lengths: Sequence[int], max_length: int
) -> dict[str, Any]:
    values = np.asarray(lengths, dtype=np.int64)
    truncated = int(np.sum(values > max_length))
    return {
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
        "max": int(values.max()),
        "truncated_texts": truncated,
        "truncated_rate": truncated / len(values),
    }


def token_length_audit(
    model: Any, texts: Sequence[str], max_length: int
) -> dict[str, Any]:
    lengths: list[int] = []
    for start in range(0, len(texts), 512):
        encoded = model.tokenizer(
            list(texts[start : start + 512]),
            padding=False,
            truncation=False,
            add_special_tokens=True,
            return_length=True,
        )
        batch_lengths = encoded.get("length")
        if batch_lengths is None:
            batch_lengths = [len(value) for value in encoded["input_ids"]]
        lengths.extend(int(value) for value in batch_lengths)
    return summarise_token_lengths(lengths, max_length)


def encode_or_load(
    texts: Sequence[str],
    model_name: str,
    spec: dict[str, Any],
    output_dir: Path,
    local_path: Path | None = None,
    requested_device: str = "auto",
) -> tuple[np.ndarray, dict[str, Any]]:
    # Sort only for encoding so similarly sized texts share a padded batch.
    # Hash lookup below restores the caller's original order exactly.
    unique_texts = sorted(dict.fromkeys(texts), key=lambda value: (len(value), value))
    expected_hash = text_set_hash(unique_texts)
    max_length = int(spec.get("max_length", DEFAULT_MAX_LENGTH))
    cache_path, metadata_path = embedding_paths(output_dir, model_name)
    checkpoint_path, checkpoint_metadata_path = embedding_checkpoint_paths(
        output_dir, model_name
    )
    if cache_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("unique_text_hashes_sha256") == expected_hash
            and metadata.get("revision") == spec["revision"]
            and int(metadata.get("dimension", -1)) == EMBEDDING_DIMENSION
            and int(metadata.get("max_length", -1)) == max_length
            and metadata.get("encode_kwargs", {}) == spec.get("encode_kwargs", {})
            and metadata.get("inference_dtype") == spec.get("inference_dtype")
        ):
            with np.load(cache_path, allow_pickle=False) as payload:
                hashes = payload["text_hashes"].astype(str).tolist()
                unique_matrix = payload["embeddings"].astype(np.float32)
            lookup = {value: index for index, value in enumerate(hashes)}
            indices = [lookup[embedding_support.text_hash(text)] for text in texts]
            return unique_matrix[indices], metadata

    from sentence_transformers import SentenceTransformer

    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = (
        "cuda"
        if requested_device == "cuda"
        or (requested_device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    started = time.perf_counter()
    source = str(local_path) if local_path is not None else str(spec["model_id"])
    verified_weights = (
        verify_local_weights(local_path, spec) if local_path is not None else {}
    )
    load_kwargs: dict[str, Any] = {
        "device": device,
        "trust_remote_code": bool(spec["trust_remote_code"]),
        "truncate_dim": EMBEDDING_DIMENSION,
    }
    if local_path is not None:
        load_kwargs["local_files_only"] = True
    inference_dtype = str(spec.get("inference_dtype", "float32"))
    if device == "cuda" and inference_dtype == "bfloat16":
        load_kwargs["model_kwargs"] = {"dtype": torch.bfloat16}
    if spec.get("tokenizer_kwargs"):
        load_kwargs["tokenizer_kwargs"] = spec["tokenizer_kwargs"]
    if local_path is None:
        load_kwargs["revision"] = str(spec["revision"])
    if spec.get("legacy_transformers_compat"):
        from transformers import PreTrainedModel

        original = PreTrainedModel.mark_tied_weights_as_initialized

        def mark_tied_weights_compat(model: Any, loading_info: Any) -> Any:
            if not hasattr(model, "all_tied_weights_keys"):
                model.all_tied_weights_keys = {}
            return original(model, loading_info)

        PreTrainedModel.mark_tied_weights_as_initialized = mark_tied_weights_compat
        try:
            model = SentenceTransformer(source, **load_kwargs)
        finally:
            PreTrainedModel.mark_tied_weights_as_initialized = original
    else:
        model = SentenceTransformer(source, **load_kwargs)
    model.max_seq_length = max_length
    token_lengths = token_length_audit(model, unique_texts, max_length)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_identity = {
        "unique_text_hashes_sha256": expected_hash,
        "revision": spec["revision"],
        "dimension": EMBEDDING_DIMENSION,
        "max_length": max_length,
        "encode_kwargs": spec.get("encode_kwargs", {}),
        "inference_dtype": inference_dtype,
        "unique_texts": len(unique_texts),
    }
    completed = 0
    checkpoint: np.memmap
    if checkpoint_path.is_file() and checkpoint_metadata_path.is_file():
        checkpoint_metadata = json.loads(
            checkpoint_metadata_path.read_text(encoding="utf-8")
        )
        identity_matches = all(
            checkpoint_metadata.get(key) == value
            for key, value in checkpoint_identity.items()
        )
        if identity_matches:
            checkpoint = np.load(checkpoint_path, mmap_mode="r+")
            if checkpoint.shape != (len(unique_texts), EMBEDDING_DIMENSION):
                raise ValueError("Embedding checkpoint shape does not match metadata")
            completed = int(checkpoint_metadata.get("completed_texts", 0))
        else:
            checkpoint = np.lib.format.open_memmap(
                checkpoint_path,
                mode="w+",
                dtype=np.float16,
                shape=(len(unique_texts), EMBEDDING_DIMENSION),
            )
    else:
        checkpoint = np.lib.format.open_memmap(
            checkpoint_path,
            mode="w+",
            dtype=np.float16,
            shape=(len(unique_texts), EMBEDDING_DIMENSION),
        )
    if completed < 0 or completed > len(unique_texts):
        raise ValueError("Embedding checkpoint completion count is invalid")

    for start in range(completed, len(unique_texts), CHECKPOINT_TEXTS):
        end = min(start + CHECKPOINT_TEXTS, len(unique_texts))
        chunk = model.encode(
            unique_texts[start:end],
            batch_size=int(spec.get("batch_size", BATCH_SIZE)),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
            **spec.get("encode_kwargs", {}),
        ).astype(np.float32)
        if chunk.shape != (end - start, EMBEDDING_DIMENSION):
            raise ValueError(f"Unexpected {model_name} chunk shape: {chunk.shape}")
        # ponytail: remote encoders may normalise before Matryoshka truncation;
        # re-normalising the retained 64 dimensions keeps encoders comparable.
        norms = np.linalg.norm(chunk, axis=1, keepdims=True)
        if np.any(~np.isfinite(norms)) or np.any(norms <= 0):
            raise AssertionError(f"{model_name} produced invalid embedding norms")
        chunk /= norms
        checkpoint[start:end] = chunk.astype(np.float16)
        checkpoint.flush()
        write_json(
            checkpoint_metadata_path,
            {**checkpoint_identity, "completed_texts": end},
        )
        print(
            f"embedding_checkpoint model={model_name} completed={end}/"
            f"{len(unique_texts)}",
            flush=True,
        )

    unique_matrix = np.asarray(checkpoint, dtype=np.float32)
    if not np.allclose(np.linalg.norm(unique_matrix, axis=1), 1.0, atol=2e-3):
        raise AssertionError(f"Stored {model_name} embeddings are not normalised")
    np.savez_compressed(
        cache_path,
        text_hashes=np.asarray(
            [embedding_support.text_hash(text) for text in unique_texts]
        ),
        embeddings=np.asarray(checkpoint, dtype=np.float16),
    )
    metadata = {
        "status": "complete",
        "model_name": model_name,
        "label": spec["label"],
        "model_id": spec["model_id"],
        "revision": spec["revision"],
        "local_snapshot": str(local_path) if local_path is not None else None,
        "verified_weight_sha256": verified_weights,
        "dimension": EMBEDDING_DIMENSION,
        "max_length": max_length,
        "token_length_quantiles": token_lengths,
        "batch_size": int(spec.get("batch_size", BATCH_SIZE)),
        "encode_kwargs": spec.get("encode_kwargs", {}),
        "inference_dtype": inference_dtype,
        "unique_texts": len(unique_texts),
        "unique_text_hashes_sha256": expected_hash,
        "device": device,
        "seconds": time.perf_counter() - started,
    }
    write_json(metadata_path, metadata)
    lookup = {
        embedding_support.text_hash(text): index
        for index, text in enumerate(unique_texts)
    }
    indices = [lookup[embedding_support.text_hash(text)] for text in texts]
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return unique_matrix[indices], metadata


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = json.loads(args.lampp_config.read_text(encoding="utf-8"))
    components, users = recovery.load_components(args.input, args.manifest, config)
    component_users = np.asarray([item.user_id for item in components])
    fields = tuple(recovery.FIELDS)
    field_texts = {
        field: recovery.masked_texts(components, field) for field in fields
    }
    all_texts = list(
        dict.fromkeys(text for field in fields for text in field_texts[field])
    )
    model_names = args.model or list(MODEL_SPECS)
    local_models = parse_local_models(args.local_model)

    outer = GroupKFold(
        n_splits=int(config["outer_cv_folds"]),
        shuffle=True,
        random_state=int(config["seed"]),
    )
    user_splits = list(outer.split(np.zeros((len(users), 1)), groups=users))
    fold_ids = (
        [args.smoke_fold]
        if args.smoke_fold is not None
        else list(range(len(user_splits)))
    )
    if any(fold < 0 or fold >= len(user_splits) for fold in fold_ids):
        raise ValueError("--smoke-fold is out of range")

    with np.load(args.base_probabilities, allow_pickle=False) as payload:
        arrays = {key: payload[key] for key in payload.files}
    if not np.array_equal(
        arrays["component_users"].astype(str), component_users.astype(str)
    ):
        raise ValueError("Base probability artifact uses a different component order")

    results: dict[str, Any] = {}
    for model_name in model_names:
        spec = MODEL_SPECS[model_name]
        all_matrix, metadata = encode_or_load(
            all_texts,
            model_name,
            spec,
            args.output_dir,
            local_path=local_models.get(model_name),
            requested_device=args.device,
        )
        text_lookup = {text: index for index, text in enumerate(all_texts)}
        model_result: dict[str, Any] = {"embedding": metadata, "fields": {}}
        for field in fields:
            labels, classes = recovery.field_labels(components, field)
            matrix = all_matrix[
                np.asarray([text_lookup[text] for text in field_texts[field]])
            ]
            predictions = np.full(
                (len(components), len(classes)), np.nan, dtype=np.float32
            )
            folds: list[dict[str, Any]] = []
            for fold in fold_ids:
                train_user_index, test_user_index = user_splits[fold]
                train_users = set(users[train_user_index].tolist())
                test_users = set(users[test_user_index].tolist())
                train_index = np.flatnonzero(
                    np.isin(component_users, list(train_users))
                )
                test_index = np.flatnonzero(
                    np.isin(component_users, list(test_users))
                )
                inner = recovery.inner_splits(
                    train_index,
                    component_users,
                    int(config["inner_cv_folds"]),
                    int(config["seed"]) + fold,
                )
                started = time.perf_counter()
                probability, selection = recovery.fit_dense_nested(
                    matrix,
                    labels,
                    train_index,
                    test_index,
                    inner,
                    int(config["seed"]) + fold,
                )
                predictions[test_index] = probability.astype(np.float32)
                folds.append(
                    {
                        "fold": int(fold),
                        "train_users": len(train_users),
                        "test_users": len(test_users),
                        "train_actions": len(train_index),
                        "test_actions": len(test_index),
                        "metrics": recovery.metrics(probability, labels[test_index]),
                        "selection": selection,
                        "seconds": time.perf_counter() - started,
                    }
                )
                print(
                    f"model={model_name} field={field} fold={fold} "
                    f"nll={folds[-1]['metrics']['nll']:.6f}",
                    flush=True,
                )

            missing_rows = np.isnan(predictions).any(axis=1)
            if args.smoke_fold is None and np.any(missing_rows):
                raise AssertionError(f"Incomplete OOF predictions: {model_name}/{field}")
            if np.any(missing_rows):
                predictions[missing_rows] = 1.0 / len(classes)
            arrays[f"{field}__{model_name}"] = predictions.astype(np.float16)
            evaluated = ~missing_rows
            model_result["fields"][field] = {
                "classes": classes,
                "folds": folds,
                "aggregate_oof_metrics": recovery.metrics(
                    predictions[evaluated], labels[evaluated]
                ),
            }
        results[model_name] = model_result
        del all_matrix
        gc.collect()

    suffix = "all" if args.smoke_fold is None else f"smoke_fold_{args.smoke_fold}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = args.output_dir / f"robustness_probabilities_{suffix}.npz"
    np.savez_compressed(artifact_path, **arrays)
    result = {
        "status": "complete",
        "analysis_type": "post-formal embedding-model robustness",
        "engineering_smoke": args.smoke_fold is not None,
        "confirmatory_payloads_parsed": 0,
        "users": len(users),
        "action_components": len(components),
        "embedding_dimension": EMBEDDING_DIMENSION,
        "models": results,
        "probability_artifact": str(artifact_path),
        "base_probability_artifact": str(args.base_probabilities),
        "input_sha256": recovery.sha256(args.input),
        "manifest_sha256": recovery.sha256(args.manifest),
        "lampp_config_sha256": recovery.sha256(args.lampp_config),
    }
    write_json(args.output_dir / f"robustness_results_{suffix}.json", result)
    return result


def self_check() -> dict[str, Any]:
    rng = np.random.default_rng(20260804)
    matrix = rng.normal(size=(16, EMBEDDING_DIMENSION)).astype(np.float32)
    labels = np.asarray([0, 1] * 8, dtype=np.int64)
    users = np.asarray([f"u{index // 2}" for index in range(16)])
    train = np.arange(12)
    test = np.arange(12, 16)
    splits = recovery.inner_splits(train, users, 3, 20260804)
    probability, _ = recovery.fit_dense_nested(
        matrix, labels, train, test, splits, 20260804
    )
    assert probability.shape == (4, 2)
    assert np.allclose(probability.sum(axis=1), 1.0)
    assert set(MODEL_SPECS) == {"jina_v3", "qwen3_4b"}
    assert parse_local_models([]) == {}
    summary = summarise_token_lengths([10, 20, DEFAULT_MAX_LENGTH + 1], DEFAULT_MAX_LENGTH)
    assert summary["truncated_texts"] == 1
    return {"status": "passed", "checks": 5}


def main() -> None:
    args = parse_args()
    if args.self_check:
        print(json.dumps(self_check(), ensure_ascii=False, indent=2))
        return
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
