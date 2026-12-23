"""Leakage-safe action-field recovery gate for LAMPP information substitution."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ar_mpp.missing_fields.masking as support
import ar_mpp.missing_fields.encode_actions as adapter_embeddings
import ar_mpp.data.preprocessing as source
import ar_mpp.training.cross_validation as lampp


FIELDS = ("target_category", "action_type")
DENSE_C_GRID = (0.1, 1.0, 10.0)
SPARSE_ALPHA_GRID = (1e-5, 1e-4, 1e-3)
TEMPERATURE_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
PROBABILITY_FLOOR = 1e-7
NUMERIC_KEYS = (
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "log_distance",
    "log_duration",
    "distance_missing",
    "duration_missing",
)


def parse_args() -> argparse.Namespace:
    study = Path(__file__).resolve().parents[2]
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
        default=study / "outputs" / "splits" / "user_split_manifest.csv",
    )
    parser.add_argument(
        "--lampp-config",
        type=Path,
        default=study / "configs" / "ar_mpp.json",
    )
    parser.add_argument(
        "--adapter-config",
        type=Path,
        default=study / "configs" / "embedding.json",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=study / "outputs" / "embedding",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=study / "docs" / "experiments.md",
    )
    parser.add_argument(
        "--implementation-note",
        type=Path,
        default=study / "docs" / "data.md",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study / "outputs" / "field_recovery",
    )
    parser.add_argument(
        "--stage",
        choices=("embeddings", "non_llm", "all"),
        default="all",
    )
    parser.add_argument("--smoke-fold", type=int, default=None)
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_components(
    input_path: Path,
    manifest_path: Path,
    config: dict[str, Any],
) -> tuple[list[lampp.ActionComponent], np.ndarray]:
    manifest = source.read_manifest(manifest_path)
    timelines = source.read_timelines(
        input_path,
        manifest,
        timedelta(minutes=int(config["merge_same_poi_gap_minutes"])),
        include_confirmatory=False,
    )
    intervals, components, _ = lampp.build_sequences(
        timelines, int(config["warmup_completed_stays"])
    )
    users = np.asarray(sorted({interval.user_id for interval in intervals}))
    eligible = set(users.tolist())
    components = [item for item in components if item.user_id in eligible]
    if len(users) != 781 or len(components) != 43_569:
        raise ValueError(
            f"Frozen open support changed: users={len(users)}, "
            f"components={len(components)}"
        )
    return components, users


def field_labels(
    components: Sequence[lampp.ActionComponent], field: str
) -> tuple[np.ndarray, list[str]]:
    prefix = support.FIELDS[field]
    values = np.asarray(
        [support.feature_value(item.features, prefix) for item in components]
    )
    classes = sorted(set(values.tolist()))
    class_index = {value: index for index, value in enumerate(classes)}
    return np.asarray([class_index[value] for value in values], dtype=np.int64), classes


def masked_structured(
    components: Sequence[lampp.ActionComponent], field: str
) -> list[dict[str, float]]:
    prefix = support.FIELDS[field]
    rows = [
        {
            key: value
            for key, value in item.features.items()
            if not key.startswith(prefix)
        }
        for item in components
    ]
    if any(any(key.startswith(prefix) for key in row) for row in rows):
        raise AssertionError(f"{field} leaked into structured rows")
    return rows


def masked_texts(components: Sequence[lampp.ActionComponent], field: str) -> list[str]:
    texts = [
        support.mask_semantic_text(item.semantic_text, field) for item in components
    ]
    marker = {
        "action_type": ";type=[MASKED]",
        "target_category": "target=P",
    }[field]
    if not all(marker in text for text in texts):
        raise AssertionError(f"Mask marker missing for {field}")
    if field == "target_category" and any(
        re.search(r"target=P\d+\[(?!MASKED\])[^\]]*\]", text) for text in texts
    ):
        raise AssertionError("Target category leaked after masking")
    labels, classes = field_labels(components, field)
    if field == "action_type":
        for text, label in zip(texts, labels, strict=True):
            if f";type={classes[int(label)]}" in text:
                raise AssertionError("Action type leaked after masking")
    return texts


def align_probabilities(
    raw: np.ndarray,
    fitted_classes: np.ndarray,
    class_count: int,
) -> np.ndarray:
    result = np.full((len(raw), class_count), PROBABILITY_FLOOR, dtype=np.float64)
    result[:, fitted_classes.astype(int)] = raw
    result = np.clip(result, PROBABILITY_FLOOR, 1.0)
    result /= result.sum(axis=1, keepdims=True)
    return result


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probabilities, PROBABILITY_FLOOR, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    result = np.exp(logits)
    return result / result.sum(axis=1, keepdims=True)


def nll(probabilities: np.ndarray, labels: np.ndarray) -> float:
    return float(
        -np.mean(
            np.log(
                np.clip(
                    probabilities[np.arange(len(labels)), labels],
                    PROBABILITY_FLOOR,
                    1.0,
                )
            )
        )
    )


def metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    chosen = probabilities[np.arange(len(labels)), labels]
    predicted = probabilities.argmax(axis=1)
    one_hot = np.zeros_like(probabilities)
    one_hot[np.arange(len(labels)), labels] = 1.0
    confidence = probabilities.max(axis=1)
    correct = predicted == labels
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        selected = (confidence > lower) & (
            confidence <= upper if upper < 1.0 else confidence <= 1.0
        )
        if selected.any():
            ece += float(selected.mean()) * abs(
                float(correct[selected].mean()) - float(confidence[selected].mean())
            )
    return {
        "nll": float(-np.log(np.clip(chosen, PROBABILITY_FLOOR, 1.0)).mean()),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "accuracy": float(correct.mean()),
        "ece10": float(ece),
    }


def prior_probabilities(
    train_labels: np.ndarray,
    count: int,
    class_count: int,
) -> np.ndarray:
    class_counts = np.bincount(train_labels, minlength=class_count).astype(np.float64)
    probabilities = (class_counts + 1.0) / (class_counts.sum() + class_count)
    return np.repeat(probabilities[None, :], count, axis=0)


def inner_splits(
    indices: np.ndarray,
    component_users: np.ndarray,
    folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    local = np.arange(len(indices))
    return [
        (indices[train], indices[valid])
        for train, valid in splitter.split(
            np.zeros((len(indices), 1)), groups=component_users[indices]
        )
    ]


def best_temperature(
    probabilities: np.ndarray, labels: np.ndarray
) -> tuple[float, float]:
    scored = [
        (nll(apply_temperature(probabilities, temperature), labels), temperature)
        for temperature in TEMPERATURE_GRID
    ]
    score, temperature = min(scored)
    return float(temperature), float(score)


def dense_factory(c_value: float, seed: int) -> Any:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c_value,
            max_iter=2_000,
            solver="lbfgs",
            random_state=seed,
        ),
    )


def sparse_factory(alpha: float, seed: int) -> SGDClassifier:
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=alpha,
        max_iter=200,
        tol=1e-3,
        random_state=seed,
        average=False,
    )


def fit_dense_nested(
    matrix: np.ndarray,
    labels: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    class_count = int(labels.max()) + 1
    candidates: list[dict[str, Any]] = []
    for c_value in DENSE_C_GRID:
        oof = np.full((len(train_index), class_count), np.nan, dtype=np.float64)
        position = {int(value): offset for offset, value in enumerate(train_index)}
        for inner_fold, (inner_train, inner_valid) in enumerate(splits):
            model = dense_factory(c_value, seed + inner_fold)
            model.fit(matrix[inner_train], labels[inner_train])
            raw = model.predict_proba(matrix[inner_valid])
            fitted_classes = model[-1].classes_
            oof[[position[int(value)] for value in inner_valid]] = align_probabilities(
                raw, fitted_classes, class_count
            )
        if not np.isfinite(oof).all():
            raise AssertionError("Dense OOF predictions are incomplete")
        temperature, score = best_temperature(oof, labels[train_index])
        candidates.append({"value": c_value, "temperature": temperature, "nll": score})
    selected = min(candidates, key=lambda item: item["nll"])
    model = dense_factory(float(selected["value"]), seed)
    model.fit(matrix[train_index], labels[train_index])
    raw = model.predict_proba(matrix[test_index])
    probabilities = align_probabilities(raw, model[-1].classes_, class_count)
    return apply_temperature(probabilities, float(selected["temperature"])), {
        "selected_c": float(selected["value"]),
        "temperature": float(selected["temperature"]),
        "inner_nll": float(selected["nll"]),
        "candidates": candidates,
    }


def fit_sparse_nested(
    matrix: sparse.spmatrix,
    labels: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    class_count = int(labels.max()) + 1
    candidates: list[dict[str, Any]] = []
    position = {int(value): offset for offset, value in enumerate(train_index)}
    for alpha in SPARSE_ALPHA_GRID:
        oof = np.full((len(train_index), class_count), np.nan, dtype=np.float64)
        for inner_fold, (inner_train, inner_valid) in enumerate(splits):
            model = sparse_factory(alpha, seed + inner_fold)
            model.fit(matrix[inner_train], labels[inner_train])
            raw = model.predict_proba(matrix[inner_valid])
            oof[[position[int(value)] for value in inner_valid]] = align_probabilities(
                raw, model.classes_, class_count
            )
        if not np.isfinite(oof).all():
            raise AssertionError("Sparse OOF predictions are incomplete")
        temperature, score = best_temperature(oof, labels[train_index])
        candidates.append({"value": alpha, "temperature": temperature, "nll": score})
    selected = min(candidates, key=lambda item: item["nll"])
    model = sparse_factory(float(selected["value"]), seed)
    model.fit(matrix[train_index], labels[train_index])
    probabilities = align_probabilities(
        model.predict_proba(matrix[test_index]), model.classes_, class_count
    )
    return apply_temperature(probabilities, float(selected["temperature"])), {
        "selected_alpha": float(selected["value"]),
        "temperature": float(selected["temperature"]),
        "inner_nll": float(selected["nll"]),
        "candidates": candidates,
    }


def fit_tfidf_nested(
    texts: Sequence[str],
    labels: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    def new_vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            max_features=20_000,
            min_df=3,
            sublinear_tf=True,
            dtype=np.float32,
        )

    class_count = int(labels.max()) + 1
    position = {int(value): offset for offset, value in enumerate(train_index)}
    oof = {
        alpha: np.full((len(train_index), class_count), np.nan, dtype=np.float64)
        for alpha in SPARSE_ALPHA_GRID
    }
    inner_vocabulary_sizes = []
    for inner_fold, (inner_train, inner_valid) in enumerate(splits):
        vectorizer = new_vectorizer()
        train_matrix = vectorizer.fit_transform([texts[index] for index in inner_train])
        valid_matrix = vectorizer.transform([texts[index] for index in inner_valid])
        inner_vocabulary_sizes.append(len(vectorizer.vocabulary_))
        positions = [position[int(value)] for value in inner_valid]
        for alpha in SPARSE_ALPHA_GRID:
            model = sparse_factory(alpha, seed + inner_fold)
            model.fit(train_matrix, labels[inner_train])
            oof[alpha][positions] = align_probabilities(
                model.predict_proba(valid_matrix), model.classes_, class_count
            )
    candidates = []
    for alpha, probabilities in oof.items():
        if not np.isfinite(probabilities).all():
            raise AssertionError("TF-IDF OOF predictions are incomplete")
        temperature, score = best_temperature(probabilities, labels[train_index])
        candidates.append({"value": alpha, "temperature": temperature, "nll": score})
    selected = min(candidates, key=lambda item: item["nll"])
    vectorizer = new_vectorizer()
    train_matrix = vectorizer.fit_transform([texts[index] for index in train_index])
    test_matrix = vectorizer.transform([texts[index] for index in test_index])
    model = sparse_factory(float(selected["value"]), seed)
    model.fit(train_matrix, labels[train_index])
    probabilities = align_probabilities(
        model.predict_proba(test_matrix), model.classes_, class_count
    )
    return apply_temperature(probabilities, float(selected["temperature"])), {
        "selected_alpha": float(selected["value"]),
        "temperature": float(selected["temperature"]),
        "inner_nll": float(selected["nll"]),
        "candidates": candidates,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "inner_vocabulary_sizes": inner_vocabulary_sizes,
        "vocabulary_fit_scope": "inner_training_text_only_then_outer_training_refit",
    }


def embedding_cache_path(output_dir: Path, variant: str) -> Path:
    return output_dir / "recovery_embeddings" / f"{variant}.npz"


def embedding_metadata_path(output_dir: Path, variant: str) -> Path:
    return output_dir / "recovery_embeddings" / f"{variant}.metadata.json"


def build_embeddings(
    components: Sequence[lampp.ActionComponent],
    adapter_config: dict[str, Any],
    adapter_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    import torch

    field_texts = {field: masked_texts(components, field) for field in FIELDS}
    texts = list(
        dict.fromkeys(text for values in field_texts.values() for text in values)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summaries: dict[str, Any] = {}
    for variant in ("generic", "joint"):
        cache_path = embedding_cache_path(output_dir, variant)
        metadata_path = embedding_metadata_path(output_dir, variant)
        expected_hash = hashlib.sha256(
            "\n".join(adapter_embeddings.text_hash(text) for text in texts).encode(
                "ascii"
            )
        ).hexdigest()
        if cache_path.is_file() and metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("unique_text_hashes_sha256") == expected_hash:
                summaries[variant] = metadata
                continue
        tokenizer, model, adapter_sha = adapter_embeddings.load_encoder(
            variant, adapter_config, adapter_dir, device
        )
        matrix, diagnostics = adapter_embeddings.encode_texts(
            texts, tokenizer, model, adapter_config, device
        )
        adapter_embeddings.save_cache(cache_path, texts, matrix)
        metadata = {
            "variant": variant,
            "model_id": adapter_config["base_model_id"],
            "model_revision": adapter_config["base_model_revision"],
            "adapter_sha256": adapter_sha,
            "dimension": int(matrix.shape[1]),
            "unique_texts": len(texts),
            "unique_text_hashes_sha256": expected_hash,
            "fields": list(FIELDS),
            "confirmatory_payloads_parsed": 0,
            **diagnostics,
        }
        write_json(metadata_path, metadata)
        summaries[variant] = metadata
        del tokenizer, model, matrix
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summaries


def load_embedding_matrix(
    texts: Sequence[str], output_dir: Path, variant: str
) -> np.ndarray:
    path = embedding_cache_path(output_dir, variant)
    if not path.is_file():
        raise FileNotFoundError(f"Run --stage embeddings first: {path}")
    with np.load(path) as payload:
        hashes = payload["text_hashes"].tolist()
        matrix = payload["embeddings"].astype(np.float32)
    lookup = {str(value): index for index, value in enumerate(hashes)}
    indices = [lookup[adapter_embeddings.text_hash(text)] for text in texts]
    return matrix[indices]


def permutation_predictions(
    matrix: np.ndarray,
    labels: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    c_value: float,
    temperature: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    permuted = labels[train_index].copy()
    rng.shuffle(permuted)
    model = dense_factory(c_value, seed)
    model.fit(matrix[train_index], permuted)
    raw = model.predict_proba(matrix[test_index])
    probabilities = align_probabilities(raw, model[-1].classes_, int(labels.max()) + 1)
    return apply_temperature(probabilities, temperature)


def bootstrap_comparison(
    first: np.ndarray,
    second: np.ndarray,
    labels: np.ndarray,
    users: np.ndarray,
    replicates: int,
    seed: int,
) -> dict[str, float | int]:
    first_loss = -np.log(
        np.clip(first[np.arange(len(labels)), labels], PROBABILITY_FLOOR, 1.0)
    )
    second_loss = -np.log(
        np.clip(second[np.arange(len(labels)), labels], PROBABILITY_FLOOR, 1.0)
    )
    difference = first_loss - second_loss
    unique_users, inverse = np.unique(users, return_inverse=True)
    totals = np.bincount(inverse, weights=difference)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sampled = rng.integers(0, len(unique_users), size=len(unique_users))
        draws[index] = totals[sampled].sum() / counts[sampled].sum()
    return {
        "users": int(len(unique_users)),
        "actions": int(len(labels)),
        "mean_difference": float(difference.mean()),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    lampp_config = json.loads(args.lampp_config.read_text(encoding="utf-8"))
    adapter_config = json.loads(args.adapter_config.read_text(encoding="utf-8"))
    components, users = load_components(args.input, args.manifest, lampp_config)
    component_users = np.asarray([item.user_id for item in components])
    if args.stage == "embeddings":
        return {
            "status": "complete",
            "stage": "embeddings",
            "summaries": build_embeddings(
                components, adapter_config, args.adapter_dir, args.output_dir
            ),
            "confirmatory_payloads_parsed": 0,
        }

    outer_splitter = GroupKFold(
        n_splits=int(lampp_config["outer_cv_folds"]),
        shuffle=True,
        random_state=int(lampp_config["seed"]),
    )
    user_splits = list(outer_splitter.split(np.zeros((len(users), 1)), groups=users))
    fold_ids = [args.smoke_fold] if args.smoke_fold is not None else list(range(5))
    variants = ["prior", "numeric_logistic", "structured_hash", "tfidf"]
    if args.stage == "all":
        variants += ["generic_qwen", "joint_qwen", "permuted_qwen"]
    output_probabilities: dict[str, dict[str, np.ndarray]] = {}
    result_fields: dict[str, Any] = {}

    for field_index, field in enumerate(FIELDS):
        labels, classes = field_labels(components, field)
        structured = masked_structured(components, field)
        texts = masked_texts(components, field)
        numeric = np.asarray(
            [[row[key] for key in NUMERIC_KEYS] for row in structured],
            dtype=np.float64,
        )
        hashed = FeatureHasher(
            n_features=4096, input_type="dict", alternate_sign=True
        ).transform(structured)
        embeddings: dict[str, np.ndarray] = {}
        if args.stage == "all":
            embeddings = {
                variant: load_embedding_matrix(texts, args.output_dir, variant)
                for variant in ("generic", "joint")
            }
        full_predictions = {
            variant: np.full((len(components), len(classes)), np.nan, dtype=np.float32)
            for variant in variants
        }
        folds: list[dict[str, Any]] = []
        for fold in fold_ids:
            train_user_index, test_user_index = user_splits[fold]
            train_users = set(users[train_user_index].tolist())
            test_users = set(users[test_user_index].tolist())
            train_index = np.flatnonzero(np.isin(component_users, list(train_users)))
            test_index = np.flatnonzero(np.isin(component_users, list(test_users)))
            splits = inner_splits(
                train_index,
                component_users,
                int(lampp_config["inner_cv_folds"]),
                int(lampp_config["seed"]) + fold,
            )
            predictions: dict[str, np.ndarray] = {
                "prior": prior_probabilities(
                    labels[train_index], len(test_index), len(classes)
                )
            }
            selections: dict[str, Any] = {}
            started = time.perf_counter()
            predictions["numeric_logistic"], selections["numeric_logistic"] = (
                fit_dense_nested(
                    numeric,
                    labels,
                    train_index,
                    test_index,
                    splits,
                    int(lampp_config["seed"]) + fold,
                )
            )
            print(
                f"field={field} fold={fold} stage=numeric "
                f"seconds={time.perf_counter() - started:.1f}",
                flush=True,
            )
            started = time.perf_counter()
            predictions["structured_hash"], selections["structured_hash"] = (
                fit_sparse_nested(
                    hashed,
                    labels,
                    train_index,
                    test_index,
                    splits,
                    int(lampp_config["seed"]) + fold,
                )
            )
            print(
                f"field={field} fold={fold} stage=structured_hash "
                f"seconds={time.perf_counter() - started:.1f}",
                flush=True,
            )
            started = time.perf_counter()
            predictions["tfidf"], selections["tfidf"] = fit_tfidf_nested(
                texts,
                labels,
                train_index,
                test_index,
                splits,
                int(lampp_config["seed"]) + fold,
            )
            print(
                f"field={field} fold={fold} stage=tfidf "
                f"seconds={time.perf_counter() - started:.1f}",
                flush=True,
            )
            if args.stage == "all":
                started = time.perf_counter()
                predictions["generic_qwen"], selections["generic_qwen"] = (
                    fit_dense_nested(
                        embeddings["generic"],
                        labels,
                        train_index,
                        test_index,
                        splits,
                        int(lampp_config["seed"]) + fold,
                    )
                )
                print(
                    f"field={field} fold={fold} stage=generic_qwen_head "
                    f"seconds={time.perf_counter() - started:.1f}",
                    flush=True,
                )
                started = time.perf_counter()
                predictions["joint_qwen"], selections["joint_qwen"] = fit_dense_nested(
                    embeddings["joint"],
                    labels,
                    train_index,
                    test_index,
                    splits,
                    int(lampp_config["seed"]) + fold,
                )
                print(
                    f"field={field} fold={fold} stage=joint_qwen_head "
                    f"seconds={time.perf_counter() - started:.1f}",
                    flush=True,
                )
                generic_selection = selections["generic_qwen"]
                predictions["permuted_qwen"] = permutation_predictions(
                    embeddings["generic"],
                    labels,
                    train_index,
                    test_index,
                    float(generic_selection["selected_c"]),
                    float(generic_selection["temperature"]),
                    int(lampp_config["seed"]) + 10_000 + fold + 100 * field_index,
                )
            fold_metrics = {
                variant: metrics(probabilities, labels[test_index])
                for variant, probabilities in predictions.items()
            }
            for variant, probabilities in predictions.items():
                full_predictions[variant][test_index] = probabilities.astype(np.float32)
            folds.append(
                {
                    "fold": int(fold),
                    "train_users": len(train_users),
                    "test_users": len(test_users),
                    "train_actions": len(train_index),
                    "test_actions": len(test_index),
                    "metrics": fold_metrics,
                    "selections": selections,
                }
            )
            print(
                f"field={field} fold={fold} "
                + " ".join(
                    f"{name}={value['nll']:.6f}" for name, value in fold_metrics.items()
                ),
                flush=True,
            )
        evaluated = np.flatnonzero(np.isfinite(full_predictions["prior"]).all(axis=1))
        aggregate = {
            variant: metrics(full_predictions[variant][evaluated], labels[evaluated])
            for variant in variants
        }
        comparisons: dict[str, Any] = {}
        gate: dict[str, Any] | None = None
        if args.stage == "all":
            for llm in ("generic_qwen", "joint_qwen"):
                for baseline in (
                    "prior",
                    "numeric_logistic",
                    "structured_hash",
                    "tfidf",
                    "permuted_qwen",
                ):
                    key = f"{llm}_minus_{baseline}"
                    comparison = bootstrap_comparison(
                        full_predictions[llm][evaluated],
                        full_predictions[baseline][evaluated],
                        labels[evaluated],
                        component_users[evaluated],
                        int(lampp_config["bootstrap_replicates"]),
                        int(lampp_config["seed"])
                        + len(comparisons)
                        + field_index * 100,
                    )
                    signs = sum(
                        item["metrics"][llm]["nll"] < item["metrics"][baseline]["nll"]
                        for item in folds
                    )
                    comparison["favourable_outer_folds"] = int(signs)
                    comparison["passed"] = bool(
                        comparison["ci_upper"] < 0.0 and signs >= 4
                    )
                    comparisons[key] = comparison
            gate = {}
            for llm in ("generic_qwen", "joint_qwen"):
                required = [
                    comparisons[f"{llm}_minus_{baseline}"]["passed"]
                    for baseline in (
                        "prior",
                        "numeric_logistic",
                        "structured_hash",
                        "tfidf",
                        "permuted_qwen",
                    )
                ]
                gate[llm] = {
                    "passed_all_required_comparisons": bool(all(required)),
                    "passed_comparisons": int(sum(required)),
                    "required_comparisons": len(required),
                }
        output_probabilities[field] = {
            variant: full_predictions[variant] for variant in variants
        }
        result_fields[field] = {
            "classes": classes,
            "class_counts": Counter(
                classes[int(value)] for value in labels
            ).most_common(),
            "folds": folds,
            "aggregate_metrics": aggregate,
            "comparisons": comparisons,
            "recovery_gate": gate,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "smoke" if args.smoke_fold is not None else args.stage
    probability_path = args.output_dir / f"recovery_probabilities_{suffix}.npz"
    arrays: dict[str, np.ndarray] = {
        "component_users": component_users,
    }
    for field in FIELDS:
        labels, classes = field_labels(components, field)
        arrays[f"{field}__labels"] = labels
        arrays[f"{field}__classes"] = np.asarray(classes)
        for variant, probabilities in output_probabilities[field].items():
            arrays[f"{field}__{variant}"] = probabilities.astype(np.float16)
    np.savez_compressed(probability_path, **arrays)
    result = {
        "status": "complete",
        "stage": args.stage,
        "engineering_smoke": args.smoke_fold is not None,
        "confirmatory_payloads_parsed": 0,
        "users": len(users),
        "action_components": len(components),
        "fields": result_fields,
        "probability_artifact": str(probability_path),
        "input_sha256": sha256(args.input),
        "manifest_sha256": sha256(args.manifest),
        "lampp_config_sha256": sha256(args.lampp_config),
        "adapter_config_sha256": sha256(args.adapter_config),
        "protocol_sha256": sha256(args.protocol),
        "implementation_note_sha256": sha256(args.implementation_note),
    }
    output = args.output_dir / f"recovery_results_{suffix}.json"
    write_json(output, result)
    return result


def self_check() -> dict[str, Any]:
    probabilities = np.asarray([[0.8, 0.2], [0.3, 0.7]], dtype=np.float64)
    labels = np.asarray([0, 1])
    assert math.isclose(nll(probabilities, labels), -math.log(math.sqrt(0.56)))
    warmed = apply_temperature(probabilities, 2.0)
    assert np.allclose(warmed.sum(axis=1), 1.0)
    assert np.all(warmed.max(axis=1) < probabilities.max(axis=1))
    aligned = align_probabilities(np.asarray([[0.75, 0.25]]), np.asarray([0, 2]), 3)
    assert aligned.shape == (1, 3)
    assert aligned[0, 1] > 0.0
    text = (
        "PRIOR;type=route;origin=P1[home];target=P2[office];mode=car | "
        "CURRENT;type=search;origin=P2[office];target=P3[food];mode=unknown"
    )
    assert "type=route" not in support.mask_semantic_text(text, "action_type")
    target_masked = support.mask_semantic_text(text, "target_category")
    assert "target=P2[office]" not in target_masked
    assert "origin=P2[office]" in target_masked
    return {"status": "passed", "checks": 8}


def main() -> None:
    args = parse_args()
    if args.self_check:
        print(json.dumps(self_check(), ensure_ascii=False, indent=2))
        return
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
