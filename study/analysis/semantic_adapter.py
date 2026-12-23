"""Train frozen-protocol LBS semantic LoRA adapters.

The script never joins MII, CCI, and Task 3 by nominal user identifier.
Full training is opt-in via ``--execute-training``.  ``--self-check`` uses
only synthetic tensors; ``--smoke`` loads the local Qwen checkpoint, performs
one small optimizer update, and verifies adapter save/reload.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


MII_INSTRUCTION = (
    "Represent how compatible a candidate mobility intention is with the "
    "strictly pre-trigger mobility context."
)
CCI_INSTRUCTION = (
    "Represent whether a candidate statement is supported by the supplied "
    "mobility profile and behavior sequence."
)
FORBIDDEN_MII_SPLITS = {
    "external_confirmatory",
    "excluded_prior_confirmatory_overlap",
}
OPEN_MII_SPLITS = {"development_open_overlap", "external_validation"}
ADAPTER_NAMES = ("mii", "cci", "joint", "permuted")
TIME_RE = re.compile(
    r"(?:时间|time)\s*[:：]\s*"
    r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class AuxiliaryRecord:
    task: str
    payload_sha256: str
    split: str
    candidate_texts: tuple[str, ...]
    ranking: tuple[int, ...] = ()
    binary_labels: tuple[float, ...] = ()

    @property
    def candidate_count(self) -> int:
        return len(self.candidate_texts)

    @property
    def decision_count(self) -> int:
        return self.candidate_count

    @property
    def answer_cardinality(self) -> int:
        return int(sum(self.binary_labels))


class AuxiliaryHeads(nn.Module):
    """Task-local diagnostic heads; only the LoRA encoder is transferred."""

    def __init__(self, dimension: int):
        super().__init__()
        self.mii = nn.Linear(dimension, 1)
        self.cci = nn.Linear(dimension, 1)

    def forward(self, task: str, embeddings: torch.Tensor) -> torch.Tensor:
        return getattr(self, task)(embeddings).squeeze(-1)


def parse_args() -> argparse.Namespace:
    study = Path(__file__).resolve().parents[1]
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mii-input",
        type=Path,
        default=project
        / "LBS-IntentBench"
        / "data"
        / "task1_mii"
        / "mobility_intent_inference.csv",
    )
    parser.add_argument(
        "--mii-manifest",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "v4_task1_p0"
        / "task1_user_split_manifest.csv",
    )
    parser.add_argument(
        "--cci-input",
        type=Path,
        default=project
        / "LBS-IntentBench"
        / "data"
        / "task2_cci"
        / "contextual_constraint_inference.csv",
    )
    parser.add_argument(
        "--config",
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
        "--output-dir",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_domain_adapter_v1",
    )
    parser.add_argument(
        "--adapters",
        nargs="+",
        choices=ADAPTER_NAMES,
        default=list(ADAPTER_NAMES),
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--execute-training", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def compact_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "protocol_version",
        "seed",
        "base_model_id",
        "base_model_revision",
        "embedding_dimension",
        "adapter_max_length",
        "source_serialization",
        "context_behavior_order",
        "source_truncation_side",
        "pooling",
        "embedding_normalization",
        "lora_rank",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
        "adapter_learning_rate",
        "adapter_weight_decay",
        "adapter_max_epochs",
        "adapter_patience_epochs",
        "adapter_micro_batch_records",
        "adapter_max_candidate_texts_per_forward",
        "adapter_gradient_accumulation",
        "adapter_gradient_clip_norm",
        "adapter_validation_fraction",
        "adapter_split_key",
        "mii_loss",
        "cci_loss",
        "joint_loss_aggregation",
        "mii_remove_post_trigger_behaviors",
        "mii_exclude_empty_payloads",
        "mii_group_duplicate_payloads",
        "permutation_strata",
        "attention_backend",
        "torch_dtype",
        "num_workers",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"Adapter config is missing keys: {sorted(missing)}")
    frozen = {
        "pooling": "last_token",
        "embedding_normalization": "l2",
        "source_serialization": (
            "mandatory_candidate_anchor_then_priority_context_v1"
        ),
        "context_behavior_order": "released_timestamp_descending",
        "source_truncation_side": (
            "right_after_mandatory_candidate_anchor"
        ),
        "adapter_split_key": "canonical_payload_sha256",
        "mii_loss": "normalized_plackett_luce",
        "cci_loss": "unweighted_candidate_bernoulli_bce",
        "joint_loss_aggregation": (
            "sum_nll_divided_by_labelled_candidate_decisions"
        ),
    }
    for key, expected in frozen.items():
        if config[key] != expected:
            raise ValueError(f"Frozen setting {key!r} changed")
    if int(config["embedding_dimension"]) != 64:
        raise ValueError("Frozen Matryoshka embedding dimension must be 64")
    if int(config["adapter_micro_batch_records"]) != 2:
        raise ValueError("Frozen source-task micro-batch maximum is two records")
    if int(config["adapter_max_candidate_texts_per_forward"]) != 8:
        raise ValueError("Frozen source forward-pass candidate budget is eight")
    return config


def read_mii_manifest(path: Path) -> dict[str, str]:
    output: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            user_id = str(row.get("user_id") or "").strip()
            split = str(row.get("split") or "").strip()
            if not user_id or user_id in output:
                raise ValueError(f"Invalid duplicate/empty MII manifest id: {user_id!r}")
            output[user_id] = split
    return output


def timestamp_key(value: str) -> str:
    """Return a sortable released timestamp without calendar repair.

    A small number of benchmark strings contain impossible calendar dates.
    Their fixed-width ISO-like representation still defines the released
    ordering, so filtering must not silently coerce or discard them.
    """
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}", value) is None:
        raise ValueError(f"Invalid released timestamp syntax: {value!r}")
    return " ".join(value.split())


def behavior_timestamp(value: str) -> str:
    match = TIME_RE.search(value)
    if match is None:
        raise ValueError("MII behavior lacks a parseable timestamp")
    return timestamp_key(match.group(1))


def remove_post_trigger_behaviors(
    behaviors: Sequence[str], trigger: dict[str, Any]
) -> tuple[list[str], int]:
    trigger_time = timestamp_key(str(trigger["timestamp"]))
    retained: list[str] = []
    removed = 0
    for behavior in behaviors:
        if behavior_timestamp(str(behavior)) > trigger_time:
            removed += 1
        else:
            retained.append(str(behavior))
    return retained, removed


def deterministic_payload_split(
    payload_sha256: str, seed: int, validation_fraction: float
) -> str:
    keyed = sha256_text(f"{seed}|{payload_sha256}")
    fraction = int(keyed[:16], 16) / float(2**64)
    return "validation" if fraction < validation_fraction else "train"


def serialize_candidate(
    task: str, context: dict[str, Any], candidate: str
) -> str:
    instruction = MII_INSTRUCTION if task == "mii" else CCI_INSTRUCTION
    behaviors = [str(value) for value in context.get("behavior_sequence") or []]
    indexed_behaviors = list(enumerate(behaviors))

    def behavior_order(item: tuple[int, str]) -> tuple[str, int]:
        index, value = item
        match = TIME_RE.search(value)
        released_time = timestamp_key(match.group(1)) if match else ""
        return released_time, -index

    newest_first = [
        value
        for _, value in sorted(
            indexed_behaviors, key=behavior_order, reverse=True
        )
    ]
    if task == "mii":
        priority_keys = ("trigger_info", "user_prior_profile")
    else:
        priority_keys = ("user_profile_raw",)
    context_lines = [
        f"{key}={compact_json(context[key])}"
        for key in priority_keys
        if key in context
    ]
    context_lines.extend(
        f"{key}={compact_json(context[key])}"
        for key in sorted(
            set(context) - set(priority_keys) - {"behavior_sequence"}
        )
    )
    context_lines.append(
        "behavior_sequence_newest_first=" + compact_json(newest_first)
    )
    return (
        f"Instruct: {instruction}\n"
        f"Candidate={candidate}\n"
        "Context:\n"
        + "\n".join(context_lines)
    )


def parse_mii_ranking(answer: str, letters: Sequence[str]) -> tuple[int, ...]:
    ranked = tuple(item.strip() for item in answer.split(">") if item.strip())
    if len(ranked) != len(letters) or set(ranked) != set(letters):
        raise ValueError("MII answer is not a complete candidate ranking")
    index = {letter: position for position, letter in enumerate(letters)}
    return tuple(index[letter] for letter in ranked)


def parse_cci_labels(answer: str, letters: Sequence[str]) -> tuple[float, ...]:
    selected = {character for character in answer if character in set(letters)}
    if not selected:
        raise ValueError("CCI answer has no valid selected candidate")
    return tuple(float(letter in selected) for letter in letters)


def load_mii_records(
    input_path: Path,
    manifest_path: Path,
    config: dict[str, Any],
) -> tuple[list[AuxiliaryRecord], dict[str, Any]]:
    manifest = read_mii_manifest(manifest_path)
    records: list[AuxiliaryRecord] = []
    audit: Counter[str] = Counter()
    split_by_hash: dict[str, str] = {}
    with input_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            audit["csv_rows_seen"] += 1
            user_id = str(row.get("id") or "").strip()
            if user_id not in manifest:
                raise ValueError(f"MII id absent from frozen manifest: {user_id}")
            source_split = manifest[user_id]
            if source_split in FORBIDDEN_MII_SPLITS:
                # Critical boundary: content and answer remain unparsed.
                audit[f"skipped_before_payload_parse_{source_split}"] += 1
                continue
            if source_split not in OPEN_MII_SPLITS:
                raise ValueError(f"Unexpected MII manifest split: {source_split}")
            content = json.loads(str(row["content"]))
            audit["payloads_parsed"] += 1
            if not content:
                audit["excluded_empty_payloads"] += 1
                continue
            context = copy.deepcopy(dict(content["context"]))
            trigger = dict(context.get("trigger_info") or {})
            behaviors = list(context.get("behavior_sequence") or [])
            retained, removed = remove_post_trigger_behaviors(behaviors, trigger)
            context["behavior_sequence"] = retained
            audit["post_trigger_behaviors_removed"] += removed
            options = dict(content["candidate_options"])
            letters = tuple(sorted(str(letter) for letter in options))
            canonical = {
                "task": "mii",
                "context": context,
                "candidate_options": {
                    letter: str(options[letter]) for letter in letters
                },
            }
            payload_hash = sha256_text(compact_json(canonical))
            adapter_split = deterministic_payload_split(
                payload_hash,
                int(config["seed"]),
                float(config["adapter_validation_fraction"]),
            )
            previous = split_by_hash.setdefault(payload_hash, adapter_split)
            if previous != adapter_split:
                raise AssertionError("Duplicate MII payload crossed adapter splits")
            records.append(
                AuxiliaryRecord(
                    task="mii",
                    payload_sha256=payload_hash,
                    split=adapter_split,
                    candidate_texts=tuple(
                        serialize_candidate("mii", context, str(options[letter]))
                        for letter in letters
                    ),
                    ranking=parse_mii_ranking(str(row["answer"]), letters),
                )
            )
    audit["eligible_records"] = len(records)
    audit["unique_payload_hashes"] = len(split_by_hash)
    audit["duplicate_records"] = len(records) - len(split_by_hash)
    audit["train_records"] = sum(record.split == "train" for record in records)
    audit["validation_records"] = sum(
        record.split == "validation" for record in records
    )
    audit["forbidden_payloads_parsed"] = 0
    if not records:
        raise RuntimeError("No eligible MII records")
    return records, dict(audit)


def cci_context(content: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    options = content.get("候选集合")
    context = content.get("用户信息")
    if not isinstance(options, dict) or not isinstance(context, dict):
        raise ValueError("CCI payload does not contain released option/context fields")
    return dict(context), dict(options)


def load_cci_records(
    input_path: Path, config: dict[str, Any]
) -> tuple[list[AuxiliaryRecord], dict[str, Any]]:
    records: list[AuxiliaryRecord] = []
    split_by_hash: dict[str, str] = {}
    with input_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            content = json.loads(str(row["content"]))
            context, options = cci_context(content)
            letters = tuple(sorted(str(letter) for letter in options))
            canonical = {
                "task": "cci",
                "context": context,
                "candidate_options": {
                    letter: str(options[letter]) for letter in letters
                },
            }
            payload_hash = sha256_text(compact_json(canonical))
            adapter_split = deterministic_payload_split(
                payload_hash,
                int(config["seed"]),
                float(config["adapter_validation_fraction"]),
            )
            previous = split_by_hash.setdefault(payload_hash, adapter_split)
            if previous != adapter_split:
                raise AssertionError("Duplicate CCI payload crossed adapter splits")
            records.append(
                AuxiliaryRecord(
                    task="cci",
                    payload_sha256=payload_hash,
                    split=adapter_split,
                    candidate_texts=tuple(
                        serialize_candidate("cci", context, str(options[letter]))
                        for letter in letters
                    ),
                    binary_labels=parse_cci_labels(str(row["answer"]), letters),
                )
            )
    if not records:
        raise RuntimeError("No eligible CCI records")
    audit = {
        "csv_rows_seen": len(records),
        "payloads_parsed": len(records),
        "eligible_records": len(records),
        "unique_payload_hashes": len(split_by_hash),
        "duplicate_records": len(records) - len(split_by_hash),
        "train_records": sum(record.split == "train" for record in records),
        "validation_records": sum(
            record.split == "validation" for record in records
        ),
    }
    return records, audit


def permute_labels_within_strata(
    records: Sequence[AuxiliaryRecord], seed: int
) -> list[AuxiliaryRecord]:
    output = list(records)
    strata: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        key = (
            (record.task, record.candidate_count)
            if record.task == "mii"
            else (record.task, record.candidate_count, record.answer_cardinality)
        )
        strata[key].append(index)
    rng = random.Random(seed)
    for indices in strata.values():
        donors = list(indices)
        rng.shuffle(donors)
        for receiver, donor in zip(indices, donors, strict=True):
            source = records[donor]
            target = records[receiver]
            output[receiver] = replace(
                target,
                ranking=source.ranking,
                binary_labels=source.binary_labels,
            )
    return output


def records_for_adapter(
    name: str,
    mii: Sequence[AuxiliaryRecord],
    cci: Sequence[AuxiliaryRecord],
    seed: int,
) -> list[AuxiliaryRecord]:
    if name == "mii":
        return list(mii)
    if name == "cci":
        return list(cci)
    joint = list(mii) + list(cci)
    if name == "joint":
        return joint
    if name == "permuted":
        return permute_labels_within_strata(joint, seed)
    raise ValueError(f"Unknown adapter: {name}")


def last_token_pool(
    hidden: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Identical pooling rule used by the existing Qwen cache scripts."""
    if bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item()):
        return hidden[:, -1]
    lengths = attention_mask.sum(dim=1) - 1
    return hidden[
        torch.arange(hidden.shape[0], device=hidden.device),
        lengths,
    ]


def pooled_embeddings(
    model: nn.Module,
    encoded: dict[str, torch.Tensor],
    dimension: int,
) -> torch.Tensor:
    output = model(**encoded, use_cache=False)
    pooled = last_token_pool(output.last_hidden_state, encoded["attention_mask"])
    # The frozen encoder may run in BF16, while the lightweight auxiliary
    # heads remain FP32 for stable source-task likelihood optimization.
    return F.normalize(pooled[:, :dimension], p=2, dim=1).float()


def record_loss_sum(
    record: AuxiliaryRecord,
    scores: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    if record.task == "mii":
        remaining = list(range(scores.shape[0]))
        terms: list[torch.Tensor] = []
        for chosen in record.ranking:
            remaining_tensor = torch.tensor(
                remaining, dtype=torch.long, device=device
            )
            terms.append(
                torch.logsumexp(scores[remaining_tensor], dim=0) - scores[chosen]
            )
            remaining.remove(chosen)
        return torch.stack(terms).sum(), record.decision_count
    labels = torch.tensor(
        record.binary_labels, dtype=scores.dtype, device=device
    )
    return F.binary_cross_entropy_with_logits(
        scores, labels, reduction="sum"
    ), record.decision_count


def encode_record(
    record: AuxiliaryRecord,
    tokenizer: Any,
    model: nn.Module,
    heads: AuxiliaryHeads,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, int, int]:
    return encode_record_batch(
        [record], tokenizer, model, heads, config, device
    )


def encode_record_batch(
    records: Sequence[AuxiliaryRecord],
    tokenizer: Any,
    model: nn.Module,
    heads: AuxiliaryHeads,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, int, int]:
    if not records:
        raise ValueError("A source-task micro-batch cannot be empty")
    candidate_texts = [
        text for record in records for text in record.candidate_texts
    ]
    untruncated = tokenizer(
        candidate_texts, padding=False, truncation=False
    )
    lengths = [len(value) for value in untruncated["input_ids"]]
    encoded = tokenizer(
        candidate_texts,
        padding=True,
        truncation=True,
        max_length=int(config["adapter_max_length"]),
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    embeddings = pooled_embeddings(
        model, encoded, int(config["embedding_dimension"])
    )
    losses: list[torch.Tensor] = []
    decisions = 0
    offset = 0
    for record in records:
        stop = offset + record.candidate_count
        scores = heads(record.task, embeddings[offset:stop])
        record_loss, record_decisions = record_loss_sum(
            record, scores, device
        )
        losses.append(record_loss)
        decisions += record_decisions
        offset = stop
    if offset != embeddings.shape[0]:
        raise AssertionError("Source-task candidate offsets do not cover the batch")
    return (
        torch.stack(losses).sum(),
        decisions,
        sum(length > int(config["adapter_max_length"]) for length in lengths),
    )


def memory_bounded_micro_batches(
    records: Sequence[AuxiliaryRecord],
    max_records: int,
    max_candidates: int,
) -> Iterable[Sequence[AuxiliaryRecord]]:
    batch: list[AuxiliaryRecord] = []
    candidate_count = 0
    for record in records:
        if record.candidate_count > max_candidates:
            raise ValueError(
                "One source record exceeds the frozen candidate-memory budget"
            )
        if batch and (
            len(batch) >= max_records
            or candidate_count + record.candidate_count > max_candidates
        ):
            yield batch
            batch = []
            candidate_count = 0
        batch.append(record)
        candidate_count += record.candidate_count
    if batch:
        yield batch


def validation_nll(
    records: Sequence[AuxiliaryRecord],
    tokenizer: Any,
    model: nn.Module,
    heads: AuxiliaryHeads,
    config: dict[str, Any],
    device: torch.device,
) -> float:
    model.eval()
    heads.eval()
    total = 0.0
    decisions = 0
    max_records = int(config["adapter_micro_batch_records"])
    max_candidates = int(config["adapter_max_candidate_texts_per_forward"])
    with torch.no_grad():
        for micro_batch in memory_bounded_micro_batches(
            records, max_records, max_candidates
        ):
            loss_sum, count, _ = encode_record_batch(
                micro_batch,
                tokenizer,
                model,
                heads,
                config,
                device,
            )
            total += float(loss_sum.item())
            decisions += count
    return total / max(1, decisions)


def token_length_audit(
    records: Sequence[AuxiliaryRecord],
    tokenizer: Any,
    max_length: int,
) -> dict[str, Any]:
    texts = [
        text for record in records for text in record.candidate_texts
    ]
    lengths: list[int] = []
    for start in range(0, len(texts), 128):
        encoded = tokenizer(
            texts[start : start + 128],
            padding=False,
            truncation=False,
        )
        lengths.extend(len(value) for value in encoded["input_ids"])
    prefixes = [text.split("\nContext:\n", 1)[0] for text in texts]
    prefix_lengths: list[int] = []
    for start in range(0, len(prefixes), 128):
        encoded = tokenizer(
            prefixes[start : start + 128],
            padding=False,
            truncation=False,
        )
        prefix_lengths.extend(len(value) for value in encoded["input_ids"])
    overlong_prefixes = sum(length > max_length for length in prefix_lengths)
    if overlong_prefixes:
        raise ValueError(
            f"{overlong_prefixes} mandatory candidate anchors exceed max_length"
        )
    truncated = sum(length > max_length for length in lengths)
    return {
        "candidate_texts": len(texts),
        "token_length_quantiles": {
            "p50": float(np.quantile(lengths, 0.50)),
            "p90": float(np.quantile(lengths, 0.90)),
            "p99": float(np.quantile(lengths, 0.99)),
            "max": int(max(lengths)),
        },
        "mandatory_prefix_token_max": int(max(prefix_lengths)),
        "mandatory_candidate_anchors_preserved": len(prefix_lengths),
        "mandatory_candidate_anchors_over_max_length": overlong_prefixes,
        "truncation_side": tokenizer.truncation_side,
        "tokenizer_truncated_candidates": truncated,
        "tokenizer_truncated_rate": truncated / len(lengths),
    }


def load_lora_model(
    config: dict[str, Any], device: torch.device
) -> tuple[Any, nn.Module]:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(config["base_model_id"]),
        revision=str(config["base_model_revision"]),
        local_files_only=True,
        padding_side="left",
        truncation_side="right",
    )
    if tokenizer.truncation_side != "right":
        raise AssertionError("Candidate-anchor serialization requires right truncation")
    dtype = (
        torch.bfloat16
        if str(config["torch_dtype"]) == "bfloat16" and device.type == "cuda"
        else torch.float32
    )
    base = AutoModel.from_pretrained(
        str(config["base_model_id"]),
        revision=str(config["base_model_revision"]),
        local_files_only=True,
        dtype=dtype,
        attn_implementation=str(config["attention_backend"]),
    )
    lora = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        inference_mode=False,
        r=int(config["lora_rank"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        target_modules=list(config["lora_target_modules"]),
    )
    model = get_peft_model(base, lora).to(device)
    model.config.use_cache = False
    return tokenizer, model


def checkpoint_probe(
    tokenizer: Any,
    model: nn.Module,
    heads: AuxiliaryHeads,
    record: AuxiliaryRecord,
    config: dict[str, Any],
    device: torch.device,
    adapter_dir: Path,
) -> tuple[nn.Module, dict[str, Any]]:
    from peft import PeftModel

    model.eval()
    heads.eval()
    encoded = tokenizer(
        list(record.candidate_texts[:2]),
        padding=True,
        truncation=True,
        max_length=int(config["adapter_max_length"]),
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        before = pooled_embeddings(
            model, encoded, int(config["embedding_dimension"])
        ).float()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir, safe_serialization=True)
    torch.save(heads.state_dict(), adapter_dir / "auxiliary_heads.pt")
    base = model.unload()
    reloaded = PeftModel.from_pretrained(
        base, adapter_dir, is_trainable=False
    ).to(device)
    reloaded.eval()
    reloaded_heads = AuxiliaryHeads(int(config["embedding_dimension"])).to(device)
    reloaded_heads.load_state_dict(
        torch.load(
            adapter_dir / "auxiliary_heads.pt",
            map_location=device,
            weights_only=True,
        )
    )
    with torch.no_grad():
        after = pooled_embeddings(
            reloaded, encoded, int(config["embedding_dimension"])
        ).float()
    difference = float(torch.max(torch.abs(before - after)).item())
    if difference > 2e-4:
        raise AssertionError(f"Adapter save/reload drift is too large: {difference}")
    return reloaded, {
        "save_reload_max_abs_difference": difference,
        "small_batch_shape": list(after.shape),
        "small_batch_all_finite": bool(torch.isfinite(after).all().item()),
        "adapter_sha256": sha256_tree(adapter_dir),
    }


def train_adapter(
    name: str,
    records: Sequence[AuxiliaryRecord],
    config: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    # Every adapter, especially joint and its permutation control, starts from
    # the identical frozen random state.
    torch.manual_seed(int(config["seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(config["seed"]))
    train_records = [record for record in records if record.split == "train"]
    validation_records = [
        record for record in records if record.split == "validation"
    ]
    if not train_records or not validation_records:
        raise RuntimeError(f"{name} lacks an adapter train/validation partition")
    if smoke:
        tasks = sorted({record.task for record in records})
        memory_key = lambda record: (
            record.candidate_count,
            sum(len(text) for text in record.candidate_texts),
        )
        smoke_records_per_task = int(config["adapter_micro_batch_records"])
        train_records = [
            record
            for task in tasks
            for record in sorted(
                (record for record in train_records if record.task == task),
                key=memory_key,
                reverse=True,
            )[:smoke_records_per_task]
        ]
        validation_records = [
            record
            for task in tasks
            for record in sorted(
                (record for record in validation_records if record.task == task),
                key=memory_key,
                reverse=True,
            )[:smoke_records_per_task]
        ]

    tokenizer, model = load_lora_model(config, device)
    source_token_audit = token_length_audit(
        list(train_records) + list(validation_records),
        tokenizer,
        int(config["adapter_max_length"]),
    )
    heads = AuxiliaryHeads(int(config["embedding_dimension"])).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameters.extend(heads.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(config["adapter_learning_rate"]),
        weight_decay=float(config["adapter_weight_decay"]),
    )
    epochs = 1 if smoke else int(config["adapter_max_epochs"])
    accumulation = int(config["adapter_gradient_accumulation"])
    best_validation = math.inf
    best_epoch = 0
    best_model: dict[str, torch.Tensor] | None = None
    best_heads: dict[str, torch.Tensor] | None = None
    stale = 0
    truncation_count = 0
    rng = random.Random(int(config["seed"]))
    epoch_rows: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        heads.train()
        shuffled = list(train_records)
        rng.shuffle(shuffled)
        epoch_sum = 0.0
        epoch_decisions = 0
        max_records = int(config["adapter_micro_batch_records"])
        max_candidates = int(config["adapter_max_candidate_texts_per_forward"])
        for start in range(0, len(shuffled), accumulation):
            block = shuffled[start : start + accumulation]
            block_decisions = sum(record.decision_count for record in block)
            optimizer.zero_grad(set_to_none=True)
            for micro_batch in memory_bounded_micro_batches(
                block, max_records, max_candidates
            ):
                loss_sum, decisions, truncated = encode_record_batch(
                    micro_batch,
                    tokenizer,
                    model,
                    heads,
                    config,
                    device,
                )
                # Backpropagate each micro-batch immediately. Dividing by the
                # effective block's fixed decision total is algebraically
                # identical to backpropagating the summed eight-record loss.
                (loss_sum / block_decisions).backward()
                epoch_sum += float(loss_sum.detach().item())
                epoch_decisions += decisions
                truncation_count += truncated
            torch.nn.utils.clip_grad_norm_(
                parameters, float(config["adapter_gradient_clip_norm"])
            )
            optimizer.step()
        score = validation_nll(
            validation_records, tokenizer, model, heads, config, device
        )
        epoch_rows.append(
            {
                "epoch": epoch,
                "train_nll_per_candidate": epoch_sum / max(1, epoch_decisions),
                "validation_nll_per_candidate": score,
            }
        )
        print(
            json.dumps(
                {
                    "adapter": name,
                    "epoch": epoch,
                    "train_nll_per_candidate": epoch_rows[-1][
                        "train_nll_per_candidate"
                    ],
                    "validation_nll_per_candidate": score,
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
            flush=True,
        )
        if score < best_validation - 1e-8:
            best_validation = score
            best_epoch = epoch
            best_model = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
                if "lora_" in key
            }
            best_heads = {
                key: value.detach().cpu().clone()
                for key, value in heads.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
        if stale >= int(config["adapter_patience_epochs"]):
            break
    if best_model is None or best_heads is None:
        raise AssertionError("No adapter checkpoint was selected")
    current = model.state_dict()
    current.update({key: value.to(device) for key, value in best_model.items()})
    model.load_state_dict(current)
    heads.load_state_dict(best_heads)

    adapter_dir = output_dir / name
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    model, probe = checkpoint_probe(
        tokenizer,
        model,
        heads,
        validation_records[0],
        config,
        device,
        adapter_dir,
    )
    del model, heads, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    result = {
        "adapter": name,
        "status": "engineering_smoke" if smoke else "complete",
        "train_records": len(train_records),
        "validation_records": len(validation_records),
        "train_candidate_decisions": sum(
            record.decision_count for record in train_records
        ),
        "validation_candidate_decisions": sum(
            record.decision_count for record in validation_records
        ),
        "best_epoch": best_epoch,
        "best_validation_nll_per_candidate": best_validation,
        "tokenizer_truncated_candidates_during_training": truncation_count,
        "source_token_audit": source_token_audit,
        "epochs": epoch_rows,
        **probe,
    }
    write_json(adapter_dir / "training_summary.json", result)
    return result


def package_versions() -> dict[str, str]:
    output = {
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    for name in ("transformers", "peft", "numpy"):
        try:
            output[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            output[name] = "not-installed"
    return output


def base_model_artifact_audit(config: dict[str, Any]) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=str(config["base_model_id"]),
            revision=str(config["base_model_revision"]),
            local_files_only=True,
        )
    )
    weight_files = sorted(
        set(snapshot.glob("*.safetensors")) | set(snapshot.glob("*.bin"))
    )
    if not weight_files:
        raise FileNotFoundError("Local base-model weight artifact is missing")
    weight_hashes = {
        path.name: sha256_path(path) for path in weight_files
    }
    identity = "\n".join(
        f"{name}:{digest}" for name, digest in weight_hashes.items()
    )
    return {
        "snapshot_revision": config["base_model_revision"],
        "weight_file_sha256": weight_hashes,
        "weight_set_sha256": sha256_text(identity),
        "config_json_sha256": sha256_path(snapshot / "config.json"),
    }


def self_check() -> dict[str, Any]:
    trigger = {"timestamp": "2026-01-02 12:00:00"}
    behaviors = [
        "时间:2026-01-02 13:00:00|行为类型:post",
        "时间:2026-01-02 11:00:00|行为类型:pre",
    ]
    retained, removed = remove_post_trigger_behaviors(behaviors, trigger)
    if removed != 1 or "pre" not in retained[0]:
        raise AssertionError("Post-trigger MII filtering failed")
    payload = sha256_text("same")
    if deterministic_payload_split(payload, 7, 0.15) != deterministic_payload_split(
        payload, 7, 0.15
    ):
        raise AssertionError("Payload split is not deterministic")
    serialized = serialize_candidate(
        "mii",
        {
            "trigger_info": {"timestamp": "2026-01-03 00:00:00"},
            "user_prior_profile": {"age": "test"},
            "behavior_sequence": [
                "时间:2026-01-01 00:00:00|行为类型:older",
                "时间:2026-01-02 00:00:00|行为类型:newer",
            ],
        },
        "candidate-anchor",
    )
    if not (
        serialized.index("Candidate=candidate-anchor")
        < serialized.index("Context:")
        < serialized.index("行为类型:newer")
        < serialized.index("行为类型:older")
    ):
        raise AssertionError("Candidate-anchor or recency-preserving packing failed")

    mii_a = AuxiliaryRecord(
        "mii", "a", "train", ("a", "b", "c"), ranking=(0, 1, 2)
    )
    mii_b = AuxiliaryRecord(
        "mii", "b", "train", ("d", "e", "f"), ranking=(2, 1, 0)
    )
    cci_a = AuxiliaryRecord(
        "cci", "c", "train", ("a", "b", "c"), binary_labels=(1, 0, 1)
    )
    cci_b = AuxiliaryRecord(
        "cci", "d", "train", ("d", "e", "f"), binary_labels=(0, 1, 1)
    )
    bounded = list(
        memory_bounded_micro_batches(
            [mii_a, cci_a, mii_b], max_records=2, max_candidates=6
        )
    )
    if [len(batch) for batch in bounded] != [2, 1] or any(
        sum(record.candidate_count for record in batch) > 6
        for batch in bounded
    ):
        raise AssertionError("Candidate-memory-bounded batching failed")
    permuted = permute_labels_within_strata(
        [mii_a, mii_b, cci_a, cci_b], 11
    )
    before = Counter(
        (record.task, record.candidate_count, record.answer_cardinality)
        for record in (mii_a, mii_b, cci_a, cci_b)
    )
    after = Counter(
        (record.task, record.candidate_count, record.answer_cardinality)
        for record in permuted
    )
    if before != after:
        raise AssertionError("Permutation did not preserve frozen strata")
    scores = torch.tensor([1.0, 0.5, -0.2], requires_grad=True)
    loss, decisions = record_loss_sum(mii_a, scores, torch.device("cpu"))
    (loss / decisions).backward()
    if not torch.isfinite(scores.grad).all():
        raise AssertionError("MII loss gradient is invalid")

    # Per-record backward passes with a shared block denominator must be
    # gradient-equivalent to one backward pass through the summed block loss.
    combined_parameter = torch.tensor(0.3, requires_grad=True)
    combined_losses = (
        (combined_parameter - 1.0).square(),
        2.0 * (combined_parameter + 0.5).square(),
    )
    (sum(combined_losses) / 5.0).backward()
    combined_gradient = combined_parameter.grad.detach().clone()
    streamed_parameter = torch.tensor(0.3, requires_grad=True)
    streamed_losses = (
        (streamed_parameter - 1.0).square(),
        2.0 * (streamed_parameter + 0.5).square(),
    )
    for streamed_loss in streamed_losses:
        (streamed_loss / 5.0).backward()
    if not torch.allclose(
        combined_gradient, streamed_parameter.grad, atol=1e-7, rtol=0.0
    ):
        raise AssertionError("Streamed gradient accumulation changed the gradient")

    class TinyOutput:
        def __init__(self, hidden: torch.Tensor):
            self.last_hidden_state = hidden

    class TinyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(16, 8)

        def forward(self, input_ids: torch.Tensor, **_: Any) -> TinyOutput:
            return TinyOutput(self.embedding(input_ids))

    class TinyTokenizer:
        truncation_side = "right"

        def __call__(
            self,
            texts: Sequence[str],
            *,
            padding: bool,
            truncation: bool,
            max_length: int | None = None,
            return_tensors: str | None = None,
        ) -> dict[str, Any]:
            rows = [
                [1 + (ord(character) % 15) for character in text[:4]]
                for text in texts
            ]
            if truncation and max_length is not None:
                rows = [row[:max_length] for row in rows]
            if not padding:
                return {"input_ids": rows}
            width = max(len(row) for row in rows)
            padded = [[0] * (width - len(row)) + row for row in rows]
            masks = [[0] * (width - len(row)) + [1] * len(row) for row in rows]
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor(padded),
                    "attention_mask": torch.tensor(masks),
                }
            return {"input_ids": padded, "attention_mask": masks}

    encoded = {
        "input_ids": torch.tensor([[1, 2, 0], [3, 4, 5]]),
        "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
    }
    tiny = TinyEncoder()
    first = pooled_embeddings(tiny, encoded, 4)
    with tempfile.TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "tiny.pt"
        torch.save(tiny.state_dict(), checkpoint)
        restored = TinyEncoder()
        restored.load_state_dict(torch.load(checkpoint, weights_only=True))
        second = pooled_embeddings(restored, encoded, 4)
    if not torch.equal(first, second) or first.shape != (2, 4):
        raise AssertionError("Tiny save/reload forward check failed")
    tiny_heads = AuxiliaryHeads(4)
    batched_loss, batched_decisions, _ = encode_record_batch(
        [mii_a, cci_a],
        TinyTokenizer(),
        TinyEncoder(),
        tiny_heads,
        {
            "adapter_max_length": 8,
            "embedding_dimension": 4,
        },
        torch.device("cpu"),
    )
    batched_loss.backward()
    if batched_decisions != 6 or not torch.isfinite(batched_loss):
        raise AssertionError("Mixed-task source micro-batch failed")
    return {
        "status": "passed",
        "post_trigger_filter": True,
        "payload_split_deterministic": True,
        "candidate_anchor_before_context": True,
        "behavior_context_newest_first": True,
        "candidate_memory_bounded_batching": True,
        "permutation_strata_preserved": True,
        "loss_gradient_finite": True,
        "streamed_gradient_accumulation_equivalent": True,
        "mixed_task_micro_batch": True,
        "save_reload_small_batch_forward": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.self_check:
        return self_check()
    if not args.smoke and not args.execute_training:
        raise RuntimeError(
            "Use --smoke for an engineering probe or --execute-training "
            "for the frozen full run"
        )
    config = load_config(args.config)
    if not args.protocol.is_file():
        raise FileNotFoundError("Frozen adapter protocol is missing")
    if args.smoke and args.output_dir.name == "lampp_domain_adapter_v1":
        args.output_dir = args.output_dir.with_name(
            "lampp_domain_adapter_v1_smoke"
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    random.seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    torch.manual_seed(int(config["seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(config["seed"]))

    mii, mii_audit = load_mii_records(
        args.mii_input, args.mii_manifest, config
    )
    cci, cci_audit = load_cci_records(args.cci_input, config)
    results = []
    for name in args.adapters:
        records = records_for_adapter(
            name, mii, cci, int(config["seed"])
        )
        results.append(
            train_adapter(
                name, records, config, args.output_dir, device, args.smoke
            )
        )
    summary = {
        "status": "engineering_smoke" if args.smoke else "complete",
        "protocol_version": config["protocol_version"],
        "adapters": results,
        "mii_audit": mii_audit,
        "cci_audit": cci_audit,
        "cross_task_user_linkage_used": False,
        "user_ids_in_model_input": False,
        "task3_outcomes_used_for_checkpoint_selection": False,
        "confirmatory_payloads_parsed": 0,
        "input_sha256": {
            "mii": sha256_path(args.mii_input),
            "mii_manifest": sha256_path(args.mii_manifest),
            "cci": sha256_path(args.cci_input),
        },
        "protocol_sha256": sha256_path(args.protocol),
        "config_sha256": sha256_path(args.config),
        "script_sha256": sha256_path(Path(__file__).resolve()),
        "base_model": {
            "id": config["base_model_id"],
            "revision": config["base_model_revision"],
            "artifact_audit": base_model_artifact_audit(config),
        },
        "device": str(device),
        "seed": int(config["seed"]),
        "package_versions": package_versions(),
    }
    write_json(args.output_dir / "adapter_training_summary.json", summary)
    return summary


def main() -> None:
    args = parse_args()
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
