"""Encode masked action texts for missing-field evaluation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import ar_mpp.missing_fields.imputation as recovery
import ar_mpp.missing_fields.encode_actions as embedding
import ar_mpp.missing_fields.embeddings as robustness

OUT = Path(__file__).resolve().parents[1] / "outputs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["generic", "jina_v3", "qwen3_4b"], required=True
    )
    args = parser.parse_args()
    name = args.model
    OUT.mkdir(parents=True, exist_ok=True)
    # Direct Python streams avoid PowerShell's buffered redirection of long runs.
    sys.stdout = (OUT / f"embedding_{name}.stdout.log").open(
        "a", encoding="utf-8", buffering=1
    )
    sys.stderr = (OUT / f"embedding_{name}.stderr.log").open(
        "a", encoding="utf-8", buffering=1
    )
    torch.set_num_threads(2)
    config_path = ROOT / "configs/ar_mpp.json"
    config = read(config_path)
    components, users = recovery.load_components(
        ROOT / "LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv",
        OUT / "splits/user_split_manifest.csv",
        config,
    )
    texts = list(
        dict.fromkeys(
            t
            for field in recovery.FIELDS
            for t in recovery.masked_texts(components, field)
        )
    )
    if name == "generic":
        destination = OUT / "field_recovery/recovery_embeddings/generic.npz"
        adapter_config = read(ROOT / "configs/embedding.json")
    else:
        texts = sorted(texts, key=lambda t: (len(t), t))
        destination = OUT / f"field_embeddings/embeddings/{name}.npz"
        spec = robustness.MODEL_SPECS[name]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if name == "generic":
        tokenizer, model, _ = embedding.load_encoder(
            "generic", adapter_config, OUT / "embedding", torch.device("cuda")
        )
        matrix, _ = embedding.encode_texts(
            texts, tokenizer, model, adapter_config, torch.device("cuda")
        )
    else:
        matrix, _ = robustness.encode_or_load(
            texts,
            name,
            spec,
            OUT / "embedding_delta",
            local_path=None,
            requested_device="cuda",
        )
    assert matrix.shape == (len(texts), 64) and np.isfinite(matrix).all()
    embedding.save_cache(destination, texts, matrix)
    meta = {
        "status": "complete",
        "all_texts_reencoded": True,
        "cache_sha256": recovery.sha256(destination),
    }
    destination.with_suffix(".metadata.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
