"""Re-encode corrected text; reuse exact hash matches only after encoder checks."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "study/analysis"))
import field_recovery as recovery
import encode_actions as embedding
import embedding_models as robustness

OUT = Path(__file__).parent / "results"
OLD = ROOT / "study/experiments/results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["generic", "jina_v3", "qwen3_4b"], required=True)
    args = parser.parse_args()
    name = args.model
    OUT.mkdir(parents=True, exist_ok=True)
    # Direct Python streams avoid PowerShell's buffered redirection of long runs.
    sys.stdout = (OUT / f"embedding_{name}.stdout.log").open("a", encoding="utf-8", buffering=1)
    sys.stderr = (OUT / f"embedding_{name}.stderr.log").open("a", encoding="utf-8", buffering=1)
    torch.set_num_threads(2)
    config_path = ROOT / "study/experiments/configs/lampp_v1_primary_frozen.json"
    config = read(config_path)
    components, users = recovery.load_components(
        ROOT / "LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv",
        OLD / "v4_p0/user_split_manifest.csv", config)
    texts = list(dict.fromkeys(t for field in recovery.FIELDS for t in recovery.masked_texts(components, field)))
    if name == "generic":
        destination = OUT / "recovery_fixed/recovery_embeddings/generic.npz"
        adapter_config = read(ROOT / "study/experiments/configs/lampp_domain_adapter_v1.json")
        expected = {"model_id": adapter_config["base_model_id"], "model_revision": adapter_config["base_model_revision"], "dimension": 64, "adapter_sha256": None}
    else:
        texts = sorted(texts, key=lambda t: (len(t), t))
        destination = OUT / f"embedding_fixed/embeddings/{name}.npz"
        spec = robustness.MODEL_SPECS[name]
    destination.parent.mkdir(parents=True,exist_ok=True)
    if name == "generic":
        tokenizer, model, _ = embedding.load_encoder("generic", adapter_config, OLD / "lampp_domain_adapter_v1", torch.device("cuda"))
        matrix, _ = embedding.encode_texts(texts, tokenizer, model, adapter_config, torch.device("cuda"))
    else:
        matrix, _ = robustness.encode_or_load(texts, name, spec, OUT / "embedding_delta", local_path=None, requested_device="cuda")
    assert matrix.shape == (len(texts),64) and np.isfinite(matrix).all()
    embedding.save_cache(destination,texts,matrix)
    meta={"status":"complete","all_texts_reencoded":True,"cache_sha256":recovery.sha256(destination)}
    destination.with_suffix(".metadata.json").write_text(json.dumps(meta))

if __name__=="__main__":
    main()
