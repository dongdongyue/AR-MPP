"""Original nested classifiers on corrected frozen text embeddings."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
import ar_mpp.missing_fields.imputation as recovery
import ar_mpp.missing_fields.encode_actions as embedding

OUT = Path(__file__).resolve().parents[1] / "outputs/embedding_heads"
RESULTS = ROOT / "outputs"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["generic_qwen", "jina_v3", "qwen3_4b"],
        action="append",
        required=True,
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    label = "_".join(args.model)
    sys.stdout = (OUT / f"{label}.stdout.log").open("a", encoding="utf8", buffering=1)
    sys.stderr = (OUT / f"{label}.stderr.log").open("a", encoding="utf8", buffering=1)
    config_path = ROOT / "configs/ar_mpp.json"
    config = json.loads(config_path.read_text())
    components, users = recovery.load_components(
        ROOT / "LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv",
        RESULTS / "splits/user_split_manifest.csv",
        config,
    )
    component_users = np.asarray([c.user_id for c in components])
    splits = list(
        GroupKFold(n_splits=5, shuffle=True, random_state=config["seed"]).split(
            users, groups=users
        )
    )
    for model in args.model:
        cache = OUT.parent / (
            "field_recovery/recovery_embeddings/generic.npz"
            if model == "generic_qwen"
            else f"field_embeddings/embeddings/{model}.npz"
        )
        metadata = json.loads(cache.with_suffix(".metadata.json").read_text())
        assert metadata["status"] == "complete" and metadata["all_texts_reencoded"]
        assert metadata["cache_sha256"] == recovery.sha256(cache)
        with np.load(cache, allow_pickle=False) as z:
            lookup = {h: i for i, h in enumerate(z["text_hashes"].astype(str))}
            matrix = z["embeddings"].astype(np.float32)
        arrays = {"component_users": component_users}
        report = {
            "model": model,
            "fields": {},
            "embedding_cache_sha256": metadata["cache_sha256"],
            "config_sha256": recovery.sha256(config_path),
            "script_sha256": recovery.sha256(Path(__file__)),
            "confirmatory_payloads_parsed": 0,
        }
        for field in recovery.FIELDS:
            texts = recovery.masked_texts(components, field)
            features = matrix[[lookup[embedding.text_hash(t)] for t in texts]]
            labels, classes = recovery.field_labels(components, field)
            pred = np.full((len(components), len(classes)), np.nan, np.float32)
            coverage = np.zeros(len(components), int)
            folds = []
            for fold, (tr, te) in enumerate(splits):
                train = np.flatnonzero(np.isin(component_users, users[tr]))
                test = np.flatnonzero(np.isin(component_users, users[te]))
                checkpoint = OUT / f"{model}_{field}_{fold}.npz"
                record_path = checkpoint.with_suffix(".json")
                identity = {
                    "embedding_cache_sha256": metadata["cache_sha256"],
                    "config_sha256": report["config_sha256"],
                    "model": model,
                    "field": field,
                    "fold": fold,
                }
                if checkpoint.exists() and record_path.exists():
                    record = json.loads(record_path.read_text())
                    assert all(record[k] == v for k, v in identity.items())
                    with np.load(checkpoint, allow_pickle=False) as z:
                        assert np.array_equal(z["test_indices"], test)
                        prob = z["probabilities"]
                else:
                    inner = recovery.inner_splits(
                        train,
                        component_users,
                        config["inner_cv_folds"],
                        config["seed"] + fold,
                    )
                    started = time.perf_counter()
                    prob, selection = recovery.fit_dense_nested(
                        features, labels, train, test, inner, config["seed"] + fold
                    )
                    record = {
                        **identity,
                        "selection": selection,
                        "metrics": recovery.metrics(prob, labels[test]),
                        "train_users": len(tr),
                        "test_users": len(te),
                        "seconds": time.perf_counter() - started,
                    }
                    np.savez_compressed(
                        checkpoint, test_indices=test, probabilities=prob
                    )
                    recovery.write_json(record_path, record)
                assert (
                    prob.shape == (len(test), len(classes))
                    and np.isfinite(prob).all()
                    and np.allclose(prob.sum(1), 1, atol=1e-6)
                )
                pred[test] = prob
                coverage[test] += 1
                folds.append(record)
                print(
                    json.dumps(
                        {
                            "model": model,
                            "field": field,
                            "fold": fold,
                            "nll": record["metrics"]["nll"],
                        }
                    ),
                    flush=True,
                )
            assert np.all(coverage == 1) and np.isfinite(pred).all()
            arrays[f"{field}__labels"] = labels
            arrays[f"{field}__classes"] = np.asarray(classes)
            arrays[f"{field}__{model}"] = pred.astype(np.float16)
            report["fields"][field] = {
                "classes": classes,
                "folds": folds,
                "aggregate_metrics": recovery.metrics(pred, labels),
            }
        np.savez_compressed(OUT / f"{model}_probabilities.npz", **arrays)
        report.update(status="complete", users=len(users), actions=len(components))
        recovery.write_json(OUT / f"{model}_results.json", report)
        print(f"COMPLETE {model}", flush=True)


if __name__ == "__main__":
    main()
