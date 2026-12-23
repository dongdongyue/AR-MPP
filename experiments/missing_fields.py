"""Corrected posteriors through unchanged AR-MPP field marginalization."""

import json
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
import ar_mpp.training.cross_validation as lm
import ar_mpp.evaluation.forecasting as secondary
import ar_mpp.missing_fields.marginalization as partial
import ar_mpp.missing_fields.imputation as recovery

RESULTS = Path(__file__).resolve().parents[1] / "outputs"
OUT = RESULTS / "missing_fields"
VARIANTS = (
    "prior",
    "numeric_logistic",
    "structured_hash",
    "tfidf",
    "generic_qwen",
    "jina_v3",
    "qwen3_4b",
)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = (OUT / "run.stdout.log").open("a", encoding="utf8", buffering=1)
    sys.stderr = (OUT / "run.stderr.log").open("a", encoding="utf8", buffering=1)
    torch.set_num_threads(2)
    device = torch.device("cpu")
    config_path = ROOT / "configs/ar_mpp.json"
    config = read(config_path)
    baseline = RESULTS / "field_recovery/recovery_probabilities_non_llm.npz"
    assert (
        read(baseline.with_name("recovery_results_non_llm.json"))["status"]
        == "complete"
    )
    with np.load(baseline, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    posterior_hashes = {str(baseline.relative_to(ROOT)): recovery.sha256(baseline)}
    for model in ["generic_qwen", "jina_v3", "qwen3_4b"]:
        path = RESULTS / f"embedding_heads/{model}_probabilities.npz"
        assert read(path.with_name(f"{model}_results.json"))["status"] == "complete"
        with np.load(path, allow_pickle=False) as z:
            for key in [
                "component_users",
                *[
                    f"{f}__{part}"
                    for f in recovery.FIELDS
                    for part in ["labels", "classes"]
                ],
            ]:
                assert np.array_equal(arrays[key], z[key]), key
            for f in recovery.FIELDS:
                arrays[f"{f}__{model}"] = z[f"{f}__{model}"]
        posterior_hashes[str(path.relative_to(ROOT))] = recovery.sha256(path)
    np.savez_compressed(OUT / "corrected_posteriors.npz", **arrays)
    input_path = (
        ROOT / "LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv"
    )
    manifest = ROOT / "outputs/splits/user_split_manifest.csv"
    timelines = lm.source.read_timelines(
        input_path,
        lm.source.read_manifest(manifest),
        timedelta(minutes=15),
        include_confirmatory=False,
    )
    intervals, components, counts = lm.build_sequences(
        timelines, config["warmup_completed_stays"]
    )
    users = np.asarray(sorted({it.user_id for it in intervals}))
    component_users = np.asarray([c.user_id for c in components])
    assert np.array_equal(component_users, arrays["component_users"])
    matrix = lm.hashed_action_matrix(components, config["action_hash_features"])
    with np.load(OUT / "corrected_posteriors.npz", allow_pickle=False) as z:
        fields = secondary.field_inputs(components, config["action_hash_features"], z)
    for field in recovery.FIELDS:
        for variant in VARIANTS:
            fields[field][variant] = partial.normalise_probability(
                arrays[f"{field}__{variant}"]
            )
    reference = pd.read_csv(
        ROOT / "outputs/diagnostics/source_data/interval_diagnostics.csv"
    ).set_index(["user_id", "interval_end"])
    hashes = {
        str(p.relative_to(ROOT)): recovery.sha256(p)
        for p in [
            Path(__file__),
            config_path,
            input_path,
            manifest,
            Path(lm.__file__),
            Path(partial.__file__),
            Path(secondary.__file__),
        ]
    }
    identity = {
        "posterior_sha256": posterior_hashes,
        "source_sha256": hashes,
        "variant_policy": "all prespecified non-LLM and three paper encoders; no reselection of strongest",
    }
    if (OUT / "identity.json").exists():
        assert read(OUT / "identity.json") == identity
    else:
        recovery.write_json(OUT / "identity.json", identity)
    all_rows = []
    checks = []
    splits = GroupKFold(n_splits=5, shuffle=True, random_state=config["seed"]).split(
        users, groups=users
    )
    for fold, (tr, te) in enumerate(splits):
        csv = OUT / f"fold_{fold}_user_scores.csv"
        checkpath = OUT / f"fold_{fold}_checks.json"
        if csv.exists() and checkpath.exists():
            all_rows.extend(pd.read_csv(csv).to_dict("records"))
            checks.append(read(checkpath))
            continue
        train_users, test_users = set(users[tr]), set(users[te])
        selected = [it for it in intervals if it.user_id in test_users]
        full = lm.build_batch(
            intervals, test_users, train_users, counts, matrix, components, device
        )
        model = lm.model_factory(full, "learned")
        weight = RESULTS / f"ranking/fold_{fold}_learned.pt"
        model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
        with torch.no_grad():
            direct = model.interval_nll(full)[0].numpy()
        expected = np.asarray(
            [
                reference.loc[(it.user_id, it.end.isoformat()), "ar_mpp_nll"]
                for it in selected
            ]
        )
        assert np.max(abs(direct - expected)) < 0.002
        check = {
            "fold": fold,
            "weight_sha256": recovery.sha256(weight),
            "original_nll_max_error": float(np.max(abs(direct - expected))),
            "full_information_marginal_max_errors": {},
        }
        actionmask = np.isin(component_users, list(test_users))
        rows = []
        for field, data in fields.items():
            base = lm.build_batch(
                intervals,
                test_users,
                train_users,
                counts,
                data["base_matrix"],
                data["components"],
                device,
            )
            parameters = secondary.extended_parameters(
                model, data["base_matrix"], data["deltas"]
            )
            labels = np.asarray(data["labels"])
            fractions = np.asarray(
                [
                    secondary.stable_fraction(config["seed"], field, str(c.user_id), i)
                    for i, c in enumerate(components)
                ]
            )
            for rate in secondary.MISSING_RATES:
                mask = actionmask & (fractions < rate)
                probabilities = {
                    "full_information": secondary.mixed_probabilities(
                        labels, None, np.zeros_like(mask), missing_state=True
                    ),
                    "missing_field": secondary.mixed_probabilities(
                        labels, None, mask, missing_state=True
                    ),
                }
                for variant in VARIANTS:
                    probabilities[variant] = secondary.mixed_probabilities(
                        labels, data[variant], mask, missing_state=False
                    )
                if rate == 1.0:
                    probabilities["generic_qwen_hard"] = secondary.mixed_probabilities(
                        labels,
                        data["generic_qwen"],
                        mask,
                        missing_state=False,
                        hard=True,
                    )
                for variant, p in probabilities.items():
                    score, values, _, nll = partial.score_marginal(
                        model, base, p, parameters
                    )
                    assert np.isfinite(nll).all()
                    if variant == "full_information":
                        error = float(np.max(abs(nll - direct)))
                        assert error < 0.002, error
                        check["full_information_marginal_max_errors"][field] = error
                    rows.extend(
                        {
                            "user_id": u,
                            "fold": fold,
                            "field": field,
                            "missing_rate": rate,
                            "variant": variant,
                            "nll": v,
                        }
                        for u, v in values.items()
                    )
                print(
                    json.dumps(
                        {
                            "fold": fold,
                            "field": field,
                            "rate": rate,
                            "masked_actions": int(mask.sum()),
                        }
                    ),
                    flush=True,
                )
        pd.DataFrame(rows).to_csv(csv, index=False)
        recovery.write_json(checkpath, check)
        all_rows.extend(rows)
        checks.append(check)
    frame = pd.DataFrame(all_rows)
    assert not frame.duplicated(["user_id", "field", "missing_rate", "variant"]).any()
    sensitivity = {}
    hard = {}
    for field in recovery.FIELDS:
        rates = []
        for i, rate in enumerate(secondary.MISSING_RATES):
            part = frame[(frame.field == field) & (frame.missing_rate == rate)].pivot(
                index="user_id", columns="variant", values="nll"
            )
            assert len(part) == 781 and part.notna().all().all()
            comparisons = {
                v: lm.paired_bootstrap(
                    part.full_information.to_dict(),
                    part[v].to_dict(),
                    2000,
                    config["seed"] + 8000 + i,
                )
                for v in part.columns
                if v != "full_information"
            }
            rates.append(
                {
                    "missing_rate": rate,
                    "mean_user_joint_nll": part.mean().to_dict(),
                    "comparisons_minus_full": comparisons,
                }
            )
            if rate == 1.0:
                hard[field] = {
                    "mean_user_joint_nll": {
                        "marginal": float(part.generic_qwen.mean()),
                        "argmax": float(part.generic_qwen_hard.mean()),
                    },
                    "marginal_minus_argmax": lm.paired_bootstrap(
                        part.generic_qwen_hard.to_dict(),
                        part.generic_qwen.to_dict(),
                        2000,
                        config["seed"] + 9000 + list(recovery.FIELDS).index(field),
                    ),
                }
        sensitivity[field] = {
            "rates": rates,
            "original_simple_comparator": partial.FIELD_SPECS[field][
                "strongest_non_llm"
            ],
        }
    report = {
        "status": "complete",
        "users": 781,
        "intervals": 24268,
        "events": 23489,
        "action_components": 43569,
        "confirmatory_payloads_parsed": 0,
        "missing_rate_sensitivity": sensitivity,
        "hard_vs_marginal": hard,
        "checks": checks,
        **identity,
    }
    recovery.write_json(OUT / "results.json", report)
    print(json.dumps({"complete": True, "hard_vs_marginal": hard}), flush=True)


if __name__ == "__main__":
    main()
