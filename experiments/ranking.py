"""Top-k extension under saved outer settings, with NLL reproduction checks."""

import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
import ar_mpp.training.cross_validation as lm
import ar_mpp.evaluation.likelihood as diagnostics
import ar_mpp.evaluation.diagnostics as figures
from experiments.behavior import interval as bootstrap

OUT = Path(__file__).resolve().parents[1] / "outputs/ranking"
OLD = ROOT / "outputs"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = (OUT / "run.stdout.log").open("a", encoding="utf-8", buffering=1)
    sys.stderr = (OUT / "run.stderr.log").open("a", encoding="utf-8", buffering=1)
    torch.set_num_threads(2)
    config = json.loads((ROOT / "configs/ar_mpp.json").read_text())
    primary = json.loads((OLD / "cross_validation/nested_results.json").read_text())
    timelines = lm.source.read_timelines(
        ROOT / "LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv",
        lm.source.read_manifest(OLD / "splits/user_split_manifest.csv"),
        timedelta(minutes=config["merge_same_poi_gap_minutes"]),
        include_confirmatory=False,
    )
    intervals, components, counts = lm.build_sequences(
        timelines, config["warmup_completed_stays"]
    )
    matrix = lm.hashed_action_matrix(components, config["action_hash_features"])
    users = np.asarray(sorted({it.user_id for it in intervals}))
    source_data = OLD / "diagnostics/source_data"
    reference = pd.read_csv(source_data / "interval_diagnostics.csv").set_index(
        ["user_id", "interval_end"]
    )
    reference_events = pd.read_csv(source_data / "event_diagnostics.csv").set_index(
        ["user_id", "interval_end"]
    )
    assert len(users) == 781 and len(intervals) == 24268 and len(components) == 43569
    splits = GroupKFold(n_splits=5, shuffle=True, random_state=config["seed"]).split(
        users, groups=users
    )
    checks, all_rows = [], []
    for fold, (tr, te) in enumerate(splits):
        train_users, test_users = set(users[tr]), set(users[te])
        selected = [it for it in intervals if it.user_id in test_users]
        train = lm.build_batch(
            intervals,
            train_users,
            train_users,
            counts,
            matrix,
            components,
            torch.device("cpu"),
        )
        test = lm.build_batch(
            intervals,
            test_users,
            train_users,
            counts,
            matrix,
            components,
            torch.device("cpu"),
        )
        models, check = {}, {"fold": fold, "model_checks": {}}
        for mode, col in [("routine", "routine_nll"), ("learned", "ar_mpp_nll")]:
            settings = primary["folds"][fold][mode]
            cache = OUT / f"fold_{fold}_{mode}.pt"
            model = lm.model_factory(train, mode)
            if cache.exists():
                model.load_state_dict(
                    torch.load(cache, weights_only=True, map_location="cpu")
                )
                origin = str(cache.relative_to(ROOT))
            else:
                model = lm.fit_for_epochs(
                    train,
                    mode,
                    settings["selected_l2"],
                    settings["selected_epochs"],
                    config,
                    config["seed"] + fold,
                )
                origin = "CPU refit using original selected L2, epochs and seed"
            with torch.no_grad():
                losses = model.interval_nll(test)[0].numpy()
            expected = np.asarray(
                [
                    reference.loc[(it.user_id, it.end.isoformat()), col]
                    for it in selected
                ]
            )
            max_error = float(np.abs(losses - expected).max())
            mean = float(
                pd.Series(losses).groupby([it.user_id for it in selected]).mean().mean()
            )
            mean_error = abs(mean - settings["test_mean_user_interval_nll"])
            check["model_checks"][mode] = {
                "source": origin,
                "max_interval_nll_error": max_error,
                "mean_user_nll_error": mean_error,
                "selected_l2": settings["selected_l2"],
                "selected_epochs": settings["selected_epochs"],
            }
            assert max_error < 0.002 and mean_error < 0.0001, check
            torch.save(model.state_dict(), cache)
            models[mode] = diagnostics.parameter_arrays(model, test)
        rows, flat, offsets, observed = [], {"routine": [], "learned": []}, [0], []
        cursor = 0
        for i, it in enumerate(selected):
            if not it.has_event:
                continue
            n = len(it.candidates)
            features = (
                test.candidate_features[cursor : cursor + n].numpy().astype(np.float64)
            )
            cursor += n
            index = next(j for j, c in enumerate(it.candidates) if c.observed)
            row = {
                "user_id": it.user_id,
                "fold": fold,
                "interval_end": it.end.isoformat(),
                "candidate_count": n,
                "named_outcome": it.candidates[index].poi != "__NEW__",
            }
            for mode, p in models.items():
                probs = figures.softmax(features @ p["mark_weights"])
                if mode == "learned":
                    rates = (
                        figures.routine_hazard(
                            it.duration_hours,
                            float(p["routine_mu"][i]),
                            float(p["routine_sigma"]),
                        )
                        * probs
                    )
                    ids = np.asarray(it.active_action_ids, dtype=int)
                    if len(ids):
                        density = p["action_alpha"][ids] * figures.lognormal_pdf_array(
                            np.asarray(it.action_upper_hours),
                            p["action_mu"][ids],
                            float(p["action_sigma"]),
                        )
                        lookup = {c.poi: j for j, c in enumerate(it.candidates)}
                        np.add.at(
                            rates, [lookup[components[k].target] for k in ids], density
                        )
                    probs = rates / rates.sum()
                assert (
                    np.isfinite(probs).all()
                    and np.all(probs >= 0)
                    and abs(probs.sum() - 1) < 1e-8
                )
                rank = 1 + int(np.sum(probs > probs[index]))
                row[mode + "_rank"] = rank
                row[mode + "_top1"] = float(rank <= 1)
                row[mode + "_top5"] = float(rank <= 5)
                row[mode + "_correct_probability"] = float(probs[index])
                flat[mode].extend(probs)
            offsets.append(offsets[-1] + n)
            observed.append(index)
            rows.append(row)
        assert cursor == len(test.candidate_features)
        frame = pd.DataFrame(rows)
        for mode, col in [("routine", "routine_top1"), ("learned", "ar_mpp_top1")]:
            expected = np.asarray(
                [
                    reference_events.loc[(r["user_id"], r["interval_end"]), col]
                    for r in rows
                ]
            )
            check["model_checks"][mode]["top1_event_disagreements"] = int(
                np.sum(expected != frame[mode + "_top1"].to_numpy())
            )
            assert check["model_checks"][mode]["top1_event_disagreements"] == 0, check
        frame.to_csv(OUT / f"fold_{fold}_ranks.csv", index=False)
        np.savez_compressed(
            OUT / f"fold_{fold}_probabilities.npz",
            offsets=offsets,
            observed_index=observed,
            routine_probabilities=np.asarray(flat["routine"]),
            learned_probabilities=np.asarray(flat["learned"]),
        )
        checks.append(check)
        all_rows.extend(rows)
        (OUT / "reproduction_checks.json").write_text(json.dumps(checks, indent=2))
        print(json.dumps(check), flush=True)
    frame = pd.DataFrame(all_rows)
    assert (
        len(frame) == 23489 and not frame.duplicated(["user_id", "interval_end"]).any()
    )
    summaries = []
    for subset, group in [
        ("all_including_NEW", frame),
        ("named_outcome_only", frame[frame.named_outcome]),
    ]:
        record = {
            "subset": subset,
            "events": len(group),
            "users": int(group.user_id.nunique()),
            "fewer_than_five_candidates": int((group.candidate_count < 5).sum()),
            "metrics": {},
        }
        for k in [1, 5]:
            values = group.groupby("user_id")[
                [f"routine_top{k}", f"learned_top{k}"]
            ].mean()
            gain, lo, hi = bootstrap(
                values[f"learned_top{k}"] - values[f"routine_top{k}"],
                config["seed"] + k,
            )
            record["metrics"][f"top{k}"] = {
                "routine": float(values.iloc[:, 0].mean()),
                "ar_mpp": float(values.iloc[:, 1].mean()),
                "gain": gain,
                "gain_ci95": [lo, hi],
            }
        summaries.append(record)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "summaries": summaries,
                "confirmatory_payloads_parsed": 0,
                "definition": "conditional on observed event time; best rank for ties; named-outcome subset retains full candidate space including NEW",
                "reproduction": "CPU refits with the selected outer-fold settings",
                "bootstrap_replicates": 2000,
            },
            indent=2,
        )
    )
    print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
