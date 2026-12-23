"""Descriptive heterogeneity from saved outer-fold predictions; no fitting.

User-cluster bootstrap intervals
are pointwise and descriptive. Positive gains favor AR-MPP.
"""

import hashlib
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/diagnostics/source_data"
OUT = Path(__file__).resolve().parents[1] / "outputs/behavior"
SEED = 20260727
REPLICATES = 2000


def observation_days(user_ids):
    import ar_mpp.data.preprocessing as source

    config = json.loads((ROOT / "configs/ar_mpp.json").read_text())
    manifest = source.read_manifest(ROOT / "outputs/splits/user_split_manifest.csv")
    timelines = source.read_timelines(
        ROOT / "LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv",
        manifest,
        timedelta(minutes=config["merge_same_poi_gap_minutes"]),
        include_confirmatory=False,
    )
    spans = {
        t.user_id: (
            t.current_time - t.stays[config["warmup_completed_stays"] - 1].start
        ).total_seconds()
        / 86400
        for t in timelines
        if t.user_id in user_ids
    }
    result = pd.Series(spans).reindex(user_ids)
    assert result.notna().all() and (result > 0).all()
    return result


def interval(values, seed):
    values = np.asarray(values, dtype=float)
    assert len(values) and np.isfinite(values).all()
    if len(values) < 2:
        return float(values.mean()), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.asarray(
        [
            rng.choice(values, len(values), replace=True).mean()
            for _ in range(REPLICATES)
        ]
    )
    return float(values.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()


def summarize(groups, metrics):
    rows = []
    for g, (name, frame) in enumerate(groups):
        row = {"group": name, "events": len(frame), "users": frame.user_id.nunique()}
        for j, metric in enumerate(metrics):
            per_user = frame.groupby("user_id")[metric].mean().dropna()
            row[metric + "_users"] = len(per_user)
            mean, low, high = interval(per_user, SEED + 100 * g + j)
            row.update(
                {metric: mean, metric + "_ci_lower": low, metric + "_ci_upper": high}
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    actions = pd.read_csv(SOURCE / "action_realisation_records.csv")
    events = pd.read_csv(SOURCE / "event_diagnostics.csv")
    users = pd.read_csv(SOURCE / "user_gain.csv").set_index("user_id")
    assert len(actions) == 43569 and len(events) == 23489 and len(users) == 781
    assert not users.index.duplicated().any()
    users["actions"] = (
        actions.groupby("user_id").size().reindex(users.index, fill_value=0)
    )
    users["observation_days"] = observation_days(users.index)
    users["actions_per_observed_day"] = users.actions / users.observation_days
    edges = users.actions.quantile([0.25, 0.5, 0.75]).to_numpy()
    assert len(np.unique(edges)) == 3, (
        "Report collapsed tied quantiles explicitly before proceeding"
    )
    labels = ["Q1", "Q2", "Q3", "Q4"]
    users["activity_group"] = pd.cut(
        users.actions, [-np.inf, *edges, np.inf], labels=labels, right=True
    )
    assert users.activity_group.notna().all()
    assert abs(users.joint_gain.mean() - 0.5098462615468059) < 1e-6
    top1 = events.groupby("user_id").top1_gain.mean()
    users["top1_gain"] = top1.reindex(users.index)
    activity = []
    for i, label in enumerate(labels):
        group = users[users.activity_group == label]
        row = {
            "group": label,
            "users": len(group),
            "actions_min": int(group.actions.min()),
            "actions_max": int(group.actions.max()),
            "intervals": int(group.intervals.sum()),
            "events": int(events.user_id.isin(group.index).sum()),
        }
        row.update(
            {
                "observation_days_" + key: float(value)
                for key, value in zip(
                    ["q25", "median", "q75"],
                    group.observation_days.quantile([0.25, 0.5, 0.75]),
                )
            }
        )
        for j, metric in enumerate(
            ["joint_gain", "time_gain", "place_gain", "top1_gain"]
        ):
            mean, low, high = interval(group[metric].dropna(), SEED + i * 100 + j)
            row.update(
                {metric: mean, metric + "_ci_lower": low, metric + "_ci_upper": high}
            )
        activity.append(row)
    activity = pd.DataFrame(activity)
    assert activity.users.sum() == 781 and activity.events.sum() == 23489
    assert activity.intervals.sum() == 24268

    rate_edges = users.actions_per_observed_day.quantile([0.25, 0.5, 0.75]).to_numpy()
    assert len(np.unique(rate_edges)) == 3
    users["rate_group"] = pd.cut(
        users.actions_per_observed_day, [-np.inf, *rate_edges, np.inf], labels=labels
    )
    rate_rows = summarize(
        users.reset_index().groupby("rate_group", observed=True),
        ["joint_gain", "top1_gain"],
    )
    rate_rows = rate_rows.rename(columns={"events": "user_records"})
    for i, row in rate_rows.iterrows():
        group = users[users.rate_group == row["group"]]
        rate_rows.loc[i, "events"] = int(events.user_id.isin(group.index).sum())
        for key, value in zip(
            ["q25", "median", "q75"], group.observation_days.quantile([0.25, 0.5, 0.75])
        ):
            rate_rows.loc[i, "observation_days_" + key] = value

    def type_group(value):
        types = set(str(value).split("|")) if pd.notna(value) and str(value) else set()
        return (
            "no matching action"
            if not types
            else next(iter(types))
            if len(types) == 1
            else "mixed types"
        )

    events["matching_type_group"] = events.matching_types.map(type_group)
    assert set(events.matching_type_group) <= set(actions.action_type) | {
        "no matching action",
        "mixed types",
    }
    metric_names = ["joint_gain", "place_gain", "top1_gain"]
    type_rows = summarize(
        events.groupby("matching_type_group", sort=True), metric_names
    )
    support_rows = summarize(events.groupby("support_group", sort=True), metric_names)
    assert type_rows.events.sum() == support_rows.events.sum() == 23489
    OUT.mkdir(parents=True, exist_ok=True)
    activity.to_csv(OUT / "activity_quartiles.csv", index=False)
    type_rows.to_csv(OUT / "matching_action_type.csv", index=False)
    support_rows.to_csv(OUT / "destination_support.csv", index=False)
    users.reset_index().to_csv(OUT / "user_activity_and_gain.csv", index=False)
    rate_rows.to_csv(OUT / "activity_rate_quartiles.csv", index=False)
    metadata = {
        "status": "complete",
        "analysis": "saved outer-fold descriptive heterogeneity",
        "seed": SEED,
        "bootstrap_replicates": REPLICATES,
        "intervals": "pointwise 95% percentiles; resample users within each displayed group",
        "activity_quartiles": edges.tolist(),
        "activity_measure": "retained action count per eligible timeline, not daily rate",
        "observation_span": "calendar days from fifth completed stay start through observed current_time; same bounds as retained action introduction; includes stay time",
        "rate_quartiles_actions_per_observed_day": rate_edges.tolist(),
        "rate_sensitivity": "retained target-linked actions divided by this observed calendar span; not all platform actions or a population daily rate",
        "activity_nll": "mean interval gain within each user, including censoring, then across users",
        "type_and_support_nll": "observed-event loss gain within each contributing user, then across users; excludes censoring",
        "top1_gain": "conditional-on-event-time mark Top-1 difference; includes NEW; proportion units",
        "type_rule": "unique set of active types targeting the observed mark; mixed/no matching kept separate; one row per event",
        "caveats": [
            "descriptive, not causal",
            "users can contribute to multiple type/support groups",
            "count differences may reflect different observation spans",
            "no multiplicity-adjusted significance claims",
            "no bootstrap interval when fewer than two users; very small groups remain exploratory",
        ],
        "source_sha256": {
            name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest()
            for name in [
                "user_gain.csv",
                "event_diagnostics.csv",
                "action_realisation_records.csv",
            ]
        },
    }
    (OUT / "analysis.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        activity[
            [
                "group",
                "users",
                "actions_min",
                "actions_max",
                "joint_gain",
                "joint_gain_ci_lower",
                "joint_gain_ci_upper",
                "top1_gain",
            ]
        ].to_string(index=False)
    )
    print(
        type_rows[
            [
                "group",
                "events",
                "users",
                "place_gain",
                "place_gain_ci_lower",
                "place_gain_ci_upper",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
