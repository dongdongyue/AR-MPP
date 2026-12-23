"""Fit the paper likelihood on synthetic histories. No network or benchmark required."""

import json
from datetime import datetime, timedelta
from pathlib import Path
import sys

import numpy as np
import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ar_mpp import CONFIG, ROOT, core, scores, source


def timeline(uid, case, query, outcome, route=True):
    """Minutes are relative to leaving the final observed place."""

    def at(minutes):
        return datetime(2026, 1, 5, 9) + timedelta(minutes=float(minutes))

    places = case["stays"]
    dest = case["target"]
    if len(places) < 5 or not (
        0 < query and -90 < case["search_minute"] < -30 and case["route_minute"] > 0
    ):
        raise ValueError(
            "Use at least five stays, search in (-90,-30), and positive route/query times."
        )
    stays = [
        source.StayVisit(at(-90 * i - 30), at(-90 * i), place, "")
        for i, place in zip(range(len(places) - 1, -1, -1), places)
    ]
    actions = []
    for kind, key in [("search", "search_minute"), ("route", "route_minute")]:
        if case[key] < query and (
            case.get("include_search", True) if kind == "search" else route
        ):
            actions.append(
                source.ActionEvent(
                    at(case[key]),
                    kind,
                    places[-2 if kind == "search" else -1],
                    "",
                    dest,
                    "",
                    "",
                    "",
                    "",
                    None,
                    None,
                )
            )
    # A sentinel supplies the query time to the event-time evaluator. Its label
    # never enters the fit, the history features or the conditional scores.
    stays.append(source.StayVisit(at(query), at(query + 30), outcome, ""))
    return source.UserTimeline(
        uid, "development", at(query + 45), tuple(stays), tuple(actions)
    )


def simulate(case, minutes, *, mode="learned", on_rates=None):
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    training = dict(
        stays=list("ACACAC"), target="B", search_minute=-50, route_minute=12
    )
    pool = []
    for i in range(36):
        route = i % 3 != 0
        t = int(rng.integers(20, 100))
        outcome = rng.choice(
            ["B", "A", "C"], p=[0.65, 0.2, 0.15] if route else [0.2, 0.5, 0.3]
        )
        pool.append(timeline(str(i), training, t, outcome, route))
    pool += [
        timeline(f"query{i:06d}", case, t, "__unknown__") for i, t in enumerate(minutes)
    ]
    rows, acts, counts = core.build_sequences(pool, CONFIG["warmup_completed_stays"])
    matrix = core.hashed_action_matrix(acts, CONFIG["action_hash_features"])
    train = {x.user_id for x in pool[:36]}
    test = {x.user_id for x in pool[36:]}

    def batch(ids):
        return core.build_batch(
            rows, ids, train, counts, matrix, acts, torch.device("cpu")
        )

    model = core.fit_for_epochs(batch(train), mode, 0.001, 45, CONFIG, 42)
    selected = [r for r in rows if r.user_id in test]
    result = []
    test_batch = batch(test)
    for row, names, prob in scores(
        model, test_batch, selected, acts, on_rates=on_rates
    ):
        if row.outcome_poi == "__unknown__":
            result.append(dict(zip([name.upper() for name in names], prob.tolist())))
    assert len(result) == len(minutes), len(result)
    return result


def comparison(case, minute=40):
    """Score the same hypothetical start time with and without the route query."""
    return [
        ("Routine-MTPP", simulate(case, [minute], mode="routine")[0]),
        (
            "AR-MPP / search only",
            simulate(dict(case, route_minute=minute + 1), [minute])[0],
        ),
        ("AR-MPP / search + route", simulate(case, [minute])[0]),
    ]


def main():
    case = json.loads(
        (
            Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "examples/example.json"
        ).read_text()
    )
    print("Synthetic fit | P(destination given a stay starts at time t)")
    if len(sys.argv) == 1:
        print("08:10 search B | 09:00 leave C | 09:12 check route to B")
        print(f"{'09:40 / model and inputs':<27}{'A':>8}{'B':>8}   Top-1")
        for label, probs in comparison(case):
            print(
                f"{label:<27}{probs['A']:>8.1%}{probs['B']:>8.1%}   {max(probs, key=probs.get)}"
            )

    def display(v):
        if v > 0.9995:
            return ">99.9%"
        return "<0.1%" if v < 0.0005 else f"{v:.1%}"

    times = sorted({1, case["route_minute"], case["query_minute"], 40, 60, 120})
    print("\nAR-MPP | minutes since departure | all available actions")
    for t, p in zip(times, simulate(case, times), strict=True):
        print(
            f"t={t:3} min   " + "   ".join(f"{k}: {display(v)}" for k, v in p.items())
        )


if __name__ == "__main__":
    main()
