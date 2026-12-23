"""Refit both primary models on the paper's five folds using frozen tuning decisions."""

import json
from collections import defaultdict
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from ar_mpp import CONFIG, REFERENCE, ROOT, core, prepare, scores


def main():
    torch.set_num_threads(3)
    rows, acts, counts = prepare()
    matrix = core.hashed_action_matrix(acts, CONFIG["action_hash_features"])
    users = np.array(sorted({r.user_id for r in rows}))
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=CONFIG["seed"])
    report = {}
    for fold, (tr, te) in enumerate(cv.split(users, groups=users)):
        train, test = set(users[tr]), set(users[te])
        assert not train & test
        a, b = [
            core.build_batch(
                rows, group, train, counts, matrix, acts, torch.device("cpu")
            )
            for group in (train, test)
        ]
        selected = [r for r in rows if r.user_id in test]
        for mode in ("routine", "learned"):
            hp = REFERENCE["folds"][fold][mode]
            model = core.fit_for_epochs(
                a,
                mode,
                hp["selected_l2"],
                hp["selected_epochs"],
                CONFIG,
                CONFIG["seed"] + fold,
            )
            _, nll, _ = core.user_mean_nll(model, b)
            acc = defaultdict(list)
            for row, names, probs in scores(model, b, selected, acts):
                truth = next(j for j, c in enumerate(row.candidates) if c.observed)
                acc[row.user_id].append(float(probs[truth] >= probs.max()))
            print(
                fold,
                mode,
                np.mean(list(nll.values())),
                hp["test_mean_user_interval_nll"],
                flush=True,
            )
            report.setdefault(mode, {}).update(
                {
                    u: (float(x), np.mean(acc[u]) if acc[u] else None)
                    for u, x in nll.items()
                }
            )
    metrics = {}
    for mode, userscores in report.items():
        assert len(userscores) == 781
        metrics[mode] = dict(
            nll=float(np.mean([x for x, y in userscores.values()])),
            top1=float(np.mean([y for x, y in userscores.values() if y is not None])),
        )
    metrics["gain"] = metrics["routine"]["nll"] - metrics["learned"]["nll"]
    out = ROOT / "outputs/refit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(metrics)
    assert (
        abs(metrics["gain"] + REFERENCE["paired_user_bootstrap"]["mean_difference"])
        < 0.001
    )
    for mode, expected in [("routine", 0.3602), ("learned", 0.4513)]:
        assert abs(metrics[mode]["top1"] - expected) < 0.001


if __name__ == "__main__":
    main()
