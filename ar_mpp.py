"""Public entry points for the TBS AR-MPP model and conditional destination scores."""
from pathlib import Path
import csv
import json
import sys
from datetime import timedelta

import numpy as np
import torch
from scipy.special import softmax, log_ndtr

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "study"
sys.path.insert(0, str(STUDY / "analysis"))
import nested_cv as core
import mobility_data as source
from likelihood_diagnostics import parameter_arrays

ARMPP = core.LamppModel
CONFIG = json.loads((STUDY / "experiments/configs/lampp_v1_primary_frozen.json").read_text())
REFERENCE = json.loads((ROOT / "reference/primary.json").read_text())
DATA = ROOT / "LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv"
MANIFEST = STUDY / "experiments/results/v4_p0/user_split_manifest.csv"


def prepare(path=DATA):
    """Bind split labels to the exact benchmark CSV before parsing open histories."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing CSV at {path}. Run python reproduce.py prepare.")
    if source.sha256_path(path) != REFERENCE["input_sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}. Move the file aside and rerun python reproduce.py prepare.")
    labels = (ROOT / "reference/split.txt").read_text().strip()
    groups = dict(d="development", v="validation", c="confirmatory")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        mapping = {row["id"].strip():groups[label] for row,label in
                   zip(csv.DictReader(stream), labels, strict=True)}
    if len(mapping) != len(labels):
        raise ValueError("Duplicate user ID")
    users = source.read_timelines(path, mapping, timedelta(minutes=CONFIG["merge_same_poi_gap_minutes"]),
                                  include_confirmatory=False)
    intervals, actions, counts = core.build_sequences(users, CONFIG["warmup_completed_stays"])
    stats = dict(users=len({x.user_id for x in intervals}), intervals=len(intervals),
                 events=sum(x.has_event for x in intervals), action_components=len(actions))
    if any(v != REFERENCE[k] for k,v in stats.items()):
        raise ValueError(stats)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "split"])
        writer.writerows(mapping.items())
    print(stats, flush=True)
    return intervals, actions, counts


def scores(model, batch, intervals, actions, *, on_rates=None):
    """Yield conditional mark distributions at event times, skipping censored rows."""
    p = parameter_arrays(model, batch)
    features = batch.candidate_features.cpu().numpy().astype(float)
    pos = 0
    for i, row in enumerate(intervals):
        if not row.has_event:
            continue
        names = [c.poi for c in row.candidates]
        prior = softmax(features[pos:pos+len(names)] @ p["mark_weights"])
        pos += len(names)
        t = row.duration_hours
        sd = p["routine_sigma"]
        z = (np.log(t) - p["routine_mu"][i])/sd
        rates = prior * np.exp(-0.5*z*z-log_ndtr(-z))/(t*sd*np.sqrt(2*np.pi))
        if on_rates is not None:
            baseline = dict(zip(names, rates.tolist()))
            contributions = []
        if model.mode == "learned":
            idx = np.asarray(row.active_action_ids, dtype=int)
            age = np.asarray(row.action_upper_hours)
            sd = p["action_sigma"]
            z = (np.log(age)-p["action_mu"][idx])/sd
            additions = p["action_alpha"][idx]*np.exp(-0.5*z*z)/(age*sd*np.sqrt(2*np.pi))
            lookup = {name:j for j,name in enumerate(names)}
            for k, value in zip(idx, additions, strict=True):
                rates[lookup[actions[k].target]] += value
                if on_rates is not None:
                    contributions.append((actions[k].target, float(value)))
        elif model.mode != "routine":
            raise ValueError(model.mode)
        if on_rates is not None:
            on_rates(row, baseline, contributions)
        yield row, names, rates/rates.sum()
    assert pos == len(features)
