"""Pile-plate checks and model averages for 021 (development set only, saved predictions, no model).

Usage (repository root): python experiments/021-depth-combinations/code/pile_metrics.py
Per run: 3-seed mean score, score of the 3 seeds averaged, error on photos of 400 g or more, predicted-vs-true
mass slope, and the share of error shared within plates (same definitions as 018's plate_error_analysis.py).
Averages of runs combine all their seeds' predictions with equal weight.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.evaluate import TARGETS, load_split, normalized_nutrient_mae

EXP = ROOT / "experiments"
RUNS = {
    "B11": EXP / "013-b-clip-vitb16" / "results" / "B11",
    "B13": EXP / "017-b13-composition" / "results" / "B13",
    "B15": EXP / "021-depth-combinations" / "results" / "B15",
    "B16": EXP / "021-depth-combinations" / "results" / "B16",
    "B17": EXP / "021-depth-combinations" / "results" / "B17",
}
AVERAGES = {"B11 + B13": ["B11", "B13"], "B15 + B16": ["B15", "B16"]}

ids, groups, y = load_split(ROOT / "data" / "splits" / "dev.csv")
train_mean = load_split(ROOT / "data" / "splits" / "train.csv")[2].mean(0)


def seed_predictions(folder):
    out = []
    for s in "012":
        with open(folder / f"dev_predictions_seed{s}.csv", encoding="utf-8") as stream:
            rows = {r["dish_id"]: r for r in csv.DictReader(stream)}
        out.append(np.array([[float(rows[d][f"pred_{t}"]) for t in TARGETS] for d in ids]))
    return out


plates = defaultdict(list)
for i, g in enumerate(groups):
    plates[g].append(i)
multi = [m for m in plates.values() if len(m) > 1]
rows_multi = np.concatenate(multi)
plate_of = np.concatenate([[k] * len(m) for k, m in enumerate(multi)])
big = y[:, 0] >= 400


def describe(seeds):
    pred = np.mean(seeds, axis=0)
    signed = (pred - y) / train_mean
    shared = []
    for k in range(1, 5):
        e = signed[rows_multi, k]
        s = (np.bincount(plate_of, e) / np.bincount(plate_of))[plate_of]
        shared.append(100 * np.var(s) / np.var(e))
    return {
        "seed_scores": [round(normalized_nutrient_mae(y, p, train_mean), 4) for p in seeds],
        "seed_mean": round(float(np.mean([normalized_nutrient_mae(y, p, train_mean) for p in seeds])), 4),
        "seeds_averaged": round(normalized_nutrient_mae(y, pred, train_mean), 4),
        "error_400g_plus": round(normalized_nutrient_mae(y[big], pred[big], train_mean), 4),
        "error_under_400g": round(normalized_nutrient_mae(y[~big], pred[~big], train_mean), 4),
        "mass_slope": round(float(np.polyfit(y[:, 0], pred[:, 0], 1)[0]), 3),
        "shared_within_plate_pct": [round(v, 1) for v in shared],
    }


preds = {name: seed_predictions(folder) for name, folder in RUNS.items()}
report = {"photos_400g_plus": int(big.sum()), "photos": len(ids)}
for name in RUNS:
    report[name] = describe(preds[name])
for name, parts in AVERAGES.items():
    report[name] = describe([p for part in parts for p in preds[part]])
    report[name]["seed_scores"] = None
    report[name]["seed_mean"] = None
print(json.dumps(report, indent=1))
