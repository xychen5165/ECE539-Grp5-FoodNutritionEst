"""Laptop lookups on the trained features of 021 (development set only; saved features and predictions, no model).

Usage (repository root): python experiments/021-depth-combinations/code/lookups.py

1. Similar-dish lookup (as 019) with each model's own trained features: B11 (013, exported) and B15.
   Per seed: k and sharpness chosen on the training split with each dish's own plate excluded; then
   0.75 x that seed's saved prediction + 0.25 x lookup, compared with the same seed's model (fixed in advance).
2. Ingredients + lookup, for the ingredient models B13 (017) and B16: the model gives the mass; nutrients per gram
   are copied from the most similar training dishes (sum of their nutrients / sum of their mass, so small dishes do
   not dominate). Per-gram values do not depend on portion size, unlike the amounts copied in 019.
   k chosen on training (own plate excluded) using the true training mass, so the choice does not depend on how well
   the model fits its own training photos. Main: model's mass x looked-up nutrients per gram, compared with the same
   model. Sensitivity only: the average of that and the model's own nutrients.
Similarity: cosine of the fused numbers before each model's final layer (128 for B11/B13, 160 for B15/B16).
Outputs: experiments/021-depth-combinations/lookups/<name>/ (per-seed predictions, metrics.json, paired_vs_*.json)
and lookups/summary.json. The test split is never read.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.evaluate import TARGETS, evaluate, load_split, normalized_nutrient_mae, write_predictions
from B_nutrition_estimation.train_ingredient_head import paired_compare
from B_nutrition_estimation.lookup_similar_dishes import (K_CHOICES, MAIN_WEIGHT, SHARPNESS_CHOICES, lookup, unit,
                                                          weighted_lookup)

EXP = ROOT / "experiments"
R021 = EXP / "021-depth-combinations" / "results"
OUT = EXP / "021-depth-combinations" / "lookups"
SEEDS = ["0", "1", "2"]
# name: (feature file pattern, folder with the model's saved development predictions)
SIMILAR = {"B11": (R021 / "exports" / "b11_features_seed{}.npz", EXP / "013-b-clip-vitb16" / "results" / "B11"),
           "B15": (R021 / "B15" / "features_seed{}.npz", R021 / "B15")}
INGREDIENT = {"B13": (R021 / "exports" / "b13_features_seed{}.npz", EXP / "017-b13-composition" / "results" / "B13"),
              "B16": (R021 / "B16" / "features_seed{}.npz", R021 / "B16")}

train_ids, train_groups, y_train = load_split(ROOT / "data" / "splits" / "train.csv")
dev_ids, dev_groups, y_dev = load_split(ROOT / "data" / "splits" / "dev.csv")
train_mean = y_train.mean(axis=0)
groups = np.array(train_groups)
same_plate = groups[:, None] == groups[None, :]


def saved_predictions(folder, seed):
    with open(folder / f"dev_predictions_seed{seed}.csv", encoding="utf-8") as stream:
        rows = {r["dish_id"]: r for r in csv.DictReader(stream)}
    true = np.array([[float(rows[d][f"true_{t}"]) for t in TARGETS] for d in dev_ids])
    assert np.allclose(true, y_dev, atol=1e-3), f"{folder} labels differ from dev.csv"
    return np.array([[float(rows[d][f"pred_{t}"]) for t in TARGETS] for d in dev_ids])


def similarities(pattern, seed, saved):
    npz = np.load(str(pattern).format(seed))
    row_of = {d: i for i, d in enumerate(npz["dish_ids"])}
    # The exported predictions must match the saved ones (same model, same photos).
    gap = np.abs(npz["prediction"][[row_of[d] for d in dev_ids]] - saved).max()
    assert gap < 0.05, f"{pattern} seed {seed}: exported predictions differ from saved ones by {gap}"
    fused = unit(npz["fused"].astype(np.float64))
    x_train, x_dev = fused[[row_of[d] for d in train_ids]], fused[[row_of[d] for d in dev_ids]]
    sim_train = x_train @ x_train.T
    sim_train[same_plate] = -np.inf
    return sim_train, x_dev @ x_train.T, float(gap)


def per_gram_lookup(similarity, k, mass):
    """Nutrients per gram of the k most similar training dishes (sum / sum), times the given mass."""
    top = np.argsort(-similarity, axis=1)[:, :k]
    per_gram = y_train[top, 1:].sum(axis=1) / y_train[top, 0].sum(axis=1, keepdims=True)
    return np.column_stack([mass, mass[:, None] * per_gram])


def save(name, preds, reference, role):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    for s in SEEDS:
        write_predictions(out / f"dev_predictions_seed{s}.csv", dev_ids, dev_groups, y_dev, preds[s])
        per_seed[s] = {"dev": evaluate(y_dev, preds[s], dev_groups, train_mean)}
    (out / "metrics.json").write_text(json.dumps(
        {"name": name, "role": role, "train_mean": {t: float(v) for t, v in zip(TARGETS, train_mean)},
         "per_seed": per_seed}, indent=2) + "\n", encoding="utf-8")
    ref_name, ref_dir = reference
    paired = paired_compare(out, ref_dir)
    (out / f"paired_vs_{ref_name}.json").write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")
    scores = [per_seed[s]["dev"]["normalized_nutrient_mae"] for s in SEEDS]
    return {"role": role, "per_seed": dict(zip(SEEDS, scores)), "mean": round(float(np.mean(scores)), 4),
            f"paired_vs_{ref_name}": paired}


summary = {"similar_dish_lookup": {}, "ingredients_plus_lookup": {}}

for model, (pattern, folder) in SIMILAR.items():
    entry = {"choices": {}}
    blend, blend_w = {}, {}
    for s in SEEDS:
        saved = saved_predictions(folder, s)
        sim_train, sim_dev, gap = similarities(pattern, s, saved)
        k_scores = {k: round(normalized_nutrient_mae(y_train, lookup(sim_train, y_train, k)[0], train_mean), 4)
                    for k in K_CHOICES}
        h_scores = {h: round(normalized_nutrient_mae(y_train, weighted_lookup(sim_train, y_train, h)[0],
                                                     train_mean), 4) for h in SHARPNESS_CHOICES}
        k, h = min(k_scores, key=k_scores.get), min(h_scores, key=h_scores.get)
        top_k, weighted = lookup(sim_dev, y_train, k)[0], weighted_lookup(sim_dev, y_train, h)[0]
        blend[s] = (1 - MAIN_WEIGHT) * saved + MAIN_WEIGHT * top_k
        blend_w[s] = (1 - MAIN_WEIGHT) * saved + MAIN_WEIGHT * weighted
        entry["choices"][s] = {"export_gap": round(gap, 5), "k": k, "k_training_scores": k_scores,
                               "sharpness": h, "sharpness_training_scores": h_scores,
                               "model_alone_dev": round(normalized_nutrient_mae(y_dev, saved, train_mean), 4),
                               "top_k_alone_dev": round(normalized_nutrient_mae(y_dev, top_k, train_mean), 4),
                               "weighted_alone_dev": round(normalized_nutrient_mae(y_dev, weighted, train_mean), 4)}
    entry["blend_top_k_0.25"] = save(f"{model}-lookup-blend", blend, (model, folder), "main (fixed in advance)")
    entry["blend_weighted_0.25"] = save(f"{model}-weighted-lookup-blend", blend_w, (model, folder), "main (fixed in advance)")
    summary["similar_dish_lookup"][model] = entry

for model, (pattern, folder) in INGREDIENT.items():
    entry = {"choices": {}}
    main, half = {}, {}
    for s in SEEDS:
        saved = saved_predictions(folder, s)
        sim_train, sim_dev, gap = similarities(pattern, s, saved)
        k_scores = {k: round(normalized_nutrient_mae(y_train, per_gram_lookup(sim_train, k, y_train[:, 0]),
                                                     train_mean), 4) for k in K_CHOICES}
        k = min(k_scores, key=k_scores.get)
        main[s] = per_gram_lookup(sim_dev, k, saved[:, 0])
        half[s] = (main[s] + saved) / 2
        entry["choices"][s] = {"export_gap": round(gap, 5), "k": k,
                               "k_training_scores_with_true_mass": k_scores,
                               "model_alone_dev": round(normalized_nutrient_mae(y_dev, saved, train_mean), 4),
                               "true_mass_x_lookup_dev": round(normalized_nutrient_mae(
                                   y_dev, per_gram_lookup(sim_dev, k, y_dev[:, 0]), train_mean), 4)}
    entry["mass_x_lookup"] = save(f"{model}-mass-x-lookup", main, (model, folder), "main (fixed in advance)")
    entry["half_and_half"] = save(f"{model}-mass-x-lookup-half", half, (model, folder), "sensitivity only")
    summary["ingredients_plus_lookup"][model] = entry

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=1))
