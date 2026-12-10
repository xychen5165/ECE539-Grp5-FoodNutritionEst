"""Predict a dish's nutrients from the most similar training photos, alone and blended with 013 (B11).

Usage:
    python B_nutrition_estimation/lookup_similar_dishes.py
    python B_nutrition_estimation/train_ingredient_head.py --compare <run A> <run B>   # paired comparison

Idea: the photos come from one cafeteria, so the same meals repeat. Instead of predicting the nutrients, find the
training photos that look most like the new photo and use their known labels.

Method (all choices fixed before looking at development results):
- Features: frozen CLIP ViT-B/32 features of the original photo (experiment 002), unit length; similarity is the
  cosine (dot product).
- Lookup prediction: the average label of the k most similar training dishes.
- k is chosen on the training split only: each training dish looks up the other training dishes, excluding every
  photo of its own plate (they would be near-duplicates), for k in 1, 3, 5, 10, 20, 40; the k with the lowest
  normalized nutrient error is used. Development dishes look up all training dishes (no plate is shared).
- Blend with 013: (1 - w) x 013's prediction + w x lookup prediction, per seed of 013's saved development
  predictions. Main setting w = 0.25, fixed in advance; w = 0.1, 0.5 and 1.0 are reported as a sensitivity check
  only (chosen after seeing development results would be optimistic).

Outputs in experiments/019-similar-dish-lookup/: lookup/ (dev predictions and metrics), blend-w<w>/ (per seed, same
format as other runs, so --compare works against 013's results), summary.json, examples.csv. The test split is
never read.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import TARGETS, evaluate, load_split, normalized_nutrient_mae, write_predictions
from B_nutrition_estimation.train_ingredient_head import paired_compare

SPLITS = REPO_ROOT / "data" / "splits"
FEATURES = REPO_ROOT.parent / "data" / "nutrition5k" / "features" / "clip_vitb32_original.npz"
B11 = REPO_ROOT / "experiments" / "013-b-clip-vitb16" / "results" / "B11"
OUT = REPO_ROOT / "experiments" / "019-similar-dish-lookup"
K_CHOICES = [1, 3, 5, 10, 20, 40]
# Weighted version: every training photo counts, weight = softmax(similarity / sharpness) (d2l.ai 11.2,
# attention pooling by similarity). Smaller sharpness values let the most similar photos dominate.
SHARPNESS_CHOICES = [0.005, 0.01, 0.02, 0.03, 0.05, 0.1]
MAIN_WEIGHT = 0.25
SENSITIVITY_WEIGHTS = [0.1, 0.5, 1.0]


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def lookup(similarity, y_train, k):
    """Average label of the k most similar training dishes (rows of similarity = queries)."""
    top = np.argsort(-similarity, axis=1)[:, :k]
    return y_train[top].mean(axis=1), top


def weighted_lookup(similarity, y_train, sharpness):
    """Weighted average of all training labels; more similar photos get more weight."""
    logits = similarity / sharpness
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)                       # excluded photos (similarity -inf) get weight 0
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ y_train, weights


def read_predictions(path):
    with open(path, encoding="utf-8") as stream:
        rows = {r["dish_id"]: r for r in csv.DictReader(stream)}
    return rows


def adaptive_lookup(features_dir):
    """The same lookup using B11's own trained features (export_b11_features.py), one B11 model per seed.

    For each seed: k (top-k) and sharpness (all photos weighted) are chosen on the training split with each dish's
    own plate excluded, exactly as for the frozen features; then 0.75 x that seed's B11 prediction + 0.25 x lookup
    is compared with the same seed's B11 prediction. Caution: B11 was trained on the training photos, so similarity
    among training photos may look tighter than for new photos; the choices made on training may be slightly off.
    """
    train_ids, train_groups, y_train = load_split(SPLITS / "train.csv")
    dev_ids, dev_groups, y_dev = load_split(SPLITS / "dev.csv")
    train_mean = y_train.mean(axis=0)
    groups = np.array(train_groups)
    b11_metrics = json.loads((B11 / "metrics.json").read_text(encoding="utf-8"))
    seeds = sorted(b11_metrics["per_seed"])
    out_root = OUT / "adaptive"
    preds = {"top-k": {}, "weighted": {}}
    summary = {"features": str(features_dir), "per_seed": {}}
    for s in seeds:
        npz = np.load(Path(features_dir) / f"b11_features_seed{s}.npz")
        row_of = {d: i for i, d in enumerate(npz["dish_ids"])}
        fused = unit(npz["fused"].astype(np.float64))
        x_train = fused[[row_of[d] for d in train_ids]]
        x_dev = fused[[row_of[d] for d in dev_ids]]
        sim_train = x_train @ x_train.T
        sim_train[groups[:, None] == groups[None, :]] = -np.inf
        k_scores = {k: round(normalized_nutrient_mae(y_train, lookup(sim_train, y_train, k)[0], train_mean), 4)
                    for k in K_CHOICES}
        sharp_scores = {h: round(normalized_nutrient_mae(y_train, weighted_lookup(sim_train, y_train, h)[0],
                                                         train_mean), 4) for h in SHARPNESS_CHOICES}
        k, sharpness = min(k_scores, key=k_scores.get), min(sharp_scores, key=sharp_scores.get)
        sim_dev = x_dev @ x_train.T
        preds["top-k"][s] = lookup(sim_dev, y_train, k)[0]
        preds["weighted"][s] = weighted_lookup(sim_dev, y_train, sharpness)[0]
        summary["per_seed"][s] = {
            "k": k, "k_training_scores": k_scores, "sharpness": sharpness, "sharpness_training_scores": sharp_scores,
            "top_k_alone_dev": round(normalized_nutrient_mae(y_dev, preds["top-k"][s], train_mean), 4),
            "weighted_alone_dev": round(normalized_nutrient_mae(y_dev, preds["weighted"][s], train_mean), 4)}
    for method in ("top-k", "weighted"):
        for w in [MAIN_WEIGHT] + SENSITIVITY_WEIGHTS:
            out = out_root / f"{method}-blend-w{w}"
            out.mkdir(parents=True, exist_ok=True)
            per_seed = {}
            for s in seeds:
                rows = read_predictions(B11 / f"dev_predictions_seed{s}.csv")
                b11 = np.array([[float(rows[d][f"pred_{t}"]) for t in TARGETS] for d in dev_ids])
                pred = (1 - w) * b11 + w * preds[method][s]
                write_predictions(out / f"dev_predictions_seed{s}.csv", dev_ids, dev_groups, y_dev, pred)
                per_seed[s] = {"dev": evaluate(y_dev, pred, dev_groups, train_mean)}
            (out / "metrics.json").write_text(json.dumps(
                {"lookup": method, "lookup_weight": w, "features": "B11 trained features (same seed)",
                 "train_mean": {t: float(v) for t, v in zip(TARGETS, train_mean)}, "per_seed": per_seed},
                indent=2) + "\n")
            paired = paired_compare(out, B11)
            (out / "paired_vs_B11.json").write_text(json.dumps(paired, indent=2) + "\n")
            scores = [per_seed[s]["dev"]["normalized_nutrient_mae"] for s in seeds]
            summary[f"{method}-blend-w{w}"] = {
                "role": "main (fixed in advance)" if w == MAIN_WEIGHT else "sensitivity only",
                "per_seed": dict(zip(seeds, scores)), "mean": round(float(np.mean(scores)), 4),
                "paired_vs_B11": paired}
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--b11-features":
        adaptive_lookup(sys.argv[2])
        return
    npz = np.load(FEATURES)
    row_of = {d: i for i, d in enumerate(npz["dish_ids"])}
    features = unit(npz["features"].astype(np.float64))
    train_ids, train_groups, y_train = load_split(SPLITS / "train.csv")
    dev_ids, dev_groups, y_dev = load_split(SPLITS / "dev.csv")
    x_train = features[[row_of[d] for d in train_ids]]
    x_dev = features[[row_of[d] for d in dev_ids]]
    train_mean = y_train.mean(axis=0)

    # 1. Choose k on the training split, excluding each dish's own plate.
    sim_train = x_train @ x_train.T
    groups = np.array(train_groups)
    sim_train[groups[:, None] == groups[None, :]] = -np.inf
    k_scores = {k: round(normalized_nutrient_mae(y_train, lookup(sim_train, y_train, k)[0], train_mean), 4)
                for k in K_CHOICES}
    k = min(k_scores, key=k_scores.get)
    print("training (own plate excluded):", k_scores, "-> k =", k, flush=True)

    # 2. Lookup alone on the development split.
    pred_lookup, top = lookup(x_dev @ x_train.T, y_train, k)
    (OUT / "lookup").mkdir(parents=True, exist_ok=True)
    write_predictions(OUT / "lookup" / "dev_predictions.csv", dev_ids, dev_groups, y_dev, pred_lookup)
    lookup_dev = evaluate(y_dev, pred_lookup, dev_groups, train_mean)
    (OUT / "lookup" / "metrics.json").write_text(json.dumps(
        {"k": k, "train_mean": {t: float(v) for t, v in zip(TARGETS, train_mean)}, "dev": lookup_dev}, indent=2) + "\n")

    # 2b. Weighted version: all training photos count. Sharpness chosen on training (own plate excluded).
    sharp_scores = {s: round(normalized_nutrient_mae(y_train, weighted_lookup(sim_train, y_train, s)[0], train_mean), 4)
                    for s in SHARPNESS_CHOICES}
    sharpness = min(sharp_scores, key=sharp_scores.get)
    print("weighted, training (own plate excluded):", sharp_scores, "-> sharpness =", sharpness, flush=True)
    pred_weighted, weights = weighted_lookup(x_dev @ x_train.T, y_train, sharpness)
    photos_that_matter = 1.0 / (weights ** 2).sum(axis=1)  # how many photos effectively share the weight
    (OUT / "weighted").mkdir(parents=True, exist_ok=True)
    write_predictions(OUT / "weighted" / "dev_predictions.csv", dev_ids, dev_groups, y_dev, pred_weighted)
    weighted_dev = evaluate(y_dev, pred_weighted, dev_groups, train_mean)
    (OUT / "weighted" / "metrics.json").write_text(json.dumps(
        {"sharpness": sharpness, "train_mean": {t: float(v) for t, v in zip(TARGETS, train_mean)},
         "dev": weighted_dev}, indent=2) + "\n")

    # Examples: every 50th development dish and the ids of its most similar training photos.
    with open(OUT / "examples.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["dev_dish_id", "true_energy_kcal", "lookup_energy_kcal", "most_similar_training_dish_ids"])
        for i in range(0, len(dev_ids), 50):
            writer.writerow([dev_ids[i], round(y_dev[i, 1], 1), round(pred_lookup[i, 1], 1),
                             " ".join(train_ids[j] for j in top[i])])

    # 3. Blend with 013's saved development predictions, per seed.
    b11_metrics = json.loads((B11 / "metrics.json").read_text(encoding="utf-8"))
    seeds = sorted(b11_metrics["per_seed"])
    b11_pred = {}
    for s in seeds:
        rows = read_predictions(B11 / f"dev_predictions_seed{s}.csv")
        b11_pred[s] = np.array([[float(rows[d][f"pred_{t}"]) for t in TARGETS] for d in dev_ids])
        assert np.allclose(np.array([[float(rows[d][f"true_{t}"]) for t in TARGETS] for d in dev_ids]), y_dev,
                           atol=1e-3), "013 labels differ from dev.csv"
    summary = {"k": k, "k_training_scores": k_scores,
               "lookup_alone_dev": lookup_dev["normalized_nutrient_mae"],
               "lookup_alone_dev_95ci": lookup_dev["normalized_nutrient_mae_95ci"],
               "lookup_alone_mae": lookup_dev["mae"],
               "weighted_sharpness": sharpness, "weighted_training_scores": sharp_scores,
               "weighted_alone_dev": weighted_dev["normalized_nutrient_mae"],
               "weighted_alone_dev_95ci": weighted_dev["normalized_nutrient_mae_95ci"],
               "weighted_alone_mae": weighted_dev["mae"],
               "weighted_photos_that_matter_median": round(float(np.median(photos_that_matter)), 1),
               "b11": {}, "blends": {}}
    for s in seeds:
        summary["b11"][s] = round(normalized_nutrient_mae(y_dev, b11_pred[s], train_mean), 4)
    for prefix, pred_lookup in (("blend", pred_lookup), ("weighted-blend", pred_weighted)):
      for w in [MAIN_WEIGHT] + SENSITIVITY_WEIGHTS:
        name = f"{prefix}-w{w}"
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        per_seed = {}
        for s in seeds:
            pred = (1 - w) * b11_pred[s] + w * pred_lookup
            write_predictions(out / f"dev_predictions_seed{s}.csv", dev_ids, dev_groups, y_dev, pred)
            per_seed[s] = {"dev": evaluate(y_dev, pred, dev_groups, train_mean)}
        (out / "metrics.json").write_text(json.dumps(
            {"lookup_weight": w, "lookup": "top-k" if prefix == "blend" else "all photos, weighted",
             "k": k, "sharpness": sharpness, "train_mean": {t: float(v) for t, v in zip(TARGETS, train_mean)},
             "per_seed": per_seed}, indent=2) + "\n")
        paired = paired_compare(out, B11)
        (out / "paired_vs_B11.json").write_text(json.dumps(paired, indent=2) + "\n")
        scores = [per_seed[s]["dev"]["normalized_nutrient_mae"] for s in seeds]
        summary["blends"][name] = {"role": "main (fixed in advance)" if w == MAIN_WEIGHT else "sensitivity only",
                                   "per_seed": dict(zip(seeds, scores)),
                                   "mean": round(float(np.mean(scores)), 4), "paired_vs_B11": paired}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
