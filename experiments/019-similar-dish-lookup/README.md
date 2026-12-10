# 019 - Predicting from the most similar training photos (lookup)

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: Completed (development set), no gain. The lookup with B11's and B15's trained features was run in [021](../021-depth-combinations/README.md#lookups-on-the-trained-features-laptop-no-training), also no gain.

**Result:** looking up the most similar training photos and averaging their labels scores **0.419** on its own, much better than the median guess (0.737) but worse than a trained network on the same features (0.355). Blending it into 013 (B11) does **not** lower the error: 25% lookup gives 0.2847 against 0.2778 (worse in two of three seeds).

## Question

The photos come from one cafeteria, so meals repeat. Instead of predicting nutrients, can we find training photos of the same kind of meal and use their known labels, alone or mixed into 013's prediction? (A cheap version of "compare the photo with plates whose contents are known", without generating images.)

## Method

All choices were fixed before looking at development results.

- **Features:** frozen CLIP ViT-B/32 features of the original photo (experiment 002); similarity = cosine.
- **Lookup prediction:** average label of the k most similar training dishes.
- **k chosen on training only:** each training dish looks up the other training dishes, excluding every photo of its own plate (near-duplicates). k = 1, 3, 5, 10, 20, 40 gave 0.518, 0.441, 0.426, **0.422**, 0.431, 0.447, so k = 10.
- **All photos, weighted:** every training photo counts, with weight growing with similarity (weights = softmax of similarity ÷ sharpness, d2l.ai 11.2 "attention pooling by similarity"). Sharpness chosen on training the same way: 0.005, 0.01, 0.02, 0.03, 0.05, 0.1 gave 0.424, **0.417**, 0.492, 0.556, 0.622, 0.675, so 0.01. With it, the weight is effectively shared by about 20 photos (median).
- **Blend with 013:** (1 − w) × 013's saved prediction + w × lookup, per 013 seed. Main setting w = 0.25 (fixed in advance); w = 0.1, 0.5, 1.0 are a sensitivity check only.

## Results (development set, 538 dishes)

| Prediction | Normalized nutrient error | Seeds 0 / 1 / 2 | Paired vs. 013, seeds 0 / 1 / 2 (95% interval) |
|---|---|---|---|
| Median guess (001) | 0.737 | — | — |
| Lookup alone, 10 most similar photos | 0.419 [0.371, 0.475] | — | — |
| Lookup alone, all photos weighted | 0.424 [0.375, 0.478] | — | — |
| 013 (B11) | **0.2778** | 0.2776 / 0.2779 / 0.2780 | — |
| **013 + 25% lookup (main)** | 0.2847 | 0.2797 / 0.2887 / 0.2857 | +0.002 [−0.006, +0.010] / **+0.011** [+0.004, +0.018] / **+0.008** [+0.000, +0.015] |
| 013 + 25% all-photos weighted lookup | 0.2869 | — | +0.004 [−0.005, +0.013] / **+0.013** [+0.005, +0.021] / **+0.010** [+0.003, +0.018] |
| 013 + 10% lookup (sensitivity) | 0.2767 | 0.2738 / 0.2789 / 0.2774 | −0.004 [−0.007, −0.001] / +0.001 [−0.002, +0.004] / −0.001 [−0.003, +0.002] |
| 013 + 50% lookup (sensitivity) | 0.3148 | 0.3088 / 0.3195 / 0.3162 | all worse |

Lookup alone, average error: mass 61.1 g, energy 90.3 kcal, protein 8.1 g, carbohydrate 7.5 g, fat 6.3 g.

Examples (development dish → three most similar training dishes):

| Development dish | Similar training dishes | Energy, true → lookup |
|---|---|---|
| pizza 74 g | pepperoni pizza 170 g; cheese pizza 108 g; pizza 53 g | 197 → 298 kcal |
| green beans 47 g | green beans 39 g; 77 g; 84 g | 15 → 61 kcal |
| apple 154 g + corn 110 g | apple 154 g + grapes 123 g; apple + grapes; apple + grapes | 229 → 187 kcal |
| eggs 126 g | yam 93 g; eggs 111 g; fish 39 g | 196 → 67 kcal |

## Findings

- **The lookup finds the right kind of food but copies other plates' amounts.** Similar photos show the same food in different portions, so the averaged label is often far off in grams. Amount is exactly what a lookup cannot adjust.
- **Using all photos with weights changes nothing.** The best weighting still concentrates on about 20 photos; spreading the weight wider makes it worse (0.49–0.68), because less similar plates pull the guess toward an average dish.
- **No gain when mixed into 013.** The fixed 25% blend is worse; only a 10% blend is about equal (0.2767, one seed clearly better, chosen after seeing results). 013 already recognizes the food and also judges the amount.

## Adaptive features (run in 021)

**Result:** with B11's trained features the lookup alone improves (0.419 → 0.377–0.388), but B11 + 25% lookup is still not better than B11 (0.2816 vs 0.2778); with B15's features, 0.2755 vs 0.2705. The export below was done by YifeiDorthy and the lookup was run by [021's code/lookups.py](../021-depth-combinations/code/lookups.py) (results there), not by the command in step 2.

Original plan:

The frozen features know what the food is, not how much there is. B11's own trained features (013: adapted ViT-B/16, original + crop, trained to predict nutrients) may also place plates of similar size close together. The same lookup is repeated with them:

1. **Export (YifeiDorthy's server, GPU, a few minutes, no training):** [code/export_b11_features.py](code/export_b11_features.py) loads each of B11's three checkpoints and saves, for every training and development photo, the 128 numbers B11 feeds into its final layer, plus its prediction. It stops unless the recomputed development predictions match B11's saved ones (within 0.05). Output: `results/b11_features/b11_features_seed<N>.npz` (about 1–2 MB each) and `export_check_b11.json`. The same script with `--model B13` exports 017's ingredient model (`b13_features_seed<N>.npz`, including predicted grams per ingredient) for the ingredients + lookup test in [021](../021-depth-combinations/README.md).
2. **Lookup (laptop):** `python B_nutrition_estimation/lookup_similar_dishes.py --b11-features experiments/019-similar-dish-lookup/results/b11_features`. Per seed: the number of photos and the weighting sharpness are chosen on training (own plate excluded); B11 + 25% lookup (fixed in advance) is compared with the same seed's B11. Results go to `adaptive/`.

Caution: B11 was trained on the training photos, so similarity among them may look tighter than for new photos.

## Limitations

- Results above use frozen ViT-B/32 features of the original photo only; the lookup with trained features is in 021.
- Development set used for the sensitivity weights.

## Setup

- Contributor: xychen5165; 2026-12-02 (America/Chicago)
- Code: [B_nutrition_estimation/lookup_similar_dishes.py](../legacy-b/snapshot/B_nutrition_estimation/lookup_similar_dishes.py); 013's saved predictions [013-b-clip-vitb16/results/B11](../013-b-clip-vitb16/results/B11/); scored with [src/evaluate.py](../../src/evaluate.py)
- Features: `clip_vitb32_original.npz` (fingerprint `49225c72281ef059`, from experiment 002)
- Data: `train.csv` (2,135) and `dev.csv` (538, 182 plate groups). The test split is not used.
- Environment: laptop processor, [requirements.txt](../../requirements.txt), a few seconds

Command: `python B_nutrition_estimation/lookup_similar_dishes.py`

## Evidence

[summary.json](summary.json) (choices on training, all scores and paired comparisons), [lookup/](lookup/) and [weighted/](weighted/) (predictions and metrics), `blend-w<w>/` and `weighted-blend-w<w>/` (per-seed predictions, metrics, `paired_vs_B11.json`), [examples.csv](examples.csv) (every 50th development dish with its 10 most similar training dishes).
