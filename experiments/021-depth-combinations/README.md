# 021 - Depth on B11, alone and combined with earlier ideas

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: **Completed** (development set). GPU runs by YifeiDorthy; lookups on a laptop.

**Result:** depth helps B11 a little. B15 (B11 + depth) scores **0.2705** vs 0.2778, lower in all 3 seeds (about 0.007 each; each interval includes zero). Adding the ingredient answer (B16) gives **0.2686**, the lowest three-seed mean so far, but only 0.000–0.003 below B15. Adding before → after pairs (B17) makes it worse (0.2838, clearly in all 3 seeds). Depth does **not** fix full plates: they are still underestimated by the same amount. Lookups on the trained features (019 lookup; ingredients + lookup) do not help.

## Question

B11's remaining error is mostly on full, piled plates, repeated across a plate's photos (018 analysis). Depth is the only new information that helped on frozen features (020: 0.355 → 0.347). Does it help when CLIP adapts, and does it combine usefully with the earlier ideas?

## Runs (all on B11's setup: original + crop, ViT-B/16 blocks 10–11 trainable after 3 head-only epochs, same settings, seeds 0, 1, 2, 30 epochs)

| Run | B11 + … | Reason | Compared with |
|---|---|---|---|
| **B15** | Depth: 020's 16 height and volume numbers through a small branch (16 → 32), joined to B11's 128 numbers | Depth gives the amount a flat photo cannot show | B11 |
| **B16** | Depth + ingredient answer (016/017: mass × ingredient shares × per-gram table, + 0.1 × share cross-entropy) | Depth for how much, ingredients for what; without depth the amount was still a guess | B15 |
| **B17** | Depth + before → after pairs (018: 2,312 calorie-lens pairs, + 0.3 × change + 0.1 × added ingredients) | With depth, each pair also shows how much higher the plate got | B15 |

Not run, with reasons: pairs + lookup (no connection between them), ingredients + pairs (B14 already included an added-ingredient part, no gain), everything at once (cannot tell which part did what).

## Results (development set, 538 dishes)

| Run | Normalized nutrient error, 3 seeds | Seeds 0 / 1 / 2 | Paired difference per seed (95% interval) |
|---|---|---|---|
| B11 (013) | 0.2778 ± 0.0002 | 0.2776 / 0.2779 / 0.2780 | — |
| B13 (017, ingredients, no depth) | 0.2819 ± 0.0023 | — | vs B11: no gain |
| **B15** depth | **0.2705 ± 0.0008** | 0.2696 / 0.2712 / 0.2707 | vs B11: −0.008 [−0.018, +0.003] / −0.007 [−0.018, +0.005] / −0.007 [−0.016, +0.002] |
| **B16** depth + ingredients | **0.2686 ± 0.0006** | 0.2692 / 0.2684 / 0.2680 | vs B15: −0.000 [−0.014, +0.012] / −0.003 [−0.017, +0.011] / −0.003 [−0.017, +0.011]<br>vs B11: −0.008 / −0.009 / −0.010 (all intervals include zero)<br>vs B13: −0.011 / −0.013 / **−0.016** [−0.033, −0.001] |
| B17 depth + pairs | 0.2838 ± 0.0020 | 0.2830 / 0.2861 / 0.2823 | vs B15: **+0.014** [+0.002, +0.024] / **+0.015** [+0.001, +0.028] / **+0.012** [+0.001, +0.023] (worse) |

Negative = better than the run compared with. Bold intervals exclude zero.

Average error per target (mean of 3 seeds):

| Run | Mass, g | Energy, kcal | Protein, g | Carbohydrate, g | Fat, g |
|---|---|---|---|---|---|
| B11 | 37.0 | 57.3 | 5.21 | 4.90 | 4.44 |
| B15 | **34.0** | **54.0** | 5.04 | 4.91 | **4.35** |
| B16 | 36.5 | 54.7 | **4.82** | **4.85** | 4.40 |
| B17 | 37.5 | 59.0 | 5.22 | 4.96 | 4.62 |

### Full plates (the problem 021 aimed at)

From each run's three seeds averaged per dish; 64 of 538 development photos weigh 400 g or more.

| Prediction | Error, 400 g+ | Error, under 400 g | Mass slope (1.00 = no pull to the average) | Error shared within a plate (energy, protein, carbohydrate, fat) |
|---|---|---|---|---|
| B11 | 0.595 | 0.225 | 0.83 | 60 / 66 / 59 / 56% |
| B13 | 0.619 | 0.222 | 0.78 | 59 / 65 / 61 / 57% |
| B15 | 0.577 | 0.221 | 0.82 | 60 / 65 / 59 / 58% |
| B16 | 0.578 | 0.211 | 0.79 | 55 / 66 / 60 / 54% |
| B17 | 0.612 | 0.228 | 0.77 | 62 / 67 / 60 / 60% |

### Model averages (chosen after seeing development results)

| Prediction | Score |
|---|---|
| B11, 3 seeds averaged | 0.2687 |
| B15, 3 seeds averaged | 0.2633 |
| B16, 3 seeds averaged | 0.2544 |
| B11 + B13, 6 models averaged | 0.2613 |
| **B15 + B16, 6 models averaged** | **0.2510** |

## Findings

- **Depth gives a small, consistent gain** (B15 lower than B11 in all 3 seeds), mostly in mass (−3 g) and energy (−3 kcal), the same pattern as the frozen pilot (020).
- **It does not fix piles.** The 400 g+ error drops only from 0.595 to 0.577, big plates are still pulled toward an average plate (slope 0.82), and the error is still shared by a plate's photos. The 16 numbers describe the whole image (plate, frame, paper included), not the food alone.
- **Ingredients work better with depth than without.** Without depth the ingredient answer was slightly worse than B11 (017: 0.282); with depth it is slightly better than B15 and clearly better than B13 in one seed. Its gain is in protein and carbohydrate, not mass.
- **Before → after pairs hurt again** (B17), as on B11 alone (B14). Two attempts with consistent results: drop pairs.
- **Model averages are lowest** (B15 + B16: 0.251), but they need six models and depth per photo, and were chosen after seeing development results.
- Depth is not available from phone photos: these are research results; the app keeps B11 (or the B11 + B13 average).

## Lookups on the trained features (laptop, no training)

Similarity = cosine of the numbers each model feeds into its final layer (128 for B11/B13, 160 for B15/B16), per seed. Settings were chosen on the training split with each dish's own plate excluded, and the blend weight was fixed in advance. Exported predictions match the saved ones (largest difference 0.0006).

**1. Similar-dish lookup (019) with B11's and B15's own features.** Average the labels of the most similar training photos (k = 5 or 10), then 0.75 × model + 0.25 × lookup.

| Features | Lookup alone | Model alone | Model + 25% lookup | Paired vs the same model, seeds 0 / 1 / 2 |
|---|---|---|---|---|
| Frozen ViT-B/32 (019) | 0.419 | B11 0.2778 | 0.2847 | worse (2 of 3 clearly) |
| B11 trained | 0.377–0.388 | 0.2778 | 0.2816 | +0.006 / +0.003 / +0.003 (intervals include zero) |
| B15 trained | 0.364–0.381 | 0.2705 | 0.2755 | **+0.007** / −0.001 / **+0.009** |

Weighting all photos by similarity instead gives the same picture (B11: 0.2800; B15: 0.2749).

**2. Ingredients + lookup.** The ingredient model gives the mass, and nutrients per gram are copied from the 5–10 most similar training dishes (their total nutrients ÷ their total mass).

| Model | Model alone | Model's mass × copied nutrients per gram | Paired vs the model | Same, with the true mass (check) | Half model, half lookup (sensitivity) |
|---|---|---|---|---|---|
| B13 | 0.2819 | 0.3061 | **worse in all 3 seeds** (+0.021 to +0.031) | 0.241–0.249 | 0.2834 |
| B16 | 0.2686 | 0.2957 | **worse in all 3 seeds** (+0.020 to +0.032) | 0.235–0.245 | 0.2710 |

- **Trained features find better matches** (lookup alone 0.42 → 0.37), but still worse than the model itself, and mixing them in does not help.
- **Copied nutrients per gram are not precise enough.** Even with the true mass, copying gives 0.24, only a little below the models; with the predicted mass, the two errors add up. The models already judge what the food is better than similar photos do.
- Caution: the models were trained on the training photos, so training-split matches look better than development ones (0.18–0.19 vs 0.24 with the true mass). The settings chosen on training may be slightly off, but no setting would close a gap of 0.02–0.03.

## Not done

- Food-only volume (B18 idea): Part A's food-only masks are not saved for all photos (103 of 2,673 dishes have one). Only crop boxes exist ([results/exports/crop_boxes.csv](results/exports/crop_boxes.csv): the predicted food area plus 10% margin), so a food-only volume would need segmentation to be run again.

## How results are judged

- Normalized nutrient error, 3-seed mean, paired plate-group bootstrap seed by seed: B15 vs B11; B16 and B17 vs B15. A gain counts when it is better in all three seeds or by more than about 0.01.
- Pile plates: error on photos of 400 g or more, the predicted-vs-true mass slope (B11: 0.83), and the share of error shared within plates (B11: 53–66%).

## Inputs

- Depth numbers: [data/splits/train_dev_depth_features.csv](../../data/splits/train_dev_depth_features.csv) (2,673 training and development dishes; one training dish has an empty depth file in the dataset and gets the training median). SHA-256 `5cfce1a9d156e9211701536e7e266a0c48adc76c5da55f0ce90c0c299762fa05`; the script refuses a different file.
- Pairs: [data/splits/train_sequence_pairs.csv](../../data/splits/train_sequence_pairs.csv) (018).

## Code

- [code/train_b15_depth.py](code/train_b15_depth.py) `--variant B15 | B16 | B17`. Imports B11's own code unchanged; the new layers start from separate seeded generators. Each seed also saves `features_seed<N>.npz` (the 160 numbers before the final layer, predictions and, for B16, grams per ingredient) for the lookups.
- [../019-similar-dish-lookup/code/export_b11_features.py](../019-similar-dish-lookup/code/export_b11_features.py) `--model B11 | B13` for the existing models' features (completed; recomputed predictions within 0.0006 of the saved ones).
- [code/pile_metrics.py](code/pile_metrics.py): full-plate checks and model averages from saved predictions → [pile_metrics.json](pile_metrics.json).
- [code/lookups.py](code/lookups.py): both lookups from the saved features and predictions → [lookups/](lookups/) (per-seed predictions, metrics, paired comparisons, [summary.json](lookups/summary.json) with every choice made on training).

## Setup

- Contributors: xychen5165 (design, scripts, analysis); YifeiDorthy (GPU runs, 2026-12-03 UTC, NVIDIA RTX PRO 6000, about 2 hours in total)
- Data: `train.csv` (2,135), `dev.csv` (538, 182 plate groups); the test split is not used.
- Run conditions match B11 (same inputs, feature hashes, settings, seeds); B11 and B13 run folders unchanged before and after.

Commands (repository root):
```
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/021-depth-combinations/results/B15 experiments/013-b-clip-vitb16/results/B11
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/021-depth-combinations/results/B16 experiments/013-b-clip-vitb16/results/B11
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/021-depth-combinations/results/B16 experiments/017-b13-composition/results/B13
python experiments/021-depth-combinations/code/pile_metrics.py
python experiments/021-depth-combinations/code/lookups.py
```
The three comparisons in `results/` were reproduced exactly from the saved predictions.

## Evidence

YifeiDorthy's [run notes](results/RUN_NOTES.md) (exact commands, timing, environment, checks), per-run folders [results/B15](results/B15/), [B16](results/B16/), [B17](results/B17/), paired comparisons `results/paired_*.json`, [paired_B16_vs_B11.json](paired_B16_vs_B11.json), [paired_B16_vs_B13.json](paired_B16_vs_B13.json), [pile_metrics.json](pile_metrics.json), [lookups/](lookups/), feature exports in [results/exports/](results/exports/).
