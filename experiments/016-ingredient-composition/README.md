# 016 - Predicting nutrients through ingredients (pilot)

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: Completed pilot on frozen CLIP ViT-B/32 features (development set). Applied to B11 in [017](../017-b13-composition/README.md): no gain there (0.2819 vs 0.2778).

**Result:** predicting **how much food** and **which ingredients** separately, then calculating the nutrients from Nutrition5k's per-gram table, lowers the normalized nutrient error from **0.355 to 0.338** compared with the same network predicting the five totals directly. Protein error falls by 6% and carbohydrate error by 8%. Two of three seeds show a clear improvement.

## Question

B11's errors are largest for fat, protein and carbohydrate (33%, 28% and 26% of a typical dish), while its mass error is smallest (17%). The remaining error comes more from misjudging **what** the food is than **how much** there is. Can the model do better if it predicts the ingredients and lets a fixed nutrition table supply the nutrients?

## Why this can work

- Nutrition5k computes each dish's labels as the sum over its ingredients of grams × nutrients per gram. Knowing every ingredient's grams would give all five targets exactly.
- The 2,135 training dishes use 191 ingredients. Using the training per-gram table with the **true** grams of each development dish gives a normalized nutrient error of only **0.004**, so the calculation itself adds almost no error. Keeping only the 50 most common ingredients and pooling the rest would add 0.151, so all 191 are kept.
- Almost all protein (99.8%) and carbohydrate (98%) comes from visible ingredients. About 21% of fat comes from hard-to-see ingredients, mostly olive oil, so fat stays the hardest target.

## Method

Same input for every condition: frozen CLIP ViT-B/32 features of the original photos (experiment 002's features), standardized with training statistics.

| Condition | What the network predicts | How the five totals are obtained | Extra training signal |
|---|---|---|---|
| P0 direct | The five totals | Directly | None (matched baseline, same as 003's best settings) |
| P1 ingredient grams | Grams of each of 191 ingredients | Sum of grams; grams × per-gram table | Absolute error on each ingredient's grams |
| P2 ingredient totals-only | Grams of each ingredient | As P1 | None (structure only) |
| P3–P5 composition | **Total mass** and **each ingredient's share** of the plate (shares add up to 100%, softmax) | grams = mass × share; then as P1 | Cross-entropy between true and predicted shares (d2l.ai chapter 4), weight 1.0 / 0.3 / 0.1 |

Every condition also trains on the five totals (absolute error, each divided by its training mean, as in `train_head.py`). Shared settings: hidden layer 128, dropout 0.5, AdamW, learning rate 0.001, weight decay 0.001, batch size 32, 30 epochs, lowest development error epoch kept (d2l.ai 3.6), seeds 0, 1, 2. The per-gram table and ingredient list come from training dishes only.

## Results (development set, 538 dishes, mean of 3 seeds)

| Condition | Normalized nutrient error | Mass | Energy | Protein | Carbohydrate | Fat | Right-ingredient share of plate | Largest ingredient correct |
|---|---|---|---|---|---|---|---|---|
| P0 direct | 0.355 ± 0.001 | 49.2 g | 72.6 kcal | 6.85 g | 6.62 g | 5.34 g | — | — |
| P1 ingredient grams | 0.406 ± 0.006 | 145.7 g | 88.7 kcal | 8.27 g | 7.80 g | 5.36 g | 15% | 25% |
| P2 ingredient totals-only | 0.359 ± 0.004 | 50.8 g | 74.3 kcal | 6.88 g | 6.67 g | 5.42 g | 7% | 10% |
| P3 composition, weight 1.0 | 0.359 ± 0.003 | 54.3 g | 76.4 kcal | 6.83 g | 6.48 g | 5.44 g | 42% | 49% |
| P4 composition, weight 0.3 | 0.343 ± 0.004 | 52.2 g | 72.4 kcal | 6.57 g | 6.22 g | 5.19 g | 43% | 49% |
| **P5 composition, weight 0.1** | **0.338 ± 0.004** | 50.3 g | **70.4 kcal** | **6.47 g** | **6.09 g** | **5.18 g** | 40% | 47% |

± is the standard deviation across seeds. "Right-ingredient share" is, per dish, the share of the true food weight that the prediction assigns to the correct ingredient. "Largest ingredient correct" is how often the predicted heaviest ingredient is the dish's true heaviest ingredient.

**Paired comparison with P0** (difference in normalized nutrient error; plate-group bootstrap, 95% interval; negative favors the composition model):

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| P5 (weight 0.1) | −0.019 [−0.036, −0.002] | −0.014 [−0.028, 0.000] | −0.020 [−0.035, −0.006] |
| P4 (weight 0.3) | −0.012 [−0.030, 0.007] | −0.010 [−0.028, 0.008] | −0.015 [−0.031, 0.001] |
| P3 (weight 1.0) | +0.003 [−0.016, 0.023] | +0.006 [−0.010, 0.021] | +0.003 [−0.013, 0.019] |

Example P5 predictions (seed 0, five largest ingredients):

| Dish | True | Predicted |
|---|---|---|
| `dish_1557853229` | eggs 126 g | eggs 87, cauliflower 42, scrambled eggs 8 |
| `dish_1558632921` | apple 155 g | apple 124, pears 2 |
| `dish_1558029518` | yam 111 g | yam 50, sweet potato 17 |
| `dish_1560454488` | mixed greens 22, cherry tomatoes 5, cucumbers 4, olive oil 4 | mixed greens 9, spinach 8, arugula 3, cucumbers 3, olive oil 3 |
| `dish_1562959599` | roasted potatoes 65, pork 47, fish 47, arugula 15 | arugula 32, tofu 24, mixed greens 11 (wrong) |

## Longer training (60 epochs)

P5's best epochs were near the end of the 30-epoch budget, so P0 and P5 were rerun with 60 epochs (everything else identical).

| Condition | 30 epochs, best epoch | 60 epochs, best epoch | 60 epochs, last epoch | Change clear (seeds) |
|---|---|---|---|---|
| P0 direct | 0.3550 | 0.3536 (best epochs 24, 45, 44) | 0.3595 | 0 of 3 |
| P5 composition, weight 0.1 | 0.3376 | 0.3326 (best epochs 54, 60, 36) | 0.3391 | 0 of 3 |

With frozen features, more epochs barely help; the gains are within noise and partly come from choosing the best of more epochs. P5 still beats P0 at 60 epochs (0.333 vs. 0.354; clearly better in seeds 0 and 2). The team's models that adapt CLIP (B5–B7, B11) peak much closer to epoch 30, so a longer budget is more likely to matter there.

## Findings

- **Separating "how much" from "what" helps.** The composition model with a light ingredient signal (P5) beats the direct head on every nutrient except mass, with clear improvements in two of three seeds.
- **The ingredient signal must be light.** Weight 1.0 gives no gain; 0.1 works best. A strong ingredient loss pulls the model away from getting the totals right.
- **Predicting each ingredient's grams directly fails (P1).** Most ingredients are absent from any given dish, so absolute error on each one rewards predicting 0 g everywhere: P1 predicts about 29% of the true mass. Predicting shares that add up to 100% avoids this.
- **The structure alone is not enough (P2).** Without an ingredient signal, the ingredient slots become arbitrary building blocks (10% largest-ingredient accuracy) and give no gain.
- **Single foods are recognized well, mixed plates poorly.** Eggs, apples and yams are identified; complex plates are often wrong, and amounts are usually underestimated.

## Limitations

- Pilot on frozen ViT-B/32 features of the original photos, not on B11 (ViT-B/16, two trainable blocks, original + crop). The gain on B11 is unknown; B11's features are much stronger.
- The ingredient weight (three values) was chosen on the development set, so P5's score is slightly optimistic.
- A 60-epoch budget changed P5 by only −0.005 (within noise; see "Longer training").
- Ingredient names include noisy entries (for example "deprecated" and the noisy "fish" entries flagged in the splits).

## Next step

Port the composition head (weight 0.1) onto B11's pipeline as **B13**, with the same splits, seeds and paired comparison against B11. This needs a GPU and B11's code and image crops (coordinate with YifeiDorthy).

## Setup

- Contributor: xychen5165; 2026-11-30 (America/Chicago)
- Code: [B_nutrition_estimation/train_ingredient_head.py](../legacy-b/snapshot/B_nutrition_estimation/train_ingredient_head.py), scored with [src/evaluate.py](../../src/evaluate.py); branch `xin-workspace` (merged with `main` at `1ee30b0`)
- Features: `clip_vitb32_original.npz` (fingerprint `49225c72281ef059`, from experiment 002). Ingredient grams: Nutrition5k `dish_metadata_cafe1.csv`
- Data: `train.csv` (2,135 dishes) and `dev.csv` (538 dishes, 182 plate groups). The test split is not used.
- Environment: [requirements.txt](../../requirements.txt), laptop processor, about 20 seconds per condition (3 seeds)

Commands:
```
python B_nutrition_estimation/train_ingredient_head.py --mode direct --name 016-ingredient-composition/P0-direct
python B_nutrition_estimation/train_ingredient_head.py --mode ingredient --ingredient-weight 1 --name 016-ingredient-composition/P1-ingredient-grams
python B_nutrition_estimation/train_ingredient_head.py --mode ingredient --ingredient-weight 0 --name 016-ingredient-composition/P2-ingredient-totals-only
python B_nutrition_estimation/train_ingredient_head.py --mode composition --ingredient-weight 1 --name 016-ingredient-composition/P3-composition-w1
python B_nutrition_estimation/train_ingredient_head.py --mode composition --ingredient-weight 0.3 --name 016-ingredient-composition/P4-composition-w0.3
python B_nutrition_estimation/train_ingredient_head.py --mode composition --ingredient-weight 0.1 --name 016-ingredient-composition/P5-composition-w0.1
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/016-ingredient-composition/P5-composition-w0.1 experiments/016-ingredient-composition/P0-direct
python B_nutrition_estimation/train_ingredient_head.py --mode direct --epochs 60 --name 016-ingredient-composition/P0-direct-60ep
python B_nutrition_estimation/train_ingredient_head.py --mode composition --ingredient-weight 0.1 --epochs 60 --name 016-ingredient-composition/P5-composition-w0.1-60ep
```

## Evidence

Each condition folder has `metrics.json` (settings, per-seed metrics and ingredient measures), `training_log.csv` (total, totals and ingredient loss per epoch), `dev_predictions_seed<N>.csv`. Ingredient conditions also have `dev_ingredients_seed<N>.csv` (true and predicted five largest ingredients per dish) and `ingredient_table.csv` (191 ingredients with per-gram values from training). P3–P5 have `paired_vs_P0.json`. Checkpoints stay local and are not in Git.
