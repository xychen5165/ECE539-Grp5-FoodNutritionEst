# B11 development error analysis

Owner: YifeiDorthy. Server-only descriptive analysis. No training, new model inference, test access, or GitHub publication.

## Findings

The residual errors include both portion-size and nutrient-composition failures. Crop omission is not established as the dominant problem. One reviewed regression includes neighboring-plate food in its crop. These are observations, not causal attribution.

From retained prediction CSVs, B11 scores 0.277823 versus B6 0.299572. Differences from 0.2778/0.2996 are rounding. Averaging absolute errors over seeds, 298 dishes improve and 240 worsen. Ranking uses mean absolute error across seeds, not the error of their ensemble.

## Concentration of error

| Worst fraction | Dishes | Plate groups | Share of total error |
|---|---:|---:|---:|
| 1% | 6 | 4 | 7.4% |
| 5% | 27 | 17 | 21.8% |
| 10% | 54 | 33 | 33.5% |
| 20% | 108 | 61 | 50.2% |

These subsets are selected by dev error. Removing them would change the evaluation population, not improve the model. Repeated scans within plate groups are correlated.

## Target errors

| Target | B6 MAE | B11 MAE | B11 MAE / training mean | B11 signed bias |
|---|---:|---:|---:|---:|
| mass_g | 39.839 | 37.011 | 0.169 | -5.116 |
| energy_kcal | 60.399 | 57.329 | 0.224 | -5.969 |
| protein_g | 5.441 | 5.214 | 0.283 | -1.251 |
| carbohydrate_g | 5.795 | 4.904 | 0.255 | -0.887 |
| fat_g | 4.643 | 4.436 | 0.349 | -0.926 |

Fat has the largest normalized error (0.349), followed by protein (0.283). The headline averages four nutrients and excludes mass. This is not per-dish percentage error.

## Portion size

Mass bins use training-set quartiles: 94, 184 and 311 g.

| Bin | Dishes | B11 score | B6 score | Mean true mass | Mean predicted mass |
|---|---:|---:|---:|---:|---:|
| Q1 | 132 | 0.1074 | 0.1025 | 58.2 g | 69.5 g |
| Q2 | 139 | 0.2006 | 0.2040 | 134.6 g | 141.0 g |
| Q3 | 138 | 0.2937 | 0.3195 | 244.8 g | 248.1 g |
| Q4 | 129 | 0.5185 | 0.5829 | 438.7 g | 395.3 g |

The largest stratum averages 438.7 g true versus 395.3 g predicted; the smallest averages 58.2 versus 69.5 g. This is consistent with prediction-range compression. With this fixed-training-mean normalization, larger absolute targets naturally have more influence; these strata do not establish worse relative accuracy for large meals. No cause such as loss function or sample imbalance has been isolated.

In the high-fat tail (above the training 90th percentile), average true/predicted fat is 45.4/32.6 g. For the high-protein tail it is 61.4/46.3 g.

## Concrete examples

Values shown are predictions averaged across seeds for illustration.

| Dish | True / predicted mass | True / predicted energy | Observation |
|---|---|---|---|
| dish_1563476577 | 857/437 g | 1238/634 kcal | Mass and nutrients substantially underestimated. |
| dish_1568401090 | 614/507 g | 1159/564 kcal | Mass error alone does not explain the roughly halved energy. |
| dish_1566501153 | 419/450 g | 1007/558 kcal | Mass is close; fat is 83.8/30.4 g, indicating a composition failure. |
| dish_1562691538 | 96/230 g | 50/178 kcal | Regression with neighboring-plate food visible in crop; causal effect untested. |

No label has been declared incorrect or changed. Extreme plate groups warrant provenance review before any cleaning decision; dev outliers must not be removed to improve scores.

## Segmentation and crop evidence

All 103 annotated dev images (81 groups) retain 100% of annotated food pixels inside the current crop bbox. This measures crop retention, not SAM mask IoU or background purity, and covers this subset rather than all 538 images.

Only 45/103 archived mask PNGs exactly match the SHA256 in the crop handoff. Their recomputed metrics match the retained segmentation results; all 45 pass the old criterion, with mean IoU 0.9709. Hash mismatch does not prove pixel differences, but the other 58 versions cannot be equated without further provenance. No pass/fail causal comparison is available. This annotated dev subset previously selected the SAM checkpoint, so it is not an independent segmentation test.

Visual review covers 20 distinct plate groups: 12 high-error cases, 4 additional regressions and 4 additional improvements. No obvious loss of a major visible portion was observed. One crop includes neighboring-plate food; tiny edge coverage is uncertain in some cases. These qualitative notes are not segmentation ground truth. Contact sheets show original plus red bbox on the left, crop on the right.

## Label-assisted diagnostic

Multiply each retained nutrient prediction by true_mass / predicted_mass: mean score becomes 0.238764, versus 0.277823. **This uses true dev mass. It is not deployable, a trained-model result, or a guaranteed gain.** It motivates testing portion information while showing residual composition error. Error cancellation prevents interpreting the change as an additive causal attribution.

## Other descriptive checks

Ingredient-count scores are 0.1234 (1), 0.2134 (2-3), 0.3398 (4-6), and 0.3638 (7+). Count means metadata entries, not separately visible objects. It correlates with size and calories, so this does not isolate complexity as a cause.

26 existing energy_mismatch_flag dishes score 0.3903 versus 0.2721 for the other 512. A flag warrants review, not automatic relabeling. The largest displayed failures have flag 0.

A post-hoc mean of the three existing B11 predictions scores 0.268739 on dev, versus 0.277823 for the average individual model. This is a different predictor and must be reported separately. No extra training or test evaluation was performed.

## Next controlled experiments to consider

1. Preserve B11. Audit severe plate groups and neighboring-food crops without changing dev labels or membership based on model error.
2. Test explicit mass and per-gram nutrient-density prediction using training labels only; predict both from RGB at inference, keeping splits, tuning budget and output metrics fixed. The oracle motivates this experiment, not its expected result.
3. If changing crop rules, test general neighboring-plate rejection against the original crop baseline. Existing evidence does not show that mask tuning alone solves the nutrition errors.
4. Evaluate seed-average predictions as a separately named condition if desired, retaining seed-level results.

## Files and provenance

CSV files retain all 538 dish errors, target summaries, strata, concentration and plate groups. `annotated_dev_segmentation_join.csv` contains all 103 annotation joins with explicit mask-provenance status. `visual-review-notes.json` records observations. `analysis.json`, `provenance.json`, and `verification.json` retain numeric evidence and checks. Permanent artifacts and scripts remain on the server, outside the frozen execution source.

Images: public [Google Nutrition5k dataset](https://github.com/google-research-datasets/Nutrition5k), under the Creative Commons V4.0 license linked by its official README. All 20 review RGBs were checked byte-for-byte (SHA256) against the official public bucket; see `public-image-provenance.json`. Temporary review copies were inspected outside local Git repositories. No local project or GitHub changes were made.
