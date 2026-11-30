# B12 mass-density experiment and D1 neighboring-food diagnosis

Owner: YifeiDorthy. Server-only.

B12 execution source: `5bbcb2a85019db2ab199d3575afbaa36f321cf4b`. All 24 tests, data checks, checkpoint reloads, frozen/update checks and independent metric recomputation passed.

B11 mean normalized nutrient MAE: **0.277833** (sample SD 0.000208).
B12 mean normalized nutrient MAE: **0.279000** (sample SD 0.004521).
B12 minus B11: **+0.001167**. Relative error reduction: **-0.42%**. Negative deltas favor B12. These means use rounded per-seed metrics.

## Treatment and controls

B12 predicts positive mass and four positive per-gram nutrient densities jointly, then multiplies its own predicted mass by densities to form nutrient totals. Real mass is never supplied at inference. Supervision is the original five normalized total L1 plus fixed 0.25 four-density L1; training labels alone define density targets and scales. This condition combines factorization and auxiliary supervision and does not isolate their individual effects.

Same B11 inputs/crops, ViT-B/16 weights, train/dev split, train-only feature normalization, raw head initial parameters, 66,309 head parameters, last-two-block trainable subset, optimizer, dropout and tuning budget: seeds 0/1/2, 30 epochs with 3 head-only, batch 8 / accumulation 4. All settings were frozen before formal training. The original model was preserved.

## Paired development comparison

| Seed | B11 | B12 | B12 best epoch | Delta from CSV | Paired 95% group-bootstrap CI |
|---|---:|---:|---:|---:|---|
| 0 | 0.2776 | 0.2778 | 24 | +0.000159 | [-0.008702, +0.009845] |
| 1 | 0.2779 | 0.2752 | 30 | -0.002677 | [-0.012976, +0.007529] |
| 2 | 0.2780 | 0.2840 | 20 | +0.005991 | [-0.003894, +0.015946] |

Intervals resample 182 dev plate groups, retaining all 538 dishes, with 1,000 bootstrap draws and random seed 0. They are conditional on each trained seed, not training-seed confidence intervals. This is exploratory repeated dev evaluation; no final-test data were accessed.

## Physical target MAE

| Target | B11 | B12 | B12-B11 |
|---|---:|---:|---:|
| mass_g | 37.0110 | 36.3683 | -0.6427 |
| energy_kcal | 57.3297 | 57.6047 | +0.2750 |
| protein_g | 5.2143 | 5.4023 | +0.1880 |
| carbohydrate_g | 4.9033 | 4.9900 | +0.0867 |
| fat_g | 4.4360 | 4.2937 | -0.1423 |

## Per-gram density diagnostic

This secondary diagnostic uses true densities only for evaluation. B11 density is induced by predicted nutrient total / predicted mass. It is not the headline total-nutrient metric.

| Nutrient per g | B11 density MAE | B12 density MAE |
|---|---:|---:|
| energy_kcal / g | 0.256665 | 0.214340 |
| protein_g / g | 0.019832 | 0.019092 |
| carbohydrate_g / g | 0.027624 | 0.025184 |
| fat_g / g | 0.020159 | 0.017566 |

## Descriptive portion strata

Same training-mass cutoffs (94, 184 and 311 g), no subgroup tuning. Density MAE averages per-gram errors equally; whole-dish errors also depend on portion size, error signs and correlations. Improved component MAEs alone do not guarantee an improved product. These strata are descriptive and the headline still includes every dev dish.

| Mass stratum | Dishes | B11 score | B12 score |
|---|---:|---:|---:|
| Q1 | 132 | 0.1074 | 0.1058 |
| Q2 | 139 | 0.2006 | 0.1945 |
| Q3 | 138 | 0.2937 | 0.3044 |
| Q4 | 129 | 0.5185 | 0.5200 |

The headline is the average energy/protein/carbohydrate/fat MAE divided by respective training means. Mass is reported separately. This is not per-dish MAPE or accuracy.

## D1: neighboring-food sensitivity, separate from B12

One earlier dev-selected failure (`dish_1562691538`) has 96 g and 49.92 kcal ground truth. Retained B11 checkpoints were replayed on all 538 dev dishes for each seed before interventions; maximum absolute differences from retained rounded CSVs are below 0.001.

Manual image-only ROIs were visually checked before intervention inference: neighbor strip [0,150,90,420] and equal-area non-food sham [110,150,200,420]. Both are 90x270 pixels and lie fully in the existing crop. An initial proposed sham overlapped small target-food bits; it was corrected before any intervention inference, with the amendment recorded outside the immutable B12 source. Two fixed fill colors and original-only/crop-only/both interventions were retained. No nutrition label located the ROIs.

| Fill RGB | Variant | Predicted mass (g) | Predicted energy (kcal) | Per-dish normalized error |
|---|---|---:|---:|---:|
| none | baseline | 230.31 | 177.92 | 0.4892 |
| 122_116_104 | neighbor_crop_only | 185.46 | 134.46 | 0.2988 |
| 122_116_104 | neighbor_original_only | 166.79 | 129.26 | 0.2914 |
| 122_116_104 | neighbor_both | 130.80 | 95.39 | 0.1564 |
| 122_116_104 | sham_both | 200.72 | 146.90 | 0.3579 |
| 200_200_200 | neighbor_crop_only | 182.17 | 160.79 | 0.3871 |
| 200_200_200 | neighbor_original_only | 184.67 | 146.11 | 0.3570 |
| 200_200_200 | neighbor_both | 142.94 | 131.38 | 0.2761 |
| 200_200_200 | sham_both | 194.23 | 147.78 | 0.3658 |

Rows average three seed-specific predictions/errors. Both neighbor removal and sham occlusion change the prediction; background geometry and appearance remain confounds. This supports sensitivity to surrounding image content in this selected case, not an automatic crop solution or a population-level nutrition gain. Original and crop branches both show sensitivity. A general neighboring-plate rule would require a separately fixed method and broader evaluation.

## Files, limits and scope

`run/results/B12/` retains checkpoints, totals and density prediction CSVs, metrics and 90 training-log rows. `run/comparison.json` includes B11 and B6 paired comparisons. `run/environment.json` fingerprints the clean execution source, protocol, inputs and dependencies. `neighbor-diagnostic/` retains its fixed protocol provenance, baseline reload checks, all seed/variant predictions and edited inputs. `neighbor-protocol.json` records the pre-inference ROI amendment.

This is a project-specific RGB-only mass/density adaptation, not a reproduction of the architectures or depth/volume experiments in [Nutrition5k sections 4.3–4.4](https://arxiv.org/html/2103.03375v1). Its oracle-ground-truth-mass results cannot be substituted for B12 predicted-mass scores.

No test labels/images were accessed, no dev outcomes were used to change this frozen training recipe, and no local project Git repository or GitHub publication was performed. Permanent code, models and reports remain on the server.
