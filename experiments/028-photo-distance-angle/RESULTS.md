# Measured results for the four photographs

The original photos show one unchanged plate, as confirmed by the photographer. The values below are predictions from the completed fixed-weight GPU run; they are not true nutrient amounts or prediction errors. Each row averages three fixed seeds. Individual predictions are in `results/predictions.csv`.

## Predictions

| Photo | Condition | Model / review | Mass (g) | kcal | Protein (g) | Carbs (g) | Fat (g) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| IMG_3884 | far framing, near overhead | B11 | 157.76 | 182.91 | 12.19 | 13.16 | 10.06 |
| IMG_3884 | far framing, near overhead | B18-auto | 148.66 | 172.20 | 7.01 | 21.71 | 6.76 |
| IMG_3884 | far framing, near overhead | B18-reviewed-adds | 148.66 | 199.51 | 8.32 | 17.73 | 10.66 |
| IMG_3885 | close framing, near overhead | B11 | 267.31 | 311.42 | 17.60 | 22.78 | 18.41 |
| IMG_3885 | close framing, near overhead | B18-auto | 262.10 | 330.34 | 19.81 | 10.00 | 23.56 |
| IMG_3885 | close framing, near overhead | B18-reviewed-adds | 262.10 | 324.07 | 13.02 | 25.81 | 18.98 |
| IMG_3888 | higher viewpoint, landscape | B11 | 246.15 | 280.64 | 17.26 | 20.84 | 15.51 |
| IMG_3888 | higher viewpoint, landscape | B18-auto | 255.01 | 310.96 | 19.27 | 9.42 | 21.88 |
| IMG_3888 | higher viewpoint, landscape | B18-reviewed-adds | 255.01 | 313.23 | 12.49 | 25.52 | 18.12 |
| IMG_3887 | low oblique viewpoint, landscape | B11 | 270.58 | 272.76 | 11.92 | 26.39 | 14.26 |
| IMG_3887 | low oblique viewpoint, landscape | B18-auto | 245.46 | 196.25 | 11.95 | 13.54 | 11.40 |
| IMG_3887 | low oblique viewpoint, landscape | B18-reviewed-adds | 245.46 | 300.11 | 11.65 | 25.31 | 17.13 |

## Paired sensitivity

Changes are computed within each seed first, then averaged. Signed changes are comparison minus reference. The symmetric percentage uses the mean of the two predictions as denominator and is not a percentage error against ground truth. It need not equal the percentage computed from the displayed three-seed mean predictions.

| Pair | Model / review | Mass change (g) | Mass symmetric change | Energy change (kcal) | Energy symmetric change |
| --- | --- | ---: | ---: | ---: | ---: |
| framing distance | B11 | +109.55 | 51.9% | +128.51 | 52.2% |
| framing distance | B18-auto | +113.45 | 55.2% | +158.14 | 126.8% |
| framing distance | B18-reviewed-adds | +113.45 | 55.2% | +124.56 | 48.5% |
| viewpoint | B11 | +24.43 | 9.6% | -7.88 | 2.9% |
| viewpoint | B18-auto | -9.56 | 3.8% | -114.71 | 47.8% |
| viewpoint | B18-reviewed-adds | -9.56 | 3.8% | -13.12 | 4.3% |

## What this case shows

The distant IMG_3884 mask includes a non-food section of the ruler above the plate. Its crop consequently includes the ruler and more background. The closer image has a tighter food-centered crop. This is a concrete Stage A error that changes the image passed to the nutrition model. It also means this pair combines framing sensitivity with segmentation behavior; the experiment does not isolate a purely geometric distance effect.

Both B11 and B18 predict substantially less mass in the distant view than in the closer view. B18 mass rises from 148.66 g to 262.10 g even though the real plate is unchanged. Adding the three food names cannot fix this difference, because the add-only interface keeps predicted total mass fixed. The dual-view crop therefore does not guarantee invariance to camera framing.

In the viewpoint pair, B18 automatic mean energy changes from 310.96 kcal in IMG_3888 to 196.25 kcal in IMG_3887. With the same reported food names added, the estimates are 313.23 and 300.11 kcal. The per-seed symmetric energy change decreases from 47.8% to 4.3% for this pair. This shows more consistent predictions in this case, without establishing which value is correct.

Ingredient proposals also differ across views and seeds. For the distant image, seeds 0, 1, and 2 propose broccoli, cheese pizza, and cherry tomatoes respectively. The latter two do not match the user-reported plate. Add-only review retains such suggestions; the ingredient records preserve them rather than silently correcting them.

These observations motivate cleaner food framing, non-food foreground checks, and an interface that can correct mistaken suggestions as well as add missing foods. These are proposed improvements, not changes trained or evaluated in this experiment.

The food-name mapping uses `roasted potatoes` as a proxy for Redstone potatoes and `broccoli` for steamed broccoli. No weighed mass, recipe-specific nutrient label, or segmentation ground-truth mask is available. Results describe this single plate only.

![Original, predicted mask, and crop for each photo](results/figures/segmentation_comparison.png)

![Prediction sensitivity across the four views](results/figures/prediction_comparison.png)
