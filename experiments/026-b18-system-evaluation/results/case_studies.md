# Selected development cases

Cases were selected by the frozen rules in [protocol.json](../protocol.json) after scoring all 538 development dishes. They are post-hoc extremes, not representative samples. The model columns below are prediction means for display only, not a deployed ensemble. Error scores average separate seed errors. Raw RGBs remain on the public Nutrition5k host; source hashes and visual observations are in [image_review.json](image_review.json).

## primary failure

**dish_1568401090**, group_01942. [Source RGB](https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/dish_1568401090/rgb.png).

| Quantity | True | B11 mean | B18 + adds mean | B18 tapped mean |
|---|---:|---:|---:|---:|
| mass_g | 614.000 | 507.308 | 502.208 | 502.208 |
| energy_kcal | 1158.990 | 563.963 | 540.759 | 578.299 |
| protein_g | 108.668 | 59.382 | 67.402 | 72.362 |
| carbohydrate_g | 18.446 | 17.519 | 20.550 | 20.876 |
| fat_g | 73.226 | 26.499 | 22.233 | 23.883 |

Mean individual normalized nutrient error: B11 **2.1946**, B18 + adds **2.1976**. Replacing B18's predicted mass by true mass while retaining its per-gram composition gives a diagnostic error of **1.8406**. This reads the label and is not a deployable result.

| Seed 0 joint planner input | True final daily kcal | True final target deviation |
|---|---:|---:|
| true-intake | 2029.24 | 0.00608 |
| B11 | 2446.74 | 0.17293 |
| B18-auto-adds | 2433.24 | 0.13334 |

## largest regression

**dish_1560370804**, group_01264. [Source RGB](https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/dish_1560370804/rgb.png).

| Quantity | True | B11 mean | B18 + adds mean | B18 tapped mean |
|---|---:|---:|---:|---:|
| mass_g | 6.000 | 36.445 | 34.287 | 34.287 |
| energy_kcal | 25.134 | 42.194 | 189.582 | 60.234 |
| protein_g | 0.474 | 1.398 | 11.059 | 4.567 |
| carbohydrate_g | 4.740 | 2.906 | 2.850 | 3.361 |
| fat_g | 0.426 | 1.063 | 15.232 | 3.265 |

Mean individual normalized nutrient error: B11 **0.0656**, B18 + adds **0.6447**. Replacing B18's predicted mass by true mass while retaining its per-gram composition gives a diagnostic error of **0.1267**. This reads the label and is not a deployable result.

| Seed 0 joint planner input | True final daily kcal | True final target deviation |
|---|---:|---:|
| true-intake | 2002.35 | 0.00029 |
| B11 | 1991.35 | 0.00108 |
| B18-auto-adds | 1881.85 | 0.03387 |

## success contrast

**dish_1563476463**, group_01627. [Source RGB](https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/dish_1563476463/rgb.png).

| Quantity | True | B11 mean | B18 + adds mean | B18 tapped mean |
|---|---:|---:|---:|---:|
| mass_g | 542.000 | 445.549 | 445.116 | 445.116 |
| energy_kcal | 1067.511 | 633.993 | 939.294 | 974.533 |
| protein_g | 82.448 | 58.061 | 68.572 | 65.196 |
| carbohydrate_g | 65.623 | 35.854 | 65.603 | 70.995 |
| fat_g | 50.651 | 29.977 | 43.139 | 46.160 |

Mean individual normalized nutrient error: B11 **1.5484**, B18 + adds **0.5512**. Replacing B18's predicted mass by true mass while retaining its per-gram composition gives a diagnostic error of **0.5080**. This reads the label and is not a deployable result.

| Seed 0 joint planner input | True final daily kcal | True final target deviation |
|---|---:|---:|
| true-intake | 2000.13 | 0.00002 |
| B11 | 2308.13 | 0.04052 |
| B18-auto-adds | 2028.13 | 0.00352 |

## Interpretation

The primary failure underestimates both portion mass and nutrient density. Giving B18 the true mass leaves substantial error, and the tapped list still underestimates energy/fat. Thus this case is not solved by food-list correction alone. With seed 0, its joint recommendation would bring the true day to 2,433.24 kcal, exceeding the fixed 2,200 kcal ceiling even though the planner satisfies the ceiling on its perceived intake.

The largest regression is a small-item case: B18 auto and auto-adds have identical saved nutrient predictions and much larger error than B11. Using the correct-list condition reduces its error at the same estimated mass, while true-mass rescaling also helps. These are separate diagnostic interventions; no actual suggestion list was retained, so the result does not establish which particular food was suggested or omitted.

The success contrast has nearly equal B11/B18 mass estimates but substantially better B18 nutrient estimates, illustrating composition gains without better mass. In seed 0, the B11-driven joint recommendation produces 2,308.13 true kcal, while B18 produces 2,028.13. This is one rule-selected contrast, not a population improvement claim.

Source-image observations cannot prove neighbouring-food contamination, mask failure, hidden fat, or ingredient-label correctness. No fresh image inference, mask intervention, or label cleaning was performed. All cases remain in the aggregate results.
