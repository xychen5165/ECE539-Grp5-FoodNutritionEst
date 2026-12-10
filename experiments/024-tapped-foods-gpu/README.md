# 024 - Food list on B11 and on B11 + depth (B18, B19)

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: **Completed** (development set; runs by YifeiDorthy, 3 seeds each).

**Result:** when the user taps the visible foods, the error drops to **0.2365** (B18, B11 0.2778) and **0.2309** (B19, B15 0.2705), lower in all 3 seeds. When the model suggests foods and the user only adds the missing ones, the error is 0.2555 / 0.2532. That is lower in every seed, but the confidence intervals touch zero. Without a list from the user, the model is much worse (about 0.52). The model's own food guess keeps a median of 1 food and finds only 25% of the visible foods, so the user would still add most of them.

## Results (development set, 538 dishes, 3-seed mean ± SD)

| List used | B18 (on B11) | B19 (on B11 + depth) |
|---|---|---|
| tapped (user taps the visible foods) | **0.2365 ± 0.0043** | **0.2309 ± 0.0041** |
| auto-adds (model suggests, user adds missing) | 0.2555 ± 0.0013 | 0.2532 ± 0.0050 |
| auto (model's guess only) | 0.5153 ± 0.0138 | 0.5186 ± 0.0376 |
| menu65 (day's menu only) | 0.5049 ± 0.0112 | 0.4993 ± 0.0044 |
| all (no list) | 0.5447 ± 0.0191 | 0.5358 ± 0.0090 |
| reference without a list | B11 0.2778 | B15 0.2705, B16 0.2685 |

**Paired comparisons** (difference, seeds 0 / 1 / 2; negative = lower error):

| Comparison | Difference | 95% intervals |
|---|---|---|
| B18 tapped vs B11 | −0.042 / −0.037 / −0.046 | all below zero |
| B18 auto-adds vs B11 | −0.024 / −0.021 / −0.022 | all touch zero (upper ends +0.003 / +0.001 / +0.000) |
| B18 auto vs B11 | +0.227 / +0.253 / +0.232 | all above zero |
| B19 tapped vs B15 | −0.038 / −0.037 / −0.044 | all below zero |
| B19 tapped vs B16 | −0.037 / −0.034 / −0.042 | all below zero |
| B19 auto-adds vs B15 | −0.015 / −0.024 / −0.013 | only seed 1 below zero |
| B19 auto-adds vs B16 | −0.015 / −0.021 / −0.011 | all include zero |
| B19 vs B18 (tapped) | −0.004 / −0.007 / −0.006 | all include zero |

The first five rows were computed by YifeiDorthy; I reproduced two of them exactly. I computed the last three (and B19 auto-adds vs B18 auto-adds, which includes zero in all seeds); they are in this folder.

**Error by nutrient** (MAE as % of the training mean, 3-seed mean):

| Run | Mass | Energy | Protein | Carbohydrate | Fat |
|---|---|---|---|---|---|
| B11 | 17.0 | 22.1 | 28.5 | 26.4 | 32.8 |
| B18 tapped | 17.1 | 20.5 | 22.8 | 22.8 | 27.4 |
| B18 auto-adds | 17.1 | 22.0 | 25.0 | 23.8 | 30.1 |
| B19 tapped | 15.9 | 19.7 | 22.7 | 21.9 | 26.9 |

The mass error does not change with the list (the total mass does not use the list). The gain is in protein, carbohydrate and fat: the list tells the model which foods share the grams.

**Model's own food guess** (on development, same for B18 and B19): median 1 food kept; 25% of the visible foods found; 52% of the kept foods are right.

## Findings

- **Knowing what is on the plate is worth about 0.04**, on B11's adapted ViT-B/16 as in the frozen pilot 023 (0.05). The remaining error is mainly the amount (mass 16–17%).
- **The suggestion step is weak.** The guess finds a quarter of the foods, and about half of its suggestions are wrong. In auto-adds the wrong suggestions stay on the list, so it loses part of the gain (0.2555 vs 0.2365). An app should let the user remove wrong suggestions too. Removing them as well as adding the missing foods gives the tapped list.
- **Depth adds little on top of the list** (B19 vs B18 within noise), and phones do not provide it. B18 is the app candidate.
- **Without user input B18 is not usable** (0.52). The app falls back to B11 if the user skips the check.
- **Caveats:** the tapped and auto-adds lists are simulated from the dish's recorded ingredients (a perfect user). The menus are simulated from Nutrition5k, not live Gordon menus. The best epoch is chosen with the tapped score on development. All results are on development only.

## Question

The frozen-feature pilot [023](../023-menu-aware-composition/README.md) showed that knowing which visible foods are on the plate (the user taps them, without amounts) lowers the error from 0.338 to 0.290, and that the model can propose the list and the user only add what it missed (0.310). Does this hold on B11's adapted ViT-B/16, alone and with depth, and how good does the model's own food guess become?

## Runs (B11's setup: original + crop, ViT-B/16 blocks 10–11 trainable after 3 head-only epochs, same settings, seeds 0, 1, 2, 30 epochs)

| Run | Base | Added | Compared with |
|---|---|---|---|
| **B18** | B11 (013) | Total mass × shares over the plate's list; nutrients from the per-gram table; + 0.1 × share cross-entropy | B11 (0.2778) |
| **B19** | B15 (021: B11 + 16 depth numbers) | The same | B15 (0.2705), B16 (0.2686) |

**The list** (training and main score): the dish's visible ingredients, as a user would tap them, plus every hidden-type ingredient (oil, salt, pepper, vinegar, water, sugar, spice, seasoning, butter, garlic: 14 of 191) on every plate, so the model judges whether there is oil and how much (023's C5).

**Food guess:** an extra output predicts which visible foods are on the plate. It learns from a detached copy of the model's numbers, so it cannot change the main result.

**Each run is scored with five lists** (fixed in advance):

| List | Meaning |
|---|---|
| tapped (main) | the user taps the visible foods |
| auto | fully automatic: the model's guess (foods on the day's 65-item menu with probability ≥ 0.3, at least one) |
| auto-adds | the model proposes; the user adds the foods it missed |
| menu65 | only the day's 65-item menu, no tapping |
| all | no list |

## How results are judged

- Normalized nutrient error, 3-seed mean; paired plate-group bootstrap per seed: B18 (each list) vs B11; B19 vs B15 and B16.
- The tapped and auto-adds scores use information from the user, so they describe the app with confirmation, not a photo-only model; auto and all are photo-only.
- Depth (B19) is not available from phone photos: research result only.

## Code

[code/train_b18_tapped.py](code/train_b18_tapped.py) `--variant B18 | B19`, built from 021's script (same B11 protocol, same checks). Checks without a GPU: the self-test passes for both variants (depth file fingerprint, 191 ingredients, 14 hidden-type ingredients, median list 18 items, shares only inside the list, food guess gives no gradient to the main model, losses decrease); with 013's stored `B11Model` and a stand-in for CLIP, one step updates the selected CLIP parts, B11's branches, the depth branch and the new output, leaves the frozen CLIP parts and B11's own final layer unchanged, and a saved and reloaded model gives identical predictions and food guesses.

## Setup

- Contributor: xychen5165 (design, script, write-up); runs: YifeiDorthy, 2026-12-05/06 (records, commands and checks in [results/](results/README.md))
- Data: `train.csv` (2,135), `dev.csv` (538, 182 plate groups); the test split is not used.
