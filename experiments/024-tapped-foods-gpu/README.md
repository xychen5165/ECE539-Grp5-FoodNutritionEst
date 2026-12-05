# 024 - Food list on B11 and on B11 + depth (B18, B19)

Status: **Planned.** Script written and checked without a GPU; runs pending (YifeiDorthy, B11 environment).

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

- Contributor: xychen5165 (design, script); runs: YifeiDorthy (pending)
- Data: `train.csv` (2,135), `dev.csv` (538, 182 plate groups); the test split is not used.
