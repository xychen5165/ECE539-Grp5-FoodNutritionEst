# 021 - Depth on B11, alone and combined with earlier ideas

Status: **Planned.** Script written and checked without a GPU; runs pending (YifeiDorthy, B11 environment).

## Question

B11's remaining error is mostly on full, piled plates, repeated across a plate's photos (018 analysis). Depth is the only new information that helped on frozen features (020: 0.355 → 0.347). Does it help when CLIP adapts, and does it combine usefully with the earlier ideas?

## Runs (all on B11's setup: original + crop, ViT-B/16 blocks 10–11 trainable after 3 head-only epochs, same settings, seeds 0, 1, 2, 30 epochs)

| Run | B11 + … | Reason | Compared with |
|---|---|---|---|
| **B15** | Depth: 020's 16 height and volume numbers through a small branch (16 → 32), joined to B11's 128 numbers | Depth gives the amount a flat photo cannot show | B11 |
| **B16** | Depth + ingredient answer (016/017: mass × ingredient shares × per-gram table, + 0.1 × share cross-entropy) | Depth for how much, ingredients for what; without depth the amount was still a guess | B15 |
| **B17** | Depth + before → after pairs (018: 2,312 calorie-lens pairs, + 0.3 × change + 0.1 × added ingredients) | With depth, each pair also shows how much higher the plate got | B15 |

Not run, with reasons: pairs + lookup (no connection between them), ingredients + pairs (B14 already included an added-ingredient part, no gain), everything at once (cannot tell which part did what; only parts that each help are combined in a follow-up).

**On a laptop afterwards (no training):**
- Similar-dish lookup (019) on the exported features of B11 and B15.
- **Ingredients + lookup:** the ingredient models (B13 from 017, and B16) give the mass; nutrients per gram are copied from the most similar training dishes. Per-gram values do not depend on portion size, so copying them is reasonable, unlike copying amounts (019).
- Averages of models (B11 + B13 gave 0.261 vs 0.269).

**Also requested (optional, not needed for B15–B17):** where the food is in each photo: Part A's food-only masks (`mask.png`; the bare plate counts as background), or the natural-crop boxes as a fallback, for measuring food volume from depth inside the food area (planned follow-up: mass = measured volume × density). No new segmentation is run.

## How results are judged

- Normalized nutrient error, 3-seed mean, paired plate-group bootstrap seed by seed: B15 vs B11; B16 and B17 vs B15. A gain counts when it is better in all three seeds or by more than about 0.01.
- Pile plates: error on photos of 400 g or more, the predicted-vs-true mass slope (B11: 0.83), and the share of error shared within plates (B11: 53–66%).
- Depth is not available from phone photos: these are research results; the app keeps B11 (or the B11 + B13 average).

## Inputs

- Depth numbers: [data/splits/train_dev_depth_features.csv](../../data/splits/train_dev_depth_features.csv) (2,673 training and development dishes; one training dish has an empty depth file in the dataset and gets the training median). SHA-256 `5cfce1a9d156e9211701536e7e266a0c48adc76c5da55f0ce90c0c299762fa05`; the script refuses a different file.
- Pairs: [data/splits/train_sequence_pairs.csv](../../data/splits/train_sequence_pairs.csv) (018).

## Code

- [code/train_b15_depth.py](code/train_b15_depth.py) `--variant B15 | B16 | B17`. Imports B11's own code unchanged; the new layers start from separate seeded generators. Each seed also saves `features_seed<N>.npz` (the 160 numbers before the final layer, predictions and, for B16, grams per ingredient) for the lookups.
- [../019-similar-dish-lookup/code/export_b11_features.py](../019-similar-dish-lookup/code/export_b11_features.py) `--model B11 | B13` for the existing models' features.

Checks done without a GPU: the self-test passes for all three variants (depth file fingerprint, 2,312 pairs, 191 ingredients, losses decrease, B11's unused final layer stays unchanged); with 013's stored `B11Model` and a stand-in for CLIP, one training step updates CLIP, B11's branches, the depth branch and the new final layer (and the pair layer in B17), and a saved and reloaded model gives identical predictions and features. The B13 export rebuilds 017's final layer exactly (same stored names and outputs). Not checked: the GPU runs.

## Setup

- Contributor: xychen5165 (design, scripts); runs: YifeiDorthy (pending)
- Data: `train.csv` (2,135), `dev.csv` (538, 182 plate groups); the test split is not used.
