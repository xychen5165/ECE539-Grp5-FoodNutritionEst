# 020 - Adding simple height and volume numbers from the depth images (pilot)

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: Completed pilot on frozen CLIP ViT-B/32 features (development set).

**Result:** 16 simple numbers measured from Nutrition5k's overhead depth images (heights and volume above the plate's base) lower the error from **0.3550 to 0.3468** when added to the same network's CLIP features: better in all three seeds, clearly in one. Mass improves most (49.2 → 46.9 g). On their own the depth numbers score 0.576. They do **not** fix the underestimation of big plates.

## Question

Experiment 018's analysis showed that B11's largest errors are on full or crowded plates and calorie-dense foods, which a flat photo shows poorly: how high the food is piled is not visible. Nutrition5k's overhead camera also recorded depth. Does height information help?

## Data

- `depth_raw.png` for every training and development dish (2,673 files, about 0.5 GB), downloaded next to the photos by [download_depth.py](../legacy-b/snapshot/B_nutrition_estimation/download_depth.py). Test depth images were not downloaded.
- 16-bit distance from the camera in units of 0.1 mm (checked on one dish: table about 419 mm, paper on the scale about 373 mm, food up to about 9 cm above the paper).
- The plate stands on a raised scale covered with paper, so heights are measured from the paper, found as the largest peak of depth values in the central part of the image.
- One training dish (`dish_1564159636`) has an empty depth file in the dataset; it gets the training median of each depth number so every condition uses the same 2,135 training dishes.

Example (photo and height above the paper; red = higher):

![photo and height map](depth_example.png)

## Method

16 numbers per photo, fixed before looking at results: share of the image above 3, 10, 20, 30 and 50 mm; volume (sum of heights) above 3 mm and of the part above 10 mm (log); median, 90th and 99th percentile, maximum and spread of the heights above 3 mm; number of pixels above 3 mm (log); camera-to-paper distance; share of pixels without a reading; share above 10 mm in the central box. Standardized with training statistics.

Same network and settings as 016's P0 and 018's S0: 512 (+16) → 128 (ReLU, dropout 0.5) → 5, AdamW, learning rate 0.001, weight decay 0.001, batch 32, 30 epochs, best development epoch, seeds 0, 1, 2. The CLIP-only condition reproduces P0 exactly.

## Results (development set, 538 dishes)

| Condition | Normalized nutrient error | Seeds 0 / 1 / 2 | Mass | Energy | Protein | Carbohydrate | Fat |
|---|---|---|---|---|---|---|---|
| D0 CLIP only | 0.3550 | 0.3555 / 0.3558 / 0.3538 | 49.2 g | 72.6 kcal | 6.85 g | 6.62 g | 5.34 g |
| **D1 CLIP + depth** | **0.3468** | 0.3470 / 0.3457 / 0.3476 | **46.9 g** | **70.3 kcal** | **6.49 g** | **6.50 g** | 5.35 g |
| D2 depth only | 0.5759 | 0.5763 / 0.5764 / 0.5751 | 69.9 g | 122.7 kcal | 11.65 g | 10.03 g | 8.52 g |

Paired comparison, D1 minus D0 (plate-group bootstrap, 95% interval): seed 0 −0.009 [−0.023, +0.006], seed 1 **−0.010 [−0.021, −0.000]**, seed 2 −0.006 [−0.014, +0.002].

Big plates (photos of 400 g or more, 64): mean signed mass error −43% (D0) vs −40% (D1) of a typical dish; predicted-vs-true mass slope 0.76 vs 0.78. The pull toward an average plate remains.

## Findings

- **Depth adds real information:** a small gain in all three seeds (clear in one), mostly in mass, energy and protein. Fat does not improve, as expected (hidden oil has no height).
- **The simple numbers are too coarse for big plates.** They describe the whole image (plate, rim and any neighbouring food together) rather than the food itself, so they cannot correct the underestimation of large, crowded plates.
- **Depth alone (0.576)** is much better than the median guess (0.737) but far behind the photo: what the food is matters more than its height.

## Limitations

- Pilot on frozen ViT-B/32 features and hand-made depth numbers; not applied to B11. A stronger test would measure height only inside Part A's food mask, or feed the depth image to the network as an extra channel (GPU).
- **Not usable in the app:** ordinary phone photos have no depth. This is a research comparison for the report, not a change to the deployed model.

## Setup

- Contributor: xychen5165; 2026-12-02 (America/Chicago)
- Code: [B_nutrition_estimation/train_depth_features.py](../legacy-b/snapshot/B_nutrition_estimation/train_depth_features.py) (uses `train_one_seed` from `train_sequence_pairs.py` with no pair training), [B_nutrition_estimation/download_depth.py](../legacy-b/snapshot/B_nutrition_estimation/download_depth.py); scored with [src/evaluate.py](../../src/evaluate.py)
- Features: `clip_vitb32_original.npz` (fingerprint `49225c72281ef059`, from 002); depth numbers cached locally in `depth_features_train_dev.npz` (not in Git)
- Data: `train.csv` (2,135) and `dev.csv` (538, 182 plate groups). The test split is not used.
- Environment: laptop processor, [requirements.txt](../../requirements.txt); depth numbers about a minute, each condition about a minute

Commands:
```
python B_nutrition_estimation/download_depth.py
python B_nutrition_estimation/train_depth_features.py --inputs clip --name 020-depth-volume/D0-clip-only
python B_nutrition_estimation/train_depth_features.py --inputs both --name 020-depth-volume/D1-clip-plus-depth
python B_nutrition_estimation/train_depth_features.py --inputs depth --name 020-depth-volume/D2-depth-only
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/020-depth-volume/D1-clip-plus-depth experiments/020-depth-volume/D0-clip-only
```

## Evidence

Each condition folder has `metrics.json`, `training_log.csv` and `dev_predictions_seed<N>.csv`; D1 has `paired_vs_D0.json`.
