# Experiment results summary

> Overview of all experiments (001–018): [README.md](../README.md). This file is the original B4–B12 summary.

Owner: YifeiDorthy. Updated November 30, 2026. All figures below are development results; final-test images and labels have not been evaluated.

## What is best now?

**Lowest computed development score: B11 three-model seed-average predictions, 0.2687387.** This is a post-hoc arithmetic average of the three existing B11 outputs for each image, not new training or independent final-test confirmation. [Full-precision predictions and metrics](../013-b-clip-vitb16/results/ensemble/metrics.json).

**Best single-model method by three-run mean: B11, 0.2778 +/- 0.0002.** It uses official CLIP ViT-B/16, shared original/crop visual encoder, two 512-to-64 regression branches, a positive five-target head, and last-two-visual-block adaptation. Keep it as the reference; this is not a deployed app change.

**Lowest individual training run: B12 seed 1, 0.2752, epoch 30.** B12 across all seeds is 0.2790 +/- 0.0045 and did not establish improvement over B11; do not select a method by its luckiest seed.

## Comparable three-seed development records

| Condition | Change | Mean +/- sample SD |
|---|---|---:|
| [B4](../006-b-natural-crop/README.md) | Natural original/crop dual view | 0.3255 +/- 0.0020 |
| [B5](../007-b-partial-clip-finetune/README.md) | Last visual block adaptation | 0.3169 +/- 0.0048 |
| [B6](../008-b-two-block-clip/README.md) | Last two ViT-B/32 visual blocks | 0.2996 +/- 0.0017 |
| [B7](../009-b-full-visual-clip/README.md) | Full visual adaptation | 0.2994 +/- 0.0018 |
| [B8](../010-b-gated-residual/README.md) | Frozen-feature gated residual fusion | 0.3307 +/- 0.0027 |
| [B9](../011-b-log-huber/README.md) | Log targets / Huber | 0.3435 +/- 0.0019 |
| [B10](../012-b-energy-consistency/README.md) | Energy consistency penalty | 0.3428 +/- 0.0025 |
| [B11](../013-b-clip-vitb16/README.md) | Official ViT-B/16 encoder package | 0.2778 +/- 0.0002 |
| [B12](../014-b-mass-density/README.md) | Predicted mass x nutrient density + auxiliary loss | 0.2790 +/- 0.0045 |
| [B13](../017-b13-composition/README.md) | Predicted mass x ingredient shares and training-only nutrient table | 0.2819 +/- 0.0023 |

These conditions share the canonical 2,135 train / 538 dev split (182 inferred dev groups). Historical Colab/server runtime and encoder feature-extraction differences are disclosed in individual records. This table alone is not an isolated attribution of every difference. Earlier baseline/input studies remain in the [experiment index](../README.md).

## Why the numbers differ

- 0.2778: train B11 three times and average their separate errors.
- 0.2687: average the three B11 prediction vectors for each dish, then calculate the error of that combined predictor. Deployment would require three model forwards/checkpoints.
- 0.2752: one selected B12 run; the other B12 seeds must not be discarded.

The headline metric is mean(MAE_energy / train_mean_energy, MAE_protein / train_mean_protein, MAE_carbohydrate / train_mean_carbohydrate, MAE_fat / train_mean_fat). Mass is separate. It is not average per-dish percentage error or classification accuracy.

## Main findings and limits

- B11 versus B6: about 7.25% relative mean-score reduction; all three paired group-bootstrap intervals favor B11. Encoder/weights package comparison, not patch size alone.
- B12 versus B11: 0.2790 versus 0.2778; all three primary paired intervals contain zero. Per-gram density errors decreased, but whole-dish nutrition did not improve. This tests this fixed version/budget, not the impossibility of mass-density methods.
- B13 versus B11: 0.2819 versus 0.2778; all three paired intervals contain zero. Ingredient-composition supervision did not establish improvement at this fixed budget. [Results and intervals](../017-b13-composition/results/RUN_NOTES.md).
- Worst 54/538 B11 dishes contribute 33.5% of total error. Keep all dev samples; deleting difficult cases is not a model improvement.
- Current crop bboxes retain all annotated food pixels on 103 annotated dev images; this does not prove all mask contours or backgrounds are correct. Only 45 archived mask versions exactly match handoff hashes.
- D1 neighboring-food sensitivity: true 96 g; original B11 predicts 230 g; selected neighbor-strip occlusion in both inputs gives 131-143 g, while equal-area sham gives 194-201 g. One manually chosen dev case is not an automated method or a dataset-wide score.
- True-mass oracle 0.2388 is diagnostic and uses the answer; never report it as deployable performance.

All settings, negative outcomes, checkpoint selection and post-hoc diagnostics are retained. Repeated dev use means independent final evaluation is still required under the team protocol. Shared A/B/C/D product code and splits are unchanged. The author requested main integration on November 29, 2026; verified records were fast-forward merged at 5cec389. Independent teammate review has not been recorded, and no approval is claimed.

## Evidence and reproduction

[B11](../013-b-clip-vitb16/README.md) · [B11 ensemble](../013-b-clip-vitb16/run-records/B11-ensemble.md) · [B12](../014-b-mass-density/README.md) · [Error/neighbor diagnostics](../015-b-dev-error-analysis/README.md) · [CPU-only record verification](../013-b-clip-vitb16/RUN.md) · [Supplementary development log](DEVELOPMENT_LOG.md).

Large weights, raw RGB/crops, edited images, masks and feature arrays remain in the approved external server storage; hashes and access instructions are in each artifact manifest. This owner-authorized publication contains records and code only; no new training or final-test evaluation occurred during packaging.

B13 was subsequently integrated at the owner's request on November 30, 2026. Its completed training used the same canonical train/dev split and fixed B11 budget. [B13 run record](../017-b13-composition/RUN.md). The best-method and ensemble conclusions above are unchanged.
