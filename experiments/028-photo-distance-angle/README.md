# 028 — Photo distance and viewing-angle case study

Status: **Completed; integrated into main.**

Four photos show the same plate of Redstone potatoes, scrambled eggs, and steamed broccoli. The photographer confirmed that no food was eaten or added between photos. The four views were selected before running the models.

This experiment tests how the deployed image pipeline responds to a change in framing or viewpoint. It uses the existing SAM decoder and B11/B18 checkpoints, with no training or model selection. The current model implementation is unchanged.

## Question and setup

- Contributor: YifeiDorthy; photographs and unchanged-plate confirmation supplied by the project owner.
- Execution: December 9, 2026, 20:37:53–20:38:30 UTC (14:37:53–14:38:30 America/Chicago); 37.43 seconds.
- Question: how much do fixed-model predictions change with framing and viewpoint on one unchanged plate?
- Source: base `c7c5ce6cc6fa85547d3d3c1e7aed2825ffc5affe`; result commit `31b0ab551a20439b18598c6a6f5cca9e23c45bd0`. Executed script hashes are in [run_receipt.json](results/run_receipt.json).
- Environment: Linux, Python 3.9.25, PyTorch 2.8.0+cu128, NumPy 2.0.2, OpenCLIP 2.24.0; NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition; batch 4, FP16 autocast.
- Data: four original photographs selected before inference, outside Nutrition5k's train/dev/test splits; no nutrition or segmentation ground truth. IDs, sizes and hashes are in [selection.json](photos/selection.json) and [protocol.json](protocol.json).
- Seeds: fixed checkpoints 0/1/2, separately evaluated; 36 photo/model-condition/seed rows.
- Training/loss: not applicable; all weights and training-derived vocabulary/statistics remain frozen. No new fitting or checkpoint selection.
- Exact reproduction commands: see **Run** below. The receipt records runtime and input/weight fingerprints; commands use caller-supplied external weight paths.

## Comparisons

| Pair | Reference | Comparison |
| --- | --- | --- |
| Framing distance | IMG_3884: farther, approximately overhead | IMG_3885: closer, approximately overhead |
| Viewpoint | IMG_3888: higher landscape view | IMG_3887: lower oblique landscape view |

These are qualitative capture conditions. Camera distance and tilt were not measured, and lighting, framing, plate coverage, and perspective also vary. The closer overhead photograph clips part of the plate rim. The ruler in the photographs is not used as a scale input.

## Fixed settings

- Use the existing epoch-12 SAM mask decoder without point or box prompts, followed by a natural crop with a 10% margin. Both the original image and the crop go to each nutrition model.
- Evaluate the same selected B11 and B18 seeds 0, 1, and 2 used in the final evaluation. Report all three seeds; no seed is selected using these photographs.
- B18 automatic review uses the full trained vocabulary, the existing hidden-ingredient keyword rule, and presence probability 0.3 with a top-one visible fallback. It does not use the annotation-assisted menu65 lists from the dataset evaluation.
- The reviewed condition adds the same three reported food names to each photo's model suggestions. Original suggestions remain, including incorrect ones. Ingredient amounts remain model estimates and total predicted mass stays fixed during review.
- The vocabulary maps Redstone potatoes to `roasted potatoes` and steamed broccoli to `broccoli`; `scrambled eggs` is already supported. The potato entry is a proxy, not a verified recipe-specific nutrition record.

## Reading the results

`results/predictions.csv` contains every photo, model condition, and seed (36 rows). `comparison.json` stores the mean and sample standard deviation across the three seed predictions for each view. Error bars are seed standard deviations, not confidence intervals. Averaging here describes three models' responses to a photo; it does not change the deployed predictor.

For each matched seed and target, the paired change is comparison minus reference. Its symmetric percentage change is `100 * abs(comparison - reference) / mean(comparison, reference)`. The reported percentage is the mean of these three per-seed changes. It is not a percentage prediction error or MAE, because the plate's true mass and nutrient values were not measured.

The segmentation grid shows the exact original → predicted mask → natural crop handoff. The prediction figure shows the resulting mass and nutrition estimates. A smaller pairwise change indicates greater consistency for that pair, but cannot establish greater accuracy. Four views of one plate do not establish general robustness or an isolated effect of distance or angle.

## Evidence

- Predictions: [predictions.csv](results/predictions.csv), with photo IDs and seeds; no true nutrient labels exist for these photos.
- Metrics: [comparison.json](results/comparison.json); units are grams, kcal, and symmetric percentage changes, not accuracy or MAE.
- Intermediate outputs: [segmentation.json](results/segmentation.json), [masks](results/masks/), and [ingredient predictions](results/ingredient_predictions.json).
- Execution/environment and protected weight hashes: [run receipt](results/run_receipt.json); arithmetic checks: [verification.json](results/verification.json).
- External weights: B11/B18 assets use the [final notebook shared folder](https://drive.google.com/drive/folders/1hLvzQw2h0uXg5mgshqAopj_o76ACAHY5). SAM setup and selected decoder access are documented in [component A](../../A_food_segmentation/README.md). The runner verifies all weight hashes; no weights are fitted here.
- Training logs/curves: not applicable (inference only).

## Outcome and interpretation

[RESULTS.md](RESULTS.md) reports framing-sensitive mass estimates and a ruler
incorrectly included in the distant-view mask. Common food additions reduce some
viewpoint-related nutrient variation but cannot change predicted mass or remove
false proposals. Capture guidance and editable proposal removal are possible
follow-ups, not evaluated improvements. This four-photo case does not establish
accuracy or an isolated causal effect of camera distance/angle.

## Saved results

The completed experiment and its interpretation are in [RESULTS.md](RESULTS.md). Both numerical result files and figures are included, so no model execution is needed to inspect the findings.

![Original, mask, and crop comparison](results/figures/segmentation_comparison.png)

![Prediction comparison](results/figures/prediction_comparison.png)

## Run

Use the final notebook's Setup environment, CUDA, `open_clip_torch==2.24.0`, and the existing fixed SAM/CLIP/B11/B18 weights. From the repository root:

```bash
python experiments/028-photo-distance-angle/code/run_experiment.py \
  --sam /path/to/sam_vit_b_01ec64.pth \
  --decoder /path/to/food_decoder_no_prompt.pt \
  --b11-dir /path/to/B11_original/checkpoints \
  --b18-dir /path/to/B18_weights \
  --clip-cache /path/to/clip \
  --output /tmp/photo-view-run

python experiments/028-photo-distance-angle/code/verify_results.py --output /tmp/photo-view-run
python experiments/028-photo-distance-angle/code/render_results.py --output /tmp/photo-view-run
```

Choose a new output directory for each run. The runner verifies photo, runtime-source, and checkpoint hashes, generates fresh SAM masks and crops, and checks that protected weights remain unchanged. Full-resolution intermediate crops are regenerated and kept in the run directory; only the masks, numerical results, and summary figures are saved with the branch.

The original photos are full-resolution sRGB JPEG conversions from the photographer's HEIC files. `photos/selection.json` records the pre-inference choice; `protocol.json` records the photo checksums, pairs, food-name mapping, and fixed settings. `results/run_receipt.json` and `results/verification.json` record the executed run and independent arithmetic checks.

Source: existing Stage A runtime and experiment 027 checkpoint loader inherited from the base main revision recorded in `protocol.json`; these source files are reused without modification.
