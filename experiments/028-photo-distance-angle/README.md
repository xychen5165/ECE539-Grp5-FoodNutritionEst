# Photo distance and viewing-angle case study

Four photos show the same plate of Redstone potatoes, scrambled eggs, and steamed broccoli. The photographer confirmed that no food was eaten or added between photos. The four views were selected before running the models.

This branch tests how the deployed image pipeline responds to a change in framing or viewpoint. It uses the existing SAM decoder and B11/B18 checkpoints, with no training or model selection. Main is unchanged.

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
