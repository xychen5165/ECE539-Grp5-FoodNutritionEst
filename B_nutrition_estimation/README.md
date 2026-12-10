# B — Current B18 nutrition inference with B11 fallback

This package implements the nutrition stage of the
[final demonstration notebook](../final/Final_results_with_Pipeline_demo.ipynb).
It contains only the current B18 runtime and the B11 fallback. Earlier training,
feature, depth, and ablation scripts are preserved under
[experiments/legacy-b](../experiments/legacy-b/README.md); recorded experiment
results and training sources remain in their numbered experiment directories.

## Behavior

1. A supplies the original RGB image and its natural food crop (mask bounding box
   plus 10% margin). Both views use CLIP ViT-B/16.
2. B18 proposes visible foods at probability 0.3, retaining the highest-ranked
   visible food if none reaches the threshold. Hidden-type ingredients remain
   available according to the checkpoint's keyword rule.
3. Confirm the suggestions, optionally adding food names or 1-based IDs. Existing
   suggestions remain. B18 redistributes the same predicted total mass and
   recomputes nutrients from ingredient grams.
4. Explicitly skip review (`/skip` or `None`) to use B11 direct regression.
   **Confirming an empty additions list is still B18**, matching Enter in the
   notebook. Missing B11 weights cause an error, not unreviewed B18 fallback.
5. Pass the selected whole-plate prediction to C only after confirmation. C
   applies the consumed fraction and performs daily bookkeeping; D plans meals.

## Use

Install the [current inference environment](../README.md#current-inference-environment).
Obtain B18 `seed0.pt` and `B11_original/` from the
[shared assets](https://drive.google.com/drive/folders/1hLvzQw2h0uXg5mgshqAopj_o76ACAHY5).
Use seed 0 for the notebook's single-photo demonstration; it is not an ensemble.

```python
from PIL import Image
from B_nutrition_estimation import load_b18, load_b11, predict_meal
from B_nutrition_estimation.b18_runtime import predict_reviewed

b18 = load_b18(
    "/path/to/B18_weights/seed0.pt", "/path/to/clip", device="cpu",
    expected_sha256="55e85f16a046977512659a28225853ffe79244aeb5a488deeefbef1982de76c7",
)
b11 = load_b11("/path/to/B11_original", "/path/to/clip", device="cpu")
photo, crop = Image.open("meal.jpg"), Image.open("crop.png")
preview = predict_reviewed(b18[0], b18[1], photo, crop, b18[2]["ingredients"])
print(preview["auto_proposals"])
review = input("Add foods or IDs; Enter confirms; /skip uses B11: ")
result = predict_meal(photo, crop, review=review, b18=b18, b11=b11)
print(result["prediction"])  # mass_g, energy_kcal, protein_g, carbohydrate_g, fat_g
```

The loader uses the same model definitions, CLIP presets, preprocessing and FP32
prediction arithmetic as notebook Part 3. `predict_meal` accepts a review decision
from its caller; it does not itself display UI, run SAM, log consumption or fetch
menus. Use the notebook for those integrated stages. The notebook remains the
self-contained pinned report reproduction entry point; it is not silently
redirected to newly edited main code.

B18 returns full ingredient grams and before/after nutrients. Both paths return
`prediction`, `used_b11_fallback`, `food_review_skipped`, and `mode`. With B11,
`ingredient_grams` is `None`. No ground-truth labels are inference inputs.

## Training and evidence

- [024 training source and original run setup](../experiments/024-tapped-foods-gpu/results/RUN_NOTES.md): B18/B19, three seeds, development-selected weights. Training requires the recorded historical workspace; it is not part of the live inference package.
- [026 development replay](../experiments/026-b18-system-evaluation/README.md).
- [027 fixed-model test](../experiments/027-heldout-test/README.md): normalized MAE 0.2799 for B11 and 0.2627 for simulated-additions B18; paired interval includes zero and no downstream improvement was established.
- [028 photo consistency case](../experiments/028-photo-distance-angle/README.md).
- [Runtime tests](../tests/test_b18_runtime.py): CPU model parity and review/fallback behavior without downloads. These are not a fresh GPU checkpoint evaluation.
