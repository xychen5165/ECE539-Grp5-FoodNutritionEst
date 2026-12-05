# Photo-to-meal recommendation demo

This branch runs a single meal through food segmentation, B11 nutrition estimation, daily intake tracking, and portion ranking. The demo uses a fixed prior intake and an illustrative dinner menu.

## Verified example

On Nutrition5k image `dish_1562691538`, the workflow detected crop `[0, 135, 533, 445]`. B11 estimated **197.35 kcal** and the tracker computed **352.65 kcal** remaining. The planner recommended **half a rice bowl and one oat cup**. [Full GitHub Actions run](https://github.com/xychen5165/ECE539-Grp5-FoodNutritionEst/actions/runs/47472676096)

## Run locally

Install the [segmentation dependencies](../A_food_segmentation/requirements.txt) and OpenCLIP 2.24.0 in the same Python environment. Provide the official SAM ViT-B and OpenAI ViT-B/16 weights, plus the team’s original B11 `seed0.pt`. See the [segmentation setup](../A_food_segmentation/README.md) and [B11 checkpoint manifest](../experiments/013-b-clip-vitb16/artifact-manifest.json).

~~~sh
python -m pip install -r A_food_segmentation/requirements.txt 'open_clip_torch==2.24.0'
python -m final.run_abcd \
  --image path/to/rgb.png \
  --sam-checkpoint path/to/sam_vit_b_01ec64.pth \
  --decoder-checkpoint A_food_segmentation/model_weights/food_decoder_no_prompt.pt \
  --clip-weights path/to/ViT-B-16.pt \
  --b11-checkpoint path/to/seed0.pt \
  --device cpu --confirmed-fraction 1
~~~

The command prints JSON with the crop bounds, B11 estimates, tracker summary, and ranked recommendation. `--confirmed-fraction 1` records the full photographed portion in the example log.

The [live integration workflow](../.github/workflows/b11-live-integration.yml) runs the full image-to-recommendation path. The [replay workflow](../.github/workflows/b11-mock-integration.yml) checks the C and D handoff with an archived B11 prediction. These checks cover one illustration. The 506-dish final test remains separate.
