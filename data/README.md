# Data

The implemented photo-estimation system uses [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) Cafe 1 overhead RGB images and dish/ingredient nutrition metadata. Gordon menu data is used downstream for recommendations, not as labels for arbitrary meal photos.

## Inputs and targets

The image source is `imagery/realsense_overhead/<dish_id>/rgb.png`. Final B18 inference uses the original RGB and a natural crop from A's predicted food mask. Targets are mass (g), energy (kcal), protein (g), carbohydrate (g), and fat (g). Mass is evaluated separately from the four nutrients used for daily tracking and meal planning.

B18's vocabulary, per-gram nutrient table, feature normalization, and target scales are fitted on training dishes. Its assisted evaluation uses ingredient annotations to simulate correct visible-food lists and user additions; these are additional information conditions, not unrestricted photo-only predictions.

## Formal split manifests

| Manifest | Dishes | Inferred physical plates | Use |
|---|---:|---:|---|
| [train.csv](splits/train.csv) | 2,135 | 746 | Fit model parameters and training-derived statistics |
| [dev.csv](splits/dev.csv) | 538 | 182 | Choose settings/checkpoints and conduct development comparisons |
| [test.csv](splits/test.csv) | 506 | 204 | Fixed-model final evaluation; kept separate from model selection |

The [split guide](splits/README.md) documents eligibility, exclusions, grouping rules, CSV fields, and rebuild commands. [summary.json](splits/summary.json) records counts and fingerprints. Related incremental photos are grouped to reduce leakage; test-linked training candidates are excluded. Grouping is inferred and can miss repeat plates.

The initial proposal's approximate 640/160/200 subset was superseded by these manifests. Development data supported method and checkpoint selection. The completed [experiment 027](../experiments/027-heldout-test/README.md) then evaluated all 506 formal test dishes with those weights and the evaluation protocol fixed. It reports normalized nutrient MAE of 0.2799 for B11 and 0.2627 for B18 with simulated additions; the paired interval includes zero. These test measurements remain separate from the historical development scores. The notebook's Part 2 covers development evaluation, while Part 4 reruns the independent test from prepared inputs.

## Segmentation subset

A uses 454 annotated training dishes and 103 annotated development dishes, excluding test and test-linked plates. Its human-mask source, pinned assignments, preparation instructions, and development comparison are documented in [A's protocol](../A_food_segmentation/method_comparison/protocol/README.md) and [method comparison](../A_food_segmentation/method_comparison/COMPARISON.md). Segmentation IoU and nutrient MAE measure different stages.

## Access and preparation

For the integrated inference demo, [notebook Setup](../final/Final_results_with_Pipeline_demo.ipynb) downloads assets from the configured [shared Drive folder](https://drive.google.com/drive/folders/1hLvzQw2h0uXg5mgshqAopj_o76ACAHY5?usp=drive_link), including model weights, logs, the bundled photo, and the development evaluation bundle. Internet and shared-folder access are required. Uploading the notebook alone does not upload its data.

Part 2 expects the configured `dev_eval_bundle.zip` to provide `dev_manifest.json` plus the referenced original/cropped images. If the expected development manifest is unavailable, the current notebook explicitly displays historical references instead of running batch evaluation.

Part 4 locates or downloads `test_eval_bundle.zip`: 506 original RGB images, fixed SAM crops, labels, and simulated food-list inputs. It contains no saved predictions or report metrics. Part 4 computes new B11/B18 predictions with the three development-selected checkpoints, then repeats the frozen C/D replay. For fresh SAM preprocessing, follow experiment 027 instead. The [final notebook guide](../final/README.md#independent-test-reproduction-part-4) gives both paths.

For dataset preparation or training reproduction:

1. Follow Nutrition5k's official download instructions and source terms. Keep metadata/images in a configurable external data root.
2. Use the [formal split rebuild instructions](splits/README.md#rebuild) for the metadata and calorie-lens grouping input.
3. [src/download_photos.py](../src/download_photos.py) supports the project's overhead-image preparation; use the repository's recorded commands and the intended data root.
4. For B18, use the [recorded training source setup, input hashes, and commands](../experiments/024-tapped-foods-gpu/results/RUN_NOTES.md). Original/crop inputs were reused from the matched B11 run. Historical server paths identify the executed run and need mapping to available local assets. Earlier B scripts have moved to [legacy-b](../experiments/legacy-b/README.md); restore its recorded workspace before running their historical commands.

## Storage and provenance

Keep raw images, crops, feature arrays, large external checkpoints, credentials, and private intake/profile records outside the public repository. Keep split manifests, small metrics/predictions, commands, source/checkpoint fingerprints, and run records in Git. The selected A decoder weights are tracked under [A model_weights](../A_food_segmentation/model_weights/README.md).

The [final architecture](../docs/architecture.md) connects these data conditions to the deployed B18 demo and its evaluation limits.
