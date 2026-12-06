# Experiment 024: B18 and B19 run notes

Status: both registered variants completed. B18 and B19 each ran seeds 0, 1 and 2 for 30 epochs, after a successful one-epoch GPU smoke run. Training settings, data splits and the supplied training script were unchanged.

This is the current combined record. [RUN_NOTES_B18.md](RUN_NOTES_B18.md) preserves the original B18-only stage record verbatim, including its historical statement that B19 had not yet run. [RUN_NOTES_B19.md](RUN_NOTES_B19.md) records the subsequently authorized B19 follow-up. Historical no-publication flags in captured logs/JSON describe the training stage; this branch publication is a later, separately authorized step. Neither main nor xin-workspace is modified by the result commit.

## Outcome

| Inference list | B18 mean ± sample SD | B19 mean ± sample SD |
| --- | --- | --- |
| tapped | 0.2365 ± 0.0043 | 0.2309 ± 0.0041 |
| auto | 0.5153 ± 0.0138 | 0.5186 ± 0.0376 |
| auto-adds | 0.2555 ± 0.0013 | 0.2532 ± 0.0050 |
| menu65 | 0.5049 ± 0.0112 | 0.4993 ± 0.0044 |
| all | 0.5447 ± 0.0191 | 0.5358 ± 0.0090 |

| Reference | Mean ± sample SD |
| --- | --- |
| B11 | 0.2778 ± 0.0002 |
| B15 | 0.2705 ± 0.0008 |
| B16 | 0.2685 ± 0.0006 |

All scores use the same 538 development dishes and 182 inferred plate groups. They are means of three individual seed scores, not ensemble scores. Normalized nutrient MAE averages energy, protein, carbohydrate and fat MAEs divided by training means; mass is separate. These are not per-dish percentage errors or accuracy.

B18 tapped improves on B11 in all three registered paired intervals. B19 tapped improves on B15 and B16 in all three registered paired intervals for each reference. B19 has a slightly lower point mean than B18, but an additional B19-versus-B18 paired comparison was not run. Auto and menu-only modes remain much worse than the original photo-based references. No final-test evaluation or comparison claiming superiority over the Nutrition5k paper was performed.

Tapped and auto-adds use annotated visible ingredients to simulate user confirmation/additions. They are assisted conditions, not measured real-user behavior. The 65-item candidate menu is simulated from Nutrition5k and contains the dish ingredients; it is not a live Gordon menu. Auto uses this candidate menu. All 14 hidden-type ingredients are offered on every plate. All five lists are inference conditions on the tapped-trained model, not five independent training runs.

## Training and evaluation protocol

B18 uses the B11 original-image and natural-crop branches (two 512→64 projections), with CLIP ViT-B/16. B19 adds 16 depth features through a 16→32 branch. The fused dimensions are 128 and 160 respectively. The new output predicts total mass and list-restricted ingredient shares, then calculates nutrients with a training-only per-gram table. B11's original final output layer is unused.

Loss: normalized five-target L1 + 0.1 × share cross-entropy + food-presence BCE. The presence classifier receives detached fused features and cannot update the main prediction network through its own loss. Training-only fitting is used for normalization, ingredient vocabulary/table, target scales and missing-depth imputation.

Both variants: 2,135 train dishes; 538 dev dishes; batch 8 × four accumulation steps; 30 epochs; seeds 0/1/2; three head-only warmup epochs; AdamW; head LR 0.001; selected CLIP LR 0.00001; weight decay 0.001; dropout 0.5. After warmup, visual blocks 10/11, post-LN and projection are trainable; remaining visual parameters and the text tower are frozen. Best epoch is chosen by tapped dev score. Checkpoint reload and parameter-freeze/update checks passed for all six runs.

## Source and inputs

Result branch base: `4cabd8f4e0859da4868381bb0cebaccdbc14659f`. Restored B11 source base: `94249505a0853cef0494b183ef976c11ec246384`. Training-script SHA-256: `86e99ec4783a78a84f6a0faf8d2fa37e24454d6e8618c29781da36ce64067956`. Depth SHA-256: `5cfce1a9d156e9211701536e7e266a0c48adc76c5da55f0ce90c0c299762fa05`.

The source used for GPU execution was a detached worktree of the recorded B11 source commit, with experiments/024-tapped-foods-gpu/code/train_b18_tapped.py copied unchanged into B_nutrition_estimation/. Reproduction must retain that source setup rather than assuming arbitrary later main changes are equivalent.

Original RGBs, fixed natural crops, official CLIP caches, and B11 input features were reused from their existing folders. They were not regenerated. See preflight.json and preflight_B19.json for paths, hashes and the formal B11 feature manifest used for verification. Raw data and checkpoints are not included in this branch. The original source files outside results/ remain unchanged.

## Setup and exact run commands

Recorded environment: Python 3.9.25, PyTorch 2.8.0+cu128, OpenCLIP 2.24.0, NumPy 2.0.2; one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, CUDA 12.8, device 0. No packages were installed, upgraded or removed. Detailed records: environment.json and environment_B19.json.

The recorded commands below use the original folder paths. To reproduce in a new environment, provide the same hashed inputs and caches, use a fresh output root, and adjust only paths. Do not reuse an already populated output folder. No test input is required.

The fixed CPU self-test passed for both architectures before B18. B19 reused it after script and input hashes were reverified. The per-seed initialization boundaries are not emitted by the unchanged training script; observed epoch timings and their estimation limits are explicitly documented in the per-variant notes.

### B18 stage

**self-test** — start UTC `2026-12-05T18:56:44.899084+00:00`, finish UTC `2026-12-05T18:56:53.749848+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --self-test --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv
```

**smoke-B18** — start UTC `2026-12-05T18:56:53.750538+00:00`, finish UTC `2026-12-05T18:57:57.426770+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --variant B18 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv --output-root /home/yuyf/cs539/b18-tapped-20261205/run/smoke-B18 --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --epochs 1 --warmup-epochs 0 --seeds 0
```

**full-B18** — start UTC `2026-12-05T18:57:57.427602+00:00`, finish UTC `2026-12-05T19:26:55.289818+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --variant B18 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv --output-root /home/yuyf/cs539/b18-tapped-20261205/run/results --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --epochs 30 --warmup-epochs 3 --seeds 0 1 2
```

**paired_B18_vs_B11** — start UTC `2026-12-05T19:26:55.293919+00:00`, finish UTC `2026-12-05T19:26:56.474374+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B18 experiments/013-b-clip-vitb16/results/B11
```

**paired_B18-auto_vs_B11** — start UTC `2026-12-05T19:26:56.474717+00:00`, finish UTC `2026-12-05T19:26:57.646146+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B18-auto experiments/013-b-clip-vitb16/results/B11
```

**paired_B18-auto-adds_vs_B11** — start UTC `2026-12-05T19:26:57.646487+00:00`, finish UTC `2026-12-05T19:26:58.822553+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B18-auto-adds experiments/013-b-clip-vitb16/results/B11
```

### B19 stage

**smoke-B19** — start UTC `2026-12-05T20:12:41.215010+00:00`, finish UTC `2026-12-05T20:13:45.401003+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --variant B19 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv --output-root /home/yuyf/cs539/b18-tapped-20261205/run/smoke-B19 --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --epochs 1 --warmup-epochs 0 --seeds 0
```

**full-B19** — start UTC `2026-12-05T20:13:45.402390+00:00`, finish UTC `2026-12-05T20:42:44.137631+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/source`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b18_tapped.py --variant B19 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b18-tapped-20261205/checkout/data/splits/train_dev_depth_features.csv --output-root /home/yuyf/cs539/b18-tapped-20261205/run/results --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --epochs 30 --warmup-epochs 3 --seeds 0 1 2
```

**paired_B19_vs_B15** — start UTC `2026-12-05T20:42:44.141854+00:00`, finish UTC `2026-12-05T20:42:45.321661+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B19 experiments/021-depth-combinations/results/B15
```

**paired_B19_vs_B16** — start UTC `2026-12-05T20:42:45.321984+00:00`, finish UTC `2026-12-05T20:42:46.507978+00:00`, exit 0. Working directory: `/home/yuyf/cs539/b18-tapped-20261205/checkout`.

```bash
/home/yuyf/cs539/b6-env/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/024-tapped-foods-gpu/results/B19 experiments/021-depth-combinations/results/B16
```

## Integrity, warnings and deviations

B18's before/after audit verified 113 old B11/B13/021 run files unchanged. B19's before/after audit verified 195 pre-existing files, including B18 outputs and records, unchanged. Original feature arrays, input manifests and cached CLIP weights also match. See protected_files_check.json and protected_files_check_B19.json.

The first extra B18 audit referenced old B/32 preflight hashes. That reference was corrected to the formal B11 ViT-B/16 feature manifest before training; no inputs changed. Some setup SSH connections closed and were retried, with tmux existence checked to avoid duplicate jobs. Each variant's smoke/full training ran once. The existing timm import deprecation warning and the self-test tensor-to-scalar assertion warning were retained in the logs. No code or settings were changed to silence warnings.

No additional training variants, extra seeds, tuning, test-split evaluation, new segmentation or unregistered paired comparisons were run. The five inference lists and feature exports are those written by the supplied script. Detailed warnings, exact commands and timing limitations remain in the archived variant records.

## Stored artifacts and server locations

For each of B18/B19, the primary folder contains metrics.json, training_log.csv, three dev prediction CSVs and three small features_seed*.npz exports. Each of -auto, -auto-adds, -menu65 and -all contains metrics.json and three prediction CSVs. The six small exports contain learned fused vectors and model outputs for train/dev; they do not contain original images or B11 input feature arrays.

Run folders: /home/yuyf/cs539/b18-tapped-20261205/run/results/B18 and /home/yuyf/cs539/b18-tapped-20261205/run/results/B19. Checkpoints remain in each run's checkpoints/ subfolder. Smoke runs remain under /home/yuyf/cs539/b18-tapped-20261205/run/smoke-B18 and smoke-B19. Audit records remain under /home/yuyf/cs539/b18-tapped-20261205/audit. No server address or login is required in the repository.

The original execution used tmux sessions cs539-b18 and cs539-b19. Full training console logs are train_B18.log and train_B19.log. The five registered comparison JSONs are stored beside these notes. Paired comparisons use 1,000 plate-group bootstrap resamples with seed 0; differences are candidate minus reference.

This publication contains only experiment result records under results/. Source code, model weights, inputs, dependencies, shared splits, main and xin-workspace remain unchanged. No pull request is opened and no merge is performed. Teammate review remains pending.
