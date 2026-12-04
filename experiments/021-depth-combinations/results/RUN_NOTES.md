# 021 depth combinations: execution record

Design/scripts: xychen5165. Execution: YifeiDorthy. Development-set evidence only; no PR or merge is part of this handoff.

## Outcome

| Run | Technical change | Normalized nutrient MAE, mean ± sample SD over 3 seeds |
|---|---|---:|
| B11 | Reference, RGB + natural crop | 0.277833 ± 0.000208 |
| B15 | B11 + 16 depth features | 0.270500 ± 0.000819 |
| B16 | Depth + mass/ingredient-share output | 0.268533 ± 0.000611 |
| B17 | Depth + before/after pair losses | 0.283800 ± 0.002022 |

The metric averages energy/protein/carbohydrate/fat absolute errors normalized by their training means. Mass is a separate training target and physical MAE, excluded from this headline score. Lower is better; this is not average per-dish percentage error. Scores select the best dev epoch per seed, not independent final-test performance or ensemble results.

| Run | Seed | Best epoch | Score | Compared with | Paired difference | Paired 95% interval |
|---|---|---:|---:|---|---:|---|
| B15 | 0 | 20 | 0.2696 | B11 | -0.0081 | [-0.0181, +0.0025] |
| B15 | 1 | 27 | 0.2712 | B11 | -0.0067 | [-0.0182, +0.0053] |
| B15 | 2 | 29 | 0.2707 | B11 | -0.0073 | [-0.0158, +0.0017] |
| B16 | 0 | 22 | 0.2692 | B15 | -0.0003 | [-0.0144, +0.0122] |
| B16 | 1 | 30 | 0.2684 | B15 | -0.0027 | [-0.0172, +0.0112] |
| B16 | 2 | 27 | 0.2680 | B15 | -0.0026 | [-0.0171, +0.0113] |
| B17 | 0 | 20 | 0.2830 | B15 | +0.0135 | [+0.0024, +0.0242] |
| B17 | 1 | 30 | 0.2861 | B15 | +0.0149 | [+0.0008, +0.0281] |
| B17 | 2 | 30 | 0.2823 | B15 | +0.0116 | [+0.0014, +0.0229] |

The supplied comparison script uses 1,000 paired plate-group bootstrap resamples, RNG seed 0. A negative difference favors the named run; a positive difference favors its reference. Displayed seed metrics are rounded separately from differences computed from prediction CSVs. Interpret each interval individually; an interval containing zero does not establish a reliable paired difference.

| Run | Mass MAE, g | Energy MAE, kcal | Protein MAE, g | Carbohydrate MAE, g | Fat MAE, g |
|---|---:|---:|---:|---:|---:|
| B11 | 37.0110 | 57.3297 | 5.2143 | 4.9033 | 4.4360 |
| B15 | 34.0483 | 53.9643 | 5.0350 | 4.9083 | 4.3503 |
| B16 | 36.5127 | 54.6577 | 4.8237 | 4.8540 | 4.4010 |
| B17 | 37.4597 | 58.9563 | 5.2220 | 4.9617 | 4.6163 |

Completed variants: `B15, B16, B17`. Pipeline status: `completed_steps`. See [status.json](status.json) for exact per-step status, command, exit code and any recorded error. No additional variants, extended epochs, lookup experiments, model averages or new segmentation were run.

All three requested training runs completed; none was skipped and no training retry was needed. B15 is numerically lower than B11 in all three seeds, but all three paired intervals include zero. B16 is numerically lower than B15 in all three seeds, again with all intervals including zero. B17 is worse than B15 in all three seeds, and all three intervals are entirely above zero. These are the specified development comparisons, not final-test results. [Handoff integrity checks](handoff-validation.json) confirm all 15 requested feature files, canonical train/dev rows, fixed settings and the original exported bytes.

## Existing-model feature exports

| Model | Seed | Largest difference from saved dev predictions | Export status |
|---|---|---:|---|
| B11 | 0 | 0.000512695 | Completed |
| B11 | 1 | 0.000530273 | Completed |
| B11 | 2 | 0.000511230 | Completed |
| B13 | 0 | 0.000562500 | Completed |
| B13 | 1 | 0.000547852 | Completed |
| B13 | 2 | 0.000542236 | Completed |

The unchanged export script checks a maximum absolute difference threshold of 0.05 in physical g/kcal units. The stored check JSON files retain checkpoint hashes and observed maxima. Features include all 2,135 train and 538 dev dishes in canonical order: B11/B13 fused size 128, B15/B16/B17 fused size 160; B13/B16 also store ingredient weights. Only the explicitly requested trained-feature NPZ files are included; B11 input feature arrays and checkpoints remain on the server.

## Food location

Complete food-only masks for all 2,673 inputs were not available. A read-only inventory found 517 historical `mask.png` paths covering 103 distinct canonical dishes across different methods; 45 dishes had a saved mask matching the exact mask SHA recorded for the actual natural crop. These partial historical outputs were not represented as a complete mask collection, and no mask archive was made.

Fallback: [exports/crop_boxes.csv](exports/crop_boxes.csv), 2673 rows with `dish_id,left,top,right,bottom` in the 640 × 480 original image. Server path: `/home/yuyf/cs539/b15-depth-20261202/exports/crop_boxes.csv`; SHA-256 `267dcece85193faecf09dfc503064861b9c29e369903e3dd20b4ee66f6aa2f8d`. Source: `/home/yuyf/cs539/b6-inputs/crop_metadata.json`, SHA-256 `460f2960dbfc248790860098c29977bde7bcf1d64e9cc486e4d962844bb0aab1`. Definition: predicted-mask bbox plus 10% bbox-width/height context, clamped. Thus boxes include context and are not food-only pixel masks. No segmentation was rerun. [Inventory summary](food_location.json).

## Matched inputs, settings and provenance

- Result branch: `021-depth-runs-results`, created at `92f5862b9b9eda5f229c10580403d4442abd1089`. This is the pinned pre-results checkout identity; the final results commit is reported by Git and in the handoff. No changes to xin-workspace, main, existing READMEs, splits, scripts or other experiments are part of this handoff.
- Server workspace: `/home/yuyf/cs539/b15-depth-20261202/source`, detached B11 commit `94249505a0853cef0494b183ef976c11ec246384`. The two supplied source files were copied unchanged into `B_nutrition_estimation/`; the commit alone does not include those added files. Both source and data fingerprints are retained in [source-manifest.json](source-manifest.json).
- Export script SHA-256: `4625361183c9ae0fb5ad4356ed1783f4c30db34b06964a938cdda16b467b6ac1`.
- Depth training script SHA-256: `64e590c37e4f2bab4861f4d23f7030f19bb0a0fac095ad00f48841ea4741094a`.
- Depth input SHA-256: `5cfce1a9d156e9211701536e7e266a0c48adc76c5da55f0ce90c0c299762fa05`; 16 depth numbers, train-only median imputation and standardization as provided. No depth input values were edited.
- Pair input SHA-256: `1bffefc4154216adababcecbfffd252834dd020af1681f3c19c420830aa408b8`; the existing fixed 2,312 training pairs, not a rebuilt split.
- Metadata SHA-256: `881df31f27c2343d0ce219964527e0796f6ddadd60701ce6840fa801e8c2a960`, at `/home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv`.
- Canonical 2,135 train / 538 dev split with 182 dev plate groups. Train SHA-256 `0fe38b0f6ff50e7031dea091da19675a76adfba533e44e2bff3276cd9e5b9fbd`; dev `c6462b3444676502915de5606891b4fbe162e248e186c3df7d7bd4d7ee179a31`. The test split was not read or evaluated.
- Original RGB, natural crops, official ViT-B/16 weights and train-only feature statistics match B11. Original input feature SHA-256 `e1e4b05826056fca4751779bfc3f7c843090a1ad1f3a790c789dc4aec78af774`; crop `881f933eff7b9e1af4dc98e5b2588293f874fd132d6aaa0d6e67d3ab4490bafd`. The completed-run metrics retain the same hashes.
- Same B11 encoder/branches, selected visual blocks 10–11/post-LN/projection after three head-only epochs, remaining visual/text parameters frozen; dropout 0.5. Depth branch and 160-input final layer are the specified additions. B16 has the specified ingredient output/0.1 share loss; B17 uses the specified default 8 pairs per step, 0.3 change and 0.1 added-ingredient losses. No defaults were overridden beyond the given commands.
- Seeds 0/1/2, 30 epochs each, AdamW head LR 0.001 / CLIP LR 0.00001, weight decay 0.001, batch size 8 × accumulation 4, workers 2, mixed precision, lowest-dev-error checkpoint per seed. B15/B16/B17 full runs execute sequentially in that order, on GPU 0. No code, seed, epoch, input-file or training-setting change was made.
- Old B11 and B13 run folders were hashed before any export/training and after all model steps: before 65 files, after 65; unchanged: `True`. [Before hashes](protected-before.json), [after hashes](protected-after.json), [comparison](protected-check.json). No old files were moved/deleted or edited. B14 directories were not modified.

## Timing and environment

All times are UTC. The runner records process launch and exit for each prescribed step:

| Step | Status | Process started UTC | Process finished UTC | Exit |
|---|---|---|---|---|
| export_B11 | completed | 2026-12-03T05:15:20.337375+00:00 | 2026-12-03T05:16:30.116271+00:00 | 0 |
| export_B13 | completed | 2026-12-03T05:16:30.116845+00:00 | 2026-12-03T05:17:39.764594+00:00 | 0 |
| self_test | completed | 2026-12-03T05:17:39.765344+00:00 | 2026-12-03T05:17:48.737865+00:00 | 0 |
| smoke_B15 | completed | 2026-12-03T05:17:48.738473+00:00 | 2026-12-03T05:18:37.437527+00:00 | 0 |
| smoke_B16 | completed | 2026-12-03T05:18:37.438787+00:00 | 2026-12-03T05:19:26.408589+00:00 | 0 |
| smoke_B17 | completed | 2026-12-03T05:19:26.409868+00:00 | 2026-12-03T05:20:29.442636+00:00 | 0 |
| full_B15 | completed | 2026-12-03T05:20:29.443971+00:00 | 2026-12-03T05:48:37.651464+00:00 | 0 |
| full_B16 | completed | 2026-12-03T05:48:37.652987+00:00 | 2026-12-03T06:16:55.101409+00:00 | 0 |
| full_B17 | completed | 2026-12-03T06:16:55.103001+00:00 | 2026-12-03T07:06:39.485796+00:00 | 0 |

| Run | Seed | Estimated timed-loop start UTC | Epoch 30 log observed UTC | Estimated timed-section finish UTC | Script per-seed seconds |
|---|---|---|---|---|---:|
| B15 | 0 | 2026-12-03T05:20:39+00:00 | 2026-12-03T05:29:35.348976+00:00 | 2026-12-03T05:29:53+00:00 | 554.475 |
| B15 | 1 | 2026-12-03T05:29:56+00:00 | 2026-12-03T05:38:54.336000+00:00 | 2026-12-03T05:39:13+00:00 | 556.727 |
| B15 | 2 | 2026-12-03T05:39:15+00:00 | 2026-12-03T05:48:16.751874+00:00 | 2026-12-03T05:48:35+00:00 | 559.409 |
| B16 | 0 | 2026-12-03T05:48:47+00:00 | 2026-12-03T05:57:44.721239+00:00 | 2026-12-03T05:58:03+00:00 | 555.992 |
| B16 | 1 | 2026-12-03T05:58:06+00:00 | 2026-12-03T06:07:09.171553+00:00 | 2026-12-03T06:07:27+00:00 | 561.906 |
| B16 | 2 | 2026-12-03T06:07:30+00:00 | 2026-12-03T06:16:33.793523+00:00 | 2026-12-03T06:16:52+00:00 | 561.765 |
| B17 | 0 | 2026-12-03T06:17:04+00:00 | 2026-12-03T06:33:14.341197+00:00 | 2026-12-03T06:33:32+00:00 | 987.975 |
| B17 | 1 | 2026-12-03T06:33:35+00:00 | 2026-12-03T06:49:44.642930+00:00 | 2026-12-03T06:50:03+00:00 | 987.757 |
| B17 | 2 | 2026-12-03T06:50:05+00:00 | 2026-12-03T07:06:18.385271+00:00 | 2026-12-03T07:06:36+00:00 | 990.989 |

The source scripts report per-seed elapsed seconds, not wall-clock boundary timestamps. The runner records UTC receipt of each flushed epoch line. Estimated starts subtract the first epoch's recorded duration from its observed timestamp; estimated finishes add the source's per-seed elapsed value, which is recorded before final metric aggregation. These are approximate seed boundaries, distinguished from observed process/epoch timestamps. No source script was instrumented or changed. See the `full_B15_epochs.jsonl`, `full_B16_epochs.jsonl` and `full_B17_epochs.jsonl` files for completed runs.

Python `3.9.25`; package versions: `{"Pillow": "11.3.0", "numpy": "2.0.2", "open_clip_torch": "2.24.0", "torch": "2.8.0+cu128", "torchvision": "0.23.0+cu128"}`. GPU query:

```text
index, name, driver_version, memory.total [MiB]
0, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 590.48.01, 97887 MiB
1, NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 590.48.01, 97887 MiB
```

No package was installed, upgraded or removed. [environment.json](environment.json). Paired comparisons ran CPU-only on local Python 3.10.12, NumPy 2.2.6 and torch 2.14.1 using the unchanged `B_nutrition_estimation/train_ingredient_head.py`; no model inference was part of those comparisons.

## Exact commands

Local branch preparation used `git fetch origin`, followed by:

```bash
git worktree add -b 021-depth-runs-results /Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst-depth-runs-results 92f5862b9b9eda5f229c10580403d4442abd1089
```

Server source was prepared with the given `git -C /home/yuyf/cs539/b11-clip-vitb16-20261129/source worktree add --detach /home/yuyf/cs539/b15-depth-20261202/source HEAD`; the two provided scripts were copied from the pinned handoff snapshot into its `B_nutrition_estimation/` folder. A persistent `cs539-021-depth` tmux session ran the unchanged model commands through the retained [run_021.py](run_021.py) process/logging driver. `CUDA_VISIBLE_DEVICES=0` and `PYTHONDONTWRITEBYTECODE=1` were set in the child environment; no other runtime/training settings were adjusted. Each prescribed command and its actual working directory follow:

### export_B11

```bash
cd /home/yuyf/cs539/b15-depth-20261202/source
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/export_b11_features.py --model B11 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --checkpoints /home/yuyf/cs539/b11-clip-vitb16-20261129/run/results/B11/checkpoints --saved-predictions /home/yuyf/cs539/b11-clip-vitb16-20261129/run/results/B11 --output /home/yuyf/cs539/b15-depth-20261202/exports
```

### export_B13

```bash
cd /home/yuyf/cs539/b15-depth-20261202/source
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/export_b11_features.py --model B13 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --checkpoints /home/yuyf/cs539/b13-composition-20261130/run/results/B13/checkpoints --saved-predictions /home/yuyf/cs539/b13-composition-20261130/run/results/B13 --output /home/yuyf/cs539/b15-depth-20261202/exports
```

### self_test

```bash
cd /home/yuyf/cs539/b15-depth-20261202/source
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b15_depth.py --self-test --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_dev_depth_features.csv --pairs /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_sequence_pairs.csv
```

### smoke_B15

```bash
cd /home/yuyf/cs539/b15-depth-20261202/source
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b15_depth.py --variant B15 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_dev_depth_features.csv --pairs /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_sequence_pairs.csv --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --output-root /home/yuyf/cs539/b15-depth-20261202/run/smoke-B15 --epochs 1 --warmup-epochs 0 --seeds 0
```

### smoke_B16

```bash
cd /home/yuyf/cs539/b15-depth-20261202/source
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b15_depth.py --variant B16 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_dev_depth_features.csv --pairs /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_sequence_pairs.csv --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --output-root /home/yuyf/cs539/b15-depth-20261202/run/smoke-B16 --epochs 1 --warmup-epochs 0 --seeds 0
```

### smoke_B17

```bash
cd /home/yuyf/cs539/b15-depth-20261202/source
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b15_depth.py --variant B17 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_dev_depth_features.csv --pairs /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_sequence_pairs.csv --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --output-root /home/yuyf/cs539/b15-depth-20261202/run/smoke-B17 --epochs 1 --warmup-epochs 0 --seeds 0
```

### full_B15

```bash
cd /home/yuyf/cs539/b15-depth-20261202/source
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b15_depth.py --variant B15 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_dev_depth_features.csv --pairs /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_sequence_pairs.csv --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --output-root /home/yuyf/cs539/b15-depth-20261202/run/results --epochs 30 --warmup-epochs 3 --seeds 0 1 2
```

### full_B16

```bash
cd /home/yuyf/cs539/b15-depth-20261202/source
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b15_depth.py --variant B16 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_dev_depth_features.csv --pairs /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_sequence_pairs.csv --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --output-root /home/yuyf/cs539/b15-depth-20261202/run/results --epochs 30 --warmup-epochs 3 --seeds 0 1 2
```

### full_B17

```bash
cd /home/yuyf/cs539/b15-depth-20261202/source
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b15_depth.py --variant B17 --image-root /home/yuyf/cs539/b6-inputs --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache --reference-clip-cache /home/yuyf/cs539/b6-clip-cache --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv --depth /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_dev_depth_features.csv --pairs /home/yuyf/cs539/b15-depth-20261202/handoff/data/splits/train_sequence_pairs.csv --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 --output-root /home/yuyf/cs539/b15-depth-20261202/run/results --epochs 30 --warmup-epochs 3 --seeds 0 1 2
```


The three requested CPU-only paired-comparison commands were run from `/Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst-depth-runs-results` for completed runs only, using `/Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst/.venv/bin/python -B` with `PYTHONDONTWRITEBYTECODE=1`:

```bash
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/021-depth-combinations/results/B15 experiments/013-b-clip-vitb16/results/B11 > experiments/021-depth-combinations/results/paired_B15_vs_B11.json
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/021-depth-combinations/results/B16 experiments/021-depth-combinations/results/B15 > experiments/021-depth-combinations/results/paired_B16_vs_B15.json
python B_nutrition_estimation/train_ingredient_head.py --compare experiments/021-depth-combinations/results/B17 experiments/021-depth-combinations/results/B15 > experiments/021-depth-combinations/results/paired_B17_vs_B15.json
```

Actual comparison commands, start/finish UTC and status are retained in [comparison-steps.json](comparison-steps.json). Input copies came from a selected-file snapshot of the pinned checkout at `/home/yuyf/cs539/b15-depth-20261202/handoff`, rather than copying a full repository with a test manifest to the server. The local result branch remains the full pinned checkout.

## Warnings, errors, retries, skipped steps and deviations

- Self-test requirements: 16 depth numbers, correct hash, 2,312 pairs, 191 ingredients and decreasing B15/B16/B17 losses; results in [self-test.log](self-test.log). Smoke and completed-run checkpoints/parameter checks are retained in their original metrics.
- Nonfatal `timm.models.layers` deprecation `FutureWarning` appears in the logs. No package/source change was made to suppress it.
- An auxiliary read-only status query, not a model command, raised `KeyError: 'status'` while a smoke step was still running: `[(k, v['status']) for k, v in s['steps'].items()]`. A current step receives its final status only when the process ends. The failed query stopped; it changed no data or source, and the independent prescribed runner continued. No model command was retried because of this inspection error. It is retained in `inspection-errors.log`.
- The optional food-location inventory/fallback was prepared during setup before model exports, rather than after exports. This only read existing files and wrote new crop-box outputs. No incomplete mask collection was archived and no new segmentation was run.
- Server paths use the selected-file handoff snapshot described above; source and input hashes are unchanged. Only the given two scripts were added to the fresh source workspace; existing source folders and run data were not edited. The worktree-add Git metadata operation is the setup explicitly requested.
- The runner and logging/packaging helpers are execution records, not modified model scripts. Per-seed UTC estimation limitations are stated above. No feature lookup, further ablation, extra seed, longer training, tuning, test access, PR, or merge was performed.
- Actual retries: `[]`. Any model step that did not complete, its exact exit code/error and any skipped variant are stated in `status.json` and the outcome table; no unavailable result is presented as measured.

## Server artifacts

For each completed variant, checkpoints remain at `/home/yuyf/cs539/b15-depth-20261202/run/results/<variant>/checkpoints/seed0.pt`, `seed1.pt`, `seed2.pt`. Trained features and existing-model exports also remain under that new run's results and exports folders. Access uses `yuyf@117.74.66.56`; no outside storage service or sharing link was used.

There is no food-mask archive. The complete fallback box file is `/home/yuyf/cs539/b15-depth-20261202/exports/crop_boxes.csv`. Images, crops, masks, pretrained weights, checkpoints and B11's original input feature arrays are not included in Git. Only the explicitly requested trained-feature NPZ files, numerical results and supporting logs/notes are added under `experiments/021-depth-combinations/results/`.

## Transfer and publication follow-up

Two earlier SCP attempts failed with SSH `Broken pipe`; their incomplete local files were not copied into the repository. The first archive integrity assertion was attempted while SCP was still running and failed before a results directory was created. Extraction stopped immediately. The archive transfer step was then stopped and reported after the second failure, as requested. No model, input or training setting was changed. [Transfer history](transfer-events.json).

YifeiDorthy subsequently requested completion of the remote publication. The complete archive was resumed using already-installed rsync 2.6.9, with SSH keepalives; no package was installed. Full archive size **13,639,055 bytes**, SHA-256 `396e2beaf2f443809e09fa9b7029fefeb288233cd51afa117a8ace3abe0d40cc`, matched the server before extraction. All exported members retain their original bytes and match [export-manifest.json](export-manifest.json). The rsync transfer and the separate monitoring-log transfer both exited successfully.

```bash
rsync -v --partial --inplace --checksum --timeout=45 -e 'ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=3' yuyf@117.74.66.56:/home/yuyf/cs539/b15-depth-20261202/results-export.tar.gz /private/tmp/depth-021-preparation-20261202/results-export.tar.gz
```

Three monitoring SSH sessions disconnected, and one read-only monitoring request encountered an automatic permission-review deadline before its permitted retry. The original tmux job continued; no model run was restarted. The earlier read-only status-query KeyError is also retained in [inspection-errors.log](inspection-errors.log). These monitoring and transfer incidents are separate from the successful prescribed model commands and their zero training-retry count.

The process timestamps in the step table were recorded by the runner. Per-seed boundaries are explicitly reconstructed estimates as explained above. Setup hashing and the optional file-inventory/crop-box preparation were not separately wall-timed; no exact setup timestamps are invented.

The repository's existing `.gitignore` ignores `*.npz`. Only the 15 explicitly requested trained-feature exports are force-added individually; `.gitignore` is not edited. No checkpoint, image, crop, mask, mask archive or `clip_original.npz`/`clip_crop.npz` input array is included. Only files under `experiments/021-depth-combinations/results/` are added. No pull request, main merge or xin-workspace change is part of this publication.
