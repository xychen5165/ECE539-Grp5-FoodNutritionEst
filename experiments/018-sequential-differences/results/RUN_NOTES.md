# B14 sequence-pair run (018)

Status: **Completed on development**, three seeds. Design/script: xychen5165; execution: YifeiDorthy. No PR or main/xin-workspace merge is part of this result handoff.

## Outcome

B14 normalized nutrient MAE: **0.290500 ± 0.001015** (sample SD across three seeds). Matched B11: **0.277833 ± 0.000208**. Lower is better. B14 − B11 mean difference: +0.012667, or +4.56% relative.

| Seed | B14 best epoch | B14 | B11 | B14 − B11 | Paired 95% interval |
|---|---:|---:|---:|---:|---|
| 0 | 29 | 0.2894 | 0.2776 | +0.0118 | [-0.0015, +0.0259] |
| 1 | 19 | 0.2907 | 0.2779 | +0.0128 | [+0.0034, +0.0228] |
| 2 | 17 | 0.2914 | 0.2780 | +0.0134 | [+0.0041, +0.0229] |

Differences use the saved predictions, so they need not equal subtraction of separately rounded reported scores. The unchanged supplied comparison script uses 1,000 paired plate-group bootstrap resamples, RNG seed 0. Interpret the per-seed intervals above individually; an interval entirely below zero favors B14, entirely above zero favors B11. These are best-development-epoch model comparisons, not ensemble results or independent final-test evidence. B14 did not improve the primary nutrition metric. Seeds 1 and 2 have paired intervals entirely above zero (favoring B11); seed 0 remains inconclusive.

| Physical MAE, mean across seeds | B14 | B11 |
|---|---:|---:|
| mass_g | 39.3693 | 37.0110 |
| energy_kcal | 61.3913 | 57.3297 |
| protein_g | 5.3183 | 5.2143 |
| carbohydrate_g | 5.1323 | 4.9033 |
| fat_g | 4.6553 | 4.4360 |

Mass/protein/carbohydrate/fat units are grams; energy is kcal. The headline normalized nutrient MAE averages energy/protein/carbohydrate/fat errors divided by their training means; mass is excluded from this headline score. It is not average per-dish percentage error.

## Development-pair diagnostics

The supplied script evaluates all 356 neighbouring before→after pairs formed within the 182 existing dev plate groups. These are diagnostic pairs, not the 2,312 checked training pairs; they include true label decreases. No dev pairs are used for training.

| Seed | After predicted lighter, % | After truly lighter, % | Change error / train mean, mass % | Energy % | Protein % | Carbohydrate % | Fat % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.9 | 0.8 | 16.0 | 19.8 | 28.7 | 22.9 | 29.7 |
| 1 | 6.5 | 0.8 | 15.7 | 19.9 | 27.9 | 23.5 | 29.6 |
| 2 | 6.2 | 0.8 | 16.0 | 19.8 | 27.4 | 24.2 | 29.3 |

Mean after-predicted-lighter percentage: **6.200000%**. Change error is MAE of predicted minus true before→after differences, normalized by each target's training mean. These diagnostics do not establish performance on held-out final-test plates or identify why a prediction changed. Independent CSV recomputation, with rounding tolerances, is retained in [record_validation.json](record_validation.json).

## Matched conditions and provenance

- Result branch: `018-b14-sequence-pairs-results`, created exactly at `e1ab0cd80a33bd3204be85353ea330c3293b805b`, not a later xin-workspace commit. This SHA is the pre-results checkout identity. The final result commit is reported by Git and in the handoff message; it cannot be embedded in its own committed notes without changing that identity.
- Server workspace: `/home/yuyf/cs539/b14-sequence-pairs-20261201/source`, detached original B11 commit `94249505a0853cef0494b183ef976c11ec246384`. The supplied B14 file was added unchanged and uncommitted; both identities and its hash are required to describe the execution source.
- Script SHA-256: `9a29b0fe03953881cf0f1cf1251588808a5a06f4797bcd43a24d1e1cffbc7c1c`.
- Pair-file SHA-256: `1bffefc4154216adababcecbfffd252834dd020af1681f3c19c420830aa408b8`.
- Metadata SHA-256: `881df31f27c2343d0ce219964527e0796f6ddadd60701ce6840fa801e8c2a960`.
- [Input fingerprints](input-identities.txt), [source snapshot manifest](source-manifest.json), [workspace commit](workspace_commit.txt).
- Canonical train/dev manifests are unchanged: 2,135 train, 538 dev dishes / 182 dev groups. Train SHA-256 `0fe38b0f6ff50e7031dea091da19675a76adfba533e44e2bff3276cd9e5b9fbd`; dev `c6462b3444676502915de5606891b4fbe162e248e186c3df7d7bd4d7ee179a31`. Test split not read or evaluated.
- Original RGB and SAM natural crops are the same existing inputs as B11. Original/crop FP32 feature hashes match B11 exactly: `e1e4b05826056fca4751779bfc3f7c843090a1ad1f3a790c789dc4aec78af774` / `881f933eff7b9e1af4dc98e5b2588293f874fd132d6aaa0d6e67d3ab4490bafd`. Training-only feature statistics/target means and the official ViT-B/16 preprocessing remain unchanged. Seed-matched initial regression-head fingerprints also match B11, as verified in [record checks](record_validation.json).
- B11's image model and final five-target layer are unchanged: shared CLIP ViT-B/16, two 512→64 branches, dropout 0.5, last two visual blocks plus post-LN/projection trainable after three head-only epochs. Remaining visual parameters and text tower stay frozen. Selected visual parameters: 14,570,496.
- Same AdamW settings and seeds 0/1/2: head LR 0.001, CLIP LR 0.00001, weight decay 0.001, batch 8 × accumulation 4, workers 2, mixed precision, 30 epochs, warmup 3, lowest dev error checkpoint per seed.
- Only the specified training additions: 8 sampled pairs per step, chains sampled evenly then a pair within the chain; change loss weight 0.3 and added-ingredient cross-entropy weight 0.1. Vocabulary has 191 training ingredients. All 2,312 fixed pairs have added food and cover 503 chains. Pair sampling, extra forwards and dropout draws are intrinsic additions; identical seed labels do not imply an identical sequence of dropout masks to B11.
- Prediction still takes one dish as original+crop and does not require a before photo, true ingredient labels or true nutrient changes. The added-ingredient layer is training-only.
- Earlier B11/B12/B13 source/run files: all 794 protected hashes unchanged. Detailed manifest remains on server at `/home/yuyf/cs539/b14-sequence-pairs-20261201/run/protected-before.json`; [verification summary](server_validation.json).

## Timing (UTC)

- Overall start (checks and smoke included): `2026-12-02T01:38:53Z`.
- Full process started: `2026-12-02T01:39:53.035448+00:00`.
- Full process finished: `2026-12-02T02:28:59.254342+00:00`, exit code `0`.
- Overall finish, including preserved-file checks: `2026-12-02T02:28:59Z`.
- Overall wall runtime: 3006 seconds (50.10 minutes). Full training script reports 2936.791 seconds for the seed loop.

| Seed | Estimated loop start, UTC | Epoch 30 log observed, UTC | Estimated timed-section finish, UTC | Script per-seed seconds |
|---|---|---|---|---:|
| 0 | 2026-12-02T01:40:02+00:00 | 2026-12-02T01:56:15.023171+00:00 | 2026-12-02T01:56:19+00:00 | 976.345 |
| 1 | 2026-12-02T01:56:21+00:00 | 2026-12-02T02:12:31.977892+00:00 | 2026-12-02T02:12:36+00:00 | 974.321 |
| 2 | 2026-12-02T02:12:38+00:00 | 2026-12-02T02:28:52.601305+00:00 | 2026-12-02T02:28:56+00:00 | 977.975 |

The model script reports elapsed per-seed seconds but no seed-boundary wall timestamps. The timing wrapper records UTC receipt of each flushed epoch line in [epoch_timestamps.jsonl](epoch_timestamps.jsonl). Estimated starts subtract the first epoch's recorded duration from its observed UTC; estimated finishes add the script's per-seed elapsed time. The source records that elapsed value before final per-seed metric aggregation, so it is not a timestamp for the entire seed-reporting stage. These are approximate wall-clock boundaries, explicitly distinguished from observed process/epoch timestamps. No model code was modified for timing.

## Environment

Python 3.9.25; torch 2.8.0+cu128; torchvision 0.23.0+cu128; open_clip_torch 2.24.0; NumPy 2.0.2; Pillow 11.3.0. GPU 0: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition. [Environment](environment.json), [GPU/driver](gpu.txt). CPU-only comparison/record review used local Python 3.10.12, NumPy 2.2.6 and torch 2.14.1, without image-model inference or GPU training.

## Exact commands

Local result branch:

```bash
git fetch origin
git worktree add -b 018-b14-sequence-pairs-results /Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst-b14-sequence-pairs-results e1ab0cd80a33bd3204be85353ea330c3293b805b
```

Server preparation used the exact B11 workspace command:

```bash
git -C /home/yuyf/cs539/b11-clip-vitb16-20261129/source worktree add --detach /home/yuyf/cs539/b14-sequence-pairs-20261201/source HEAD
cp /home/yuyf/cs539/b14-sequence-pairs-20261201/handoff/experiments/018-sequential-differences/code/train_b14_sequence_pairs.py /home/yuyf/cs539/b14-sequence-pairs-20261201/source/B_nutrition_estimation/
tmux new-session -d -s cs539-b14 -c /home/yuyf/cs539/b14-sequence-pairs-20261201 'bash /home/yuyf/cs539/b14-sequence-pairs-20261201/run-b14.sh; rc=$?; printf "\nB14 exit=%s\n" "$rc"; sleep 30'
tmux set-option -t cs539-b14 remain-on-exit on
```

From `/home/yuyf/cs539/b14-sequence-pairs-20261201/source`, with `CUDA_VISIBLE_DEVICES=0` and `PYTHONDONTWRITEBYTECODE=1` exported:

```bash
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b14_sequence_pairs.py --self-test \
  --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv \
  --pairs /home/yuyf/cs539/b14-sequence-pairs-20261201/handoff/data/splits/train_sequence_pairs.csv

/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b14_sequence_pairs.py \
  --image-root /home/yuyf/cs539/b6-inputs \
  --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features \
  --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache \
  --reference-clip-cache /home/yuyf/cs539/b6-clip-cache \
  --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv \
  --pairs /home/yuyf/cs539/b14-sequence-pairs-20261201/handoff/data/splits/train_sequence_pairs.csv \
  --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 \
  --weight-decay 0.001 --workers 2 --difference-weight 0.3 --added-weight 0.1 \
  --output-root /home/yuyf/cs539/b14-sequence-pairs-20261201/run/smoke \
  --epochs 1 --warmup-epochs 0 --seeds 0

/home/yuyf/cs539/b6-env/bin/python -u -B /home/yuyf/cs539/b14-sequence-pairs-20261201/run_with_timestamps.py \
  /home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b14_sequence_pairs.py \
  --image-root /home/yuyf/cs539/b6-inputs \
  --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features \
  --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache \
  --reference-clip-cache /home/yuyf/cs539/b6-clip-cache \
  --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv \
  --pairs /home/yuyf/cs539/b14-sequence-pairs-20261201/handoff/data/splits/train_sequence_pairs.csv \
  --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 \
  --weight-decay 0.001 --workers 2 --difference-weight 0.3 --added-weight 0.1 \
  --output-root /home/yuyf/cs539/b14-sequence-pairs-20261201/run/results \
  --epochs 30 --warmup-epochs 3 --seeds 0 1 2
```

[run-b14.sh](run-b14.sh) retains the exact fail-fast driver and [run_with_timestamps.py](run_with_timestamps.py) the logging wrapper. [train.log](train.log) retains expanded commands and console output; [full-process.json](full-process.json) records the full command array and actual process boundaries. `pairs-per-step` was not passed on the command line; its unchanged default is 8, recorded in metrics.

Comparison from `/Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst-b14-sequence-pairs-results`:

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst/.venv/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/018-sequential-differences/results/B14 experiments/013-b-clip-vitb16/results/B11 > experiments/018-sequential-differences/results/paired_vs_B11.json
```

Independent record checks used `/private/tmp/b14-preparation-20261201/verify_b14_records.py` with the result-branch root argument. The identical helper is retained as [verify_records.py](verify_records.py); it uses train/dev and the saved results only.

## Verification, warnings, errors, retries and deviations

- [Self-test](self-test.log): passed with all requested counts/hash and both pair losses decreasing. [Smoke](smoke_metrics.json): completed, reload and parameter checks passed; matching B11 feature hashes confirmed before full training.
- [Full metrics](B14/metrics.json): three seeds completed, all reload and warmup/frozen/update checks passed. [Training log](B14/training_log.csv): 90 epochs. [Recorded pairs](B14/pairs.csv): all 2,312 training-only pairs, unchanged IDs and groups.
- [Record validation](record_validation.json): passed, including common B11 dev IDs/groups/labels, settings, feature hashes and initial heads; saved total errors and pair diagnostics independently recomputed with CSV rounding tolerance.
- Nonfatal `timm.models.layers` deprecation `FutureWarning`, retained in the console log. No dependency changes were made to suppress it.
- No self-test, smoke or full-run failures; no training retries, environment fixes or hyperparameter changes.
- Transfer/layout deviation: the server uses a selected-file snapshot at `/home/yuyf/cs539/b14-sequence-pairs-20261201/handoff` rather than a full result-branch Git checkout. Only the pinned B14 script, pinned training-pair CSV and source-identity manifest were transferred; both data/code hashes were verified before execution. The complete result-branch checkout remains local. This avoids copying a test manifest or changing the existing server source.
- A separate wrapper timestamps stdout and returns the model process's exit code unchanged. It does not alter the supplied script, inputs, model or settings. Per-seed UTC estimation limits are stated above.
- Only `experiments/018-sequential-differences/results/` is added on the new branch. Existing READMEs, code, splits and earlier results are not edited. Their existing status text remains for xychen5165 to update separately. No PR or main/xin-workspace merge is performed.

## Checkpoints and transport

Checkpoints remain at `yuyf@117.74.66.56:/home/yuyf/cs539/b14-sequence-pairs-20261201/run/results/B14/checkpoints/seed0.pt`, `seed1.pt`, `seed2.pt`; access requires the server account. Existing images/crops, feature arrays and pretrained weights remain in their original approved server directories. No such large artifacts are committed.

The small export archive SHA-256 is `5815b4280ddc3d1c6821ae0aa32eb2a88b5419edb6d3725acfb734e99991574f`; all exported bytes were checked against [export-manifest.json](export-manifest.json) before copying into this result directory.
