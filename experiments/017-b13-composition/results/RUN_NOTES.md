# B13 composition run

Status: **Completed**, three seeds. Results only; no merge into main.

## Outcome

B13 normalized nutrient MAE: **0.2819 ± 0.002272** (sample SD across seeds). Matched B11: **0.277833 ± 0.000208**. Lower is better. B13's mean is higher by 0.004067 (about 1.46% relative).

| Seed | B13 best epoch | B13 | B11 | B13 − B11 | Paired 95% interval |
|---|---:|---:|---:|---:|---|
| 0 | 26 | 0.2803 | 0.2776 | +0.0026 | [-0.0122, +0.0186] |
| 1 | 28 | 0.2809 | 0.2779 | +0.0030 | [-0.0097, +0.0164] |
| 2 | 29 | 0.2845 | 0.2780 | +0.0065 | [-0.0077, +0.0216] |

Paired differences are computed from the saved prediction CSVs; displayed metrics are rounded separately. The supplied comparison script uses 1,000 paired plate-group bootstrap resamples, RNG seed 0. All intervals include zero: this run does not establish an improvement or a reliable degradation. B11 remains the lower-error method by the three-run mean. This compares individual-model runs, not an ensemble. Development data selected each checkpoint; no final-test claim is made.

| Physical MAE, averaged across seeds | B13 | B11 |
|---|---:|---:|
| mass_g | 41.0973 | 37.0110 |
| energy_kcal | 58.1637 | 57.3297 |
| protein_g | 5.1883 | 5.2143 |
| carbohydrate_g | 5.0780 | 4.9033 |
| fat_g | 4.5023 | 4.4360 |

Ingredient diagnostics (seed 0 / 1 / 2): correct-share metric **44.5 / 45.6 / 44.4%**, heaviest ingredient correct **59.0 / 56.2 / 55.9%**. These are the supplied script's auxiliary metrics over the training ingredient vocabulary. The top-five ingredient CSVs are diagnostic summaries, not complete 191-dimensional predictions.

## Setup and matched conditions

- Hypothesis: ingredient-composition supervision improves B11's total-nutrient prediction.
- Source branch: `xin-workspace`, commit `b3560c3017e77f9a5b8f0650b13aefd014265ce3`.
- Original B11 workspace retained at `/home/yuyf/cs539/b11-clip-vitb16-20261129/source`.
- Execution workspace: `/home/yuyf/cs539/b13-composition-20261130/source`, detached B11 commit `94249505a0853cef0494b183ef976c11ec246384`. The provided B13 file was added unchanged and uncommitted; its SHA-256 is recorded below. The execution commit alone therefore does not include that file.
- A separate workspace was created with `git -C /home/yuyf/cs539/b11-clip-vitb16-20261129/source worktree add --detach /home/yuyf/cs539/b13-composition-20261130/source HEAD`. No existing training code or outputs were edited.
- Output root `/home/yuyf/cs539/b13-composition-20261130/run` did not exist before launch. Smoke and full runs use separate fresh subdirectories.
- Training 2,135 dishes; development 538 dishes / 182 plate groups; seeds 0, 1, 2. No test split was read or evaluated.
- Original RGB + existing SAM natural crop; official CLIP ViT-B/16 preprocessing; train-only feature statistics and target means, unchanged from B11. Original/crop feature hashes match B11 exactly.
- Shared ViT-B/16 encoder; only visual blocks 10–11, post-LN and projection train after three head-only epochs. Remaining visual parameters and text tower stay frozen.
- Same two 512-to-64 branches and dropout 0.5. Changed final layer: mass plus softmax shares over 191 training ingredients; grams = mass × share; four nutrient totals from the training-only per-gram table. No true mass or true ingredients are provided as image-model inference inputs.
- Loss: equally weighted normalized L1 over mass and four nutrient totals, plus 0.1 × ingredient-share cross-entropy. Head parameters 90,432; selected visual parameters 14,570,496. B11's head has 66,309 parameters.
- AdamW, head LR 0.001, CLIP LR 0.00001, weight decay 0.001, batch 8 × 4 accumulation, workers 2, mixed precision; 30 epochs, warmup 3. No hyperparameters, seeds, epochs or model-selection rules were changed.
- Headline metric: mean over energy, protein, carbohydrate and fat of absolute error divided by each target's training mean, then averaged across dev dishes. Mass is a training target but excluded from this headline metric. This is not per-dish percentage error.

## Timing and environment

- Start, including checks/smoke: `2026-11-30T20:39:05Z`.
- Full-run launch: `2026-11-30T20:39:51Z`.
- Finish, including preserved-file verification: `2026-11-30T21:07:18Z`.
- All times UTC. End-to-end runtime 1693 seconds (28.22 minutes); full-run wall time 1647 seconds; model script reports 1636.937 seconds for its training/seed loop.
- Python 3.9.25; torch 2.8.0+cu128; torchvision 0.23.0+cu128; open_clip_torch 2.24.0; NumPy 2.0.2; Pillow 11.3.0. See [environment.json](environment.json).
- GPU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, physical GPU 0; [driver and memory information](gpu.txt).
- CPU-only comparison was run in the result-branch checkout using local Python 3.10.12, NumPy 2.2.6 and torch 2.14.1. It consumed saved dev predictions and did not run the image model.

## Exact commands and execution record

The full driver, including fail-fast checks, logging, timing and protected-file hashing, is [run-b13.sh](run-b13.sh). The expanded commands and console output are retained in [train.log](train.log).

The driver was started in the persistent `cs539-b13` tmux session:

```bash
tmux new-session -d -s cs539-b13 -c /home/yuyf/cs539/b13-composition-20261130 'bash /home/yuyf/cs539/b13-composition-20261130/run-b13.sh; rc=$?; printf "\nB13 exit=%s\n" "$rc"; sleep 30'
tmux set-option -t cs539-b13 remain-on-exit on
```

From `/home/yuyf/cs539/b13-composition-20261130/source`, with `CUDA_VISIBLE_DEVICES=0` and `PYTHONDONTWRITEBYTECODE=1` exported:

```bash
/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b13_composition.py --self-test --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv

/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b13_composition.py \
  --image-root /home/yuyf/cs539/b6-inputs \
  --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features \
  --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache \
  --reference-clip-cache /home/yuyf/cs539/b6-clip-cache \
  --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv \
  --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 \
  --weight-decay 0.001 --workers 2 --ingredient-weight 0.1 \
  --output-root /home/yuyf/cs539/b13-composition-20261130/run/smoke \
  --epochs 1 --warmup-epochs 0 --seeds 0

/home/yuyf/cs539/b6-env/bin/python -u -B B_nutrition_estimation/train_b13_composition.py \
  --image-root /home/yuyf/cs539/b6-inputs \
  --artifact-root /home/yuyf/cs539/b11-clip-vitb16-20261129/features \
  --clip-cache /home/yuyf/cs539/b11-clip-vitb16-20261129/clip-cache \
  --reference-clip-cache /home/yuyf/cs539/b6-clip-cache \
  --metadata /home/yuyf/cs539/b13-composition-20261130/incoming/dish_metadata_cafe1.csv \
  --batch-size 8 --accumulation-steps 4 --head-lr 0.001 --clip-lr 0.00001 \
  --weight-decay 0.001 --workers 2 --ingredient-weight 0.1 \
  --output-root /home/yuyf/cs539/b13-composition-20261130/run/results \
  --epochs 30 --warmup-epochs 3 --seeds 0 1 2
```

From `/Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst-b13-results` (branch `b13-results`, based on `origin/xin-workspace`):

```bash
PYTHONDONTWRITEBYTECODE=1 /Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst/.venv/bin/python -B B_nutrition_estimation/train_ingredient_head.py --compare experiments/017-b13-composition/results/B13 experiments/013-b-clip-vitb16/results/B11 > experiments/017-b13-composition/results/paired_vs_B11.json

PYTHONDONTWRITEBYTECODE=1 /Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst/.venv/bin/python -B /private/tmp/b13-preparation-20261130/verify_b13_records.py /Users/yifei/cs539/project/ECE539-Grp5-FoodNutritionEst-b13-results
```

The verification helper is also retained as [verify_records.py](verify_records.py); pass the result-branch repository root to rerun it.

## Verification and artifacts

- CPU [self-test](self-test.log): passed, 191 ingredients; training-label table reconstruction error 0.00094.
- [Smoke metrics](smoke_metrics.json): completed; checkpoint reload and all parameter checks passed.
- [Full metrics](B13/metrics.json): all three seeds completed; all checkpoint reloads, warmup, frozen-parameter and selected-update checks passed.
- [Training log](B13/training_log.csv): 90 epochs, 30 per seed.
- [Independent record verification](record_validation.json): protocol, feature identities, same 538 dev IDs / 182 groups / labels as B11, finite nonnegative predictions and recomputed headline errors passed.
- [Paired comparison](paired_vs_B11.json): calculated with the unchanged supplied comparison script.
- [Server verification](server_validation.json): SHA-256 of all 532 protected earlier B11/B12 source/run files remained identical; detailed pre-run manifest stays at `/home/yuyf/cs539/b13-composition-20261130/run/protected-before.json`.
- B13 script SHA-256: `905adbd3927ee4e2fe752dfd356d573147e418f11b2cd22cacc173d8072b8f10`.
- Comparison script SHA-256: `102e5ea3393b792e410982dfdd740dedbbc56b02172c2ac97102ebfb11b3ae0c`.
- Train/dev/metadata fingerprints: [input-identities.txt](input-identities.txt). The official public Cafe 1 metadata was copied from the existing local Nutrition5k metadata folder because it was not present on the server; the vocabulary and per-gram table use training dish IDs only.
- Small-file transport archive SHA-256: `262ce49a5192e1a602894fc34d2d186f97e47eceba4db7cbe7d76ac868caf711`; each exported file was verified against [export-manifest.json](export-manifest.json).
- Checkpoints remain at `yuyf@117.74.66.56:/home/yuyf/cs539/b13-composition-20261130/run/results/B13/checkpoints/seed0.pt`, `seed1.pt`, `seed2.pt`; access requires the server account. No images, crops, checkpoints or feature arrays are included here.
- Existing B11/B12/015 records and README files were not edited. This result commit targets only `experiments/017-b13-composition/results/`. Independent teammate review and a main merge have not been performed.

## Warnings, errors, retries and deviations

- Training warning: `timm.models.layers` emits a nonfatal `FutureWarning` recommending `timm.layers`; retained verbatim in the console log. No dependency changes were made to suppress it.
- Self-test, smoke, full training, checkpoint verification and supplied paired comparison: no failures; no training retries or setting changes.
- Auxiliary inspection error, separate from the experiment commands: a read-only Python probe loaded B11 metrics as `b`, smoke metrics as `s`, then attempted `b['train_mean'] == s['train_mean']`. It raised `KeyError: 'train_mean'` because B11 metrics do not contain that field. The probe did not modify inputs or affect the experiment; no model command was retried or changed. The recorded train manifest, shared training implementation, matching feature hashes and independent saved-prediction checks provide the relevant comparison evidence.
- Workspace/output-path deviation only: execution used a fresh detached B11 workspace instead of adding the B13 script to the original B11 directory, to preserve existing files. The B13 source bytes and experiment settings were unchanged.
