# 011 - Log1p targets and Huber loss

Status: Completed on November 28, 2026 (America/Chicago), development only. Records packaged from main `94e6ba0`; no new training or final-test evaluation.

## Question

Does the standardized-log target and Huber package improve B8?

Keep the B8 gate/features, remove Softplus while retaining Linear initialization, standardize log1p targets using train only, and use SmoothL1/Huber beta=1.0.

Same canonical 2,135 train / 538 dev split, 182 inferred dev plate groups, original RGB plus the fixed natural predicted-mask crop.

## Measured result

| Condition | Development normalized nutrient MAE, mean +/- sample SD (3 seeds) |
| --- | ---: |
| [B8](../010-b-gated-residual/results/B8/metrics.json) | 0.3307 +/- 0.0027 |
| [B4](../006-b-natural-crop/results/B4/metrics.json) | 0.3255 +/- 0.0020 |
| B9 | 0.3435 +/- 0.0019 |

| Seed | Selected epoch | Normalized nutrient MAE |
| --- | ---: | ---: |
| 0 | 16 | 0.3453 |
| 1 | 30 | 0.3415 |
| 2 | 12 | 0.3436 |

B9 did not improve B8 numerically. All three primary paired intervals included zero. The target transform, standardization, linear output and loss form one declared package; their effects are not separately identified.

## Paired evidence

Negative candidate-minus-baseline deltas favor the candidate. Each interval uses 1,000 seed-matched paired resamples of 182 dev plate groups, RNG seed 0.

| Comparison | Seed | Normalized MAE delta | Paired 95% interval |
| --- | ---: | ---: | --- |
| B9_minus_B8 | 0 | +0.01743 | [-0.00469, +0.04184] |
| B9_minus_B8 | 1 | +0.01037 | [-0.00471, +0.02659] |
| B9_minus_B8 | 2 | +0.01049 | [-0.00805, +0.02989] |
| B9_minus_B4 | 0 | +0.01986 | [-0.00118, +0.04494] |
| B9_minus_B4 | 1 | +0.01402 | [-0.00065, +0.03166] |
| B9_minus_B4 | 2 | +0.01998 | [+0.00269, +0.03868] |

The primary metric averages four nutrient MAEs divided by their train means. Mass is separate. Physical-unit MAEs, percent-of-dev-mean errors and full precision remain in metrics/comparison JSON.

## Frozen setup

- Cached CLIP feature files stay frozen; no encoder is instantiated or optimized. Head has 74,565 parameters.
- AdamW LR 1e-3, decay 1e-3, dropout .5, batch 32, 30 epochs, seeds 0/1/2; FP32 CPU, one thread.
- Feature standardization fits train only. Lowest dev normalized nutrient MAE selects each checkpoint.
- Fit log1p label means/std on train only, std + 1e-6; equally weighted five-target Huber beta=1.0. Invert with expm1 and clamp minimum zero.
- Fresh seed-matched initialization; this is not additional training from a trained B8/B9 checkpoint. Target/feature transforms are saved in each checkpoint.

## Absolute error tails

| Seed | Target / unit | Median | P90 | P95 |
| --- | --- | ---: | ---: | ---: |
| 0 | mass_g | 28.804 | 99.082 | 139.738 |
| 0 | energy_kcal | 39.255 | 161.366 | 216.444 |
| 0 | protein_g | 2.953 | 19.111 | 24.712 |
| 0 | carbohydrate_g | 3.671 | 14.685 | 21.800 |
| 0 | fat_g | 2.468 | 14.039 | 18.421 |
| 1 | mass_g | 29.738 | 111.420 | 149.199 |
| 1 | energy_kcal | 40.963 | 150.198 | 201.031 |
| 1 | protein_g | 2.942 | 18.225 | 26.285 |
| 1 | carbohydrate_g | 3.559 | 15.011 | 20.244 |
| 1 | fat_g | 2.818 | 12.468 | 18.266 |
| 2 | mass_g | 30.612 | 110.477 | 154.429 |
| 2 | energy_kcal | 40.951 | 155.494 | 199.708 |
| 2 | protein_g | 2.984 | 19.783 | 29.386 |
| 2 | carbohydrate_g | 3.777 | 14.994 | 19.096 |
| 2 | fat_g | 2.746 | 13.320 | 17.325 |

## Evidence and reproduction

- [Frozen protocol](protocol.json), [B9 run record](run-records/B9.md), [commands](RUN.md).
- [Metrics](results/B9/metrics.json), [epoch log](results/B9/training_log.csv), and three dish/group-keyed prediction CSVs.
- [Paired comparison](comparison-011.json), [environment](environment-011.json), [external artifacts](artifact-manifest-011.json).
- [Verbatim code snapshots](code/README.md), [packaging provenance](packaging.json), [numerical verification](checks/verification.json).
- Model weights, raw RGB/crops and feature arrays remain outside Git. Original hashes/paths are retained; obtain approved access from the project owner.
- No synthetic Colab notebook was added for these terminal/server runs; RUN.md is the command-line entry guide.

## Limits

Development was used for checkpoint selection. These records do not establish final-test generalization. Original execution SHAs are historical provenance, not new execution claims for this packaging branch.

Primary adjacent baselines use the same server runtime; historical B4 runtime differs. Gate/tail/energy diagnostics were not used for checkpoint selection.

Teammate review and publication remain pending. This branch intentionally changes only experiments/; shared implementation and root development-log files remain as main.

![B9 learning curves](learning_curves.png)
