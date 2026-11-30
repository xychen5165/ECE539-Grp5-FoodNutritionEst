# 010 - Gated residual fusion with frozen CLIP

Status: Completed on November 28, 2026 (America/Chicago), development only. Records packaged from main `94e6ba0`; no new training or final-test evaluation.

## Question

Does a learned crop correction improve the B4 frozen-feature head?

B4 concatenation becomes [h_original; h_original + gate * h_crop]; gate weights start at zero, biases at -2. Head grows from 66,309 to 74,565 parameters.

Same canonical 2,135 train / 538 dev split, 182 inferred dev plate groups, original RGB plus the fixed natural predicted-mask crop.

## Measured result

| Condition | Development normalized nutrient MAE, mean +/- sample SD (3 seeds) |
| --- | ---: |
| [B4](../006-b-natural-crop/results/B4/metrics.json) | 0.3255 +/- 0.0020 |
| B8 | 0.3307 +/- 0.0027 |

| Seed | Selected epoch | Normalized nutrient MAE |
| --- | ---: | ---: |
| 0 | 27 | 0.3278 |
| 1 | 16 | 0.3311 |
| 2 | 21 | 0.3331 |

B8 did not improve the B4 development mean; all seed scores were higher. All three paired intervals included zero, so these results do not establish a significant degradation.

## Paired evidence

Negative candidate-minus-baseline deltas favor the candidate. Each interval uses 1,000 seed-matched paired resamples of 182 dev plate groups, RNG seed 0.

| Comparison | Seed | Normalized MAE delta | Paired 95% interval |
| --- | ---: | ---: | --- |
| B8_minus_B4 | 0 | +0.00243 | [-0.01065, +0.01384] |
| B8_minus_B4 | 1 | +0.00365 | [-0.00699, +0.01483] |
| B8_minus_B4 | 2 | +0.00949 | [-0.00168, +0.02016] |

The primary metric averages four nutrient MAEs divided by their train means. Mass is separate. Physical-unit MAEs, percent-of-dev-mean errors and full precision remain in metrics/comparison JSON.

## Frozen setup

- Cached CLIP feature files stay frozen; no encoder is instantiated or optimized. Head has 74,565 parameters.
- AdamW LR 1e-3, decay 1e-3, dropout .5, batch 32, 30 epochs, seeds 0/1/2; FP32 CPU, one thread.
- Feature standardization fits train only. Lowest dev normalized nutrient MAE selects each checkpoint.
- Five-target L1 on train-mean-scaled labels. The added 8,256 gate parameters mean this is not parameter matched to B4.

## Evidence and reproduction

- [Frozen protocol](protocol.json), [B8 run record](run-records/B8.md), [commands](RUN.md).
- [Metrics](results/B8/metrics.json), [epoch log](results/B8/training_log.csv), and three dish/group-keyed prediction CSVs.
- [Paired comparison](comparison-010.json), [environment](environment-010.json), [external artifacts](artifact-manifest-010.json).
- [Verbatim code snapshots](code/README.md), [packaging provenance](packaging.json), [numerical verification](checks/verification.json).
- Model weights, raw RGB/crops and feature arrays remain outside Git. Original hashes/paths are retained; obtain approved access from the project owner.
- No synthetic Colab notebook was added for these terminal/server runs; RUN.md is the command-line entry guide.

## Limits

Development was used for checkpoint selection. These records do not establish final-test generalization. Original execution SHAs are historical provenance, not new execution claims for this packaging branch.

B8 and historical B4 use different CPU/Python/PyTorch runtime settings. Increased head capacity is part of the declared fusion change.

Teammate review and publication remain pending. This branch intentionally changes only experiments/; shared implementation and root development-log files remain as main.

![B8 learning curves](learning_curves.png)
