# 013 - CLIP ViT-B/16 encoder package

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: Completed on development; owner-authorized record publication. No final-test claim.

## Question and matched setup

Replace B6 official ViT-B/32 with official ViT-B/16 and reencode both input views FP32; keep the B6 head and tuning recipe.

Baselines: B6 (primary), B4 (secondary). Canonical 2,135 train / 538 dev dishes, 182 inferred dev plate groups; same original RGB and fixed natural predicted-mask crop. Train-only fitting; lowest dev score per seed selects a checkpoint.

## Measured result

Mean +/- sample SD across 3 seeds: **0.2778 +/- 0.0002**.

| Seed | Best epoch | Normalized nutrient MAE |
|---|---:|---:|
| 0 | 21 | 0.2776 |
| 1 | 26 | 0.2779 |
| 2 | 29 | 0.2780 |

## Paired evidence

Negative candidate-minus-baseline deltas favor the candidate. 1,000 paired resamples of the same 182 plate groups, bootstrap seed 0.

| Comparison | Seed | Delta | Paired 95% interval |
|---|---:|---:|---|
| B11_minus_B6 | 0 | -0.02262 | [-0.03989, -0.00598] |
| B11_minus_B6 | 1 | -0.01978 | [-0.03568, -0.00412] |
| B11_minus_B6 | 2 | -0.02285 | [-0.03860, -0.00802] |
| B11_minus_B4 | 0 | -0.04779 | [-0.06723, -0.02924] |
| B11_minus_B4 | 1 | -0.04963 | [-0.06679, -0.03261] |
| B11_minus_B4 | 2 | -0.04559 | [-0.06232, -0.03047] |

## Interpretation

B11 improves on B6 in all three seed-matched comparisons; all three primary intervals are below zero. It is the best tested single-model method by mean development score.

The metric averages four nutrient MAEs divided by their train means; mass is separate. It is not per-dish percentage error or accuracy.

B11 compares official encoder/weights packages, not patch size alone. Historical B/32 frozen features were made in Colab; new B/16 features were encoded FP32 on the server. B12 is a combined factorization/auxiliary-supervision treatment, not an isolated component ablation.

## Evidence and reproduction

- [Run record](run-records/B11.md), [frozen protocol](protocol.json), [commands](RUN.md).
- [Metrics](results/B11/metrics.json), epoch log and all 3 dish/group-keyed prediction CSVs.
- [Paired comparison](comparison.json), [original environment](environment.json), [verification](checks/verification.json), [external artifacts](artifact-manifest.json).
- [Verbatim execution snapshots](code/README.md), [packaging map](packaging.json), current package checks in checks/package-validation.json.

Shared product implementation, inputs, split manifests and root development log remain unchanged. The supplementary experiment development log links these attempts. Historical no-publication flags describe execution time; this later branch push is owner-authorized. Teammate review remains pending before merge.

![Development learning curves](learning_curves.png)

## Post-hoc three-model average

[Mean predictions](results/ensemble/dev_predictions_mean.csv) score **0.2687387** on dev; [metrics](results/ensemble/metrics.json) and [ensemble run record](run-records/B11-ensemble.md) distinguish this from the 0.2778 mean of individual errors. No new training; no independent test confirmation or app deployment.
