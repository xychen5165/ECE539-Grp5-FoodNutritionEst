# 014 - Predicted mass times nutrient density

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: Completed on development; owner-authorized record publication. No final-test claim.

## Question and matched setup

Reinterpret five positive outputs as mass and four nutrient densities; multiply predicted mass by density. Original total L1 plus fixed 0.25 density auxiliary L1.

Baselines: B11 (primary), B6 (secondary). Canonical 2,135 train / 538 dev dishes, 182 inferred dev plate groups; same original RGB and fixed natural predicted-mask crop. Train-only fitting; lowest dev score per seed selects a checkpoint.

## Measured result

Mean +/- sample SD across 3 seeds: **0.2790 +/- 0.0045**.

| Seed | Best epoch | Normalized nutrient MAE |
|---|---:|---:|
| 0 | 24 | 0.2778 |
| 1 | 30 | 0.2752 |
| 2 | 20 | 0.2840 |

## Paired evidence

Negative candidate-minus-baseline deltas favor the candidate. 1,000 paired resamples of the same 182 plate groups, bootstrap seed 0.

| Comparison | Seed | Delta | Paired 95% interval |
|---|---:|---:|---|
| B12_minus_B11 | 0 | +0.00016 | [-0.00870, +0.00985] |
| B12_minus_B11 | 1 | -0.00268 | [-0.01298, +0.00753] |
| B12_minus_B11 | 2 | +0.00599 | [-0.00389, +0.01595] |
| B12_minus_B6 | 0 | -0.02246 | [-0.03875, -0.00523] |
| B12_minus_B6 | 1 | -0.02246 | [-0.03791, -0.00817] |
| B12_minus_B6 | 2 | -0.01686 | [-0.03434, +0.00099] |

## Interpretation

B12 mean 0.2790 did not improve on B11 mean 0.2778. All three primary intervals include zero. Per-gram component improvements do not establish improved whole-dish prediction; retain B11 as the reference.

The metric averages four nutrient MAEs divided by their train means; mass is separate. It is not per-dish percentage error or accuracy.

B11 compares official encoder/weights packages, not patch size alone. Historical B/32 frozen features were made in Colab; new B/16 features were encoded FP32 on the server. B12 is a combined factorization/auxiliary-supervision treatment, not an isolated component ablation.

## Evidence and reproduction

- [Run record](run-records/B12.md), [frozen protocol](protocol.json), [commands](RUN.md).
- [Metrics](results/B12/metrics.json), epoch log and all 3 dish/group-keyed prediction CSVs.
- [Paired comparison](comparison.json), [original environment](environment.json), [verification](checks/verification.json), [external artifacts](artifact-manifest.json).
- [Verbatim execution snapshots](code/README.md), [packaging map](packaging.json), current package checks in checks/package-validation.json.

Shared product implementation, inputs, split manifests and root development log remain unchanged. The supplementary experiment development log links these attempts. Historical no-publication flags describe execution time; this later branch push is owner-authorized. Teammate review remains pending before merge.

![Development learning curves](learning_curves.png)
