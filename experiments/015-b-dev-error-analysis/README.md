# 015 - Development error analysis and neighboring-food controls

Status: Completed descriptive diagnostics, no new training or final-test evaluation.

## Error analysis

All 538 B11 dev dishes are ranked using mean absolute errors across seeds (not ensemble errors). The worst 54 dishes account for 33.5% of total normalized error. High-portion meals and high-fat/protein tails have severe errors; fixed-mean-normalized absolute metrics naturally emphasize larger targets. Ingredient count and meal size are correlated, so strata do not isolate a cause.

103 annotated dev crops retain 100% of the annotated food pixels. This establishes bbox retention in that subset, not perfect mask IoU or background purity. Only 45 archived mask PNGs exactly match handoff hashes; all 45 pass the earlier criteria. The remaining 58 cannot be equated without further provenance; hash mismatch alone does not prove different pixels. The annotated dev subset had selected the SAM checkpoint, so it is not an independent segmentation test.

A true-mass rescaling oracle changes 0.2778 to 0.2388. It reads the answer for diagnosis and is not deployable or a model improvement claim. The full [analysis](results/error-analysis/analysis.json), [per-dish table](results/error-analysis/per_dish_errors.csv), [concentration](results/error-analysis/error_concentration.csv), [annotated joins](results/error-analysis/annotated_dev_segmentation_join.csv) and [qualitative notes](results/error-analysis/visual-review-notes.json) preserve limits and negative cases. Manual review covered 20 different plate groups; it is not pixel-level ground truth.

## D1 neighboring-food input controls

One earlier dev-selected regression, dish_1562691538, has true mass 96 g and energy 49.92 kcal. Three retained B11 models were replayed on all 538 dev dishes; each maximum difference from rounded retained CSVs was below .001.

| Input change, both views unless noted | Fill RGB | Mean predicted mass | Mean predicted energy |
|---|---|---:|---:|
| Unchanged | none | 230.31 g | 177.92 kcal |
| Neighbor strip occluded | 122/116/104 | 130.80 g | 95.39 kcal |
| Equal-area non-food sham | 122/116/104 | 200.72 g | 146.90 kcal |
| Neighbor strip occluded | 200/200/200 | 142.94 g | 131.38 kcal |
| Equal-area non-food sham | 200/200/200 | 194.23 g | 147.78 kcal |

All original-only/crop-only/both variants and both fill colors are in [predictions](results/neighbor/predictions.csv) and [aggregates](results/neighbor/results.json). The actual [pre-inference protocol](neighbor-protocol.json) includes an image-only amendment of the sham before any intervention inference; the initial proposal remains in B12's frozen protocol. All 16 edited inputs were pixel-verified outside the registered regions.

Neighbor-strip removal affects this case more than the chosen equal-area sham, but the sham also changes predictions and geometry/appearance remain confounds. This is one manually selected case, not an automatic preprocessing method, population gain, or evidence to discard dev outliers. It motivates a separately fixed general target-plate rule and broader validation.

## Evidence and scope

- [Error-analysis run record](run-records/E1.md), [D1 run record](run-records/D1.md), [commands](RUN.md), [protocol](protocol.json).
- [Verbatim historical scripts](code/README.md), [packaging/source map](packaging.json), [external artifact access](artifact-manifest.json).
- [Portable number checks](../013-b-clip-vitb16/RUN.md) do not load models or masks, train, use final test or contact GitHub. Raw/edited image and mask pixels remain external; retained annotation evidence is explicitly not a new pixel-metric calculation.
- Teammate review remains pending before merge. Product code and data splits are unchanged.

![Development prediction diagnostics](results/error-analysis/prediction-diagnostics.png)

Original diagnostic reports/manifests are retained byte-for-byte, including their execution-time server-only/no-publication statements. This later record publication is owner-authorized and does not change what the original execution accessed.
