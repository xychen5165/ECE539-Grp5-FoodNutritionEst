# Experiments

Keep each experiment's settings, optional notebook, and small results together. Use names such as `001-baseline` and `002-<technical-change>` once the experiment is defined.

Copy [run-template.md](run-template.md) into the experiment directory as a run record. For repeated runs, use distinct run IDs and separate result paths. Update this index with links, status, and a short verified conclusion.

Shared implementation belongs in `src/`. Notebooks and configuration files are optional; exact reproducible settings and commands are required for reported results. Store large artifacts externally and document access.

The evaluation plan includes a training-set median baseline, an original-versus-SAM-masked image comparison, and joint meal ranking versus protein-only ranking. See the [evaluation plan](../docs/architecture.md#training-and-evaluation). Add run records and measured results here as experiments are executed.

## Index

| Run | Status | Result (development split) |
|---|---|---|
| [001-median-baseline](001-median-baseline/README.md) | Completed | Normalized nutrient error 0.737; energy error 172.1 kcal |
| [002-clip-head-original](002-clip-head-original/README.md) | Completed | Network on CLIP features: 0.360; energy error 74.7 kcal |
| [003-regularization](003-regularization/README.md) | Completed | Best (weight decay 0.001, dropout 0.5): 0.354; gain within noise |
| [004-ab-integration](004-ab-integration/README.md) | Completed smoke / full comparison pending | Real-image A→B smoke passed; no predictive-benefit claim |
| [005-b-input-comparison](005-b-input-comparison/README.md) | Completed | B3 0.3384; gray-mask-only B1 worsened, and B2/B3 did not establish improvement over B0 |
| [006-b-natural-crop](006-b-natural-crop/README.md) | Completed | B4 0.3255; all three paired B4−B0 intervals favored natural-crop dual view |
| [007-b-partial-clip-finetune](007-b-partial-clip-finetune/README.md) | Completed | B5 0.3169; numerically best, but only 1/3 paired seed intervals excluded zero |
| [008-b-two-block-clip](008-b-two-block-clip/README.md) | Completed; record package | B6: 0.2996 +/- 0.0017; all six paired B5/B4 intervals favored B6; runtime differences disclosed |
| [009-b-full-visual-clip](009-b-full-visual-clip/README.md) | Completed; record package | B7: 0.2994 +/- 0.0018; no reliable paired improvement over B6 |
| [010-b-gated-residual](010-b-gated-residual/README.md) | Completed; record package | B8: 0.3307 +/- 0.0027; no numerical improvement over B4 |
| [011-b-log-huber](011-b-log-huber/README.md) | Completed; record package | B9: 0.3435 +/- 0.0019; no numerical improvement over B8 |
| [012-b-energy-consistency](012-b-energy-consistency/README.md) | Completed; record package | B10: 0.3428 +/- 0.0025; slight numerical reduction vs B9, inconclusive paired evidence |
| [013-b-clip-vitb16](013-b-clip-vitb16/README.md) | Completed; record package | B11 0.2778 +/- 0.0002; post-hoc three-model mean predictions 0.2687387 |
| [014-b-mass-density](014-b-mass-density/README.md) | Completed; record package | B12 0.2790 +/- 0.0045; no reliable improvement over B11 |
| [015-b-dev-error-analysis](015-b-dev-error-analysis/README.md) | Completed diagnostics | Error concentration, annotated crop-retention checks and one-case neighboring-food controls; no new model performance claim |
| [017-b13-composition](017-b13-composition/README.md) | Completed; record package | B13 0.2819 +/- 0.0023; B11 0.2778 +/- 0.0002; all paired intervals include zero |
| [Part A method comparison](../A_food_segmentation/method_comparison/README.md) | Completed on development | Five template-based run records; selected no-prompt fine-tuned decoder reached 0.9717 mean IoU |

Record-format and evidence compliance for entries 001-007 and Part A is reviewed in
[record-audit.md](record-audit.md). The 008-012 record package is checked separately in
[package validation](008-b-two-block-clip/checks/package-validation.json). “Completed” describes the recorded development
run, not final-test evaluation or teammate approval.

The remaining B6–B10 numbering, controlled settings, branch workflow and report
requirements are frozen in the [Part B experiment handoff](b-remaining-experiment-handoff.md).

## Supplementary record package (008-012)

Added from main commit `94e6ba091545208d17358ef61220b5f0b40dc1cd` at the owner's request.
Only experiments/ is changed. Existing 001-007 records, shared implementation, data
splits and root development log remain as main. Terminal-run instructions are in
each RUN.md; notebooks are optional and were not invented for these server runs.

The measured code is stored verbatim under each code/ directory. A shared helper
materializes its original paths in a fresh external workspace so the root product
code stays unchanged. Original execution SHAs and environment/source fingerprints
are historical provenance, not new runs under this packaging commit. Metrics,
predictions, logs and frozen protocol/environment JSON are copied unchanged.

All five conditions are development evidence. No new training or final-test access
occurred during packaging. Branch publication was explicitly authorized by the owner. The author subsequently requested main integration on November 29, 2026. Independent teammate
review has not been recorded; no approval is claimed. Preparing records does not trigger automatic GitHub synchronization.

## B11/B12 and diagnostic record package (013-015)

See [RESULTS_SUMMARY.md](RESULTS_SUMMARY.md) for the best computed predictor, best single-model method by three-run mean and lowest individual run, with their distinct limits. The [supplementary development log](DEVELOPMENT_LOG.md) retains positive and negative attempts. The author requested main integration on November 29, 2026; the verified experiment records were fast-forward merged from yifei/ab-combined-experiments at 5cec389. No product-code or split change, automatic PR/review action, or independent teammate approval is claimed. Historical no-publication flags describe execution time.

The 013 helper restores an external source overlay and its verifier numerically checks B11/B12, mean predictions and diagnostics without training or final test. The original 008 helper/001-012 records remain unchanged and can be checked independently. Large artifacts and RGB/mask pixels remain external. Independent teammate review has not been recorded. Individual record-package review notes retain their pre-integration status; this index records the subsequent author-requested main integration.

## B13 composition record package (017)

Added at the owner's request on November 30, 2026, from `b13-results` commit `5a9c9743edb3694879455c1f7478bafaacaed3a6`. Only B13 and the three experiment-level index/summary/log documents are integrated; unrelated 016 results and source-branch reorganizations are not imported. The unchanged comparison dependency is archived under 017/code, with restoration instructions in [017 RUN.md](017-b13-composition/RUN.md). Existing measured 001-015 records, product code and split files remain unchanged.

B13 does not establish improvement over B11. Original results and execution notes retain their measured bytes and pre-integration status. No new training, final-test access or independent teammate approval is claimed for this integration.
