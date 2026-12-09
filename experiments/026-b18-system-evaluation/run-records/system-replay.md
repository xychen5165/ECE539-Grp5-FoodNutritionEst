# 026 system replay run record

Status: Completed development replay and diagnostics; no training or held-out evaluation.

## Question and setup

- Execution record: local CPU evaluation. Original B11 and B18 model training is credited in experiments 013 and 024.
- Execution: 2026-12-07T21:39:52.423703+00:00 to 2026-12-07T21:41:29.613208+00:00 (UTC); user-facing date December 7, 2026, Central.
- Branch: `experiment/b18-system-evaluation`, based on main `d9a40eac8ff6b0aa3d80785c367e6799ac3e6d58`. New evaluator source was uncommitted during execution; its exact SHA-256 and all inputs are retained in [run_record.json](../results/run_record.json).
- Hypothesis/change: compare B11 versus B18 simulated add-only intake estimates and joint versus protein-only ranking under fixed C/D settings. The experiment does not assume B18 must win.
- Matched conditions: same dishes, formal dev groups, prior intake, fraction, targets, menu, candidate rules, and source seed. Candidate feasibility responds to each source's perceived intake under the same hard ceiling.
- Environment: Python 3.10.12, NumPy 1.26.4, Matplotlib 3.9.2 for plotting; macOS-14.5-arm64-arm-64bit.
- Hardware/budget: local CPU, no GPU; measured evaluator elapsed time 97.19 seconds, excluding plotting and documentation.
- Configuration: [protocol.json](../protocol.json), frozen before outcomes; its SHA-256 is included in the execution record.
- Dataset: all 538 formal Nutrition5k development dishes, 182 inferred plate groups; no exclusions based on outcomes. Stored predictions are rounded to three decimals; source labels match the formal manifest within that precision.
- Randomness: neural seeds 0/1/2 are reused, not retrained; paired group bootstrap 1,000 resamples with seed 539.
- Fitting: no new fitting, optimizer, gradients, parameter changes, checkpoint selection, or neural forward pass. Vocabulary/scales and weights remain those of the original recorded models. Case normalization reads existing training-derived means.
- Components: actual DailyTracker SQLite aggregation and exact cached D action scoring, checked against production D; upstream A/B outputs are reused from saved prediction CSVs.
- Assets: normalized historical Gordon menu is committed with public source URL/date/fetch metadata. No raw photos, masks, weights, private profiles, or SQLite logs are committed.
- Metrics: true-label final joint target deviation, energy gap in kcal, protein/carbohydrate/fat gaps in g, true energy-ceiling violation rate, statuses, exact action agreement, and conditional feasible regret.

## Exact commands from repository root

```bash
python -m unittest discover -s experiments/026-b18-system-evaluation/code -p 'test_*.py' -v
python experiments/026-b18-system-evaluation/code/evaluate_system.py --output experiments/026-b18-system-evaluation/results
python experiments/026-b18-system-evaluation/code/verify_saved_results.py --results experiments/026-b18-system-evaluation/results
MPLCONFIGDIR=/private/tmp/b18-system-eval-matplotlib python experiments/026-b18-system-evaluation/code/plot_results.py --results experiments/026-b18-system-evaluation/results
```

For a repeat evaluation, choose a fresh output directory. Matplotlib's cache path is optional and can be changed to any writable temporary directory.

## Evidence

- [Per-seed/aggregate metrics and bootstrap](../results/metrics.json)
- [All 7,532 decisions and true/perceived outcomes](../results/system_outcomes.csv)
- [Full-menu production/cache parity and C checks](../results/verification.json)
- [Independent source-label/menu reconstruction](../results/independent_verification.json)
- [Complete case ranking](../results/case_ranking.csv), [case JSON](../results/cases.json), [written case studies](../results/case_studies.md)
- [Source RGB URLs/hashes and qualitative review](../results/image_review.json), [formal case flags](../results/case_metadata.json)
- [System plot](../results/system_comparison.png) and [case plot](../results/case_comparison.png)
- [Report-ready additions](../REPORT_ADDITIONS.md)

## Outcome and interpretation

Joint-policy true target deviation is 0.01035 for B11 and 0.01020 for B18 + simulated adds. The paired B18-minus-B11 difference is -0.000152, 95% group-bootstrap interval [-0.001297, 0.000992], including zero. Both have 2.04% true energy-ceiling violations despite zero perceived violations. The primary failure's seed-0 recommendation leads to 2,433.24 true kcal. These support error propagation and a conditional replay benchmark, not a conclusive downstream B18 improvement.

No method settings or case-selection rules were changed after seeing results. All dishes and non-ok states are retained. A plot-only revision improved numerical labels and spacing; it did not alter evaluation results. The standalone verification reconstructed every saved true score with zero discrepancy. CSV outputs retain Python csv.writer's standard CRLF endings; experiment-local Git attributes recognize those endings and preserve the measured bytes.

## Limits and review status

One synthetic history/target configuration and one menu; development-selected models; simulated review with annotation-containing menus; menu nutrition and future consumption assumed correct; no real-user utility or clinical claim. Extreme cases are explanatory and post-hoc. Neither model training nor a new A-to-D image run occurred. No final-test file was read by evaluation. Teammate review remains pending before any merge.
