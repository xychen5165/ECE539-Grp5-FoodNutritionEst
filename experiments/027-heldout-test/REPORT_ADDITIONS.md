# Report additions: independent reserved-test evaluation

These paragraphs supplement the historical development tables and experiment 026; they do not replace their values. The integrated notebook still evaluates development data. This separate experiment performs fresh inference on the reserved test split with fixed weights. Reference this directory and its final branch commit in the report.

## Why a separate final evaluation was needed

The formal split contains 2,135 training dishes, 538 development dishes and 506 test dishes in disjoint inferred plate groups. Training fits parameters; development supports checkpoint and method selection. Experiment 026 measured downstream planning using stored development predictions. It therefore did not establish performance on the reserved test data. On December 8, we froze experiment 027's protocol and evaluator before the first final-test prediction, then evaluated the development-selected SAM decoder and B11/B18 checkpoints on all 506 test dishes (204 groups). No weights, vocabulary, normalization statistics, thresholds or planner settings were fitted or selected on these outcomes. The three seed checkpoints were evaluated separately and their metrics averaged, without prediction ensembling.

## Final-test nutrition results

The primary comparison retained the historical B18 simulated add-only review condition: a 65-item candidate menu containing the known ingredients, automatic visible-food proposals at threshold 0.3 with top-1 fallback, fixed hidden-type candidates, and annotation-derived additions of missed supported foods. Incorrect proposals remained. This is an assisted evaluation, not fully automatic food recognition or a real-user study. B11 remained the matched RGB-only direct-regression baseline. The normalized score averages energy, protein, carbohydrate and fat MAEs divided by their respective training means; mass MAE is separate.

| Test condition | Normalized MAE (mean ± seed SD) | kcal MAE | Mass g | Protein g | Carb g | Fat g |
|---|---:|---:|---:|---:|---:|---:|
| B11 | 0.2799 ± 0.0056 | 57.05 | 36.07 | 5.05 | 5.57 | 4.22 |
| B18 + simulated additions | 0.2627 ± 0.0082 | 59.02 | 33.60 | 4.47 | 5.05 | 4.00 |

B18's primary score had a 6.1% lower point estimate, but the paired B18-minus-B11 difference was −0.01717 with 95% interval [−0.03575, 0.00095]. We averaged seed-specific paired errors per dish before 1,000 resamples of whole inferred plate groups. The interval includes zero, so the result does not establish an improvement. Protein, carbohydrate and fat point errors were lower, while calorie error was higher. Historical development values of 0.2778 and 0.2555 remain separate results.

Predeclared secondary conditions gave 0.2461 for the correct supported-food list, 0.5164 for menu-constrained automatic proposals, 0.5107 for unrestricted 191-item automatic proposals, and 0.2722 for unrestricted proposals plus simulated additions. The unrestricted reviewed comparison also had an interval containing zero. More assistance changes the information supplied to the system; the favorable correct-list reference was not substituted for the primary condition after testing.

## Final-test downstream results and component interactions

We retained experiment 026's synthetic prior, 75% consumption, targets, December 6 Gordon dinner snapshot, allowed servings and 2,200 kcal ceiling. Final target deviation uses true consumed dish nutrients plus the chosen menu nutrients, rather than the intake estimate used for selection. The same 50 foods supply 540,375 candidate combinations. C's SQLite accounting and D's scoring/tie-breaking were unchanged.

| Intake source / ranking | True final deviation | Mean energy gap kcal | True ceiling violations |
|---|---:|---:|---:|
| True labels / joint | 0.00083 | 3.76 | 0.00% |
| B11 / joint | 0.00992 ± 0.00064 | 43.17 | 1.58% |
| B18 + simulated additions / joint | 0.01015 ± 0.00096 | 44.74 | 2.90% |
| True labels / protein-only | 0.11207 | 274.86 | 0.00% |
| B11 / protein-only | 0.10818 ± 0.00133 | 248.40 | 0.59% |
| B18 + simulated additions / protein-only | 0.11167 ± 0.00071 | 258.52 | 0.79% |

The primary joint-policy difference was +0.000222 [−0.000888, 0.001375], providing no evidence that B18 improved downstream recommendations. Under secondary protein-only ranking, the true joint-objective difference was +0.003488 [0.000629, 0.006507], favoring B11 in this scenario. Joint ranking better matches its own objective; this does not establish user preference or clinical utility.

All estimated-intake plans met the perceived ceiling. True-label ceiling violations occurred in 24 of 1,518 B11 joint decisions and 44 of 1,518 B18 decisions, affecting 12 and 22 distinct dishes. Every violation involved underestimated current energy. Independent checks confirmed that true minus perceived final kcal equals the upstream intake error. This explains why a lower average error across four nutrients need not improve discrete menu choices or protect a calorie constraint. These rates describe repeated dish-by-seed decisions, not independent user trials.

## Access caveats, verification and reproducibility

A historical A audit recorded prior viewing of test photo dish_1556575327, which was not assigned to A training/tuning. We disclosed this before testing and also evaluated the predeclared exclusion of its whole plate group. On the remaining 505 dishes / 203 groups, both the primary neural and joint-planning intervals still included zero. We cannot establish that every teammate had never seen any other test photo. Six test dishes contained unsupported ingredient names; they were retained without expanding the training vocabulary. No dish required the predeclared full-frame crop fallback.

Dev-only preflight confirmed exact crop/hash parity on three dishes and exact prediction parity on 16 dishes. Independent reconstruction verified 9,108 neural rows and 7,084 planning decisions, with zero metric discrepancies; all protected weight hashes remained unchanged. The GPU server completed evaluation in approximately 9 minutes 15 seconds including image download and preparation. Saved predictions allow CPU-only metric verification without weights, raw photos or network access. One synthetic intake context, one historical menu, simulated assistance, inferred plate groups, and the absence of weighed Gordon-photo labels or real-user outcomes remain limitations. Further model changes chosen using these test outcomes would require a new independent evaluation.

## Evidence to cite

- [Frozen protocol](protocol.json), [protocol receipt](frozen_protocol_receipt.json), [frozen source manifest](frozen_source_manifest.json).
- [Per-seed and paired neural metrics](results/neural/metrics.json), [system metrics](results/system/metrics.json), [per-decision system outcomes](results/system/system_outcomes.csv).
- [Independent verification](results/audit/independent_verification.json), [505-dish sensitivity verification](results/audit/sensitivity_verification.json), [error propagation verification](results/audit/error_propagation_verification.json).
- [Run record](run-records/heldout-test.md), [commands and timestamps](results/audit/status.json), [runtime environment](results/audit/environment.json), [reproduction instructions](README.md#fast-verification-without-a-gpu).
