# Experiments

Model, integration, and system experiments in one place: what each one tested, who ran it, and what it found. Each folder holds the full record; this page is the overview.

**How to read the numbers.** Unless explicitly labelled final test in experiment 027, neural nutrition scores below are normalized nutrient MAE on the development split (538 dishes, 182 plate groups): average the energy, protein, carbohydrate, and fat MAEs after dividing each by its training mean. Lower is better; mass MAE is separate. This is not per-dish percentage error or accuracy. Where reported, "±" is the standard deviation across three training seeds. Single-run and diagnostic results are labelled separately. Experiment 027 evaluates the 506-dish reserved test split with fixed development-selected weights. Experiments 026/027 also report a separate downstream planning score; experiment 028 reports prediction consistency without nutrient ground truth.

**Folders vs. "B" labels.** Experiment folders currently run from 001 through 028; numbered model variants include B0–B19, and some folders contain pilots or diagnostics without a B label. For example, folder 005 contains B0–B3, and 024 contains B18/B19. Folder 027 is a final evaluation record, not a new B27 model.

## All experiments, by person

### xychen5165

Data splits, photo pipeline, baseline, first CLIP models, ingredient-composition pilot.

| Folder | Variant | What it tests | Score | Verdict |
|---|---|---|---|---|
| [001](001-median-baseline/README.md) | Baseline | Guess the training median for every dish; no photo | 0.737 (95% interval 0.672–0.812) | Reference: any model must beat it. Energy error 172.1 kcal |
| [002](002-clip-head-original/README.md) | — | Frozen CLIP ViT-B/32 features of the original photo → small network (also linear model, squared loss) | 0.360 ± 0.009 | Halves the baseline error. Linear 0.397; squared loss 0.372 |
| [003](003-regularization/README.md) | — | Weight decay × dropout grid for 002 | 0.354 ± 0.002 | Gain within noise; dropout 0.5 + weight decay 0.001 adopted as default |
| [016](016-ingredient-composition/README.md) | — | Predict total mass + each ingredient's share, then nutrients from Nutrition5k's per-gram table (pilot on 002's frozen features) | 0.338 ± 0.004 | Better than the matched direct head (0.355) in 2 of 3 seeds; no gain when applied to B11 (017) |
| [017](017-b13-composition/README.md) | B13 | B11 with the composition head from 016 (mass + ingredient shares; weight 0.1); run by YifeiDorthy | 0.2819 ± 0.0023 | No gain over B11 (0.2778); all paired intervals include zero. Recognizes ingredients better than 016, but the totals do not improve |
| [018](018-sequential-differences/README.md) | B14 | Extra training signal from before-and-after photos of the same plate (change in labels, added ingredients; calorie-lens pairs). Pilot on frozen features, then on B11 (B14, run by YifeiDorthy) | Pilot 0.353 (matched 0.355); B14 0.2905 ± 0.0010 | No gain: pilot within noise; B14 worse than B11 (clearly in 2 of 3 seeds) and no more consistent on before → after pairs |
| [019](019-similar-dish-lookup/README.md) | — | Average the labels of the 10 most similar training photos (frozen features); alone and blended into B11 | Lookup alone 0.419; B11 + 25% lookup 0.2847 | No gain: finds the right kind of food but copies other plates' amounts. B11 + 25% is worse in 2 of 3 seeds; also no gain with B11's and B15's trained features (021) |
| [020](020-depth-volume/README.md) | — | Add 16 height and volume numbers from Nutrition5k's overhead depth images to 002's frozen features (pilot) | 0.347 (CLIP only 0.355; depth only 0.576) | Small gain in all 3 seeds (clear in 1), mostly mass; big plates still underestimated. Research only: phone photos have no depth |
| [021](021-depth-combinations/README.md) | B15–B17 | Depth on B11 (B15), plus the ingredient answer (B16) or before → after pairs (B17); run by YifeiDorthy | B15 0.2705 ± 0.0008; B16 0.2686 ± 0.0006; B17 0.2838 ± 0.0020 | Depth: small gain over B11 (all 3 seeds, intervals include zero), mostly mass; full plates still underestimated. B16 about equal to B15; B17 worse. Lookups on the trained features (019 lookup; ingredients + lookup) do not help. Research only: phone photos have no depth |
| [022](022-gordon-menu-match/README.md) | — | App-side fix for hidden fat: CLIP picks today's Gordon menu items from the photo, nutrients come from Gordon's recipe values | Main food in CLIP's top 5 of a 65-item list: 72% (single foods 90%, mixed plates 54%), on Nutrition5k photos | Prototype; end-to-end accuracy at Gordon needs weighed Gordon photos; needs team agreement |
| [023](023-menu-aware-composition/README.md) | — | Mass × shares of the items on a known list (pilot on frozen features): the day's 65-item menu, the items the user taps, or items guessed automatically | Menu 0.337; tapped visible items **0.290**; automatic 0.458 (direct 0.355, 016 composition 0.338) | Knowing which foods are on the plate clearly lowers the error (all 3 seeds), including fat; a menu alone does not, and automatic item guessing with frozen features is too weak. Follow-up on B11 completed in 024 |
| [024](024-tapped-foods-gpu/README.md) | B18–B19 | 023's food list on B11 (B18) and on B11 + depth (B19), with the model's own food guess; scored with tapped, automatic, automatic + user additions, menu-only and no list | B18 tapped 0.2365 ± 0.0043; B19 tapped 0.2309 ± 0.0041; suggest + user adds 0.2555 / 0.2532; automatic 0.52 | Tapped foods lower the error in all seeds (vs B11, B15, B16). Suggest + add is borderline (intervals touch zero): the guess finds only 25% of the foods. Without a list, worse. Depth adds little |
| [025](025-automatic-food-list/README.md) | — | Photo-only food list: the model's own food guess used softly, with the menu, or as a list trained on its own guesses (pilot on frozen features) | Best 0.335 (no list 0.338) | No gain: a guess from the same photo adds no information. The guess is still useful as a suggestion list for the user |

### Tardirisu

Connecting part A to part B, and input variants B0–B5 (Google Colab).

| Folder | Variant | What it tests | Score | Verdict |
|---|---|---|---|---|
| [004](004-ab-integration/README.md) | — | Does part A's output plug into part B? (9-photo smoke test) | — | Interface works; no accuracy claim |
| [005](005-b-input-comparison/README.md) | B0 | Original photo (re-run of 002/003's setup) | 0.3423 ± 0.0014 | Reference for B1–B4 |
|  | B1 | Grey-masked photo only | 0.3615 ± 0.0025 | Worse than B0 |
|  | B2 | Original + grey-masked photo | 0.3390 ± 0.0008 | Recovers B1's loss; not clearly better than B0 |
|  | B3 | B2 + eight mask shape values | 0.3384 ± 0.0022 | Not clearly better than B0 or B2 |
| [006](006-b-natural-crop/README.md) | B4 | Original + natural crop around the food (mask box + 10% margin) | 0.3255 ± 0.0020 | Clearly better than B0 in all 3 seeds; better than B2 in 1 of 3 |
| [007](007-b-partial-clip-finetune/README.md) | B5 | B4 + CLIP's last block trainable | 0.3169 ± 0.0048 | Better than B4 in 1 of 3 seeds |

### YifeiDorthy

CLIP adaptation, loss and encoder variants B6–B12, error analysis (server), and part A.

| Folder | Variant | What it tests | Score | Verdict |
|---|---|---|---|---|
| [008](008-b-two-block-clip/README.md) | B6 | Last two CLIP blocks trainable | 0.2996 ± 0.0017 | Clearly better than B4 and B5 in all six comparisons |
| [009](009-b-full-visual-clip/README.md) | B7 | All of CLIP's image part trainable | 0.2994 ± 0.0018 | No reliable gain over B6 |
| [010](010-b-gated-residual/README.md) | B8 | Gated fusion of the two views, CLIP frozen | 0.3307 ± 0.0027 | No gain over B4 |
| [011](011-b-log-huber/README.md) | B9 | B8 + log targets and Huber loss | 0.3435 ± 0.0019 | No gain over B8 |
| [012](012-b-energy-consistency/README.md) | B10 | B9 + penalty when energy ≠ 9·fat + 4·carbohydrate + 4·protein | 0.3428 ± 0.0025 | Slightly lower than B9; inconclusive |
| [013](013-b-clip-vitb16/README.md) | **B11** | Official CLIP **ViT-B/16**, last two blocks trainable, original + crop | **0.2778 ± 0.0002** | **RGB baseline without food-list input**; better than B6 in all 3 seeds (about 7% lower) |
| [014](014-b-mass-density/README.md) | B12 | Predict mass × nutrients per gram, with an auxiliary density loss | 0.2790 ± 0.0045 | No reliable gain over B11 |
| [015](015-b-dev-error-analysis/README.md) | — | Where B11's error comes from (diagnostics, no new model) | — | See key findings below |
| [Part A](../A_food_segmentation/method_comparison/README.md) | — | Four SAM segmentation variants on 103 annotated development photos | — | Selected no-prompt fine-tuned decoder: mean IoU 0.9717 |

"Clearly better" means the paired plate-group bootstrap 95% interval of the score difference excludes zero for that seed.

## Downstream system replay

[026 — B18 system evaluation](026-b18-system-evaluation/README.md) replays all 538 development dishes through C/D using stored three-seed B11/B18 predictions and a fixed Gordon menu. Its final target-deviation metric is different from neural normalized nutrient MAE. Joint-policy means are 0.01035 (B11) and 0.01020 (B18 + simulated additions); the paired 95% interval includes zero. Both yield 2.04% true ceiling violations. The experiment also retains rule-selected failure/regression/success cases and report-ready analysis; no retraining, fresh image inference, or final-test evaluation is involved.

[027 — Reserved test evaluation](027-heldout-test/README.md) performs fresh fixed-SAM and B11/B18 inference on all 506 formal test dishes, followed by the unchanged C/D replay. Primary normalized nutrient MAE is 0.2799 (B11) versus 0.2627 (B18 + simulated additions), an uncertain 6.1% lower point estimate. True joint-planning deviation is 0.00992 versus 0.01015, with an interval containing zero; true ceiling violations are 1.58% versus 2.90%. No downstream improvement is established. The frozen protocol, prior-access sensitivity, per-dish predictions, audit checks, and reproduction instructions are retained in main. No models were retrained; historical no-merge statements describe the execution stage, before integration.

## Capture sensitivity

[028 — Photo distance and viewpoint](028-photo-distance-angle/README.md) compares
four photographs of one unchanged plate using fixed B11/B18 weights and three
seeds (36 prediction rows). Framing changes predicted mass; adding food names
cannot correct it. This is consistency evidence without nutrient ground truth,
not a new accuracy benchmark. Photos, masks, predictions, figures and verification
are included in main.

## Historical B source migration

The old root B scripts and their integration tests now live in
[legacy-b](legacy-b/README.md). Restore its pre-cleanup workspace before running
historical commands or 008/013 preparation helpers. This preserves original
imports, paths and fingerprinted common files, including the old requirements.
The live B package contains B18 and its B11 skip-review fallback only.

## Running current code versus frozen experiment code

Current component code lives in A/B/C/D, with the final notebook as the integrated
entry point. A frozen experiment snapshot preserves the exact files used for a
reported run, including their original imports and relative paths. For example,
`008/.../code/B_nutrition_estimation/` mirrors the old component layout; it is not
a nested copy of the whole repository.

Do not assume every archived `.py` can run in place. Experiments 008 and 013 provide
`code/prepare_workspace.py` and `RUN.md` to restore their original layout into a
new external directory. Experiment 024's `results/RUN_NOTES.md` specifies a
historical B11 checkout plus an unchanged copied training script. Experiments
026–028 provide commands executed directly from the repository root. Follow the
specific run guide and environment; preserve frozen source files and manifests.

## Final model and comparison conditions

**B18 with food review is the final integrated choice.** [Part 3 of the notebook](../final/Final_results_with_Pipeline_demo.ipynb) uses seed 0; B11 seed 0 is the explicit fallback when review is skipped. The reported three-seed means average separately evaluated models' scores and are not the demo's single-seed score or an ensemble.

| Role / condition | Historical development score | Interpretation |
|---|---|---|
| B11 — RGB baseline, no food-list input | 0.2778 ± 0.0002 | Matched baseline and demo fallback |
| B18 auto | 0.5153 ± 0.0138 | Proposals within a simulated 65-item menu; worse than B11 |
| B18 auto-adds | 0.2555 ± 0.0013 | Simulated user additions; lower point estimate, but all paired 95% intervals include zero |
| B18 tapped | 0.2365 ± 0.0043 | Correct visible-food list; improvement is conditional on this additional information |
| B19 tapped — depth research | 0.2309 ± 0.0041 | Requires depth; not the final phone-photo model |
| B11 three-model ensemble — post-hoc analysis | 0.2687 | Averages predictions; separate from three-seed score averaging and not deployed |

The batch menus contain the true ingredients, and annotations simulate user additions/tapped lists. Part 3's single-photo B18 proposals use the vocabulary without that simulated-menu restriction. These batch scores do not establish unrestricted demo or Gordon-photo accuracy. The saved Colab auto-adds rerun reports 0.2556; the table preserves the historical experimental values.

Other retained research includes B16 at 0.2686 ± 0.0006 and the B15+B16 six-model ensemble at 0.2510, both requiring depth. B12 seed 1 scored 0.2752, while its three-seed mean was 0.2790; that earlier seed diagnostic is not a model-selection rule. See [024 results](024-tapped-foods-gpu/results/README.md) and the [final architecture](../docs/architecture.md) for settings, information conditions, and limitations.

## What worked and what did not

- **Worked:** keeping the original photo; adding a natural crop around the food (B4); letting CLIP's last two blocks adapt (B6); a stronger encoder (B11, the largest single gain); predicting through ingredient shares on frozen features (016, pilot); height and volume numbers from depth images (020 pilot and B15 on B11, small gains; not available from phone photos); the ingredient answer together with depth (B16); list-constrained composition with correct visible foods (B18/B19, assisted development conditions).
- **Did not help:** a grey-masked photo alone (B1); mask shape values (B3); unfreezing all of CLIP beyond two blocks (B7); gated fusion (B8); log targets and Huber loss (B9); an energy-consistency penalty (B10); predicting mass × density (B12); stronger regularization (003, gain within noise); automatic food-list proposals as a substitute for user information (024/025); predicting each ingredient's grams directly (016, P1); the ingredient-composition head on B11 (017); learning from before-and-after photos of the same plate (018, frozen and on B11; 021, B17 with depth); looking up the most similar training photos (019; also with trained features, 021); copying nutrients per gram from similar photos (021).

## Key findings and limits

- **Error concentration (015):** the worst 54 of 538 dishes cause 33.5% of B11's total error. Portion and nutrient-density errors both occur. Keep all dishes; removing hard cases is not an improvement.
- **What B11 gets wrong:** mass MAE is about 17% of the training mean, protein 28%, carbohydrate 26%, and fat 33%. These normalized MAEs are not per-dish relative errors. Portion and composition errors both matter; 016 and 024 investigate ingredient information.
- **True-mass check (015):** if B11 were given each dish's true mass, the score would be 0.2388. This uses the answer and is a diagnostic only, never a deployable result.
- **Crops (015):** on the 103 annotated development photos, the crop boxes keep all annotated food pixels. This does not prove every mask outline or background is correct. Only 45 archived masks exactly match the handoff hashes.
- **Neighbouring food (015, D1):** in one manually chosen dish (true 96 g), B11 predicts 230 g; covering a strip of neighbouring food gives 131–143 g, while an equal-area control gives 194–201 g. One case only, not a general rule.
- **B12 vs. B11:** per-gram density errors fell, but whole-dish nutrition did not improve; all three paired intervals include zero. This tests this version and budget, not mass-density methods in general.
- **Development reuse:** method and checkpoint choices used the development split, so those scores may be optimistic. Experiment 027 completed the separate final test with fixed development-selected weights and a frozen protocol. Future changes chosen using its results require a new independent evaluation.
- **Runtime differences:** 001–003 and 016 ran on a laptop processor; 005–007 on Google Colab; 008–015 on a server (B11's ViT-B/16 features were re-encoded in FP32). Each record discloses its environment; comparisons across these groups are not fully isolated.

## What is in each experiment folder

| File | Purpose | Present in |
|---|---|---|
| `README.md` | Main record: question, method, results, conclusion | All |
| `run-records/B*.md` (also `E1`, `D1`) | One template-based record per variant | 005–015 |
| `metrics.json`, `training_log.csv`, `dev_predictions_seed<N>.csv` | Per-seed metrics, per-epoch logs, per-dish predictions | See each folder; 024 retains these under `results/` |
| `COLAB.md` / `RUN.md` | How to rerun (Colab notebook path / server terminal path) | 005–007 / 008–015 |
| `protocol.json`, `comparison.json`, `environment.json`, `artifact-manifest*.json` | Frozen settings, paired comparisons, runtime, hashes of external files | 005–015 |
| `code/` and `code/README.md` | Archived executed source; restore its recorded dependencies | 008–015 and later archived GPU experiments, including 024 |
| `checks/` | Verification outputs (for example `package-validation.json`) | 008–015 |
| `CONTRIBUTING_REVIEW.md` | Author's self-check against the contributing guide | 008–015 |

Large source inputs and model checkpoints generally stay outside Git. Some retained result packages include derived feature exports; check each record for its actual contents. Artifact manifests record fingerprints and historical locations. Integrated B18 inference downloads its configured weights/assets through notebook Setup; historical server paths alone are not a fresh-machine setup.

## Reference documents (in [reference/](reference/))

| Document | Purpose | Status |
|---|---|---|
| [RESULTS_SUMMARY.md](reference/RESULTS_SUMMARY.md) | YifeiDorthy's summary of B4–B12, merged into this page | Kept as the original record |
| [DEVELOPMENT_LOG.md](reference/DEVELOPMENT_LOG.md) | YifeiDorthy's log of the 013–015 attempts | Kept; the team log is [docs/development-log.md](../docs/development-log.md) |
| [record-audit.md](reference/record-audit.md) | Tardirisu's check that records 001–007 and Part A follow the record template (conforms / partial / exception) | Reference; dated November 22 |
| [b-remaining-experiment-handoff.md](reference/b-remaining-experiment-handoff.md) | The frozen plan for B6–B10 (numbering, settings, branch workflow) | Completed: B6–B10 are in 008–012 |
| [run-template.md](run-template.md) | Template for new run records | Use for new experiments |

## Provenance and review status

- **001–003, 016, 018 (pilot), 019, 020:** run and committed by xychen5165 on `xin-workspace`.
- **018 (B14):** script by xychen5165; run by YifeiDorthy on the B11 server, pushed on branch `018-b14-sequence-pairs-results` and merged into `xin-workspace` on December 2.
- **017:** script by xychen5165; run by YifeiDorthy on the B11 server and pushed on branch `b13-results`. YifeiDorthy also integrated it into `main` at the owner's request on November 30 (`ffcb913`), adding [RUN.md](017-b13-composition/RUN.md), `protocol.json` and an archived copy of the code it depends on (`017-b13-composition/code/`); both copies of the results are identical.
- **004–007:** run on Colab by Tardirisu and merged into `main` on November 22.
- **008–012:** a record package added from `main` commit `94e6ba0`. The measured code is stored verbatim in each `code/` folder; a shared helper recreates its original paths in a fresh external workspace, so the shared product code is unchanged. Metrics, predictions, logs and frozen protocol and environment files are copied unchanged; original execution hashes are historical provenance.
- **013–015:** published on `yifei/ab-combined-experiments` and fast-forward merged into `main` at `5cec389` on November 29 at the author's request. The 013 helper restores the external source and its verifier rechecks B11/B12, the three-model average and the diagnostics without training or test access ([RUN.md](013-b-clip-vitb16/RUN.md)).
- **024:** retained B18/B19 training, prediction, comparison, environment, and source records are in [results/](024-tapped-foods-gpu/results/README.md). Historical no-push/no-merge statements describe those execution/publication stages, not the current presence of the records on main.
- **Review:** independent teammate review of 008–015 has not been recorded. "Completed" means the development run finished, not that it was reviewed or tested on the final split.

## Adding an experiment

Use the next folder number (`029-<short-name>`) and copy [run-template.md](run-template.md) as its record. Keep settings, small results and the record together; reusable code belongs in `src/` or the part's folder. Give exact commands and settings for every reported result, store large files outside Git with access instructions, and add a row to the table above. The final design and evaluation conditions are in [docs/architecture.md](../docs/architecture.md).
