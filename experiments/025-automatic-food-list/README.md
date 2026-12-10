# 025 - Photo-only food list (pilot)

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: **Completed pilot** on frozen CLIP ViT-B/32 features (development set). No gain.

**Result:** using the model's own food guess, without any user input, does not lower the error. The best version (a soft list) scores **0.335** against 0.338 for the same features without a list (023's C1), within noise; the others are worse. A guess made from the same photo adds no new information. The gain in [023](../023-menu-aware-composition/README.md) (0.290) comes from the user's knowledge of what is on the plate.

## Question

023 showed that a correct list of the visible foods lowers the error a lot, but a hard list guessed by a model makes it much worse (0.458). Can a better use of the guess help a photo-only model?

## Method

Settings, features, seeds and hidden-type ingredients as 023. Food guess: one yes/no output per ingredient, fixed 30 epochs. Training dishes get guesses from 5 models that never saw them (5-fold split by plate group), so the main model trains on guesses as good as on new photos; development dishes use a guess model trained on all training dishes. Guess quality on development: 37% of the visible foods found; 59% of the kept foods are right.

| Condition | How the guess is used |
|---|---|
| A1 soft list | each visible food's share score + log(its guessed probability): a weak guess shrinks the share instead of removing the food |
| A2 soft list + menu | A1, foods off the day's 65-item menu removed |
| A3 hard list, trained on its own guesses | guessed foods only (probability ≥ 0.3, at least one; on the menu), trained with the cross-fitted guesses |
| A4 soft list + menu, mixed training | A2, trained half the time with the true list |

## Results (development set, 538 dishes)

| Condition | Normalized nutrient error | Paired vs C1 (0.338), seeds 0 / 1 / 2 |
|---|---|---|
| A1 soft list | 0.335 | +0.001 / −0.009 / +0.001 (all include zero) |
| A2 soft list + menu | 0.346 | all include zero |
| A3 hard list, trained on guesses | 0.364 | **worse in all 3 seeds** |
| A4 soft list + menu, mixed | 0.343 | all include zero |

References (023): C1 no list 0.338; C2 menu only 0.337; tapped visible foods 0.290; model proposes + user adds missing 0.310; hard guessed list 0.458.

## Findings

- **Without the user, the list cannot add information**: the guess comes from the same photo the main model already sees. Soft use of the guess avoids 023's large loss (0.458 → 0.335) but gains nothing.
- **The food guess is still useful as a suggestion list** for the user to check (the "model proposes, user adds" design: 0.310 in 023).
- Photo-only accuracy depends on recognition itself; the stronger B11 features (024's automatic scores) are the next test.

## Setup

- Contributor: xychen5165; 2026-12-05 (America/Chicago)
- Code: [code/train_auto_list.py](code/train_auto_list.py) (imports 023's script); output [summary.json](summary.json), one folder per condition
- Environment: repository `.venv`, laptop processor, about 15 minutes
- Command: `.venv/Scripts/python.exe experiments/025-automatic-food-list/code/train_auto_list.py`
