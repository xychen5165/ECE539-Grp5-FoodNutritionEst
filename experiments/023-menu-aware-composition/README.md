# 023 - Menu-aware composition (pilot)

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: **Completed pilot** on frozen CLIP ViT-B/32 features (development set). Not yet run on B11.

**Result:** if the model knows **which foods are on the plate** (the user taps them, without amounts), the error falls from **0.338 to 0.290**, clearly in all 3 seeds, with oil, salt and other hidden ingredients still judged by the model. Restricting the choice to a 65-item menu alone does not help (0.337), and guessing the items automatically with these features makes it much worse (0.458). Knowing the items is worth a lot; recognizing them automatically is the missing part.

## Question

At Gordon the app knows the day's menu. Can a model that chooses among the menu's items, and takes their nutrition from the menu, lower the error? Gordon photos have no weighed labels, so this is trained and measured on Nutrition5k, whose dishes list their weighed ingredients and nutrition (the Nutrition5k ingredients play the role of menu items).

## Method

- Features, settings and seeds as 016's best (P5): frozen CLIP ViT-B/32 features of the original photo; total mass × each item's share; nutrients = grams × per-gram values from training dishes; loss = totals + 0.1 × share cross-entropy; 30 epochs, best development epoch, seeds 0, 1, 2.
- **Menu** for a dish: its own ingredients plus other ingredients drawn by how common they are, up to 65 items (Gordon's lunch on 2026-12-04 had 65). A real menu also always contains what is on the plate. Development lists are drawn once before training.

| Condition | List of items the model chooses from |
|---|---|
| C0 direct | none (five totals directly; 016 P0) |
| C1 composition | all 191 ingredients (016 P5) |
| C2 composition + menu | the 65-item menu |
| C3 menu-aware | the 65-item menu; items described by their name (CLIP text) and nutrition per gram, so it also works for items never seen in training (Gordon dishes) |
| C4 tapped items | only the dish's own ingredients, including hidden ones (optimistic) |
| **C5 tapped visible items** | the dish's visible ingredients, plus every hidden-type ingredient (oil, salt, pepper, vinegar, water, sugar, spices, seasoning, butter, garlic) on every plate: the model must judge whether and how much |
| C5 automatic | as C5, but the visible items come from a separate model that guesses them (menu items with probability ≥ 0.3, at least one; fixed in advance) |

## Results (development set, 538 dishes)

| Condition | Normalized nutrient error | Seeds 0 / 1 / 2 | Paired vs C1, seeds 0 / 1 / 2 |
|---|---|---|---|
| C0 direct | 0.355 ± 0.001 | 0.3555 / 0.3558 / 0.3538 | — |
| C1 composition | 0.338 ± 0.004 | 0.3369 / 0.3422 / 0.3337 | — |
| C2 composition + menu | 0.337 ± 0.003 | 0.3363 / 0.3400 / 0.3349 | −0.001 / −0.002 / +0.001 (all include zero) |
| C3 menu-aware | 0.353 ± 0.002 | 0.3531 / 0.3518 / 0.3552 | worse (+0.010 to +0.022) |
| C4 tapped items (optimistic) | 0.275 ± 0.005 | 0.2699 / 0.2759 / 0.2797 | **−0.067 / −0.066 / −0.054** |
| **C5 tapped visible items** | **0.290 ± 0.004** | 0.2853 / 0.2923 / 0.2920 | **−0.052 / −0.050 / −0.042** (all intervals below zero) |
| C5 automatic | 0.458 ± 0.013 | 0.4556 / 0.4728 / 0.4467 | worse (+0.11 to +0.13) |
| C5, model proposes, user only **adds what is missing** (wrong guesses stay) | 0.310 | — | — |
| C5, model proposes, user only **removes wrong guesses** (missing items stay missing) | 0.494 | — | — |

Bold intervals exclude zero. For comparison, B11 (013, adapted ViT-B/16) scores 0.278.

Average error per target (mean of 3 seeds):

| Condition | Mass | Energy | Protein | Carbohydrate | Fat |
|---|---|---|---|---|---|
| C1 composition | 50.3 g | 70.4 kcal | 6.47 g | 6.09 g | 5.18 g |
| C2 + menu | 51.4 g | 71.3 kcal | 6.46 g | 6.33 g | 4.95 g |
| **C5 tapped visible items** | 49.9 g | **67.8 kcal** | **5.26 g** | **5.28 g** | **4.25 g** |

Checks:
- **Lists:** 99.8% of true ingredients are in their dish's 65-item menu (one development dish has no ingredient seen in training).
- **Menus that miss items:** with 10% of true ingredients missing from the menu, C2 rises from 0.337 to 0.344.
- **No menu:** C2 and C3 on all 191 ingredients: 0.388 and 0.384, so they rely on the menu.
- **Telling a model trained on menus the true items** does not work (C1/C2/C3 given their own items: 0.36–0.38); the model must be trained that way (C4/C5).
- **Automatic item guess:** keeps a median of 2 items per dish; finds 36% of the true visible items, and 56% of the items it keeps are right. The C5 model trusts the list, so wrong lists hurt badly.

## Findings

- **What is on the plate matters most.** Knowing the visible items lowers the error by about 0.05 even with simple frozen features, and the fat error by 18% (5.18 → 4.25 g), although oil is not named: the model learns how much oil goes with the tapped foods.
- **A menu alone is not enough.** With 65 choices, the frozen features pick the right ingredients only slightly more often (largest ingredient right 51% vs 47%), and the totals do not change.
- **Automatic recognition is the bottleneck.** With these features the item guess is too weak to replace the user's tap.
- **Propose, then correct.** If the model proposes the items and the user only adds what it missed, the error is 0.310, close to a full list (0.290); removing wrong guesses alone does not help (0.494). Missing items cost the most, so the app should make adding easy. If the user does not correct anything, the app should fall back to the plain model, since an uncorrected guess (0.458) is worse than no list.

## Next

1. The same on B11's adapted ViT-B/16 (GPU, YifeiDorthy): C5 and the item-guessing model. B11 recognizes food much better than frozen ViT-B/32, so the automatic version may close part of the gap.
2. Softer automatic lists (pass the item probabilities instead of a yes/no list) so that a wrong guess costs less.
3. At Gordon: the user taps the suggested items (022's suggestions), and the model judges amounts and hidden oil. Accuracy at Gordon still needs weighed Gordon photos.

## Limits

- Nutrition5k ingredients are raw components (green beans, olive oil); Gordon items are recipes. The pilot shows the value of knowing the items, not the accuracy at Gordon.
- The menus are simulated from Nutrition5k's ingredient list (65 of 191 items, drawn by how common they are).
- Development set used for the best epoch, as in 016; the test split is not used.

## Setup

- Contributor: xychen5165; 2026-12-05 (America/Chicago)
- Code: [code/train_menu_head.py](code/train_menu_head.py), reusing [B_nutrition_estimation/train_ingredient_head.py](../legacy-b/snapshot/B_nutrition_estimation/train_ingredient_head.py) (ingredient table, paired comparison)
- Features: `clip_vitb32_original.npz` (experiment 002); item names through CLIP ViT-B/32 text (cached as `ingredient_names_clip_vitb32_text.npz`, outside the repository)
- Environment: repository `.venv` (torch, open_clip), laptop processor, about 15 minutes
- Command: `.venv/Scripts/python.exe experiments/023-menu-aware-composition/code/train_menu_head.py`

## Evidence

[summary.json](summary.json) (all scores, list checks, automatic-list statistics, paired comparisons); one folder per condition and list with per-seed development predictions and `metrics.json`.
