# 022 - Gordon menu matching

> Historical source layout: root B training/utility scripts have moved to
> [legacy-b](../legacy-b/README.md). Restore that workspace before using the
> historical commands or source-preparation helpers below. Frozen sources and
> recorded results are unchanged.

Status: **Prototype.** Recognition tested on Nutrition5k photos; not yet tested on Gordon photos.

## Question

The photo models are weakest at how rich a food is (nutrients per gram): with exact nutrients per gram, B16's development error would drop from 0.27 to about 0.17, but with exact mass only to 0.23. Much of the fat error is hidden oil: on development dishes with oil, B16 predicts 3.1 g where the truth is 6.5 g. At Gordon, the menu gives each item's nutrition from the real recipe, oil included (Greek Style Green Beans: 11 g fat per serving, from olive oil). Can the photo pick the menu item, so the nutrients come from the menu instead of the model?

## Method

1. **Menu:** the date's breakfast, lunch or dinner from Part C's `GordonMenuClient` (public Nutrislice endpoint, cached outside the repository). Nutrients per gram where the serving is a weight (oz or g); otherwise per serving.
2. **Matching:** frozen CLIP ViT-B/32 compares the photo with each item's name ("a photo of <name>, a type of food") and lists the 5 closest items. The user confirms.
3. **Amount:** servings chosen by the user, or grams (for items with a serving weight).
4. **Nutrients:** amount × the menu's values.
5. **Menu checks:** an item is flagged when its values look wrong (over 6 kcal per gram, or over 1,000 kcal per serving).

## Results

**Gordon menu, lunch 2026-12-04:** 69 items, 65 with nutrition, 31 with a serving weight (the rest are "each", "slice", "cup" or "serving"). One item flagged: Wheat Berries Cooked, 1,282 kcal per serving (probably a whole batch). Some weights also look wrong without being flagged (Diced Chicken: 30 kcal per "1 lbs"), so per-serving amounts are the safer default.

**Can CLIP pick the right food from a menu-sized list?** No Gordon photos with weighed labels exist yet, so this was tested on 533 Nutrition5k development photos ([code/name_matching_test.py](code/name_matching_test.py)). For each photo, the main food (the visible ingredient with the most grams) is ranked among 65 names: the dish's own visible ingredients plus random other training ingredient names.

| Photos | Ranked first | In top 3 | In top 5 |
|---|---|---|---|
| All (533) | 39% | 60% | 72% |
| Single food (144) | 70% | 83% | 90% |
| 2–3 foods (86) | 37% | 70% | 83% |
| 4–7 foods (116) | 25% | 53% | 71% |
| 8+ foods (187) | 23% | 43% | 54% |
| All, against all 184 names | 28% | 48% | 55% |

On mixed plates, other foods on the same plate often rank above the main one; in the app that is not a mistake, since each food on the plate is picked separately. Near-identical names (chicken / chicken breast) also count as misses here.

**Examples against the real menu:** a Nutrition5k scrambled-egg photo → 1. Scrambled Eggs (253 kcal), 2. Scrambled Egg Whites (53 kcal), 3. Egg (JUST) Scrambled; a green-bean photo → 1. Greek Style Green Beans. Look-alike items can differ fivefold in calories, so the user's confirmation is needed.

### Real Gordon photos (no labels)

Phone photos of Gordon meals provided by YifeiDorthy: 302 photos, 278 with a capture time (2024-08-29 to 2025-04-16; breakfast 17, lunch 133, dinner 128 by time of day). The photos stay outside the repository and are never uploaded; matching works on copies without location data.

- **No menus for those dates.** Nutrislice keeps only about 6 weeks (on 2026-12-04: 2026-10-28 to 2026-12-09), and Gordon was renovated in between (March–August 2026). Each photo is therefore matched against the **pooled menu**: every item with nutrition served in those 37 days (538 distinct items; [code/pooled_menu.py](code/pooled_menu.py)), limited to the photo's meal. That is about 8 times more choices than one day's menu, so it is harder than the real app.
- **Whole photo vs pieces.** Photos usually show 2–3 plates with several foods. Matching the whole photo finds one food at most. Matching 9 overlapping pieces of the photo as well (each half the width and height) finds several: for one tray, whole photo → "Beef Gravy"; pieces → Clam Chowder, Breaded Cod, Beef Sirloin Tips, Pepperoni Pizza Slice, Balsamic Glazed Green Beans, which is what is on the tray.
- **Checked by eye, 10 photos not used for any choice** (xychen5165's assistant compared each photo with its 8 items found; not ground truth): the main foods were found in 6, partly (some foods found, the main one missed) in 3, and mostly missed in 1. Typical finds: stir fry, beef tips, ham, roast turkey, broccoli, taco meat, lo mein, pot pie, pizza. Typical misses: rice, pasta, salads, sandwiches and mixed dishes, and near-names (mac and cheese → "Broccoli Cheese Soup").
- **Similarity scores do not separate right from wrong** (top score 0.30–0.33 for 80% of photos), so matches cannot be accepted automatically by a cut-off; the user's confirmation stays necessary.

Outputs (outside the repository): `../data/Picture/matching/matches.json` and `review.html` (each photo next to the items found).

### Confirmed by xychen5165 (33 photos)

In the local portal ([code/confirm_portal.py](code/confirm_portal.py)), xychen5165 marked the items on each plate (servings estimated, not weighed): 29 confirmed, 3 unsure, 1 not Gordon food. The photos are from 2024–25 and the menu from late 2026 (after the renovation), so some picks are the closest current item. Summary: [confirmed_summary.json](confirmed_summary.json) ([code/summarize_labels.py](code/summarize_labels.py)).

| | Result |
|---|---|
| Items confirmed on 29 photos | 95 |
| Found among the 8 suggestions | 32 (34%); the other 63 were added by search |
| Photos where the first suggestion was right | 12 of 29 (41%) |
| Photos with at least one right suggestion | 21 of 29 (72%) |
| Photos where every item was suggested | 8 of 29 |
| Suggestions that were right | 14% (about 1 in 7) |
| Meal totals (menu values × servings) | median 484 kcal (39–1,653), fat 20.9 g |
| Share of energy from Gordon's own values | 91% (the rest USDA) |

Bar items were added on 7 photos, a median 17% of those meals' energy. The first 23 photos were labeled before bar items existed, so their salad-bar and sandwich parts are mostly missing and their totals are low (the 39 kcal meal is one of them). Labels saved with earlier bar item names were mapped to the current names (20 items; backup `labels.before-rename.json`).

### Learning from the labeled Gordon photos (like 019)

[code/gordon_lookup_test.py](code/gordon_lookup_test.py) → [gordon_lookup.json](gordon_lookup.json). Approximate truth per photo = Gordon menu values × estimated servings; each photo is predicted only from the other 28.

| Items on the plate (8 suggestions) | Confirmed items among them |
|---|---|
| By name (current method, bar items included) | 40% |
| By example: pieces of the photo vs pieces of other labeled photos containing each item | 23% |
| Both (top 4 + top 4) | 39% |

Only 56 of the 95 items appear on another labeled photo, so most items have no example to learn from.

| Whole-meal nutrients | Normalized nutrient error, all 29 / 14 complete photos | Energy error |
|---|---|---|
| Typical meal (median of the other photos) | **1.19** / 1.30 | 276 kcal |
| Lookup: 3 most similar other photos (019) | 1.38 / 1.38 | 327 kcal |
| Photo model trained on Nutrition5k (frozen ViT-B/32, linear; 0.414 on Nutrition5k development) | 1.34 / 1.34 | 327 kcal |
| Photo model + lookup | 1.26 / 1.26 | 296 kcal |
| Gordon values: the user's items, 1 serving each | 0.10 / 0.10 | 26 kcal (not a real accuracy: the labels use the same items and values, and most servings were left at 1) |
| Gordon values: the user's items, scaled to the photo model's energy (Gordon for what, Nutrition5k model for how much) | 1.27 / 1.26 | 327 kcal |
| Gordon values: top 3 suggestions, 1 serving each (no user input) | 1.62 / 1.64 | 400 kcal |

The combination of Gordon's values with the Nutrition5k model's amount is no better than the typical-meal guess, because the Nutrition5k model cannot judge the size of a Gordon tray. Without the user, the top suggestions alone are worse still.

Errors are relative to a typical Nutrition5k dish; a Gordon photo is a whole tray (median 484 kcal), so they are large. None beats guessing a typical meal: the Nutrition5k photo model does not carry over to Gordon trays (several plates, side angles), and 29 photos with approximate labels are too few to learn from. More labeled photos, ideally weighed and from the current menu, would be needed.

**Main gap: food that is not on the menu with nutrition.** On 15 of 19 photos, the notes list food that could not be selected: salad bar (lettuce, onion, cucumber, dressing), sandwiches from the sandwich bar, Que Rico bowls, the yogurt bar and whole fruit. On Nutrislice these are single "Build Your Own" entries (Salad Bar, Sandwich & Breakfast Sandwich, Que Rico, Yogurt Bar) with no nutrition; their components are stored only as numbers that the public endpoint does not return. Menu totals for those plates therefore miss part of the meal (for example, a sandwich and salad came out at 40 kcal from the one item that could be selected).

**Bar items added (2026-12-05).** [code/bar_items.py](code/bar_items.py) gives 91 common components of the four stations and whole fruit a standard serving and USDA values (FoodData Central SR Legacy; [bar_items.csv](bar_items.csv)): salad bar 38 (including 7 dressings), sandwich bar 22, Que Rico 19, yogurt bar 11, banana. They are searchable in the portal as "Salad Bar: …", "Sandwich Bar: …" and so on. **Que Rico uses Gordon's own values** for all 19 options, read from Nutrislice's option pages (screenshots by xychen5165); two whole-batch servings were divided down (taco shells listed per 200 shells; pico de gallo per 1 lb, scaled to 1/4 cup), and tortilla chips are flagged (283 kcal listed for 1/4 cup). Salad Bar (16 options) and Yogurt Bar (7) also follow Gordon's option lists; values are Gordon's where the same item is on Gordon's menu (spinach, broccoli florets, hard cooked egg, mushrooms, green pepper, the three yogurts, craisins, coconut flakes, vanilla granola; Ranch and Blue Cheese dressing, 2 oz) or Gordon's cheddar, and USDA at Gordon's serving otherwise. Seven common dressings not on Gordon's lists are added from USDA, marked "(USDA)". Gordon's deli has no option list on Nutrislice, so its sandwich parts (22, "Deli Sandwich: …") use USDA values.

**Rule for values (xychen5165, 2026-12-05): Gordon's value when the food is on the menu or a build-your-own option page; USDA otherwise.** [code/usda_fallback.py](code/usda_fallback.py) makes all 7,557 USDA SR Legacy foods (baby food excluded) searchable in the portal, each with one common serving (USDA's label serving where given), listed after Gordon's items and marked "USDA:".

## Findings (updated after the 23 confirmed photos)

- Matching works as a suggestion list, not on its own: in 21 of 29 photos at least one suggestion was right and the first one in 12, but only 34% of items were suggested, so search is needed for most plates.
- The menu covers hot food well, but the build-your-own stations (salad bar, sandwiches, Que Rico, yogurt bar) and fruit have no nutrition, and they appear on most plates. A Gordon estimate needs a second source for them: standard per-serving values for common salad-bar and sandwich components (for example USDA FoodData Central), or the photo model (B11) for the part of the plate not covered by the menu.

## Earlier findings

- The menu supplies what the photo models miss: recipe nutrients, including cooking oil.
- CLIP gets single foods right most of the time (90% in the top 5) and mixed plates about half the time, so the app should show the top 5 and let the user choose, with search as a fallback.
- Menu data has errors; flagged items need a warning.
- Only for Gordon food: other meals keep the photo model (B11).

## Not tested yet

End-to-end accuracy at Gordon. Needs our own small test set: photograph Gordon plates, weigh each item, and compare (1) B11 alone, (2) menu matching with the user's choice and servings, (3) menu matching with weighed grams.

Linking Part B to Gordon recipes changes the current design ("Generic meal-photo estimates are independent of Gordon menu recipes", Part C README); needs team agreement (YifeiDorthy, Tardirisu).

## Setup

- Contributor: xychen5165; 2026-12-04 (America/Chicago)
- Code: [B_nutrition_estimation/gordon_menu_match.py](../legacy-b/snapshot/B_nutrition_estimation/gordon_menu_match.py), [code/name_matching_test.py](code/name_matching_test.py); output [name_matching.json](name_matching.json)
- Environment: repository `.venv` (open_clip, ViT-B/32 openai weights), laptop processor, about 2 minutes
- Data: `dev.csv` photos; ingredient names from `train.csv` dishes. The test split is not used.

Commands:
```
.venv/Scripts/python.exe B_nutrition_estimation/gordon_menu_match.py --date 2026-12-04 --meal lunch
.venv/Scripts/python.exe B_nutrition_estimation/gordon_menu_match.py --date 2026-12-04 --meal lunch --photo <image>
.venv/Scripts/python.exe experiments/022-gordon-menu-match/code/name_matching_test.py
.venv/Scripts/python.exe experiments/022-gordon-menu-match/code/pooled_menu.py
.venv/Scripts/python.exe experiments/022-gordon-menu-match/code/gordon_photo_matching.py
.venv/Scripts/python.exe experiments/022-gordon-menu-match/code/confirm_portal.py   # http://127.0.0.1:8539
```
[code/confirm_portal.py](code/confirm_portal.py) is a local page (this computer only) for confirming the items in each photo: keep the right suggestions, search the pooled menu for missing items, set servings. Answers go to `../data/Picture/labels.json`, outside the repository.
The Gordon photos need `pillow-heif` (iPhone HEIC files), installed in the `.venv` only.
