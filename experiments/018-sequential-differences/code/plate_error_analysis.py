"""Where 013's (B11's) remaining development error sits: shared by plate, plate size, base food.

Usage (repository root): python experiments/018-sequential-differences/code/plate_error_analysis.py
Uses 013's saved development predictions (average of its three models) and the Nutrition5k metadata; no model,
no test split. Results are summarized in the 018 README, section "Why the pairs could not help".
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.evaluate import TARGETS, load_split
from B_nutrition_estimation.train_ingredient_head import read_ingredients
from B_nutrition_estimation.train_sequence_pairs import consecutive_pairs

dishes = read_ingredients(ROOT.parent / "data" / "nutrition5k" / "metadata" / "dish_metadata_cafe1.csv")
ids, groups, y = load_split(ROOT / "data" / "splits" / "dev.csv")
train_mean = load_split(ROOT / "data" / "splits" / "train.csv")[2].mean(0)
pred = []
for s in "012":
    with open(ROOT / "experiments" / "013-b-clip-vitb16" / "results" / "B11" / f"dev_predictions_seed{s}.csv",
              encoding="utf-8") as stream:
        rows = {r["dish_id"]: r for r in csv.DictReader(stream)}
    pred.append([[float(rows[d][f"pred_{t}"]) for t in TARGETS] for d in ids])
pred = np.mean(pred, axis=0)                      # average of 013's three models
signed = (pred - y) / train_mean                  # + = overestimate, as a fraction of a typical dish
absolute = np.abs(signed[:, 1:]).mean(axis=1)     # each photo's normalized nutrient error

plates = defaultdict(list)
for i, g in enumerate(groups):
    plates[g].append(i)
for members in plates.values():
    members.sort(key=lambda i: int(ids[i][5:]))
multi = [m for m in plates.values() if len(m) > 1]
print(f"Development: {len(ids)} photos, {len(plates)} plates; {sum(map(len, multi))} photos on plates with 2+ photos")

# 1. How much of the error is shared by the whole plate?
print("\n1. Share of the error variance shared by the whole plate (plates with 2+ photos)")
rows_multi = np.concatenate(multi)
plate_of = np.concatenate([[k] * len(m) for k, m in enumerate(multi)])
for k, t in enumerate(TARGETS):
    e = signed[rows_multi, k]
    shared = (np.bincount(plate_of, e) / np.bincount(plate_of))[plate_of]
    print(f"   {t:15s} shared {100 * np.var(shared) / np.var(e):5.1f}%   same sign as plate average "
          f"{100 * np.mean(np.sign(e) == np.sign(shared)):.0f}%")
P = consecutive_pairs(ids, groups)
print("   Error correlation between a photo and the next photo of the same plate: " + ", ".join(
    f"{t} {np.corrcoef(signed[P[:, 0], k], signed[P[:, 1], k])[0, 1]:.2f}" for k, t in enumerate(TARGETS)))

# 2. Which plates carry the error?
table = []
for g, members in plates.items():
    base = max(dishes[ids[members[0]]], key=lambda r: r[1])[0]
    table.append({"plate": g, "photos": len(members), "base": base, "final_mass": y[members[-1], 0],
                  "mass_err": signed[members, 0].mean(), "energy_err": signed[members, 1].mean(),
                  "error": absolute[members].mean(), "error_sum": absolute[members].sum()})
table.sort(key=lambda r: -r["error_sum"])
top = len(table) // 10
print(f"\n2. Top 10% of plates ({top}) carry {100 * sum(r['error_sum'] for r in table[:top]) / absolute.sum():.0f}% "
      "of all photo error. Largest (signed error, % of a typical dish):")
for r in table[:12]:
    print(f"   {r['photos']:2d} photos  base {r['base'][:24]:24} final {r['final_mass']:4.0f} g  "
          f"mass {100 * r['mass_err']:+4.0f}%  energy {100 * r['energy_err']:+5.0f}%")

# 3. Pull toward an average plate
fm = np.array([r["final_mass"] for r in table])
me = np.array([r["mass_err"] for r in table])
ee = np.array([r["energy_err"] for r in table])
print(f"\n3. Plate's shared mass error vs its final true mass: correlation {np.corrcoef(fm, me)[0, 1]:.2f}")
for lo, hi in [(0, 150), (150, 300), (300, 500), (500, 5000)]:
    sel = (fm >= lo) & (fm < hi)
    print(f"   final {lo:>3}-{hi:<4} g: {sel.sum():3d} plates, mean signed mass error {100 * me[sel].mean():+5.1f}%, "
          f"energy {100 * ee[sel].mean():+5.1f}%")
print(f"   Per photo: predicted-vs-true mass slope {np.polyfit(y[:, 0], pred[:, 0], 1)[0]:.2f} "
      "(1.00 = no pull toward the average)")

# 4. Base food of the first photo
by_base = defaultdict(list)
for r in table:
    by_base[r["base"]].append(r)
print("\n4. Base food of the first photo (3+ plates): mean signed energy error, mean photo error")
for b, rs in sorted(by_base.items(), key=lambda kv: -np.mean([r["error"] for r in kv[1]])):
    if len(rs) >= 3:
        print(f"   {b[:28]:28} {len(rs):2d} plates  energy {100 * np.mean([r['energy_err'] for r in rs]):+5.0f}%  "
              f"error {np.mean([r['error'] for r in rs]):.3f}")

# 5. Does the first photo's mistake carry into the later photos?
starts = []
for members in multi:
    first = members[0]
    starts.append({"first_g": y[first, 0], "first_items": len(dishes[ids[first]]),
                   "share_first": y[first, 0] / y[members[-1], 0],
                   "first_err": absolute[first], "later_err": absolute[members[1:]].mean(),
                   "first_mass": abs(signed[first, 0]), "later_mass": np.abs(signed[members[1:], 0]).mean()})
print(f"\n5. First photos: median {np.median([s['first_g'] for s in starts]):.0f} g, median share of the final plate "
      f"{100 * np.median([s['share_first'] for s in starts]):.0f}%")
for name, sel in [("first photo under 75 g", [s for s in starts if s["first_g"] < 75]),
                  ("first photo 75-150 g", [s for s in starts if 75 <= s["first_g"] < 150]),
                  ("first photo 150-300 g", [s for s in starts if 150 <= s["first_g"] < 300]),
                  ("first photo 1 item", [s for s in starts if s["first_items"] == 1]),
                  ("first photo 2-3 items", [s for s in starts if 2 <= s["first_items"] <= 3]),
                  ("first photo 4+ items", [s for s in starts if s["first_items"] >= 4]),
                  ("first photo under 150 g", [s for s in starts if s["first_g"] < 150]),
                  ("first photo 150 g+", [s for s in starts if s["first_g"] >= 150]),
                  ("all", starts)]:
    a = np.array([s["first_mass"] for s in sel])
    b = np.array([s["later_mass"] for s in sel])
    print(f"   {name:24s} {len(sel):3d} plates | error first {np.mean([s['first_err'] for s in sel]):.3f}, "
          f"later {np.mean([s['later_err'] for s in sel]):.3f} | carry-over correlation {np.corrcoef(a, b)[0, 1]:.2f}")

# 6. Additions vs. totals, in grams (neighbouring development pairs with at least 5 g added)
b, a = P[:, 0], P[:, 1]
true_add, pred_add = y[a, 0] - y[b, 0], pred[a, 0] - pred[b, 0]
keep = true_add > 5
print(f"\n6. {keep.sum()} development pairs with at least 5 g added: added median {np.median(true_add[keep]):.0f} g; "
      f"error of the predicted addition median {np.median(np.abs(pred_add - true_add)[keep]):.0f} g "
      f"({100 * np.median(np.abs(pred_add - true_add)[keep] / true_add[keep]):.0f}% of the addition); "
      f"error of the 'after' total median {np.median(np.abs(pred[a, 0] - y[a, 0])[keep]):.0f} g "
      f"(plate median {np.median(y[a, 0][keep]):.0f} g); more food predicted in {100 * np.mean(pred_add[keep] > 0):.0f}%")
