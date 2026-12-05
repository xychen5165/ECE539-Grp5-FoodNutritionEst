"""Learn from the labeled Gordon photos: which items are on a plate, and how much energy and nutrients (like 019).

Usage (repository root): .venv/Scripts/python.exe experiments/022-gordon-menu-match/code/gordon_lookup_test.py

Uses xychen5165's confirmed Gordon photos (confirm_portal.py; ../data/Picture/labels.json, outside the repository).
Approximate truth per photo: Gordon menu values x estimated servings (not weighed; the menu is from late 2026,
the photos from 2024-25). Every photo is predicted only from the OTHER labeled photos (leave one out).

1. Items on the plate (8 suggestions per photo, as in the portal):
   - by name: frozen CLIP ViT-B/32, the whole photo and 9 pieces compared with item names (current method);
   - by example: the same pieces compared with the pieces of other labeled photos; each item scores the best match
     among photos that contain it (CLIP image features, cosine; d2l.ai 11.2 attention by similarity);
   - both: the top 4 by name plus the top 4 by example (no weights to tune).
   Reported: share of confirmed items among the 8 suggestions.
2. Nutrients of the whole meal, normalized nutrient error (energy, protein, carbohydrate, fat; each error divided
   by the Nutrition5k training mean, as everywhere in Part B):
   - typical meal: median of the other photos' totals;
   - lookup: average total of the 3 most similar other photos (whole-photo features), as 019;
   - photo model trained on Nutrition5k only: ridge regression on the same frozen features (experiment 002's
     linear model), penalty chosen on Nutrition5k's development split;
   - photo model + lookup: average of the two.
   Also reported separately for "complete" photos: labeled after the bar items existed, or with no bar food in the
   note (the first photos often miss salad-bar and sandwich parts, so their totals are too low).
Output: experiments/022-gordon-menu-match/gordon_lookup.json (numbers only).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.evaluate import load_split
from B_nutrition_estimation.gordon_menu_match import Matcher, pieces
from B_nutrition_estimation.extract_clip_features import pad_to_square

BASE = ROOT.parent / "data" / "Picture"
MENUS = ROOT.parent / "data" / "gordon-menus"
N5K = ROOT.parent / "data" / "nutrition5k" / "features" / "clip_vitb32_original.npz"
OUT = ROOT / "experiments" / "022-gordon-menu-match" / "gordon_lookup.json"
NUTRIENTS = ["energy_kcal", "protein_g", "carbohydrate_g", "fat_g"]
BAR_PREFIXES = ("Salad Bar", "Que Rico", "Yogurt Bar", "Deli Sandwich", "Fruit")
BAR_WORDS = ("salad", "sub", "sandwich", "que rico", "yogurt", "banana", "topping")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main():
    labels = json.loads((BASE / "labels.json").read_text(encoding="utf-8"))
    matches = {r["photo"]: r for r in json.loads((BASE / "matching" / "matches.json").read_text(encoding="utf-8"))["photos"]}
    menu = {}
    for name in ("pooled_menu", "bar_items", "usda_items"):
        for i in json.loads((MENUS / f"{name}.json").read_text(encoding="utf-8"))["items"]:
            menu[i["clean_name"]] = i
    photos = sorted(k for k, v in labels.items() if v["status"] == "confirmed")
    items_of = {k: {c["item"] for c in labels[k]["items"]} for k in photos}
    truth = np.array([[sum(menu[c["item"]]["nutrients"][n] * c["servings"] for c in labels[k]["items"])
                       for n in NUTRIENTS] for k in photos])
    complete = np.array([any(c["item"].startswith(BAR_PREFIXES) for c in labels[k]["items"])
                         or not any(w in labels[k].get("note", "").lower() for w in BAR_WORDS) for k in photos])

    matcher = Matcher()
    images = [Image.open(BASE / "matching" / "photos" / (Path(k).stem + ".jpg")).convert("RGB") for k in photos]
    piece_f = np.stack([matcher.image_features(pieces(im)) for im in images])           # photos x 10 x 512
    whole_f = matcher.image_features([pad_to_square(im) for im in images])               # same preprocessing as 002

    # 1. Items: candidates = Gordon menu items of the photo's meal + bar items (USDA search items excluded).
    cands = [n for n, i in menu.items() if not n.startswith("USDA:")]
    text_f = matcher.text_features(cands)
    by_name_hits = by_example_hits = both_hits = total = seen_elsewhere = 0
    for a, k in enumerate(photos):
        meal = matches[k]["meal"]
        allowed = np.array([meal is None or meal in menu[n]["meals"] for n in cands])
        name_score = np.where(allowed, (piece_f[a] @ text_f.T).max(axis=0), -np.inf)
        example_score = np.full(len(cands), -np.inf)
        for j, n in enumerate(cands):
            others = [b for b, o in enumerate(photos) if o != k and n in items_of[o]]
            if others:
                example_score[j] = float((piece_f[a] @ piece_f[others].reshape(-1, 512).T).max())
        top_name = [cands[j] for j in np.argsort(-name_score)[:8]]
        top_example = [cands[j] for j in np.argsort(-example_score)[:8] if np.isfinite(example_score[j])]
        both = list(dict.fromkeys(top_name[:4] + top_example[:4] + top_name[4:]))[:8]
        for item in items_of[k]:
            total += 1
            by_name_hits += item in top_name
            by_example_hits += item in top_example
            both_hits += item in both
            seen_elsewhere += any(item in items_of[o] for o in photos if o != k)

    # 2. Nutrients.
    n5k = np.load(N5K)
    row = {d: i for i, d in enumerate(n5k["dish_ids"])}
    tr_ids, _, y_tr = load_split(ROOT / "data" / "splits" / "train.csv")
    dv_ids, _, y_dv = load_split(ROOT / "data" / "splits" / "dev.csv")
    mean = y_tr.mean(axis=0)[1:]                                      # energy, protein, carbohydrate, fat
    x_tr, x_dv = unit(n5k["features"][[row[d] for d in tr_ids]]), unit(n5k["features"][[row[d] for d in dv_ids]])

    def ridge(x, y, penalty):
        xb = np.hstack([x, np.ones((len(x), 1))])
        reg = penalty * np.eye(xb.shape[1])
        reg[-1, -1] = 0
        return np.linalg.solve(xb.T @ xb + reg, xb.T @ y)

    def predict(w, x):
        return np.hstack([x, np.ones((len(x), 1))]) @ w

    def error(t, p):
        return float((np.abs(p - t) / mean).mean())

    penalties = [0.01, 0.1, 1, 10]
    dev_err = {a: error(y_dv[:, 1:], predict(ridge(x_tr, y_tr[:, 1:], a), x_dv)) for a in penalties}
    best = min(dev_err, key=dev_err.get)
    w = ridge(np.vstack([x_tr, x_dv]), np.vstack([y_tr, y_dv])[:, 1:], best)
    photo_model = np.maximum(predict(w, unit(whole_f)), 0)

    sim = unit(whole_f) @ unit(whole_f).T
    typical, lookup = np.zeros_like(truth), np.zeros_like(truth)
    for a in range(len(photos)):
        others = [b for b in range(len(photos)) if b != a]
        typical[a] = np.median(truth[others], axis=0)
        near = sorted(others, key=lambda b: -sim[a, b])[:3]
        lookup[a] = truth[near].mean(axis=0)
    # 3. Gordon values + amount. The labels use the same Gordon values, so these mainly test the amount.
    def meal(item_names):
        return np.array([sum(menu[n]["nutrients"][m] for n in item_names) for m in NUTRIENTS])
    one_serving = np.array([meal(items_of[k]) for k in photos])            # user's items, 1 serving each
    hybrid = one_serving * (photo_model[:, :1] / np.maximum(one_serving[:, :1], 1))   # Gordon mix, model's energy
    automatic = np.array([meal([m["item"] for m in matches[k]["matches"][:3]]) for k in photos])  # no user input

    preds = {"typical meal (median of the other photos)": typical,
             "lookup: 3 most similar other photos": lookup,
             "photo model trained on Nutrition5k": photo_model,
             "photo model + lookup (average)": (photo_model + lookup) / 2,
             "Gordon values: user's items, 1 serving each": one_serving,
             "Gordon values: user's items, scaled to the photo model's energy": hybrid,
             "Gordon values: top 3 suggestions, 1 serving each (no user input)": automatic}

    summary = {
        "photos": len(photos), "complete_photos": int(complete.sum()),
        "true_meal_kcal_median": round(float(np.median(truth[:, 0]))),
        "items": {"confirmed": total, "seen_on_another_photo": seen_elsewhere,
                  "in_8_by_name": round(by_name_hits / total, 3), "in_8_by_example": round(by_example_hits / total, 3),
                  "in_8_both": round(both_hits / total, 3)},
        "nutrients_normalized_error": {name: {"all": round(error(truth, p), 3),
                                              "complete": round(error(truth[complete], p[complete]), 3)}
                                       for name, p in preds.items()},
        "photo_model": {"ridge_penalty": best, "nutrition5k_dev_error": round(dev_err[best], 3),
                        "median_predicted_kcal_on_gordon": round(float(np.median(photo_model[:, 0])))},
        "energy_mae_kcal": {name: round(float(np.abs(p[:, 0] - truth[:, 0]).mean())) for name, p in preds.items()},
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
