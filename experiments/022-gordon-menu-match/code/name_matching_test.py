"""Can CLIP pick the right food from a menu-sized list? A stand-in test on Nutrition5k development photos.

Usage (repository root): .venv/Scripts/python.exe experiments/022-gordon-menu-match/code/name_matching_test.py

There are no Gordon photos with weighed labels yet, so the step that is uncertain, naming the food from a list, is
tested on Nutrition5k: for each development photo, frozen CLIP ViT-B/32 ranks food names by similarity to the photo
("a photo of <name>, a type of food").
- Main food: the dish's ingredient with the most grams, skipping ingredients that cannot be seen or are not a food
  on their own (oil, salt, pepper, vinegar, water, sugar, spices, seasoning).
- Lists: (a) every visible ingredient name in the training dishes; (b) a menu-sized list of 65 names (Gordon's
  lunch on 2026-12-04 had 65 items with nutrition): the dish's own visible ingredients plus random other training
  names (seed 0), so the right answer is always on the list, as it is on a real day's menu.
Reported: how often the main food is ranked first, or in the top 3 / top 5, overall and by number of ingredients.
Nutrition5k ingredients are raw components (green beans, olive oil), not recipes like Gordon's items, so this only
tests recognition, not the nutrient values. Output: experiments/022-gordon-menu-match/name_matching.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.evaluate import load_split
from B_nutrition_estimation.gordon_menu_match import Matcher

DATA = ROOT.parent / "data" / "nutrition5k"
OUT = ROOT / "experiments" / "022-gordon-menu-match"
HIDDEN = re.compile(r"\b(oil|salt|pepper|vinegar|water|sugar|spices?|seasoning)\b", re.I)
MENU_SIZE = 65


def read_dishes():
    dishes = {}
    with open(DATA / "metadata" / "dish_metadata_cafe1.csv", encoding="utf-8") as stream:
        for line in stream:
            p = line.rstrip("\n").split(",")
            dishes[p[0]] = [(p[i + 1].strip().lower(), float(p[i + 2])) for i in range(6, len(p) - 6, 7)]
    return dishes


def visible(ingredients):
    return [(n, g) for n, g in ingredients if not HIDDEN.search(n) and g > 0]


def hits(scores, true_index, ks=(1, 3, 5)):
    rank = int((scores > scores[true_index]).sum())  # 0 = ranked first
    return {k: rank < k for k in ks}


def main():
    dishes = read_dishes()
    train_ids = load_split(ROOT / "data" / "splits" / "train.csv")[0]
    dev_ids = load_split(ROOT / "data" / "splits" / "dev.csv")[0]
    names = sorted({n for d in train_ids for n, _ in visible(dishes[d])})
    index = {n: i for i, n in enumerate(names)}
    keep = [d for d in dev_ids if visible(dishes[d]) and max(visible(dishes[d]), key=lambda x: x[1])[0] in index]
    matcher = Matcher()
    text = matcher.text_features(names)
    image = matcher.image_features([DATA / "imagery" / "realsense_overhead" / d / "rgb.png" for d in keep])
    sim = image @ text.T
    rng = np.random.default_rng(0)
    rows = []
    for i, d in enumerate(keep):
        vis = visible(dishes[d])
        main_food = max(vis, key=lambda x: x[1])[0]
        own = sorted({index[n] for n, _ in vis if n in index})
        others = rng.permutation([j for j in range(len(names)) if j not in own])[:max(0, MENU_SIZE - len(own))]
        menu = np.array(own + list(others))
        rows.append({"dish": d, "n_visible": len(vis), "main": main_food,
                     "all_names": hits(sim[i], index[main_food]),
                     "menu": hits(sim[i, menu], int(np.where(menu == index[main_food])[0][0])),
                     "top_guess_all": names[int(np.argmax(sim[i]))]})

    def rate(subset, key):
        return {f"top{k}": round(float(np.mean([r[key][k] for r in subset])), 3) for k in (1, 3, 5)}

    summary = {"photos": len(rows), "names_in_full_list": len(names), "menu_size": MENU_SIZE,
               "full_list": rate(rows, "all_names"), "menu_sized_list": rate(rows, "menu"), "by_ingredients": {}}
    for lo, hi in [(1, 1), (2, 3), (4, 7), (8, 99)]:
        sub = [r for r in rows if lo <= r["n_visible"] <= hi]
        summary["by_ingredients"][f"{lo}-{hi}"] = {"photos": len(sub), "menu_sized_list": rate(sub, "menu")}
    summary["examples"] = [{k: r[k] for k in ("dish", "main", "top_guess_all", "n_visible")} for r in rows[::40]]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "name_matching.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
