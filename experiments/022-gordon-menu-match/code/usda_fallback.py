"""USDA foods as a fallback for anything that is not on Gordon's menu or bar pages.

Usage (repository root): .venv/Scripts/python.exe experiments/022-gordon-menu-match/code/usda_fallback.py

Rule (xychen5165, 2026-12-05): use Gordon's value when the food is on the menu or a build-your-own option page;
otherwise use USDA. This writes every USDA FoodData Central SR Legacy food (public domain; baby food excluded) with
one common serving: the label serving ("NLEA serving") when USDA gives one, otherwise USDA's first listed portion.
The portal lists these after Gordon's items, marked "USDA:". The user adjusts the number of servings.
Needs ../data/usda/extracted/FoodData_Central_sr_legacy_food_csv_2018-04/ (see bar_items.py).
Output: ../data/gordon-menus/usda_items.json (outside the repository; about 7,700 foods).
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
USDA = ROOT.parent / "data" / "usda" / "extracted" / "FoodData_Central_sr_legacy_food_csv_2018-04"
OUT = ROOT.parent / "data" / "gordon-menus" / "usda_items.json"
NUTRIENT_IDS = {"1008": "energy_kcal", "1003": "protein_g", "1005": "carbohydrate_g", "1004": "fat_g"}


def main():
    foods = {r["fdc_id"]: r["description"] for r in csv.DictReader(open(USDA / "food.csv", encoding="utf-8"))
             if not r["description"].lower().startswith("babyfood")}
    per100 = {}
    with open(USDA / "food_nutrient.csv", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["fdc_id"] in foods and r["nutrient_id"] in NUTRIENT_IDS:
                per100.setdefault(r["fdc_id"], {})[NUTRIENT_IDS[r["nutrient_id"]]] = float(r["amount"])
    portions = {}
    with open(USDA / "food_portion.csv", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["fdc_id"] not in foods or not r["gram_weight"]:
                continue
            label = f"{r['amount']} {r['modifier']}".strip()
            best = portions.get(r["fdc_id"])
            nlea = "nlea serving" in r["modifier"].lower()
            if best is None or (nlea and not best[2]) or (not best[2] and int(r["seq_num"]) < best[3]):
                portions[r["fdc_id"]] = (label, float(r["gram_weight"]), nlea, int(r["seq_num"] or 99))
    items = []
    for fdc, name in foods.items():
        values = per100.get(fdc, {})
        if len(values) < 4:
            continue
        label, grams = (portions[fdc][0], portions[fdc][1]) if fdc in portions else ("100 g", 100.0)
        nutrients = {k: round(v * grams / 100, 2) for k, v in values.items()}
        items.append({"clean_name": f"USDA: {name}", "name": f"USDA: {name}", "meals": ["breakfast", "lunch", "dinner"],
                      "serving_size": {"amount": 1, "unit": f"{label} ({grams:g} g)"}, "grams_per_serving": grams,
                      "nutrients": nutrients, "complete_for_planning": True, "check_serving": False,
                      "per_gram": {k: v / 100 for k, v in values.items()},
                      "source": f"USDA FoodData Central SR Legacy {fdc}"})
    OUT.write_text(json.dumps({"items": items}), encoding="utf-8")
    print(f"{len(items)} USDA foods written to {OUT}")


if __name__ == "__main__":
    main()
