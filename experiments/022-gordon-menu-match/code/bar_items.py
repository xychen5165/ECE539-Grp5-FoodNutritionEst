"""Nutrition for Gordon's build-your-own stations (salad bar, sandwich bar, Que Rico, yogurt bar) and whole fruit.

Usage (repository root): .venv/Scripts/python.exe experiments/022-gordon-menu-match/code/bar_items.py

Nutrislice lists these stations as single "Build Your Own" entries without nutrition, and their components are not
returned by the public endpoint. This table gives each common component a standard serving and USDA values
(FoodData Central, SR Legacy, April 2018; public domain), so they can be selected like menu items.
- Que Rico, Salad Bar and Yogurt Bar follow Gordon's option lists (names and servings). Values: Gordon's where known
  (option pages, or the same item on Gordon's menu), otherwise USDA at Gordon's serving. The deli has no option list
  on Nutrislice, so it uses typical sandwich parts with USDA values.
- Grams per serving are standard household weights; the user adjusts the number of servings.
- These are generic values, not Gordon's recipes: dressings and sauces in particular may differ.
Needs ../data/usda/extracted/FoodData_Central_sr_legacy_food_csv_2018-04/ (download:
https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip).
Outputs: experiments/022-gordon-menu-match/bar_items.csv (in Git) and ../data/gordon-menus/bar_items.json (portal).
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
USDA = ROOT.parent / "data" / "usda" / "extracted" / "FoodData_Central_sr_legacy_food_csv_2018-04"
OUT_CSV = ROOT / "experiments" / "022-gordon-menu-match" / "bar_items.csv"
OUT_JSON = ROOT.parent / "data" / "gordon-menus" / "bar_items.json"
NUTRIENT_IDS = {"energy_kcal": "1008", "protein_g": "1003", "carbohydrate_g": "1005", "fat_g": "1004"}
LUNCH_DINNER, ALL = ["lunch", "dinner"], ["breakfast", "lunch", "dinner"]

# (station, name, serving, grams per serving, USDA fdc_id, meals)
ITEMS = [
    # Salad bar: Gordon's option list (16; screenshot 2026-12-05). Options without a Gordon value use USDA at Gordon's
    # serving; the rest come from Gordon's menu (FROM_MENU below).
    ("Salad Bar", "Spring Mix Greens", "1 cup", 36, 169249, LUNCH_DINNER),
    ("Salad Bar", "Lettuce & Romaine Mix", "1 cup", 47, 169247, LUNCH_DINNER),
    ("Salad Bar", "Carrots", "1/8 cup", 14, 170393, LUNCH_DINNER),
    ("Salad Bar", "Cottage Cheese", "1/4 cup", 57, 172179, LUNCH_DINNER),
    ("Salad Bar", "Homestyle Croutons", "1 Tbsp", 2.5, 172752, LUNCH_DINNER),
    ("Salad Bar", "Cucumber", "1/2 cup", 52, 169225, LUNCH_DINNER),
    ("Salad Bar", "Sliced Red Onion", "1/4 cup", 29, 170000, LUNCH_DINNER),
    ("Salad Bar", "Bacon Bits", "1 Tbsp", 7, 167914, LUNCH_DINNER),
    ("Salad Bar", "Sunflower Seeds", "1 Tbsp", 8, 170563, LUNCH_DINNER),
    ("Salad Bar", "Grape Tomatoes", "1 each", 8, 170457, LUNCH_DINNER),
    # Dressings not in Gordon's lists (only Ranch and Blue Cheese are); USDA, for dressings seen on plates.
    ("Salad Bar", "Italian Dressing (USDA)", "2 Tbsp", 30, 171019, LUNCH_DINNER),
    ("Salad Bar", "French Dressing, orange (USDA)", "2 Tbsp", 30, 171414, LUNCH_DINNER),
    ("Salad Bar", "Thousand Island Dressing (USDA)", "2 Tbsp", 30, 171402, LUNCH_DINNER),
    ("Salad Bar", "Honey Mustard Dressing (USDA)", "2 Tbsp", 30, 171043, LUNCH_DINNER),
    ("Salad Bar", "Caesar Dressing (USDA)", "2 Tbsp", 30, 169055, LUNCH_DINNER),
    ("Salad Bar", "Olive Oil (USDA)", "1 Tbsp", 13.5, 171413, LUNCH_DINNER),
    ("Salad Bar", "Balsamic Vinegar (USDA)", "1 Tbsp", 16, 172241, LUNCH_DINNER),
    # Deli: Gordon's deli has no option list on Nutrislice, so typical sandwich parts with USDA values
    ("Deli Sandwich", "Sub Roll (6 inch)", "1 roll", 70, 172795, ALL),
    ("Deli Sandwich", "Hard Roll", "1 roll", 57, 175031, ALL),
    ("Deli Sandwich", "Wheat Bread", "1 slice", 25, 172686, ALL),
    ("Deli Sandwich", "White Bread", "1 slice", 25, 174924, ALL),
    ("Deli Sandwich", "Bagel", "1 bagel", 98, 167533, ALL),
    ("Deli Sandwich", "Roast Beef", "2 oz", 57, 174570, ALL),
    ("Deli Sandwich", "Turkey", "2 oz", 57, 174572, ALL),
    ("Deli Sandwich", "Ham", "2 oz", 57, 173863, ALL),
    ("Deli Sandwich", "Salami", "1 oz", 28, 174603, ALL),
    ("Deli Sandwich", "Pepperoni", "1 oz", 28, 174575, ALL),
    ("Deli Sandwich", "Swiss Cheese", "1 slice", 21, 171251, ALL),
    ("Deli Sandwich", "Cheddar Cheese", "1 slice", 21, 170899, ALL),
    ("Deli Sandwich", "Mozzarella Cheese", "1 oz", 28, 170845, ALL),
    ("Deli Sandwich", "Mayonnaise", "1 Tbsp", 14, 171009, ALL),
    ("Deli Sandwich", "Mustard", "1 tsp", 5, 172234, ALL),
    ("Deli Sandwich", "Lettuce (sandwich)", "1/4 cup", 18, 169248, ALL),
    ("Deli Sandwich", "Tomato Slices", "2 slices", 40, 170457, ALL),
    ("Deli Sandwich", "Pickles", "1 oz", 28, 168558, ALL),
    ("Deli Sandwich", "Banana Peppers", "1 oz", 28, 169394, ALL),
    ("Deli Sandwich", "Jalapenos", "1 Tbsp", 9, 168576, ALL),
    ("Deli Sandwich", "Avocado", "1/4 cup", 37, 171705, ALL),
    ("Deli Sandwich", "Peanut Butter", "2 Tbsp", 32, 174294, ALL),
    # Yogurt bar: Gordon's option list (7); all but chocolate chips come from Gordon's menu (FROM_MENU below).
    ("Yogurt Bar", "Chocolate Chips", "1 Tbsp", 10, 167976, ALL),
    ("Fruit", "Banana", "1 medium", 118, 173944, ALL),
]


# Gordon's own values, read from Nutrislice option pages (screenshots by xychen5165, 2026-12-05).
# (station, name, serving, kcal, fat g, carbohydrate g, protein g, note). Whole-batch servings are divided down.
GORDON = [
    ("Que Rico", "Tortilla Chips", "1/4 cup (as listed)", 283, 14.2, 36.5, 4.0,
     "listed 283 kcal per 1/4 cup, far more than 1/4 cup of chips; serving on the menu looks wrong"),
    ("Que Rico", "Hard Corn Taco Shell", "1 shell", 10659 / 200, 466.4 / 200, 1399 / 200, 133.2 / 200,
     "listed per 200 shells (10,659 kcal); divided by 200"),
    ("Que Rico", "Flour Tortilla (10 inch)", "1 tortilla", 208, 6.3, 35.4, 5.3, ""),
    ("Que Rico", "Flour Tortilla Shell (6 inch)", "1 shell", 93, 2.6, 14.5, 2.1, ""),
    ("Que Rico", "White Corn Tortilla", "1 each", 35, 0.3, 6.5, 1.0, ""),
    ("Que Rico", "Gluten Free Tortilla", "1 each", 229, 6.5, 41.6, 4.0, "fat and protein hard to read in the screenshot"),
    ("Que Rico", "Cheddar Cheese", "1 Tbsp", 28, 2.3, 0.2, 1.8, ""),
    ("Salad Bar", "Cheddar Cheese", "1 Tbsp", 28, 2.3, 0.2, 1.8, "same option and value as Que Rico's cheddar"),
    ("Que Rico", "Vegan Mozzarella Shredded Cheese", "1/4 cup", 81, 7.1, 6.1, 0.0, ""),
    ("Que Rico", "Iceberg Lettuce", "1/4 cup", 8, 0.1, 1.8, 0.5, ""),
    ("Que Rico", "Roma Tomatoes", "1/4 cup", 9, 0.1, 1.8, 0.4, ""),
    ("Que Rico", "White Onion", "1 oz", 11, 0.0, 2.6, 0.3, ""),
    ("Que Rico", "Jalapeno Peppers", "1 oz", 5, 0.0, 1.0, 0.0, ""),
    ("Que Rico", "Guacamole", "1 oz", 34, 3.0, 2.4, 0.4, ""),
    ("Que Rico", "Corn and Black Bean Salsa", "1/4 cup", 39, 0.3, 7.7, 1.5, ""),
    ("Que Rico", "Salsa Pico de Gallo", "1/4 cup", 97 * 60 / 454, 0.8 * 60 / 454, 21.6 * 60 / 454, 4.9 * 60 / 454,
     "listed per 1 lb (97 kcal); scaled to a 1/4-cup scoop (about 60 g)"),
    ("Que Rico", "Salsa Verde", "2 oz", 12, 0.0, 3.0, 0.7, ""),
    ("Que Rico", "Nacho Cheese Sauce", "1 oz", 55, 4.1, 1.6, 2.5, ""),
    ("Que Rico", "Sour Cream", "1 Tbsp", 16, 1.3, 0.6, 0.3, ""),
    ("Que Rico", "Dairy Free Sour Cream", "1 oz", 90, 9.0, 2.0, 0.0, ""),
]

# Options whose values are on Gordon's regular menu: (station, option name, serving, menu item name, scale).
# scale converts the menu's serving to the option's serving (Broccoli Florets: menu 4 oz, option 1 oz).
FROM_MENU = [
    ("Salad Bar", "Spinach", "1/2 cup", "Spinach", 1),
    ("Salad Bar", "Broccoli Florets", "1 oz", "Broccoli Florets", 0.25),
    ("Salad Bar", "Hard Cooked Egg", "1 each", "Hard Cooked Egg", 1),
    ("Salad Bar", "Mushrooms", "1/4 cup", "Mushrooms", 1),
    ("Salad Bar", "Green Pepper", "1/4 cup", "Green Pepper", 1),
    ("Salad Bar", "Ranch Dressing", "2 oz", "Ranch Dressing", 1),
    ("Salad Bar", "Blue Cheese Dressing", "2 oz", "Blue Cheese Dressing", 1),
    ("Yogurt Bar", "Non Fat Plain Greek Yogurt", "1/4 cup", "Non Fat Plain Greek Yogurt", 1),
    ("Yogurt Bar", "Vanilla Greek Yogurt", "1/4 cup", "Vanilla Greek Yogurt", 1),
    ("Yogurt Bar", "Vanilla Coconut Milk Yogurt", "1/4 cup", "Vanilla Coconut Milk Yogurt", 1),
    ("Yogurt Bar", "Craisins", "1 Tbsp", "Craisins", 1),
    ("Yogurt Bar", "Sweetened Coconut Flakes", "1 Tbsp", "Sweetened Coconut Flakes", 1),
    ("Yogurt Bar", "Vanilla Granola", "1/4 cup", "Vanilla Granola", 1),
]
MENU = ROOT.parent / "data" / "gordon-menus" / "pooled_menu.json"


def main():
    foods = {r["fdc_id"]: r["description"] for r in csv.DictReader(open(USDA / "food.csv", encoding="utf-8"))}
    wanted = {str(i[4]) for i in ITEMS}
    per100 = {f: {} for f in wanted}
    with open(USDA / "food_nutrient.csv", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["fdc_id"] in wanted and r["nutrient_id"] in NUTRIENT_IDS.values():
                per100[r["fdc_id"]][r["nutrient_id"]] = float(r["amount"])
    rows, items = [], []
    for station, name, serving, grams, fdc, meals in ITEMS:
        values = per100[str(fdc)]
        missing = [n for n, i in NUTRIENT_IDS.items() if i not in values]
        assert not missing, f"{name}: USDA {fdc} has no {missing}"
        nutrients = {n: round(values[i] * grams / 100, 2) for n, i in NUTRIENT_IDS.items()}
        full = f"{station}: {name}"
        rows.append({"station": station, "item": name, "serving": serving, "grams_per_serving": grams,
                     **nutrients, "source": f"USDA {fdc}: {foods[str(fdc)]}", "note": ""})
        items.append({"clean_name": full, "name": full, "station": station, "meals": meals,
                      "serving_size": {"amount": 1, "unit": serving}, "grams_per_serving": grams,
                      "nutrients": nutrients, "complete_for_planning": True, "check_serving": False,
                      "per_gram": {n: v / grams for n, v in nutrients.items()},
                      "source": f"USDA FoodData Central SR Legacy {fdc} ({foods[str(fdc)]})"})
    for station, name, serving, kcal, fat, carbs, protein, note in GORDON:
        nutrients = {"energy_kcal": round(kcal, 2), "protein_g": round(protein, 2),
                     "carbohydrate_g": round(carbs, 2), "fat_g": round(fat, 2)}
        full = f"{station}: {name}"
        rows.append({"station": station, "item": name, "serving": serving, "grams_per_serving": "",
                     **nutrients, "source": "Gordon (Nutrislice option page)", "note": note})
        items.append({"clean_name": full, "name": full, "station": station,
                      "meals": ALL if station == "Yogurt Bar" else LUNCH_DINNER,
                      "serving_size": {"amount": 1, "unit": serving}, "grams_per_serving": None,
                      "nutrients": nutrients, "complete_for_planning": True,
                      "check_serving": "looks wrong" in note, "per_gram": None,
                      "source": "Gordon Nutrislice option page" + (f"; {note}" if note else "")})
    menu = {i["clean_name"]: i for i in json.loads(MENU.read_text(encoding="utf-8"))["items"]}
    for station, name, serving, menu_name, scale in FROM_MENU:
        source = menu[menu_name]
        nutrients = {k: round(v * scale, 2) for k, v in source["nutrients"].items()}
        note = f"Gordon menu item '{menu_name}'" + (f" x {scale}" if scale != 1 else "")
        full = f"{station}: {name}"
        rows.append({"station": station, "item": name, "serving": serving, "grams_per_serving": "",
                     **nutrients, "source": "Gordon (menu)", "note": note})
        items.append({"clean_name": full, "name": full, "station": station,
                      "meals": ALL if station == "Yogurt Bar" else LUNCH_DINNER,
                      "serving_size": {"amount": 1, "unit": serving}, "grams_per_serving": None,
                      "nutrients": nutrients, "complete_for_planning": True, "check_serving": False,
                      "per_gram": None, "source": note})
    rows.sort(key=lambda r: (r["station"], r["item"]))
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    OUT_JSON.write_text(json.dumps({"items": items}, indent=1), encoding="utf-8")
    print(f"{len(items)} bar items: " + ", ".join(f"{s} {sum(r['station'] == s for r in rows)}"
                                                for s in dict.fromkeys(r["station"] for r in rows)))
    for r in rows:
        if r["fat_g"] >= 5:
            print(f"  higher fat: {r['station']}: {r['item']} ({r['serving']}) {r['energy_kcal']:.0f} kcal, {r['fat_g']:.1f} g fat")


if __name__ == "__main__":
    main()
