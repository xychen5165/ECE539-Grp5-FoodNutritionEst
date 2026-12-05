"""Every Gordon menu item Nutrislice still serves (about 6 weeks), per meal, with nutrition, as one list.

Usage (repository root): .venv/Scripts/python.exe experiments/022-gordon-menu-match/code/pooled_menu.py
Nutrislice keeps only recent weeks (on 2026-12-04: about 2026-11-02 to 2026-12-13), so photos from earlier dates
are matched against this pooled list instead of their own day's menu. One request per week and meal; raw responses
are cached in ../data/gordon-menus/raw/ (outside the repository). Output: ../data/gordon-menus/pooled_menu.json
(items with nutrition, deduplicated by cleaned name; the meals and number of days each item was served).
"""
import json
import re
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from C_daily_tracking.menu import CHICAGO, GordonMenuClient, _fetch_json
from B_nutrition_estimation.gordon_menu_match import per_gram, serving_grams

CACHE = ROOT.parent / "data" / "gordon-menus"
FIRST, LAST = date(2026, 10, 26), date(2026, 12, 20)   # probed range plus a margin; empty weeks are skipped
MEALS = ["breakfast", "lunch", "dinner"]
# Kitchen codes in item names that carry no meaning for matching a photo.
CODES = re.compile(r"\s*\((?:VN|VG|V|GF|AYCTE|halal)\)|\s+-\s+(?:gcp|\d+\s*oz)\b", re.I)


def clean(name):
    return re.sub(r"\s+", " ", CODES.sub("", name)).strip()


def main():
    raw_dir = CACHE / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pooled = {}
    days_served = defaultdict(set)
    meals_served = defaultdict(set)
    monday = FIRST - timedelta(days=FIRST.weekday())
    while monday <= LAST:
        for meal in MEALS:
            path = raw_dir / f"{monday.isoformat()}-{meal}.json"
            url = (f"{GordonMenuClient.BASE_URL}/{meal}/{monday.year}/{monday.month:02d}/{monday.day:02d}/")
            if not path.exists():
                path.write_text(json.dumps(_fetch_json(url)), encoding="utf-8")
                time.sleep(0.5)
            payload = json.loads(path.read_text(encoding="utf-8"))
            for day in payload.get("days", []):
                if not day.get("menu_items"):
                    continue
                menu = GordonMenuClient._normalize(payload, date.fromisoformat(day["date"]), meal, url,
                                                   datetime.now(CHICAGO))
                for item in menu["items"]:
                    if not item["name"] or not item["complete_for_planning"]:
                        continue
                    key = clean(item["name"]).lower()
                    item["clean_name"] = clean(item["name"])
                    item["grams_per_serving"] = serving_grams(item)
                    item["per_gram"], item["check_serving"] = per_gram(item)
                    energy = item["nutrients"]["energy_kcal"]
                    item["check_serving"] = item["check_serving"] or energy > 1000
                    pooled.setdefault(key, item)
                    days_served[key].add(day["date"])
                    meals_served[key].add(meal)
        monday += timedelta(days=7)
    items = []
    for key, item in sorted(pooled.items()):
        item["days_served"] = len(days_served[key])
        item["meals"] = sorted(meals_served[key])
        items.append(item)
    all_days = sorted({d for s in days_served.values() for d in s})
    out = {"days": [all_days[0], all_days[-1]], "n_days": len(all_days), "items": items}
    (CACHE / "pooled_menu.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(items)} distinct items with nutrition from {len(all_days)} days ({all_days[0]} to {all_days[-1]}); "
          + ", ".join(f"{m}: {sum(m in i['meals'] for i in items)}" for m in MEALS)
          + f"; flagged {sum(i['check_serving'] for i in items)}")


if __name__ == "__main__":
    main()
