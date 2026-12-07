"""Match personal Gordon plate photos to the pooled Gordon menu (no labels; a look at what CLIP finds).

Usage (repository root): .venv/Scripts/python.exe experiments/022-gordon-menu-match/code/gordon_photo_matching.py
Photos: ../data/Picture/Picture (Gordon meal photos provided by YifeiDorthy, 2024-08 to 2025-04; never in Git, never uploaded).
Each photo is compared with the pooled menu (pooled_menu.py) items of its meal, decided by the capture hour
(before 10:30 breakfast, before 15:00 lunch, otherwise dinner; no date: all items). Outputs, all outside the
repository in ../data/Picture/matching/: small copies of the photos without location or other metadata, matches.json
(up to 8 items found per photo, from the whole photo and 9 overlapping pieces, with similarity and nutrition)
and review.html (photo next to the items found).
"""
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import pillow_heif

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from B_nutrition_estimation.gordon_menu_match import Matcher, PROMPT, match_photo

PHOTOS = ROOT.parent / "data" / "Picture" / "Picture"
OUT = ROOT.parent / "data" / "Picture" / "matching"
MENU = ROOT.parent / "data" / "gordon-menus" / "pooled_menu.json"
pillow_heif.register_heif_opener()


def meal_of(stamp):
    if not stamp:
        return None
    hour, minute = int(stamp[11:13]), int(stamp[14:16])
    t = hour + minute / 60
    return "breakfast" if t < 10.5 else "lunch" if t < 15 else "dinner"


def main():
    small = OUT / "photos"
    small.mkdir(parents=True, exist_ok=True)
    photos = []
    for path in sorted(PHOTOS.iterdir()):
        if path.name.startswith("._") or not path.is_file():
            continue
        image = Image.open(path)
        exif = image.getexif()
        stamp = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((800, 800))
        copy = small / (path.stem + ".jpg")
        image.save(copy, "JPEG", quality=85)            # saved without any metadata (no location)
        photos.append({"photo": path.name, "copy": copy, "taken": stamp, "meal": meal_of(stamp)})

    items = json.loads(MENU.read_text(encoding="utf-8"))["items"]
    matcher = Matcher()
    text = matcher.text_features([i["clean_name"] for i in items])
    results = []
    for p in photos:
        allowed = np.array([p["meal"] is None or p["meal"] in i["meals"] for i in items])
        found = match_photo(matcher, Image.open(p["copy"]), text, allowed, top=8)
        results.append({"photo": p["photo"], "taken": p["taken"], "meal": p["meal"],
                        "candidates": int(allowed.sum()),
                        "matches": [{"item": items[j]["clean_name"], "similarity": round(s, 4),
                                     "per_serving": items[j]["nutrients"], "serving": items[j]["serving_size"],
                                     "check_menu_values": items[j]["check_serving"]} for j, s in found]})
    (OUT / "matches.json").write_text(json.dumps({"prompt": PROMPT, "photos": results}, indent=1), encoding="utf-8")

    rows = []
    for r in results:
        cells = "".join(f"<li>{html.escape(m['item'])} <small>({m['similarity']:.3f}; "
                        f"{m['per_serving']['energy_kcal']:.0f} kcal, {m['per_serving']['fat_g']:.1f} g fat)</small></li>"
                        for m in r["matches"][:8])
        rows.append(f"<tr><td><img src='photos/{Path(r['photo']).stem}.jpg' width=320></td><td><b>{r['photo']}</b>"
                    f"<br>{r['taken'] or 'no date'} · {r['meal'] or 'all meals'} · {r['candidates']} items"
                    f"<ol>{cells}</ol></td></tr>")
    (OUT / "review.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Gordon matches</title><style>body{font:14px sans-serif}"
        "td{vertical-align:top;padding:6px;border-bottom:1px solid #ccc}</style><table>" + "".join(rows) + "</table>",
        encoding="utf-8")
    top1 = np.array([r["matches"][0]["similarity"] for r in results])
    print(f"{len(results)} photos; meals: " + ", ".join(
        f"{m}: {sum(r['meal'] == m for r in results)}" for m in ["breakfast", "lunch", "dinner", None])
          + f"; top similarity median {np.median(top1):.3f} (10th-90th: {np.percentile(top1, 10):.3f}-"
          f"{np.percentile(top1, 90):.3f}); review page: {OUT / 'review.html'}")


if __name__ == "__main__":
    main()
