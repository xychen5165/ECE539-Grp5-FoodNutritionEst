"""Gordon menu matching: photo -> likely menu items -> nutrients from Gordon's recipe values.

Idea: the photo model is weakest at how rich a food is (nutrients per gram; hidden oil, butter, dressing). At Gordon,
the menu already gives that from the real recipe. So the photo only has to pick the menu item (the user confirms),
and the amount comes from the user (servings) or a gram estimate.

Usage (repository .venv, which has open_clip):
    .venv/Scripts/python.exe B_nutrition_estimation/gordon_menu_match.py --date 2026-12-04 --meal lunch --photo <image>
    .venv/Scripts/python.exe B_nutrition_estimation/gordon_menu_match.py --date 2026-12-04 --meal lunch   # menu only

Menu data comes from Part C's GordonMenuClient (public Nutrislice endpoint), cached outside the repository in
../data/gordon-menus/. Matching uses frozen CLIP ViT-B/32 (openai): cosine similarity between the photo and the
text "a photo of <item name>, a type of food" (CLIP prompt from Radford et al. 2021).
"""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from C_daily_tracking.menu import GordonMenuClient

MENU_CACHE = REPO_ROOT.parent / "data" / "gordon-menus"
GRAMS_PER_OZ = 28.3495
NUTRIENTS = ["energy_kcal", "protein_g", "carbohydrate_g", "fat_g"]
PROMPT = "a photo of {}, a type of food"


def serving_grams(item):
    """Grams in one listed serving, or None when the serving is not a weight ("each", "serving", "slice")."""
    amount, unit = item["serving_size"]["amount"], str(item["serving_size"]["unit"] or "")
    try:
        amount = float(amount) if amount not in (None, "") else 1.0
    except ValueError:
        return None
    m = re.fullmatch(r"\s*([\d.]*)\s*(oz|ounces?|g|grams?)\s*", unit, re.I)
    if not m:
        return None
    number = float(m.group(1)) if m.group(1) else 1.0
    grams = amount * number * (GRAMS_PER_OZ if m.group(2).lower().startswith("o") else 1.0)
    return grams if grams > 0 else None


def per_gram(item):
    """Nutrients per gram from the recipe values, plus a flag for implausible entries (above 6 kcal per gram is
    only possible for oils, nuts and dressings, so it usually means a wrong serving size on the menu)."""
    grams = serving_grams(item)
    if grams is None or not item["complete_for_planning"]:
        return None, False
    values = {n: item["nutrients"][n] / grams for n in NUTRIENTS}
    return values, values["energy_kcal"] > 6


def load_menu(day, meal, cache=MENU_CACHE):
    menu = GordonMenuClient(cache).get_menu(day, meal)
    items = [i for i in menu["items"] if i["name"]]
    for item in items:
        item["grams_per_serving"] = serving_grams(item)
        item["per_gram"], item["check_serving"] = per_gram(item)
        # Over 1,000 kcal in one listed serving is almost always a whole batch entered as one serving.
        energy = item["nutrients"]["energy_kcal"]
        item["check_serving"] = item["check_serving"] or (energy is not None and energy > 1000)
    return menu, items


class Matcher:
    """Ranks candidate food names for a photo with frozen CLIP (photo and text in the same feature space)."""

    def __init__(self, device="cpu"):
        import open_clip
        import torch
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        self.model.eval().to(device)
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.device = device

    def text_features(self, names):
        with self.torch.no_grad():
            tokens = self.tokenizer([PROMPT.format(n) for n in names]).to(self.device)
            f = self.model.encode_text(tokens).float()
        return (f / f.norm(dim=1, keepdim=True)).cpu().numpy()

    def image_features(self, paths):
        from PIL import Image
        out = []
        with self.torch.no_grad():
            for start in range(0, len(paths), 32):
                batch = self.torch.stack([self.preprocess(p.convert("RGB") if isinstance(p, Image.Image)
                                                          else Image.open(p).convert("RGB"))
                                          for p in paths[start:start + 32]])
                f = self.model.encode_image(batch.to(self.device)).float()
                out.append((f / f.norm(dim=1, keepdim=True)).cpu().numpy())
        return np.concatenate(out)


def pieces(image):
    """The whole photo plus 9 overlapping pieces (half the width and height, a 3 x 3 grid), so each food on a
    plate, or each plate on a tray, gets a piece where it dominates."""
    w, h = image.size
    out = [image]
    for fy in (0, 0.25, 0.5):
        for fx in (0, 0.25, 0.5):
            out.append(image.crop((int(fx * w), int(fy * h), int((fx + 0.5) * w), int((fy + 0.5) * h))))
    return out


def match_photo(matcher, image, text, allowed=None, top=8):
    """Items found in a photo: each piece's best item, plus the whole photo's top 3; ranked by the best similarity
    any piece gives that item. Returns [(item index, similarity)]."""
    sim = matcher.image_features(pieces(image)) @ text.T
    if allowed is not None:
        sim[:, ~allowed] = -np.inf
    best = {}
    for row in range(sim.shape[0]):
        for j in np.argsort(-sim[row])[:3 if row == 0 else 1]:
            best[int(j)] = max(best.get(int(j), -np.inf), float(sim[:, j].max()))
    return sorted(best.items(), key=lambda x: -x[1])[:top]


def estimate(choices):
    """choices: list of (menu item, servings or None, grams or None). Returns total nutrients and notes."""
    total, notes = {n: 0.0 for n in NUTRIENTS}, []
    for item, servings, grams in choices:
        if not item["complete_for_planning"]:
            notes.append(f"{item['name']}: no nutrition on the menu")
            continue
        if grams is not None:
            if item["per_gram"] is None:
                notes.append(f"{item['name']}: serving is not a weight; give servings instead")
                continue
            for n in NUTRIENTS:
                total[n] += grams * item["per_gram"][n]
        else:
            for n in NUTRIENTS:
                total[n] += (servings or 1.0) * item["nutrients"][n]
        if item["check_serving"]:
            notes.append(f"{item['name']}: menu values look wrong (over 6 kcal per gram or 1,000 kcal per serving)")
    return {n: round(v, 1) for n, v in total.items()}, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--meal", default="lunch", choices=["breakfast", "lunch", "dinner"])
    parser.add_argument("--photo")
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    menu, items = load_menu(date.fromisoformat(args.date), args.meal)
    usable = [i for i in items if i["complete_for_planning"]]
    weight = [i for i in usable if i["per_gram"] is not None]
    print(f"Gordon {args.meal} {args.date}: {len(items)} items, {len(usable)} with nutrition, "
          f"{len(weight)} with a serving weight (nutrients per gram), cache {menu['cache_status']}")
    if not args.photo:
        for i in usable:
            pg = i["per_gram"]
            print(f"  {i['name'][:40]:40s} {i['nutrients']['energy_kcal']:6.0f} kcal {i['nutrients']['fat_g']:5.1f} g fat"
                  + (f"  | per 100 g: {100 * pg['energy_kcal']:4.0f} kcal, {100 * pg['fat_g']:4.1f} g fat" if pg else "")
                  + ("  CHECK MENU VALUES" if i["check_serving"] else ""))
        return
    matcher = Matcher()
    from PIL import Image
    found = match_photo(matcher, Image.open(args.photo), matcher.text_features([i["name"] for i in usable]),
                        top=args.top)
    print(f"Items found in {args.photo} (whole photo and 9 pieces):")
    for rank, (k, s) in enumerate(found, 1):
        i = usable[k]
        print(f"  {rank}. {i['name']} (similarity {s:.3f}): per serving {i['nutrients']['energy_kcal']:.0f} kcal, "
              f"{i['nutrients']['fat_g']:.1f} g fat" + ("  CHECK MENU VALUES" if i["check_serving"] else ""))


if __name__ == "__main__":
    main()
