"""Find which photos show the same plate being built up, using calorie-lens's method, and list before -> after pairs.

Usage:
    python B_nutrition_estimation/plate_sequences.py            # check against calorie-lens, write the pair list
    python B_nutrition_estimation/plate_sequences.py --check-only

Method (reimplemented from calorie-lens, n5k_labels.py `plate_groups`,
https://github.com/shalev396/ml-lab/blob/main/calorie-lens/training/src/n5k_labels.py, CC BY 4.0 data):
Nutrition5k built each plate one item at a time and photographed it after each item, so each photo is its own
"dish" named by its capture time. For every dish, look back at the dishes recorded in the previous 30 minutes and
find the one it was built from: it has fewer ingredients, and every one of its ingredients is on the new plate
with the same weight within 1 g. If several qualify, the most complete one (most ingredients) wins; ties go to
the most recent. Each dish gets at most one predecessor, so plates form chains such as
rice -> rice + chicken -> rice + chicken + broccoli.

As in calorie-lens, this runs on both cafeterias after its label fixes: the phone photo is dropped, ingredient
weights of 1,000 g or more are divided by 1,000 (scale errors), the empty-plate entry is removed, two duplicate
ingredient ids are merged, and dishes left with no ingredients are never a predecessor. calorie-lens also links
identical re-scans; together these reproduce its published `group` column exactly (checked by this script).

Pairs: every (earlier, later) pair along a chain, the neighbouring step and longer jumps, where both photos are in
the training split. Identical re-scans are not used as pairs (nothing was added). The grouping uses only labels
and capture times, never photos or model errors.

Output: data/splits/train_sequence_pairs.csv with before and after dish, chain (plate) id, number of steps, time
between the photos, longest single step, and grams added.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import load_split

WINDOW_S = 30 * 60
TOL_G = 1.0
DROP_DISHES = {"dish_1559172356"}   # photo shows a phone (calorie-lens DROP_DISHES)
PLATE_ONLY_ID = 423                 # the empty plate's own weight
MERGE_IDS = {453: 54, 458: 121}     # duplicate ingredient ids (apple, watermelon)
SCALE_ERROR_G = 1000.0


def read_content(metadata_dir):
    """dish_id -> {ingredient id: grams} for both cafeterias, after calorie-lens's label fixes."""
    content = {}
    for cafe in (1, 2):
        with open(Path(metadata_dir) / f"dish_metadata_cafe{cafe}.csv", encoding="utf-8") as stream:
            for line in stream:
                row = line.strip().split(",")
                if not row[0] or row[0] in DROP_DISHES:
                    continue
                items = {}
                for i in range(6, len(row), 7):
                    ingredient = int(row[i].replace("ingr_", ""))
                    grams = float(row[i + 2])
                    if grams >= SCALE_ERROR_G:
                        grams /= 1000
                    if ingredient == PLATE_ONLY_ID:
                        continue
                    ingredient = MERGE_IDS.get(ingredient, ingredient)
                    items[ingredient] = items.get(ingredient, 0.0) + grams
                content[row[0]] = items
    return content


def capture_time(dish_id):
    return int(dish_id.replace("dish_", ""))


def predecessors(content, window_s=WINDOW_S, tol_g=TOL_G):
    """dish -> the earlier dish it was built from (calorie-lens link a)."""
    order = sorted(content, key=capture_time)
    found = {}
    for i, later in enumerate(order):
        best = None
        for earlier in reversed(order[:i]):
            if capture_time(later) - capture_time(earlier) > window_s:
                break
            a, b = content[earlier], content[later]
            if a and len(a) < len(b) and all(k in b and abs(b[k] - g) <= tol_g for k, g in a.items()):
                if best is None or len(a) > len(content[best]):
                    best = earlier
        if best is not None:
            found[later] = best
    return found


def rescans(content, window_s=WINDOW_S):
    """Identical re-scans (calorie-lens link b): same ingredients and grams (0.1 g)."""
    links, last = [], {}
    for dish in sorted(content, key=capture_time):
        key = tuple(sorted((k, round(g, 1)) for k, g in content[dish].items()))
        if key in last and (capture_time(dish) - capture_time(last[key]) <= window_s or len(key) >= 2):
            links.append((last[key], dish))
        last[key] = dish
    return links


def groups_from_links(dishes, links):
    parent = {d: d for d in dishes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {d: find(d) for d in dishes}


def check_against_calorie_lens(content, pred, parquet_path):
    """True if our groups split the dishes exactly as calorie-lens's published `group` column does."""
    import pandas as pd
    theirs = pd.read_parquet(parquet_path, columns=["dish_id", "group"]).set_index("dish_id")["group"].to_dict()
    ours = groups_from_links(list(content), list(pred.items()) + rescans(content))
    forward, backward = defaultdict(set), defaultdict(set)
    for dish in content:
        forward[ours[dish]].add(theirs.get(dish))
        backward[theirs.get(dish)].add(ours[dish])
    same = (set(content) == set(theirs) and all(len(v) == 1 for v in forward.values())
            and all(len(v) == 1 for v in backward.values()))
    return {"identical_to_calorie_lens": bool(same), "dishes": len(content), "calorie_lens_dishes": len(theirs),
            "groups": len(set(ours.values())), "calorie_lens_groups": len(set(theirs.values())),
            "predecessor_links": len(pred)}


def training_pairs(pred, content, train_ids):
    """Every (earlier, later) pair along a chain where both photos are training dishes."""
    train = set(train_ids)
    root = {}

    def chain_root(d):
        while d in pred:
            d = pred[d]
        return d

    rows = []
    for later in sorted(train, key=capture_time):
        steps, step_gaps, earlier = 0, [], later
        while earlier in pred:
            step_gaps.append(capture_time(earlier) - capture_time(pred[earlier]))
            earlier = pred[earlier]
            steps += 1
            if earlier in train:
                added = sum(content[later].values()) - sum(content[earlier].values())
                rows.append({"before_dish_id": earlier, "after_dish_id": later,
                             "chain": root.setdefault(chain_root(later), f"chain_{len(root) + 1:05d}"),
                             "steps": steps, "gap_seconds": capture_time(later) - capture_time(earlier),
                             "longest_step_seconds": max(step_gaps), "grams_added": round(added, 1)})
    rows.sort(key=lambda r: (r["chain"], capture_time(r["before_dish_id"]), capture_time(r["after_dish_id"])))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata-dir", default=str(REPO_ROOT.parent / "data" / "nutrition5k" / "metadata"))
    p.add_argument("--calorie-lens", default=str(REPO_ROOT.parent / "data" / "calorie-lens" / "dishes.parquet"))
    p.add_argument("--out", default=str(REPO_ROOT / "data" / "splits" / "train_sequence_pairs.csv"))
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()

    content = read_content(args.metadata_dir)
    pred = predecessors(content)
    check = check_against_calorie_lens(content, pred, args.calorie_lens)
    print(json.dumps(check, indent=2))
    if not check["identical_to_calorie_lens"]:
        sys.exit("Groups differ from calorie-lens; pair list not written.")

    split_of = {}
    for split in ("train", "dev", "test"):
        ids, _, _ = load_split(REPO_ROOT / "data" / "splits" / f"{split}.csv")
        split_of.update({d: split for d in ids})
    crossing = [(a, b) for b, a in pred.items() if a in split_of and b in split_of and split_of[a] != split_of[b]]
    train_ids = [d for d, s in split_of.items() if s == "train"]
    rows = training_pairs(pred, content, train_ids)
    summary = {
        "links_crossing_our_splits": len(crossing),
        "training_pairs": len(rows),
        "neighbouring_pairs": sum(r["steps"] == 1 for r in rows),
        "longer_jumps": sum(r["steps"] > 1 for r in rows),
        "chains": len({r["chain"] for r in rows}),
        "training_dishes_in_a_pair": len({r["before_dish_id"] for r in rows} | {r["after_dish_id"] for r in rows}),
        "pairs_with_a_step_over_120_s": sum(r["longest_step_seconds"] > 120 for r in rows),
        "median_step_seconds": sorted(r["gap_seconds"] for r in rows if r["steps"] == 1)[
            sum(r["steps"] == 1 for r in rows) // 2],
    }
    print(json.dumps(summary, indent=2))
    if crossing:
        sys.exit("A same-plate link crosses our train/dev/test splits; pair list not written.")
    if not args.check_only:
        with open(args.out, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
