"""Summarize the confirmed Gordon photos (confirm_portal.py answers) against the items the matching suggested.

Usage (repository root): .venv/Scripts/python.exe experiments/022-gordon-menu-match/code/summarize_labels.py
Reads ../data/Picture/labels.json and matches.json (outside the repository); writes only counts to
experiments/022-gordon-menu-match/confirmed_summary.json (no photos, no notes).
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT.parent / "data" / "Picture"
labels = json.loads((BASE / "labels.json").read_text(encoding="utf-8"))
matches = {r["photo"]: [m["item"] for m in r["matches"]]
           for r in json.loads((BASE / "matching" / "matches.json").read_text(encoding="utf-8"))["photos"]}
confirmed = {k: v for k, v in labels.items() if v["status"] == "confirmed"}
items = [(k, c["item"]) for k, v in confirmed.items() for c in v["items"]]
found = [(k, x) for k, x in items if x in matches[k]]
# Items marked "close match" (the real item is not on the 2026 menu) are left out of the suggestion check.
exact = [(k, c["item"]) for k, v in confirmed.items() for c in v["items"] if not c.get("approx")]
ranks = Counter(matches[k].index(x) + 1 for k, x in found)
bars = ("salad", "sub", "sandwich", "que rico", "yogurt", "banana", "topping")
summary = {
    "photos_checked": len(labels),
    "status": dict(Counter(v["status"] for v in labels.values())),
    "confirmed_photos": len(confirmed),
    "confirmed_items": len(items),
    "items_in_8_suggestions": len(found),
    "items_added_by_search": len(items) - len(found),
    "rank_of_found_items": dict(sorted(ranks.items())),
    "photos_top_suggestion_right": sum(matches[k][0] in [c["item"] for c in v["items"]] for k, v in confirmed.items()),
    "photos_any_suggestion_right": sum(any(c["item"] in matches[k] for c in v["items"]) for k, v in confirmed.items()),
    "photos_all_items_in_suggestions": sum(all(c["item"] in matches[k] for c in v["items"])
                                           for k, v in confirmed.items()),
    "suggestions_that_were_right": round(len(found) / (8 * len(confirmed)), 3),
    "items_marked_close_match": sum(bool(c.get("approx")) for v in confirmed.values() for c in v["items"]),
    "exact_items": len(exact),
    "exact_items_in_8_suggestions": sum(x in matches[k] for k, x in exact),
    "photos_with_notes_on_items_not_on_menu": sum(any(b in v.get("note", "").lower() for b in bars)
                                                  for v in confirmed.values()),
}
(ROOT / "experiments" / "022-gordon-menu-match" / "confirmed_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
