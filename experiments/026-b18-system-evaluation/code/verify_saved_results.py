"""Independently reconstruct saved outcomes from source labels and menu actions."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
KEYS = ("energy_kcal", "protein_g", "carbohydrate_g", "fat_g")


def records(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((EXPERIMENT / "protocol.json").read_text())
    menu = json.loads((EXPERIMENT / protocol["menu_path"]).read_text())
    foods = {r["id"]: r for r in menu["items"]}
    source = {}
    for model, path in protocol["models"].items():
        for seed in protocol["seeds"]:
            source[(model, seed)] = {r["dish_id"]: r for r in records(ROOT / path / f"dev_predictions_seed{seed}.csv")}
    rows = records(args.results / "system_outcomes.csv")
    expected_count = 538 * (1 + 2 * 3) * 2
    assert len(rows) == expected_count
    seen = set()
    max_error = 0.
    for row in rows:
        identifier = (row["dish_id"], row["model"], int(row["seed"]), row["policy"])
        assert identifier not in seen
        seen.add(identifier)
        truth = source[("B11", 0)][row["dish_id"]]
        prediction = truth if row["model"] == "true-intake" else source[(row["model"], int(row["seed"]))][row["dish_id"]]
        assert truth["plate_group"] == row["plate_group"]
        action = json.loads(row["action"])
        assert len(action) <= 3 and len({x[0] for x in action}) == len(action)
        assert all(item_id in foods and portion in [.5, 1, 1.5] for item_id, portion in action)
        assert bool(action) == (row["status"] == "ok")
        final = {}
        for key in KEYS:
            meal = sum(float(foods[item_id]["nutrients"][key]) * portion for item_id, portion in action)
            true_current = round(protocol["prior_intake"][key] + float(truth["true_" + key]) * protocol["consumed_fraction"], 2)
            prefix = "true_" if row["model"] == "true-intake" else "pred_"
            perceived_current = round(protocol["prior_intake"][key] + float(prediction[prefix + key]) * protocol["consumed_fraction"], 2)
            assert float(row["true_logged_" + key]) == true_current
            assert float(row["logged_" + key]) == perceived_current
            assert abs(float(row["recommended_" + key]) - meal) < 1e-9
            final[key] = true_current + meal
        energy_target = protocol["targets"]["energy_kcal"]
        protein_target = protocol["targets"]["protein_g"]
        carb = protocol["targets"]["carbohydrate_range_g"]
        fat = protocol["targets"]["fat_range_g"]
        expected = (abs(final["energy_kcal"] - energy_target) / energy_target +
                    max(protein_target - final["protein_g"], 0) / protein_target +
                    max(carb[0] - final["carbohydrate_g"], 0, final["carbohydrate_g"] - carb[1]) / (sum(carb) / 2) +
                    max(fat[0] - final["fat_g"], 0, final["fat_g"] - fat[1]) / (sum(fat) / 2)) / 4
        max_error = max(max_error, abs(expected - float(row["true_joint_score"])))
        assert max_error < 1e-12
        assert int(row["true_ceiling_violation"]) == int(final["energy_kcal"] > protocol["energy_ceiling_kcal"])
        if row["status"] == "ok":
            assert int(row["perceived_ceiling_violation"]) == 0
    print(json.dumps({"verified_rows": len(rows), "unique_decisions": len(seen),
                      "max_true_score_reconstruction_error": max_error,
                      "source_labels_menu_membership_servings_and_constraints_verified": True}, indent=2))


if __name__ == "__main__":
    main()
