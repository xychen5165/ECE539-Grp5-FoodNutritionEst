"""Check cached decision equivalence and ground-truth evaluation boundaries."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate_system import (CandidateBank, DailyTargets, DailyTracker,
                             intake_summary, load_predictions, outcomes,
                             plan_from_component_c)


class SystemEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.targets = DailyTargets(2000, 100, (225, 325), (44, 78))
        nutrients = [(200, 10, 25, 8), (200, 10, 25, 8),
                     (450, 35, 30, 14), (80, 2, 17, 0)]
        self.menu = {"items": [
            {"id": str(i), "name": "Food " + str(i), "nutrients": dict(zip(
                ("energy_kcal", "protein_g", "carbohydrate_g", "fat_g"), values))}
            for i, values in enumerate(nutrients)]}
        # Exercise production duplicate filtering and incomplete nutrition handling.
        self.menu["items"] += [dict(self.menu["items"][0]), {"id": "missing", "nutrients": {}}]

    def test_cached_top_actions_match_production_including_ties_and_statuses(self):
        bank = CandidateBank(self.menu)
        for values, ceiling in [((500, 25, 60, 15), 2200),
                                ((1850, 90, 230, 55), 2200),
                                ((2000, 100, 250, 60), 2200),
                                ((2300, 80, 200, 70), 2200),
                                ((0, 0, 0, 0), 40)]:
            with self.subTest(values=values, ceiling=ceiling):
                summary = {"daily_totals": dict(zip(
                    ("energy_kcal", "protein_g", "carbohydrate_g", "fat_g"), values)),
                    "targets": self.targets.as_dict(), "incomplete_log": False}
                expected = plan_from_component_c(self.menu, summary, top_k=1,
                                                 energy_ceiling_kcal=ceiling)
                status, indices, count = bank.select(summary, ceiling)
                self.assertEqual(status, expected["status"])
                self.assertEqual(count, expected["counts"]["feasible_candidates"])
                for policy in ("joint", "protein_only"):
                    top = expected["rankings"][policy]
                    action = tuple((x["item_id"], x["servings"]) for x in top[0]["items"]) if top else ()
                    self.assertEqual(bank.action(indices[policy]), action)

    def test_scores_and_ceiling_use_true_intake_not_model_belief(self):
        def summary(energy):
            return {"daily_totals": {"energy_kcal": energy, "protein_g": 50,
                                     "carbohydrate_g": 180, "fat_g": 45}}
        result = outcomes(summary(2100), summary(1700), np.asarray([200, 20, 30, 5]),
                          self.targets, 2200)
        self.assertEqual(result["true_energy_kcal"], 2300)
        self.assertEqual(result["true_ceiling_violation"], 1)
        self.assertEqual(result["perceived_ceiling_violation"], 0)
        self.assertNotEqual(result["true_joint_score"], result["perceived_joint_score"])

    def test_c_consumed_fraction_and_repeat_replacement(self):
        protocol = {"date": "2026-12-06", "timezone": "America/Chicago",
                    "prior_intake": {"energy_kcal": 500., "protein_g": 25.,
                                     "carbohydrate_g": 60., "fat_g": 15.},
                    "consumed_fraction": .75}
        photo = {"energy_kcal": 400., "protein_g": 20., "carbohydrate_g": 30., "fat_g": 10.}
        with tempfile.TemporaryDirectory() as tmp:
            tracker = DailyTracker(Path(tmp) / "private-synthetic.sqlite3")
            summary = intake_summary(tracker, protocol, self.targets, photo, "test")
            self.assertEqual(summary["daily_totals"]["energy_kcal"], 800.)
            self.assertEqual(summary["confirmed_entry_count"], 2)

    def test_prediction_label_guard_rejects_incompatible_inputs(self):
        keys = ("mass_g", "energy_kcal", "protein_g", "carbohydrate_g", "fat_g")
        formal = [{"dish_id": "dish_one", "plate_group": "plate_one",
                   **{k: "1.0" for k in keys}}]
        row = {"dish_id": "dish_one", "plate_group": "plate_one",
               **{prefix + k: 1.0 for k in keys for prefix in ("true_", "pred_")}}
        row["true_energy_kcal"] = 50.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "True-label mismatch"):
                load_predictions(path, formal)


if __name__ == "__main__":
    unittest.main()
