"""Replay stored dev predictions through C and exact cached D candidate scoring.

No model training, image inference, live menu requests, or final-test reads.
The cache is experiment-local; product C/D implementations remain unchanged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import tempfile
import time
from datetime import datetime, time as clock_time
from itertools import combinations, product
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from C_daily_tracking import DailyTargets, DailyTracker, IntakeEntry
from D_meal_planning import plan_from_component_c
from D_meal_planning import meal_planner as d

EXPERIMENT = Path(__file__).resolve().parents[1]
NUTRIENTS = d.NUTRIENTS
TARGETS = ("mass_g",) + NUTRIENTS


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_predictions(path, formal):
    with Path(path).open(newline="") as stream:
        records = list(csv.DictReader(stream))
    if [r["dish_id"] for r in records] != [r["dish_id"] for r in formal]:
        raise ValueError(f"Prediction IDs/order do not match formal dev split: {path}")
    for row, expected in zip(records, formal):
        if row["plate_group"] != expected["plate_group"]:
            raise ValueError("Plate-group mismatch")
        for key in TARGETS:
            if abs(float(row["true_" + key]) - float(expected[key])) > .00101:
                raise ValueError(f"True-label mismatch for {row['dish_id']} {key}")
            for prefix in ("true_", "pred_"):
                value = float(row[prefix + key])
                if not np.isfinite(value) or value < 0:
                    raise ValueError("Invalid nutrient value")
    return records


class CandidateBank:
    """All unchanged-D actions, sorted once by D's score-independent tie key."""

    def __init__(self, menu, exclusions=()):
        eligible, seen = [], set()
        excluded = {str(x).strip().casefold() for x in exclusions if str(x).strip()}
        for i, item in enumerate(menu["items"]):
            identifier = d._item_id(item, i)
            if identifier in seen:
                continue
            seen.add(identifier)
            nutrition = d._nutrition(item)
            if nutrition is None or d._excluded(item, excluded)[0]:
                continue
            eligible.append((identifier, item, nutrition))
        self.eligible_count = len(eligible)
        entries = []
        for size in range(1, min(3, len(eligible)) + 1):
            for group in combinations(eligible, size):
                for portions in product(d.PORTION_MULTIPLIERS, repeat=size):
                    ids = tuple(item[0] for item in group)
                    nutrients = tuple(sum(food[2][key] * portion
                                          for food, portion in zip(group, portions))
                                      for key in NUTRIENTS)
                    entries.append(((size, sum(portions), ids, portions), nutrients))
        entries.sort(key=lambda entry: entry[0])
        self.keys = [entry[0] for entry in entries]
        self.nutrients = np.asarray([entry[1] for entry in entries], dtype=np.float64)
        if not entries:
            self.nutrients = np.empty((0, len(NUTRIENTS)), dtype=np.float64)

    def select(self, summary, ceiling):
        current = summary["daily_totals"]
        targets = summary["targets"]
        carb = tuple(targets["carbohydrate_range_g"])
        fat = tuple(targets["fat_range_g"])
        if d._goal_state(current, targets, carb, fat):
            return "already_met", {"joint": -1, "protein_only": -1}, 0
        projected = self.nutrients + np.asarray([current[k] for k in NUTRIENTS])
        feasible = projected[:, 0] <= ceiling
        count = int(feasible.sum())
        if not count:
            return "infeasible", {"joint": -1, "protein_only": -1}, 0
        e = np.abs(projected[:, 0] - targets["energy_kcal"]) / targets["energy_kcal"]
        p = np.maximum(targets["protein_g"] - projected[:, 1], 0) / targets["protein_g"]
        c = np.maximum(np.maximum(carb[0] - projected[:, 2], 0), projected[:, 2] - carb[1]) / (sum(carb) / 2)
        f = np.maximum(np.maximum(fat[0] - projected[:, 3], 0), projected[:, 3] - fat[1]) / (sum(fat) / 2)
        joint = (((e + p) + c) + f) / 4
        selected = {"joint": int(np.argmin(np.where(feasible, joint, np.inf))),
                    "protein_only": int(np.argmin(np.where(feasible, p, np.inf)))}
        return "ok", selected, count

    def action(self, index):
        if index < 0:
            return ()
        key = self.keys[index]
        return tuple(zip(key[2], key[3]))


def verify_bank(bank, menu, targets, ceiling):
    """Check full-menu cached decisions against unmodified production D."""
    # A fixed high-intake parity case limits production D's transient dictionaries.
    summary = {"daily_totals": dict(zip(NUTRIENTS, (1900., 95., 235., 60.))),
               "targets": targets.as_dict(), "incomplete_log": False}
    expected = plan_from_component_c(menu, summary, energy_ceiling_kcal=ceiling,
                                     top_k=1, exclusions=[])
    status, selected, count = bank.select(summary, ceiling)
    assert status == expected["status"]
    assert count == expected["counts"]["feasible_candidates"]
    checked = {}
    for policy in ("joint", "protein_only"):
        row = expected["rankings"][policy][0]
        action = tuple((x["item_id"], x["servings"]) for x in row["items"])
        assert bank.action(selected[policy]) == action, (policy, bank.action(selected[policy]), action)
        checked[policy] = action
    return {"status": "passed", "full_menu_feasible_candidates": count,
            "fixed_current_totals": summary["daily_totals"], "top_actions": checked}


def intake_summary(tracker, protocol, targets, photo_nutrients, source):
    day = datetime.fromisoformat(protocol["date"]).date()
    tz = ZoneInfo(protocol["timezone"])
    tracker.upsert(IntakeEntry("prior", datetime.combine(day, clock_time(8, 30), tz),
                              "breakfast", protocol["prior_intake"], source="synthetic fixed prior"))
    entry = IntakeEntry("photo", datetime.combine(day, clock_time(12, 30), tz),
                        "lunch", photo_nutrients, protocol["consumed_fraction"], source=source)
    tracker.upsert(entry)
    before = tracker.daily_summary(day, targets)
    tracker.upsert(entry)
    after = tracker.daily_summary(day, targets)
    assert before == after and after["confirmed_entry_count"] == 2
    expected = {k: round(protocol["prior_intake"][k] + photo_nutrients[k] * protocol["consumed_fraction"], 2)
                for k in NUTRIENTS}
    assert after["daily_totals"] == expected and not after["incomplete_log"]
    return after


def outcomes(true_summary, predicted_summary, meal_nutrients, targets, ceiling):
    actual = {k: true_summary["daily_totals"][k] + float(meal_nutrients[i])
              for i, k in enumerate(NUTRIENTS)}
    perceived = {k: predicted_summary["daily_totals"][k] + float(meal_nutrients[i])
                 for i, k in enumerate(NUTRIENTS)}
    score, penalties = d._score(actual, targets.as_dict(), targets.carbohydrate_range_g, targets.fat_range_g)
    perceived_score, _ = d._score(perceived, targets.as_dict(), targets.carbohydrate_range_g, targets.fat_range_g)
    return {
        "true_joint_score": score, "perceived_joint_score": perceived_score,
        "true_energy_kcal": actual["energy_kcal"],
        "true_energy_target_gap_kcal": abs(actual["energy_kcal"] - targets.energy_kcal),
        "true_protein_shortfall_g": max(targets.protein_g - actual["protein_g"], 0),
        "true_carbohydrate_range_gap_g": penalties["carbohydrate_range_distance"] * sum(targets.carbohydrate_range_g) / 2,
        "true_fat_range_gap_g": penalties["fat_range_distance"] * sum(targets.fat_range_g) / 2,
        "true_ceiling_violation": int(actual["energy_kcal"] > ceiling),
        "perceived_ceiling_violation": int(perceived["energy_kcal"] > ceiling),
    }


def bootstrap_delta(rows, formal, policy, iterations, rng_seed):
    selected = {(r["model"], int(r["seed"]), r["dish_id"]): float(r["true_joint_score"])
                for r in rows if r["policy"] == policy}
    deltas = np.asarray([np.mean([selected[("B18-auto-adds", seed, r["dish_id"])] -
                                            selected[("B11", seed, r["dish_id"])]
                                            for seed in (0, 1, 2)]) for r in formal])
    groups = sorted({r["plate_group"] for r in formal})
    group_index = {g: i for i, g in enumerate(groups)}
    indices = np.asarray([group_index[r["plate_group"]] for r in formal])
    totals = np.bincount(indices, weights=deltas)
    counts = np.bincount(indices)
    rng = np.random.default_rng(rng_seed)
    draws = rng.integers(0, len(groups), size=(iterations, len(groups)))
    boot = totals[draws].sum(1) / counts[draws].sum(1)
    return {"contrast": "B18-auto-adds minus B11", "policy": policy,
            "metric": "true_joint_score", "delta": float(deltas.mean()),
            "paired_plate_bootstrap_ci95": [float(x) for x in np.quantile(boot, [.025, .975])],
            "n_dishes": len(formal), "n_plate_groups": len(groups),
            "bootstrap_resamples": iterations, "rng_seed": rng_seed,
            "seed_aggregation": "mean paired outcome difference per dish across seeds before group resampling"}


def summarize(rows):
    summaries = []
    for model, seed, policy in sorted({(r["model"], r["seed"], r["policy"]) for r in rows}):
        subset = [r for r in rows if (r["model"], r["seed"], r["policy"]) == (model, seed, policy)]
        rec = {"model": model, "seed": seed, "policy": policy, "n_dishes": len(subset)}
        for key in ("true_joint_score", "true_energy_target_gap_kcal", "true_protein_shortfall_g",
                    "true_carbohydrate_range_gap_g", "true_fat_range_gap_g", "true_ceiling_violation",
                    "perceived_ceiling_violation", "same_action_as_reference_policy"):
            rec[key + "_mean"] = float(np.mean([r[key] for r in subset]))
        rec["infeasible_rate"] = sum(r["status"] == "infeasible" for r in subset) / len(subset)
        rec["already_met_rate"] = sum(r["status"] == "already_met" for r in subset) / len(subset)
        valid = [r["conditional_feasible_regret"] for r in subset if r["conditional_feasible_regret"] != ""]
        rec["conditional_regret_n"] = len(valid)
        rec["conditional_feasible_regret_mean"] = float(np.mean(valid)) if valid else None
        summaries.append(rec)
    aggregate = []
    for model, policy in sorted({(r["model"], r["policy"]) for r in summaries}):
        subset = [r for r in summaries if (r["model"], r["policy"]) == (model, policy)]
        rec = {"model": model, "policy": policy, "seeds": [r["seed"] for r in subset]}
        for key in subset[0]:
            if key.endswith("_mean") or key.endswith("_rate"):
                values = [r[key] for r in subset if r[key] is not None]
                rec[key] = float(np.mean(values)) if values else None
                rec[key + "_seed_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.
        aggregate.append(rec)
    return summaries, aggregate


def build_cases(predictions, formal, train_means, rows, output):
    ranking = []
    for i, record in enumerate(formal):
        means = {}
        for model in ("B11", "B18-auto-adds", "B18-auto", "B18-tapped"):
            errors = [np.mean([abs(float(predictions[(model, seed)][i]["pred_" + k]) -
                                         float(predictions[(model, seed)][i]["true_" + k])) / train_means[k]
                               for k in NUTRIENTS]) for seed in (0, 1, 2)]
            means[model] = float(np.mean(errors))
        ranking.append({"dish_id": record["dish_id"], "plate_group": record["plate_group"],
                        **{k + "_normalized_error": v for k, v in means.items()},
                        "b18_minus_b11": means["B18-auto-adds"] - means["B11"]})
    write_csv(output / "case_ranking.csv", sorted(ranking, key=lambda r: (-r["B18-auto-adds_normalized_error"], r["dish_id"])))
    chosen = {
        "primary_failure": sorted(ranking, key=lambda r: (-r["B18-auto-adds_normalized_error"], r["dish_id"]))[0],
        "largest_regression": sorted(ranking, key=lambda r: (-r["b18_minus_b11"], r["dish_id"]))[0],
        "success_contrast": sorted(ranking, key=lambda r: (r["b18_minus_b11"], r["dish_id"]))[0],
    }
    cases = {}
    for role, selected in chosen.items():
        index = next(i for i, r in enumerate(formal) if r["dish_id"] == selected["dish_id"])
        truth = {k: float(predictions[("B11", 0)][index]["true_" + k]) for k in TARGETS}
        estimates = {}
        for model in ("B11", "B18-auto-adds", "B18-auto", "B18-tapped"):
            per_seed = {str(seed): {k: float(predictions[(model, seed)][index]["pred_" + k])
                                   for k in TARGETS} for seed in (0, 1, 2)}
            means = {k: float(np.mean([s[k] for s in per_seed.values()])) for k in TARGETS}
            rescaled = []
            for seed_values in per_seed.values():
                ratio = truth["mass_g"] / seed_values["mass_g"] if seed_values["mass_g"] > 0 else 0
                rescaled.append(np.mean([abs(seed_values[k] * ratio - truth[k]) / train_means[k] for k in NUTRIENTS]))
            estimates[model] = {"per_seed_predictions": per_seed, "mean_prediction_for_display_only": means,
                                "mean_individual_normalized_error": selected[model + "_normalized_error"],
                                "true_mass_rescaled_diagnostic_error": float(np.mean(rescaled))}
        cases[role] = {**selected, "true_labels": truth, "estimates": estimates,
                       "image_url": "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/imagery/realsense_overhead/" + selected["dish_id"] + "/rgb.png",
                       "system_outcomes_seed0": [r for r in rows if r["dish_id"] == selected["dish_id"] and r["seed"] in (-1, 0)],
                       "interpretation_limits": "Selected after evaluating all dev rows. True-mass rescaling reads labels and is diagnostic only. Suggestion lists/masks are not in the CSV; no causal claim about segmentation or particular omitted foods."}
    write_json(output / "cases.json", cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    start_utc = datetime.now(ZoneInfo("UTC")).isoformat()
    protocol_path = EXPERIMENT / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    with (ROOT / "data/splits/dev.csv").open(newline="") as stream:
        formal = list(csv.DictReader(stream))
    assert len(formal) == 538 and len({r["plate_group"] for r in formal}) == 182
    source_paths = [protocol_path, EXPERIMENT / protocol["menu_path"], ROOT / "data/splits/dev.csv",
                    Path(__file__), ROOT / "C_daily_tracking/tracker.py", ROOT / "C_daily_tracking/targets.py",
                    ROOT / "D_meal_planning/meal_planner.py"]
    predictions = {}
    model_paths = dict(protocol["models"])
    model_paths.update({"B18-auto": "experiments/024-tapped-foods-gpu/results/B18-auto",
                        "B18-tapped": "experiments/024-tapped-foods-gpu/results/B18"})
    for model, path in model_paths.items():
        for seed in protocol["seeds"]:
            source = ROOT / path / f"dev_predictions_seed{seed}.csv"
            predictions[(model, seed)] = load_predictions(source, formal)
            source_paths.append(source)
    metrics_path = ROOT / model_paths["B18-tapped"] / "metrics.json"
    train_means = json.loads(metrics_path.read_text())["train_mean"]
    source_paths.append(metrics_path)
    menu = json.loads((EXPERIMENT / protocol["menu_path"]).read_text())
    targets = DailyTargets(**protocol["targets"], source="fixed synthetic evaluation targets")
    ceiling = protocol["energy_ceiling_kcal"]
    bank = CandidateBank(menu, protocol["exclusions"])
    print(f"Candidate bank: {bank.eligible_count} eligible foods, {len(bank.keys)} actions", flush=True)
    parity = verify_bank(bank, menu, targets, ceiling)
    print("Full-menu cached/production D parity passed", flush=True)
    zero = np.zeros(len(NUTRIENTS))
    all_rows = []
    with tempfile.TemporaryDirectory(prefix="nutrition-eval-ledger-") as tmp:
        tracker = DailyTracker(Path(tmp) / "synthetic.sqlite3")
        for i, formal_row in enumerate(formal):
            truth = {k: float(predictions[("B11", 0)][i]["true_" + k]) for k in TARGETS}
            true_summary = intake_summary(tracker, protocol, targets, truth, "Nutrition5k dev labels")
            true_status, true_selected, _ = bank.select(true_summary, ceiling)
            ref_meal = bank.nutrients[true_selected["joint"]] if true_status == "ok" else zero
            ref_score = outcomes(true_summary, true_summary, ref_meal, targets, ceiling)["true_joint_score"]
            sources = [("true-intake", -1, truth)] + [(model, seed, {k: float(predictions[(model, seed)][i]["pred_" + k]) for k in TARGETS})
                                                      for model in protocol["models"] for seed in protocol["seeds"]]
            for model, seed, photo in sources:
                summary = true_summary if model == "true-intake" else intake_summary(tracker, protocol, targets, photo, f"{model} seed {seed}")
                status, selected, feasible = bank.select(summary, ceiling)
                for policy in protocol["ranking_policies"]:
                    index = selected[policy]
                    meal = bank.nutrients[index] if index >= 0 else zero
                    measured = outcomes(true_summary, summary, meal, targets, ceiling)
                    regret = ""
                    if true_status == "ok" and status == "ok" and not measured["true_ceiling_violation"]:
                        regret = measured["true_joint_score"] - ref_score
                        assert regret >= -1e-12, regret
                    row = {"dish_id": formal_row["dish_id"], "plate_group": formal_row["plate_group"],
                           "model": model, "seed": seed, "policy": policy, "status": status,
                           "feasible_candidates": feasible,
                           "action": json.dumps(bank.action(index), separators=(",", ":")),
                           "same_action_as_reference_policy": int(status == true_status and index == true_selected[policy]),
                           **measured, "conditional_feasible_regret": regret}
                    for j, key in enumerate(NUTRIENTS):
                        row["logged_" + key] = summary["daily_totals"][key]
                        row["true_logged_" + key] = true_summary["daily_totals"][key]
                        row["recommended_" + key] = float(meal[j])
                    all_rows.append(row)
            if (i + 1) % 50 == 0:
                print(f"Completed {i+1}/{len(formal)} dishes", flush=True)
    per_seed, aggregate = summarize(all_rows)
    paired = [bootstrap_delta(all_rows, formal, policy, protocol["uncertainty"]["bootstrap_resamples"],
                              protocol["uncertainty"]["rng_seed"]) for policy in protocol["ranking_policies"]]
    write_csv(args.output / "system_outcomes.csv", all_rows)
    write_json(args.output / "metrics.json", {"per_seed": per_seed, "aggregate": aggregate,
                                              "paired_comparisons": paired, "protocol": protocol})
    build_cases(predictions, formal, train_means, all_rows, args.output)
    write_json(args.output / "verification.json", {"production_planner_parity": parity,
               "prediction_dev_ids_order_groups_and_labels_verified": True,
               "c_fraction_once_and_duplicate_upsert_verified_every_summary": True,
               "n_dishes": len(formal), "n_groups": 182, "outcome_rows": len(all_rows),
               "eligible_menu_items": bank.eligible_count, "candidate_bank_size": len(bank.keys)})
    write_json(args.output / "run_record.json", {"start_utc": start_utc,
               "end_utc": datetime.now(ZoneInfo("UTC")).isoformat(),
               "elapsed_seconds": time.perf_counter() - started, "python": sys.version,
               "numpy": np.__version__, "platform": platform.platform(), "command": sys.argv,
               "base_commit": protocol["base_commit"],
               "input_and_source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_paths},
               "training": False, "fresh_neural_inference": False, "test_split_read": False})
    print(json.dumps({"aggregate": aggregate, "paired": paired}, indent=2), flush=True)


if __name__ == "__main__":
    main()
