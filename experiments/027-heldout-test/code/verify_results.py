"""Reconstruct saved test errors and C/D outcomes without model inference."""
from pathlib import Path
import argparse
import csv
import json
import hashlib

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
TARGETS = ['mass_g', 'energy_kcal', 'protein_g', 'carbohydrate_g', 'fat_g']
MODELS = ['B11', 'B18-auto', 'B18-auto-adds', 'B18-tapped', 'B18-full-auto', 'B18-full-adds']


def read(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def independent_ci(values, groups):
    unique = sorted(set(groups))
    sums = np.asarray([sum(v for v, g in zip(values, groups) if g == group) for group in unique])
    counts = np.asarray([sum(g == group for g in groups) for group in unique])
    rng = np.random.default_rng(539)
    draws = rng.integers(0, len(unique), size=(1000, len(unique)))
    scores = sums[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(scores, [.025, .975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neural', type=Path, required=True)
    parser.add_argument('--system', type=Path)
    args = parser.parse_args()
    p = json.loads((EXP / 'protocol.json').read_text())
    raw_split = (ROOT / 'data/splits/test.csv').read_bytes()
    assert hashlib.sha256(raw_split).hexdigest() == p['split']['sha256']
    formal = read(ROOT / p['split']['file'])
    assert len(formal) == 506 and len({r['plate_group'] for r in formal}) == 204
    metrics = json.loads((args.neural / 'metrics.json').read_text())
    scale = np.asarray([metrics['train_mean'][k] for k in TARGETS], dtype=float)
    truth = np.asarray([[float(r[k]) for k in TARGETS] for r in formal])
    groups = [r['plate_group'] for r in formal]
    sources, errors = {}, {}
    max_metric_difference = 0.
    for model in MODELS:
        errors[model] = []
        scores, absolute = [], []
        for seed in [0, 1, 2]:
            data = read(args.neural / model / f'test_predictions_seed{seed}.csv')
            assert [r['dish_id'] for r in data] == [r['dish_id'] for r in formal]
            assert [r['plate_group'] for r in data] == groups
            true_saved = np.asarray([[float(r['true_' + k]) for k in TARGETS] for r in data])
            np.testing.assert_array_equal(true_saved, truth)
            predicted = np.asarray([[float(r['pred_' + k]) for k in TARGETS] for r in data])
            assert np.isfinite(predicted).all() and (predicted >= 0).all()
            mae = np.abs(predicted-truth).mean(0)
            score = float((mae[1:] / scale[1:]).mean())
            record = metrics['per_seed'][model][str(seed)]
            np.testing.assert_allclose(mae, [record['mae'][k] for k in TARGETS], rtol=0, atol=1e-10)
            max_metric_difference = max(max_metric_difference, abs(score-record['normalized_nutrient_mae']))
            errors[model].append(np.mean(np.abs(predicted-truth)[:, 1:] / scale[1:], axis=1))
            sources[(model, seed)] = {r['dish_id']: r for r in data}
            scores.append(score)
            absolute.append(mae)
        summary = metrics['aggregate'][model]
        np.testing.assert_allclose([np.mean(scores), np.std(scores, ddof=1)],
                                  [summary['normalized_nutrient_mae_mean'], summary['normalized_nutrient_mae_seed_sd']],
                                  rtol=0, atol=1e-10)
        np.testing.assert_allclose(independent_ci(np.mean(errors[model], axis=0), groups),
                                  summary['score_plate_ci']['ci95'], rtol=0, atol=1e-10)
    for name in MODELS[1:]:
        delta = np.mean(np.asarray(errors[name])-np.asarray(errors['B11']), axis=0)
        result = metrics['paired_differences'][name + '_minus_B11']
        np.testing.assert_allclose([delta.mean(), *independent_ci(delta, groups)],
                                  [result['mean'], *result['ci95']], rtol=0, atol=1e-10)
    report = {'status': 'passed', 'n_formal_test_dishes': 506,
              'neural_prediction_rows_verified': 506 * 3 * len(MODELS),
              'all_truth_values_ids_and_groups_verified': True,
              'all_neural_metrics_and_paired_intervals_reconstructed': True,
              'maximum_neural_score_difference': max_metric_difference}
    if args.system:
        config = p['downstream']
        menu = json.loads((ROOT / config['menu_path']).read_text())
        foods = {r['id']: r for r in menu['items']}
        rows = read(args.system / 'system_outcomes.csv')
        assert len(rows) == 506 * 7 * 2
        seen, max_error = set(), 0.
        for row in rows:
            seed = int(row['seed'])
            identifier = (row['dish_id'], row['model'], seed, row['policy'])
            assert identifier not in seen
            seen.add(identifier)
            truth_row = sources[('B11', 0)][row['dish_id']]
            prediction = truth_row if row['model'] == 'true-intake' else sources[(row['model'], seed)][row['dish_id']]
            assert row['plate_group'] == truth_row['plate_group']
            action = json.loads(row['action'])
            assert len(action) <= 3 and len({x[0] for x in action}) == len(action)
            assert all(item in foods and portion in [.5, 1., 1.5] for item, portion in action)
            assert bool(action) == (row['status'] == 'ok')
            final = {}
            for k in TARGETS[1:]:
                meal = sum(float(foods[item]['nutrients'][k]) * portion for item, portion in action)
                true_total = round(config['prior_intake'][k] + .75 * float(truth_row['true_' + k]), 2)
                prefix = 'true_' if row['model'] == 'true-intake' else 'pred_'
                perceived = round(config['prior_intake'][k] + .75 * float(prediction[prefix + k]), 2)
                assert float(row['true_logged_' + k]) == true_total
                assert float(row['logged_' + k]) == perceived
                assert abs(float(row['recommended_' + k]) - meal) < 1e-9
                final[k] = true_total + meal
            targets = config['targets']
            carb, fat = targets['carbohydrate_range_g'], targets['fat_range_g']
            score = (abs(final['energy_kcal']-targets['energy_kcal'])/targets['energy_kcal'] +
                     max(targets['protein_g']-final['protein_g'], 0)/targets['protein_g'] +
                     max(carb[0]-final['carbohydrate_g'], 0, final['carbohydrate_g']-carb[1])/(sum(carb)/2) +
                     max(fat[0]-final['fat_g'], 0, final['fat_g']-fat[1])/(sum(fat)/2))/4
            max_error = max(max_error, abs(score-float(row['true_joint_score'])))
            assert max_error < 1e-12
            assert int(row['true_ceiling_violation']) == int(final['energy_kcal'] > config['energy_ceiling_kcal'])
            if row['status'] == 'ok':
                assert int(row['perceived_ceiling_violation']) == 0
        saved = json.loads((args.system / 'metrics.json').read_text())
        for rec in saved['aggregate']:
            seeds = rec['seeds']
            means = [np.mean([float(r['true_joint_score']) for r in rows
                             if r['model'] == rec['model'] and int(r['seed']) == seed and r['policy'] == rec['policy']]) for seed in seeds]
            assert abs(np.mean(means)-rec['true_joint_score_mean']) < 1e-12
        for rec in saved['paired_comparisons']:
            lookup = {(r['dish_id'], r['model'], int(r['seed'])): float(r['true_joint_score'])
                      for r in rows if r['policy'] == rec['policy']}
            values = np.asarray([np.mean([lookup[(r['dish_id'], 'B18-auto-adds', s)]-lookup[(r['dish_id'], 'B11', s)]
                                          for s in [0, 1, 2]]) for r in formal])
            np.testing.assert_allclose([values.mean(), *independent_ci(values, groups)],
                                      [rec['delta'], *rec['paired_plate_bootstrap_ci95']], rtol=0, atol=1e-10)
        report.update({'system_decision_rows_verified': len(rows), 'unique_decisions': len(seen),
                       'maximum_true_score_reconstruction_difference': max_error,
                       'menu_membership_portions_ledger_and_true_constraints_verified': True,
                       'primary_system_aggregate_metrics_and_paired_intervals_reconstructed': True})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
