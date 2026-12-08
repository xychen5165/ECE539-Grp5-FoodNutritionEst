"""Reconstruct the predeclared prior-viewing sensitivity from saved CSVs."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / 'code'))
from verify_results import read, independent_ci, TARGETS, MODELS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neural', type=Path, required=True)
    parser.add_argument('--system', type=Path, required=True)
    args = parser.parse_args()
    p = json.loads((EXP / 'protocol.json').read_text())
    excluded = p['prior_access']['known_viewed_group']
    metrics = json.loads((args.neural / 'metrics.json').read_text())
    expected = metrics['prior_access_sensitivity']['results']
    scale = np.asarray([metrics['train_mean'][k] for k in TARGETS], dtype=float)
    errors = {}
    groups = None
    for model in MODELS:
        errors[model] = []
        for seed in [0, 1, 2]:
            rows = [r for r in read(args.neural / model / f'test_predictions_seed{seed}.csv') if r['plate_group'] != excluded]
            groups = [r['plate_group'] for r in rows]
            truth = np.asarray([[float(r['true_' + k]) for k in TARGETS] for r in rows])
            prediction = np.asarray([[float(r['pred_' + k]) for k in TARGETS] for r in rows])
            error = np.mean(np.abs(prediction-truth)[:, 1:] / scale[1:], axis=1)
            errors[model].append(error)
            assert abs(error.mean()-expected['per_seed'][model][str(seed)]['normalized_nutrient_mae']) < 1e-10
        assert abs(np.mean(errors[model])-expected['aggregate'][model]['normalized_nutrient_mae_mean']) < 1e-10
    delta = np.mean(np.asarray(errors['B18-auto-adds'])-np.asarray(errors['B11']), axis=0)
    saved = expected['paired_differences']['B18-auto-adds_minus_B11']
    np.testing.assert_allclose([delta.mean(), *independent_ci(delta, groups)], [saved['mean'], *saved['ci95']], rtol=0, atol=1e-10)
    system = json.loads((args.system / 'metrics.json').read_text())['prior_access_sensitivity']
    rows = [r for r in read(args.system / 'system_outcomes.csv') if r['plate_group'] != excluded]
    for rec in system['aggregate']:
        seed_means = [np.mean([float(r['true_joint_score']) for r in rows if r['model'] == rec['model'] and int(r['seed']) == seed and r['policy'] == rec['policy']]) for seed in rec['seeds']]
        assert abs(np.mean(seed_means)-rec['true_joint_score_mean']) < 1e-12
    order = [r['dish_id'] for r in read(args.neural / 'B11/test_predictions_seed0.csv') if r['plate_group'] != excluded]
    for rec in system['paired_comparisons']:
        lookup = {(r['dish_id'], r['model'], int(r['seed'])): float(r['true_joint_score']) for r in rows if r['policy'] == rec['policy']}
        values = np.asarray([np.mean([lookup[(dish, 'B18-auto-adds', seed)]-lookup[(dish, 'B11', seed)] for seed in [0, 1, 2]]) for dish in order])
        np.testing.assert_allclose([values.mean(), *independent_ci(values, groups)], [rec['delta'], *rec['paired_plate_bootstrap_ci95']], rtol=0, atol=1e-10)
    print(json.dumps({'status': 'passed', 'excluded_plate_group': excluded,
                      'remaining_dishes': len(order), 'remaining_plate_groups': len(set(groups)),
                      'neural_and_system_sensitivity_metrics_independently_reconstructed': True}, indent=2))


if __name__ == '__main__':
    main()
