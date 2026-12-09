"""Check that true-cap failures arise from the saved upstream intake error."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system', type=Path, required=True)
    args = parser.parse_args()
    with (args.system / 'system_outcomes.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for model in ['B11', 'B18-auto-adds']:
        selected = [r for r in rows if r['model'] == model and r['policy'] == 'joint']
        max_error, failures = 0., []
        for r in selected:
            actual = float(r['true_energy_kcal'])
            perceived = float(r['logged_energy_kcal']) + float(r['recommended_energy_kcal'])
            intake_error = float(r['true_logged_energy_kcal']) - float(r['logged_energy_kcal'])
            max_error = max(max_error, abs((actual-perceived)-intake_error))
            assert max_error < 1e-9
            if int(r['true_ceiling_violation']):
                assert int(r['perceived_ceiling_violation']) == 0 and intake_error > 0
                failures.append(r)
        result[model] = {'seed_dish_decisions': len(selected), 'true_ceiling_violations': len(failures),
                         'distinct_test_dishes_with_a_violation': len({r['dish_id'] for r in failures}),
                         'violation_rate': len(failures)/len(selected),
                         'all_true_violations_have_underestimated_current_energy': True,
                         'maximum_energy_error_propagation_identity_difference': max_error}
    print(json.dumps({'status': 'passed', 'joint_policy': result,
                      'scope': 'Consistency check of predeclared outcomes; not a new model comparison or clinical study.'}, indent=2))


if __name__ == '__main__':
    main()
