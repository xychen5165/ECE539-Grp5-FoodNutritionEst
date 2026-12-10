"""Independently reconstruct all reported means and paired view changes."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics

EXP = Path(__file__).resolve().parents[1]
TARGETS = ['mass_g', 'energy_kcal', 'protein_g', 'carbohydrate_g', 'fat_g']


def verify(output):
    output = Path(output)
    config = json.loads((EXP / 'protocol.json').read_text())
    result = json.loads((output / 'comparison.json').read_text())
    receipt = json.loads((output / 'run_receipt.json').read_text())
    assert receipt['status'] == 'completed' and receipt['model_training'] is False
    assert receipt['checkpoint_selection'] is False and receipt['ground_truth_nutrition_available'] is False
    assert hashlib.sha256((EXP / 'protocol.json').read_bytes()).hexdigest() == receipt['protocol_sha256']
    with (output / 'predictions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 36
    lookup = {(r['photo'], r['mode'], int(r['seed'])): {k: float(r[k]) for k in TARGETS} for r in rows}
    assert len(lookup) == 36 and all(math.isfinite(x) and x >= 0 for r in lookup.values() for x in r.values())
    for record in result['aggregate']:
        for key in TARGETS:
            values = [lookup[record['photo'], record['mode'], seed][key] for seed in config['seeds']]
            assert math.isclose(statistics.mean(values), record['mean'][key], rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(statistics.stdev(values), record['seed_sd'][key], rel_tol=1e-12, abs_tol=1e-12)
    assert len(result['aggregate']) == 12 and len(result['paired_changes']) == 30
    for record in result['paired_changes']:
        deltas, percents = [], []
        for seed in config['seeds']:
            a = lookup[record['reference'], record['mode'], seed][record['target']]
            b = lookup[record['comparison'], record['mode'], seed][record['target']]
            deltas.append(b - a)
            percents.append(200 * abs(b - a) / (a + b) if a + b else 0.)
        assert math.isclose(statistics.mean(deltas), record['delta_mean'], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(statistics.mean(percents), record['symmetric_change_percent_mean'], rel_tol=1e-12, abs_tol=1e-12)
    for photo in config['photos']:
        for seed in config['seeds']:
            assert lookup[photo['id'], 'B18-auto', seed]['mass_g'] == lookup[photo['id'], 'B18-reviewed-adds', seed]['mass_g']
    check = {'status': 'passed', 'all_36_predictions_complete': True, 'all_12_aggregates_reconstructed': True,
             'all_30_pair_metric_records_reconstructed': True, 'add_only_mass_unchanged': True,
             'ground_truth_accuracy_claimed': False}
    (output / 'verification.json').write_text(json.dumps(check, indent=2) + '\n')
    print(json.dumps(check, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    verify(parser.parse_args().output)
