"""Apply experiment 026's unchanged C/D replay to reserved test predictions."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from common import ROOT, EXPERIMENT, TARGETS, protocol, checked_split, read_csv, sha256, write_json

SOURCE = ROOT / 'experiments/026-b18-system-evaluation/code/evaluate_system.py'
spec = importlib.util.spec_from_file_location('development_replay', SOURCE)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    p = protocol()
    config = p['downstream'].copy()
    config['models'] = {name: name for name in p['downstream']['models']}
    formal = checked_split('test')
    started, start_utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    menu_path = ROOT / config['menu_path']
    if sha256(menu_path) != config['menu_sha256']:
        raise ValueError('The dated menu snapshot changed')
    predictions = {}
    for model in config['models']:
        for seed in p['seeds']:
            source = args.predictions / model / f'test_predictions_seed{seed}.csv'
            predictions[(model, seed)] = replay.load_predictions(source, formal)
    menu = json.loads(menu_path.read_text())
    targets = replay.DailyTargets(**config['targets'], source='frozen synthetic held-out evaluation profile')
    ceiling = config['energy_ceiling_kcal']
    bank = replay.CandidateBank(menu, config['exclusions'])
    parity = replay.verify_bank(bank, menu, targets, ceiling)
    print(f'Production D parity passed; {bank.eligible_count} foods, {len(bank.keys)} actions', flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    zero = np.zeros(len(replay.NUTRIENTS))
    rows = []
    with tempfile.TemporaryDirectory(prefix='heldout-intake-ledger-') as tmp:
        tracker = replay.DailyTracker(Path(tmp) / 'synthetic.sqlite3')
        for i, dish in enumerate(formal):
            truth = {k: float(predictions[('B11', 0)][i]['true_' + k]) for k in TARGETS}
            true_summary = replay.intake_summary(tracker, config, targets, truth, 'reserved Nutrition5k test labels')
            true_status, true_selected, _ = bank.select(true_summary, ceiling)
            ref_meal = bank.nutrients[true_selected['joint']] if true_status == 'ok' else zero
            ref_score = replay.outcomes(true_summary, true_summary, ref_meal, targets, ceiling)['true_joint_score']
            sources = [('true-intake', -1, truth)] + [(model, seed, {
                k: float(predictions[(model, seed)][i]['pred_' + k]) for k in TARGETS})
                for model in config['models'] for seed in p['seeds']]
            for model, seed, photo in sources:
                summary = true_summary if model == 'true-intake' else replay.intake_summary(tracker, config, targets, photo, f'{model} seed {seed}')
                status, selected, feasible = bank.select(summary, ceiling)
                for policy in config['ranking_policies']:
                    index = selected[policy]
                    meal = bank.nutrients[index] if index >= 0 else zero
                    measured = replay.outcomes(true_summary, summary, meal, targets, ceiling)
                    regret = ''
                    if true_status == 'ok' and status == 'ok' and not measured['true_ceiling_violation']:
                        regret = measured['true_joint_score'] - ref_score
                        if regret < -1e-12:
                            raise ValueError('A feasible action cannot beat the true-intake joint optimum')
                    row = {'dish_id': dish['dish_id'], 'plate_group': dish['plate_group'],
                           'model': model, 'seed': seed, 'policy': policy, 'status': status,
                           'feasible_candidates': feasible, 'action': json.dumps(bank.action(index), separators=(',', ':')),
                           'same_action_as_reference_policy': int(status == true_status and index == true_selected[policy]),
                           **measured, 'conditional_feasible_regret': regret}
                    for j, key in enumerate(replay.NUTRIENTS):
                        row['logged_' + key] = summary['daily_totals'][key]
                        row['true_logged_' + key] = true_summary['daily_totals'][key]
                        row['recommended_' + key] = float(meal[j])
                    rows.append(row)
            if (i + 1) % 50 == 0:
                print(f'Test C/D replay {i+1}/506', flush=True)
    per_seed, aggregate = replay.summarize(rows)
    paired = [replay.bootstrap_delta(rows, formal, policy, p['uncertainty']['bootstrap_resamples'],
                                     p['uncertainty']['rng_seed']) for policy in config['ranking_policies']]
    keep = [r for r in rows if r['plate_group'] != p['prior_access']['known_viewed_group']]
    keep_formal = [r for r in formal if r['plate_group'] != p['prior_access']['known_viewed_group']]
    sp, sa = replay.summarize(keep)
    sensitivity = {'n_dishes': len(keep_formal), 'n_plate_groups': len({r['plate_group'] for r in keep_formal}),
                   'per_seed': sp, 'aggregate': sa,
                   'paired_comparisons': [replay.bootstrap_delta(keep, keep_formal, policy, 1000, 539) for policy in config['ranking_policies']]}
    replay.write_csv(args.output / 'system_outcomes.csv', rows)
    write_json(args.output / 'metrics.json', {'split': 'test', 'n_dishes': len(formal),
               'n_plate_groups': len({r['plate_group'] for r in formal}), 'per_seed': per_seed,
               'aggregate': aggregate, 'paired_comparisons': paired,
               'prior_access_sensitivity': sensitivity, 'protocol_sha256': sha256(EXPERIMENT / 'protocol.json')})
    write_json(args.output / 'verification.json', {'production_planner_parity': parity,
               'prediction_ids_groups_and_labels_verified': True, 'n_dishes': len(formal),
               'c_fraction_once_and_duplicate_upsert_verified_every_summary': True,
               'outcome_rows': len(rows), 'eligible_menu_items': bank.eligible_count, 'candidate_bank_size': len(bank.keys)})
    write_json(args.output / 'run_record.json', {'start_utc': start_utc, 'end_utc': datetime.now(timezone.utc).isoformat(),
               'elapsed_seconds': time.perf_counter()-started, 'numpy': np.__version__, 'python': sys.version,
               'command': sys.argv, 'training': False, 'fresh_neural_inference': False,
               'reused_replay_source_sha256': sha256(SOURCE), 'menu_sha256': sha256(menu_path),
               'test_split_sha256': sha256(ROOT / p['split']['file'])})
    print(json.dumps({'aggregate': aggregate, 'paired': paired}, indent=2), flush=True)


if __name__ == '__main__':
    main()
