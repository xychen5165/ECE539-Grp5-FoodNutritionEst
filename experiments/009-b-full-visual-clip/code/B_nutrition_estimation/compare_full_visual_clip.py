"""Check B7 eligibility or compare its canonical development predictions."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from B_nutrition_estimation.compare_input_conditions import paired_interval
from src.evaluate import TARGETS, load_split, normalized_nutrient_mae


def checked(folder, seed, ids, groups, truth):
    with (folder/f'dev_predictions_seed{seed}.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if [r['dish_id'] for r in rows] != ids or [r['plate_group'] for r in rows] != groups:
        raise ValueError('Development IDs/order/groups changed: '+str(folder))
    labels = np.array([[float(r['true_'+t]) for t in TARGETS] for r in rows])
    values = np.array([[float(r['pred_'+t]) for t in TARGETS] for r in rows])
    np.testing.assert_allclose(labels, truth, rtol=0, atol=.00051)
    if values.shape != (538,5) or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Invalid predictions: '+str(folder))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--b7-results', type=Path)
    parser.add_argument('--b6-results', type=Path, required=True)
    parser.add_argument('--b5-results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _, _, train = load_split(ROOT/'data/splits/train.csv')
    ids, groups, truth = load_split(ROOT/'data/splits/dev.csv')
    assert len(ids)==538 and len(set(groups))==182
    scale = train.mean(0)
    folders = {'B4': ROOT/'experiments/006-b-natural-crop/results/B4',
               'B5': args.b5_results, 'B6': args.b6_results}
    predictions = {name: {s: checked(folder,s,ids,groups,truth) for s in (0,1,2)}
                   for name,folder in folders.items()}
    scores = {name: [normalized_nutrient_mae(truth,pred[s],scale) for s in (0,1,2)]
              for name,pred in predictions.items()}
    gate = {}
    for name in ('B5','B6'):
        intervals = [paired_interval(truth,predictions['B4'][s],predictions[name][s],groups,scale)
                     for s in (0,1,2)]
        improvement = float(np.mean(scores['B4'])-np.mean(scores[name]))
        supported = sum(ci[1]<0 for ci in intervals)
        gate[name] = {'mean_improvement_vs_B4': improvement,
                      'seed_matched_intervals': intervals,
                      'n_upper_bounds_below_zero': supported,
                      'passed': improvement >= .005 and supported >= 2}
    selected = min(('B5','B6'), key=lambda name: np.mean(scores[name]))
    passed = any(row['passed'] for row in gate.values())
    output = {'status':'passed' if passed else 'prespecified_gate_failed',
              'gate':gate, 'selected_baseline':selected,
              'baseline_scores':scores, 'n_dev':538, 'n_dev_groups':182,
              'bootstrap_draws':1000, 'bootstrap_seed':0, 'final_test_accessed':False}
    if args.b7_results:
        if not passed:
            raise ValueError('B7 was run despite failed gate')
        comparisons = {}
        for name in (selected,'B4'):
            records = {}
            for s in (0,1,2):
                candidate = checked(args.b7_results,s,ids,groups,truth)
                baseline = predictions[name][s]
                delta = np.abs(candidate-truth).mean(0)-np.abs(baseline-truth).mean(0)
                records[str(s)] = {
                    'mae_delta':dict(zip(TARGETS,map(float,delta))),
                    'normalized_nutrient_mae_delta':normalized_nutrient_mae(truth,candidate,scale)
                        -normalized_nutrient_mae(truth,baseline,scale),
                    'paired_plate_bootstrap_95ci':paired_interval(truth,baseline,candidate,groups,scale)}
            comparisons['B7_minus_'+name] = records
        output.update(status='completed', primary_comparison='B7_minus_'+selected,
                      comparisons=comparisons,
                      interpretation='Negative candidate-minus-baseline deltas favor B7')
    args.output.write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2),flush=True)


if __name__ == '__main__':
    main()
