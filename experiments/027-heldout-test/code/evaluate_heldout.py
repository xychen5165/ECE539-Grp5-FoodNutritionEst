"""Fixed-checkpoint B11/B18 inference; dev-only loader parity or full test."""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import (ROOT, EXPERIMENT, TARGETS, checked_split, protocol, sha256,
                    write_json, read_csv, group_interval, normalized_errors,
                    automatic_masks, full_masks)
from checkpoint_runtime import load_eval_model, EvalImages, eval_metric_record, write_eval_predictions

MODELS = ['B11', 'B18-auto', 'B18-auto-adds', 'B18-tapped', 'B18-full-auto', 'B18-full-adds']


def summaries(samples, predictions, scale):
    y = np.asarray([r['gt_targets'] for r in samples], dtype=np.float64)
    per_seed, aggregate = {}, {}
    for name, seeds in predictions.items():
        per_seed[name] = {str(seed): eval_metric_record(y, pred, scale) for seed, pred in seeds.items()}
        scores = [v['normalized_nutrient_mae'] for v in per_seed[name].values()]
        per_dish = np.mean([normalized_errors(y, pred, scale) for pred in seeds.values()], axis=0)
        aggregate[name] = {'normalized_nutrient_mae_mean': float(np.mean(scores)),
                           'normalized_nutrient_mae_seed_sd': float(np.std(scores, ddof=1)),
                           'mae_mean': {key: float(np.mean([v['mae'][key] for v in per_seed[name].values()])) for key in TARGETS},
                           'score_plate_ci': group_interval(per_dish, [r['plate_group'] for r in samples])}
    paired = {}
    for name in MODELS[1:]:
        delta = np.mean([normalized_errors(y, predictions[name][s], scale) -
                         normalized_errors(y, predictions['B11'][s], scale) for s in [0, 1, 2]], axis=0)
        paired[name + '_minus_B11'] = group_interval(delta, [r['plate_group'] for r in samples])
    return {'per_seed': per_seed, 'aggregate': aggregate, 'paired_differences': paired}


def run(args):
    p = protocol()
    manifest = json.loads(args.manifest.read_text())
    if args.mode == 'test':
        if manifest.get('experiment') != '027-heldout-test' or manifest['protocol_sha256'] != sha256(EXPERIMENT / 'protocol.json'):
            raise ValueError('Not the frozen test manifest')
        formal = checked_split('test')
        samples = manifest['samples']
        if len(samples) != 506 or [r['dish_id'] for r in samples] != [r['dish_id'] for r in formal]:
            raise ValueError('All formal test dishes are required, in file order')
        for row, expected in zip(samples, formal):
            assert row['plate_group'] == expected['plate_group']
            np.testing.assert_array_equal(row['gt_targets'], [float(expected[k]) for k in TARGETS])
        seeds = [0, 1, 2]
    else:
        formal = checked_split('dev')
        samples = manifest['samples'][:16]
        if [r['dish_id'] for r in samples] != [r['dish_id'] for r in formal[:16]]:
            raise ValueError('Preflight requires only the first 16 formal dev images')
        seeds = [0]
    if not torch.cuda.is_available():
        raise RuntimeError('The frozen CUDA environment is required')
    for row in samples:
        for key in ['orig_path', 'crop_path']:
            if sha256(args.manifest.parent / row[key]) != row[key + '_sha256']:
                raise ValueError('Input image changed: ' + row['dish_id'])
    if sha256(args.clip_cache / 'ViT-B-16.pt') != p['images']['clip_base_sha256']:
        raise ValueError('Not the frozen official CLIP base')
    args.output.mkdir(parents=True, exist_ok=False)
    start_utc = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    scale = np.asarray(manifest['train_mean'], dtype=np.float32)
    vocab = list(manifest['ingredients'])
    if len(vocab) != 191:
        raise ValueError('Do not expand the trained vocabulary')
    hidden = np.array([any(word in name.lower() for word in p['hidden_words']) for name in vocab])
    own = np.zeros((len(samples), len(vocab)), dtype=bool)
    menu = np.zeros_like(own)
    for i, row in enumerate(samples):
        own[i, row['gt_ingredient_ids']] = True
        menu[i, row['menu_ingredient_ids']] = True
    tapped = (own & ~hidden) | hidden
    tapped[~own.any(axis=1)] = True
    predictions = {name: {} for name in MODELS}
    checkpoints, timings, review_records = {}, {}, {}
    # Check every requested checkpoint before the first model forward pass.
    for kind, directory in [('B11', args.b11_dir), ('B18', args.b18_dir)]:
        for seed in seeds:
            key = f'{kind}/seed{seed}'
            actual = sha256(directory / f'seed{seed}.pt')
            if actual != p['checkpoint_sha256'][key]:
                raise ValueError('Checkpoint differs from the registered selection: ' + key)
            checkpoints[key] = actual
    for seed in seeds:
        for kind, directory in [('B11', args.b11_dir), ('B18', args.b18_dir)]:
            model, preprocess, checkpoint = load_eval_model(kind, directory / f'seed{seed}.pt',
                                                          args.clip_cache, 'cuda', vocab, scale)
            if checkpoint['best_epoch'] != p['selected_epochs'][kind][seed]:
                raise ValueError('The selected epoch changed')
            if checkpoint['seed'] != seed:
                raise ValueError('Checkpoint seed mismatch')
            loader = DataLoader(EvalImages(samples, args.manifest.parent, preprocess), batch_size=16,
                                shuffle=False, num_workers=0)
            names = ['B11'] if kind == 'B11' else MODELS[1:]
            parts = {name: [] for name in names}
            offset, run_start = 0, time.perf_counter()
            reviews = []
            with torch.inference_mode():
                for original, crop in loader:
                    n = len(original)
                    original, crop = original.cuda(), crop.cuda()
                    with torch.autocast(device_type='cuda', dtype=torch.float16):
                        if kind == 'B11':
                            parts['B11'].append(model(original, crop).float().clamp(min=0).cpu().numpy() * scale)
                        else:
                            features = model.b11.encode(original, crop)
                            with torch.autocast(device_type='cuda', enabled=False):
                                prob = torch.sigmoid(model.head.presence(features.float())).cpu().numpy()
                            a, adds = automatic_masks(prob, menu[offset:offset+n], own[offset:offset+n], hidden)
                            full, full_adds = full_masks(prob, own[offset:offset+n], hidden)
                            masks = {'B18-auto': a, 'B18-auto-adds': adds, 'B18-tapped': tapped[offset:offset+n],
                                     'B18-full-auto': full, 'B18-full-adds': full_adds}
                            for name, allowed in masks.items():
                                pred = model.head(features, torch.as_tensor(allowed, device='cuda'))
                                parts[name].append(pred.float().clamp(min=0).cpu().numpy() * scale)
                            for j in range(n):
                                reviews.append({'dish_id': samples[offset+j]['dish_id'],
                                                'known_visible_ids': np.flatnonzero(own[offset+j] & ~hidden).tolist(),
                                                'menu65_proposed_ids': np.flatnonzero(a[j] & ~hidden).tolist(),
                                                'full_proposed_ids': np.flatnonzero(full[j] & ~hidden).tolist(),
                                                'menu65_visible_probabilities': [float(prob[j, k]) for k in np.flatnonzero(a[j] & ~hidden)],
                                                'full_visible_probabilities': [float(prob[j, k]) for k in np.flatnonzero(full[j] & ~hidden)]})
                    offset += n
            if offset != len(samples):
                raise ValueError('Incomplete model predictions')
            for name in names:
                values = np.concatenate(parts[name])
                if not np.isfinite(values).all() or (values < 0).any():
                    raise ValueError('Non-finite or negative model output')
                predictions[name][seed] = values
                target = args.output / name
                target.mkdir(exist_ok=True)
                write_eval_predictions(target / f'{args.mode}_predictions_seed{seed}.csv', samples, values)
            if reviews:
                review_records[seed] = reviews
                write_json(args.output / f'review_seed{seed}.json', reviews)
            timings[f'{kind}/seed{seed}'] = time.perf_counter() - run_start
            print(f'{args.mode}: completed {kind} seed {seed}, {len(samples)} dishes', flush=True)
            del model, checkpoint, loader, parts, original, crop
            gc.collect()
            torch.cuda.empty_cache()
    if args.mode == 'preflight':
        comparisons = {}
        for name in ['B11', 'B18-auto', 'B18-auto-adds', 'B18-tapped']:
            old = read_csv(args.reference / name / 'dev_predictions_seed0.csv')[:16]
            expected = np.asarray([[float(r['pred_' + k]) for k in TARGETS] for r in old])
            actual = predictions[name][0]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=.002)
            comparisons[name] = {'max_absolute_prediction_difference': float(np.abs(actual-expected).max()),
                                 'within_rtol_1e-4_atol_0_002': True}
        write_json(args.output / 'preflight.json', {'status': 'passed', 'n_dev': 16, 'test_split_read': False,
                   'comparisons_with_verified_dev_run': comparisons, 'training': False})
        return
    result = summaries(samples, predictions, scale)
    keep = np.asarray([r['plate_group'] != p['prior_access']['known_viewed_group'] for r in samples])
    sensitivity = summaries([r for r, selected in zip(samples, keep) if selected],
                            {name: {s: v[keep] for s, v in values.items()} for name, values in predictions.items()}, scale)
    result.update({'status': 'completed', 'split': 'test', 'n_dishes': len(samples),
                   'n_plate_groups': len({r['plate_group'] for r in samples}), 'seeds': seeds,
                   'targets': TARGETS, 'train_mean': dict(zip(TARGETS, map(float, scale))),
                   'protocol_sha256': sha256(EXPERIMENT / 'protocol.json'), 'manifest_sha256': sha256(args.manifest),
                   'checkpoint_sha256': checkpoints, 'aggregation': 'Mean separately evaluated seed metrics; no prediction ensemble',
                   'primary': 'B18-auto-adds minus B11; menu65 simulated add-only assistance',
                   'prior_access_sensitivity': {'excluded_plate_group': p['prior_access']['known_viewed_group'],
                                               'n_excluded_dishes': int((~keep).sum()), 'results': sensitivity},
                   'list_information': p['list_conditions']})
    write_json(args.output / 'metrics.json', result)
    write_json(args.output / 'run_record.json', {'start_utc': start_utc, 'end_utc': datetime.now(timezone.utc).isoformat(),
               'elapsed_seconds': time.perf_counter()-start, 'timings_seconds': timings,
               'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__, 'platform': platform.platform(),
               'open_clip_torch': importlib.metadata.version('open_clip_torch'), 'command': sys.argv,
               'device': torch.cuda.get_device_name(0), 'batch_size': 16, 'autocast': 'float16',
               'source_sha256': {f.name: sha256(f) for f in Path(__file__).resolve().parent.glob('*.py')},
               'training': False, 'test_checkpoint_selection': False, 'fresh_image_inference': True})
    print(json.dumps({name: value['normalized_nutrient_mae_mean'] for name, value in result['aggregate'].items()}, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['preflight', 'test'], required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--b11-dir', type=Path, required=True)
    parser.add_argument('--b18-dir', type=Path, required=True)
    parser.add_argument('--clip-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='Verified dev-run directory for dev-only preflight')
    run(parser.parse_args())
