"""Prepare image-only SAM crops and fixed annotation-assisted test lists.

The preflight command touches dev inputs only. The test command requires a
frozen-protocol receipt, uses the existing model, and never fits on test labels.
"""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

from common import ROOT, EXPERIMENT, TARGETS, checked_split, check_disjoint, protocol, sha256, write_json, read_csv
sys.path.insert(0, str(ROOT))


def crop_box(mask, margin=.1):
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    if not len(xs) or len(xs) == mask.size:
        return [0, 0, width, height], True
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    mx, my = max(1, int(np.ceil((x1 - x0) * margin))), max(1, int(np.ceil((y1 - y0) * margin)))
    return [max(0, x0 - mx), max(0, y0 - my), min(width, x1 + mx), min(height, y1 + my)], False


def load_sam(args):
    p = protocol()
    for name, expected in [('sam', p['images']['official_sam_sha256']), ('decoder', p['images']['decoder_sha256'])]:
        if sha256(getattr(args, name)) != expected:
            raise ValueError('Not the frozen SAM weight: ' + name)
    from A_food_segmentation.sam_runtime import load_sam as original_loader, load_decoder
    model = original_loader(args.sam, 'cuda')
    epoch = load_decoder(model, args.decoder)
    if epoch != 12:
        raise ValueError('Not the development-selected decoder epoch')
    return model, epoch


def make_crop(model, epoch, original, destination):
    from A_food_segmentation.sam_runtime import infer_rgb_with_model
    rgb = np.asarray(Image.open(original).convert('RGB'))
    mask, record = infer_rgb_with_model(rgb, model, 'cuda', selected_epoch=epoch)
    box, fallback = crop_box(mask)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).crop(tuple(box)).save(destination)
    return box, fallback, mask, record


def metadata(path):
    dishes = {}
    with Path(path).open(newline='') as stream:
        for row in csv.reader(stream):
            dishes[row[0]] = [(row[i + 1], float(row[i + 2])) for i in range(6, len(row), 7)]
    return dishes


def build_lists(train, test, dishes, vocab):
    """Fit only distractor frequencies on training; preserve frozen vocabulary."""
    index = {name: i for i, name in enumerate(vocab)}
    freq = np.ones(len(vocab), dtype=float)
    for row in train:
        for name in {name for name, grams in dishes[row['dish_id']] if grams > 0}:
            if name in index:
                freq[index[name]] += 1.
    rng = np.random.default_rng(0)
    records = []
    for row in test:
        items = dishes[row['dish_id']]
        known = sorted({index[name] for name, grams in items if name in index and grams > 0})
        unknown = [{'name': name, 'grams': grams} for name, grams in items if name not in index and grams > 0]
        menu = np.zeros(len(vocab), dtype=bool)
        menu[known] = True
        p = freq * ~menu
        p /= p.sum()
        menu[rng.choice(len(vocab), size=max(0, 65 - int(menu.sum())), replace=False, p=p)] = True
        records.append({'gt_ingredient_ids': known, 'menu_ingredient_ids': np.flatnonzero(menu).tolist(),
                        'unsupported_ingredients': unknown})
    return records


def download_one(row, root):
    p = protocol()
    dish = row['dish_id']
    dest = root / 'images' / dish / 'rgb.png'
    url = p['images']['source'].format(dish_id=dish)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with Image.open(dest) as image:
            image.verify()
        return {'dish_id': dish, 'url': url, 'sha256': sha256(dest), 'bytes': dest.stat().st_size, 'status': 'existing_valid'}
    errors = []
    temp = dest.with_suffix('.part')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=90) as src, temp.open('wb') as output:
                while block := src.read(1 << 20):
                    output.write(block)
            with Image.open(temp) as image:
                image.verify()
            temp.replace(dest)
            return {'dish_id': dish, 'url': url, 'sha256': sha256(dest), 'bytes': dest.stat().st_size,
                    'status': 'downloaded', 'attempts': attempt + 1, 'prior_errors': errors}
        except Exception as error:
            errors.append(type(error).__name__ + ': ' + str(error))
            temp.unlink(missing_ok=True)
            time.sleep(attempt + 1)
    raise RuntimeError(f'Could not download {dish}; no test dish may be dropped: {errors}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preflight', 'test'])
    parser.add_argument('--sam', type=Path, required=True)
    parser.add_argument('--decoder', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--existing-inputs', type=Path)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--b18-checkpoint', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = datetime.now(timezone.utc).isoformat()
    p = protocol()
    if args.mode == 'preflight':
        dev = checked_split('dev')
        model, epoch = load_sam(args)
        historical = {r['dish_id']: r for r in json.loads((args.existing_inputs / 'crop_metadata.json').read_text())['records']}
        records = []
        for row in dev[:3]:
            dish = row['dish_id']
            old = historical[dish]
            original = args.existing_inputs / 'images' / dish / 'rgb.png'
            if sha256(original) != old['image_sha256']:
                raise ValueError('Dev preflight image differs from historical input')
            dest = args.output / dish / 'crop_rgb.png'
            box, fallback, mask, record = make_crop(model, epoch, original, dest)
            # Historical mask hashes were PNG bytes; crop/box parity is sufficient.
            if fallback or box != old['box_xyxy'] or sha256(dest) != old['crop_sha256']:
                raise ValueError(f'Dev SAM/crop parity failed: {dish}, {box}, expected {old["box_xyxy"]}')
            records.append({'dish_id': dish, 'crop_sha256': sha256(dest), 'box_xyxy': box, 'exact_historical_crop_match': True})
        write_json(args.output / 'preflight.json', {'status': 'passed', 'test_split_read': False,
                   'model_training': False, 'records': records, 'start_utc': start,
                   'end_utc': datetime.now(timezone.utc).isoformat()})
        print('Dev-only SAM/crop parity passed', flush=True)
        return
    receipt = EXPERIMENT / 'frozen_protocol_receipt.json'
    if not receipt.is_file() or json.loads(receipt.read_text())['protocol_sha256'] != sha256(EXPERIMENT / 'protocol.json'):
        raise ValueError('Write the immutable protocol receipt before preparing test inputs')
    splits = {name: checked_split(name) for name in ['train', 'dev', 'test']}
    check_disjoint(splits)
    test_ids = {r['dish_id'] for r in splits['test']}
    test_groups = {r['plate_group'] for r in splits['test']}
    assignment = read_csv(ROOT / 'A_food_segmentation/method_comparison/protocol/assignment.csv')
    fit_rows = [r for r in assignment if r['role'] in ['train_development', 'dev_tuning']]
    if test_ids & {r['dish_id'] for r in fit_rows} or test_groups & {r['plate_group'] for r in fit_rows}:
        raise ValueError('A training/tuning overlaps the final test')
    if sha256(args.metadata) != p['metadata_sha256']:
        raise ValueError('Unexpected ingredient metadata')
    import torch
    checkpoint = torch.load(args.b18_checkpoint, map_location='cpu', weights_only=False)
    if sha256(args.b18_checkpoint) != p['checkpoint_sha256']['B18/seed0']:
        raise ValueError('Unexpected B18 vocabulary source')
    vocab = list(checkpoint['ingredients'])
    scale = checkpoint['target_scale'].numpy().astype(np.float32)
    train_mean = np.asarray([[float(r[k]) for k in TARGETS] for r in splits['train']]).mean(axis=0).astype(np.float32)
    np.testing.assert_allclose(scale, train_mean, rtol=0, atol=1e-6)
    lists = build_lists(splits['train'], splits['test'], metadata(args.metadata), vocab)
    downloads = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download_one, row, args.output) for row in splits['test']]
        for future in as_completed(futures):
            downloads.append(future.result())
            if len(downloads) % 50 == 0:
                print(f'Downloaded {len(downloads)}/506 test images', flush=True)
    write_json(args.output / 'downloads.json', sorted(downloads, key=lambda r: r['dish_id']))
    model, epoch = load_sam(args)
    samples, crop_records = [], []
    for i, (row, item) in enumerate(zip(splits['test'], lists)):
        dish = row['dish_id']
        original = args.output / 'images' / dish / 'rgb.png'
        cropped = args.output / 'crops' / dish / 'crop_rgb.png'
        box, fallback, mask, record = make_crop(model, epoch, original, cropped)
        mask_path = args.output / 'masks' / (dish + '.png')
        mask_path.parent.mkdir(exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        entry = {'dish_id': dish, 'plate_group': row['plate_group'],
                 'gt_targets': [float(row[k]) for k in TARGETS], **item,
                 'orig_path': str(original.relative_to(args.output)), 'crop_path': str(cropped.relative_to(args.output)),
                 'orig_path_sha256': sha256(original), 'crop_path_sha256': sha256(cropped),
                 'image_url': p['images']['source'].format(dish_id=dish)}
        samples.append(entry)
        crop_records.append({'dish_id': dish, 'box_xyxy': box, 'full_frame_fallback': fallback,
                             'foreground_pixels': int(mask.sum()), 'mask_sha256': sha256(mask_path),
                             'crop_sha256': sha256(cropped), 'original_sha256': sha256(original)})
        if (i + 1) % 50 == 0:
            print(f'Fixed SAM/crop {i+1}/506', flush=True)
    write_json(args.output / 'test_manifest.json', {'schema_version': 1, 'experiment': p['experiment'],
               'protocol_sha256': sha256(EXPERIMENT / 'protocol.json'), 'targets': TARGETS,
               'ingredients': vocab, 'train_mean': scale.tolist(), 'samples': samples,
               'sources': {'test_split_sha256': p['split']['sha256'], 'metadata_sha256': sha256(args.metadata),
                           'sam_sha256': sha256(args.sam), 'decoder_sha256': sha256(args.decoder)}})
    write_json(args.output / 'crop_metadata.json', {'margin_fraction': .1, 'records': crop_records})
    unknown = [x for row in samples for x in row['unsupported_ingredients']]
    write_json(args.output / 'preparation_record.json', {'status': 'completed', 'start_utc': start,
               'end_utc': datetime.now(timezone.utc).isoformat(), 'n_test': len(samples),
               'n_test_groups': len(test_groups), 'A_train_tune_disjoint_verified': True,
               'full_frame_fallbacks': sum(r['full_frame_fallback'] for r in crop_records),
               'unsupported_ingredient_dishes': sum(bool(r['unsupported_ingredients']) for r in samples),
               'unsupported_names': sorted({r['name'] for r in unknown}),
               'unsupported_total_ingredient_grams': sum(r['grams'] for r in unknown),
               'statistics_fit_on_test': False, 'model_updates': False,
               'python': sys.version, 'numpy': np.__version__, 'torch': torch.__version__,
               'open_clip_torch': importlib.metadata.version('open_clip_torch')})
    print('Prepared all 506 test images and fixed candidate lists', flush=True)


if __name__ == '__main__':
    main()
