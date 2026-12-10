"""Fixed-model multi-view case study; no training or ground-truth accuracy claim."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import platform
import sys
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments/027-heldout-test/code'))
from checkpoint_runtime import load_eval_model, EvalImages, EVAL_TARGETS
from A_food_segmentation.sam_runtime import load_sam, load_decoder, infer_rgb_with_model


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def crop_box(mask, margin):
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) in (0, mask.size):
        return [0, 0, width, height], True
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    mx = max(1, int(np.ceil((x1 - x0) * margin)))
    my = max(1, int(np.ceil((y1 - y0) * margin)))
    return [max(0, x0 - mx), max(0, y0 - my), min(width, x1 + mx), min(height, y1 + my)], False


def paired_changes(rows, config):
    lookup = {(r['mode'], r['seed'], r['photo']): r for r in rows}
    output = []
    for pair in config['pairs']:
        for mode in ['B11', 'B18-auto', 'B18-reviewed-adds']:
            for target in EVAL_TARGETS:
                changes, relative = [], []
                for seed in config['seeds']:
                    a = lookup[mode, seed, pair['reference']][target]
                    b = lookup[mode, seed, pair['comparison']][target]
                    changes.append(b - a)
                    relative.append(100 * abs(b - a) / ((a + b) / 2) if a + b else 0.0)
                output.append({'pair': pair['name'], 'reference': pair['reference'], 'comparison': pair['comparison'],
                               'mode': mode, 'target': target, 'delta_mean': float(np.mean(changes)),
                               'symmetric_change_percent_mean': float(np.mean(relative)),
                               'per_seed_delta': changes, 'per_seed_symmetric_change_percent': relative})
    return output


def run(args):
    config = json.loads((EXP / 'protocol.json').read_text())
    frozen = json.loads((ROOT / 'experiments/027-heldout-test/protocol.json').read_text())
    if not torch.cuda.is_available():
        raise RuntimeError('Use a CUDA GPU and the final notebook Setup environment.')
    if importlib.metadata.version('open_clip_torch') != '2.24.0':
        raise ValueError('Use the existing open_clip_torch==2.24.0 environment.')
    for relative, expected in config['source_sha256'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Registered runtime source changed: ' + relative)
    for photo in config['photos']:
        if digest(EXP / photo['path']) != photo['sha256']:
            raise ValueError('Photo hash mismatch: ' + photo['id'])
    protected = {str(args.sam): frozen['images']['official_sam_sha256'],
                 str(args.decoder): frozen['images']['decoder_sha256'],
                 str(args.clip_cache / 'ViT-B-16.pt'): frozen['images']['clip_base_sha256']}
    for kind, directory in [('B11', args.b11_dir), ('B18', args.b18_dir)]:
        for seed in config['seeds']:
            protected[str(directory / f'seed{seed}.pt')] = frozen['checkpoint_sha256'][f'{kind}/seed{seed}']
    for path, expected in protected.items():
        if digest(path) != expected:
            raise ValueError('Fixed model weight changed: ' + path)
    args.output.mkdir(parents=True, exist_ok=False)
    start, clock = datetime.now(timezone.utc).isoformat(), time.perf_counter()
    torch.manual_seed(0)
    np.random.seed(0)
    sam = load_sam(args.sam, 'cuda')
    epoch = load_decoder(sam, args.decoder)
    if epoch != 12:
        raise ValueError('Expected the selected epoch-12 SAM decoder.')
    samples, segmentation = [], []
    for photo in tqdm(config['photos'], desc='Segment and crop', unit='photo'):
        with Image.open(EXP / photo['path']) as image:
            image = ImageOps.exif_transpose(image).convert('RGB')
            rgb = np.asarray(image)
        mask, record = infer_rgb_with_model(rgb, sam, 'cuda', selected_epoch=epoch)
        box, fallback = crop_box(mask, config['crop_margin'])
        folder = args.output / 'intermediate' / photo['id']
        folder.mkdir(parents=True)
        crop = folder / 'crop_rgb.png'
        Image.fromarray(rgb).crop(box).save(crop)
        mask_path = args.output / 'masks' / (photo['id'] + '.png')
        mask_path.parent.mkdir(exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        segmentation.append({'photo': photo['id'], 'box_xyxy': box, 'fallback_full_image': fallback,
                             'image_size': list(image.size), 'foreground_fraction': float(mask.mean()),
                             'crop_area_fraction': (box[2] - box[0]) * (box[3] - box[1]) / mask.size,
                             'mask_sha256': digest(mask_path), 'crop_sha256': digest(crop), 'record': record})
        samples.append({'orig_path': str((EXP / photo['path']).resolve()), 'crop_path': str(crop.resolve())})
    del sam, rgb, mask
    gc.collect()
    torch.cuda.empty_cache()
    write(args.output / 'segmentation.json', segmentation)
    source = torch.load(args.b18_dir / 'seed0.pt', map_location='cpu', weights_only=False)
    vocab, scale = list(source['ingredients']), source['target_scale'].numpy().astype(np.float32)
    del source
    known = np.array([name in config['review_food_names'] for name in vocab])
    if int(known.sum()) != len(config['review_food_names']):
        raise ValueError('A review food is absent from the fixed checkpoint vocabulary.')
    hidden = np.array([any(word in name.lower() for word in config['hidden_words']) for name in vocab])
    rows, ingredients = [], []
    for seed in config['seeds']:
        for kind, directory in [('B11', args.b11_dir), ('B18', args.b18_dir)]:
            model, preprocess, checkpoint = load_eval_model(kind, directory / f'seed{seed}.pt', args.clip_cache, 'cuda', vocab, scale)
            assert checkpoint['seed'] == seed and checkpoint['best_epoch'] == frozen['selected_epochs'][kind][seed]
            loader = DataLoader(EvalImages(samples, args.output, preprocess), batch_size=4, shuffle=False, num_workers=0)
            with torch.inference_mode():
                for original, crop in tqdm(loader, desc=f'{kind} seed {seed}', unit='batch'):
                    original, crop = original.cuda(), crop.cuda()
                    with torch.autocast(device_type='cuda', dtype=torch.float16):
                        if kind == 'B11':
                            predictions = {'B11': model(original, crop).float().cpu().numpy() * scale}
                        else:
                            fused = model.b11.encode(original, crop)
                            with torch.autocast(device_type='cuda', enabled=False):
                                prob = torch.sigmoid(model.head.presence(fused.float())).cpu().numpy()
                            visible = (prob >= config['presence_threshold']) & ~hidden
                            for i in range(len(visible)):
                                if not visible[i].any():
                                    visible[i, int(np.argmax(np.where(~hidden, prob[i], -np.inf)))] = True
                            allowed = {'B18-auto': visible | hidden, 'B18-reviewed-adds': visible | known | hidden}
                            predictions = {name: model.head(fused, torch.as_tensor(mask, device='cuda')).float().cpu().numpy() * scale
                                           for name, mask in allowed.items()}
                            np.testing.assert_allclose(predictions['B18-auto'][:, 0], predictions['B18-reviewed-adds'][:, 0], rtol=0, atol=0)
                            for i, photo in enumerate(config['photos']):
                                entry = {'photo': photo['id'], 'seed': seed,
                                         'model_suggestions': [{'name': vocab[k], 'probability': float(prob[i, k])} for k in np.flatnonzero(visible[i])],
                                         'review_foods': config['review_food_names'], 'ingredient_predictions': {}}
                                for name, mask in allowed.items():
                                    with torch.autocast(device_type='cuda', enabled=False):
                                        shares = torch.softmax(model.head.share_logits(fused[i:i+1].float()).masked_fill(~torch.as_tensor(mask[i:i+1], device='cuda'), float('-inf')), dim=1)[0].cpu().numpy()
                                    grams = shares * predictions[name][i, 0]
                                    np.testing.assert_allclose(grams.sum(), predictions[name][i, 0], rtol=1e-5)
                                    entry['ingredient_predictions'][name] = [{'name': vocab[k], 'grams': float(grams[k]),
                                        'source': 'model suggestion' if visible[i, k] else 'manual addition' if known[k] and not hidden[k] else 'hidden-type candidate'}
                                        for k in np.argsort(-grams) if mask[i, k]]
                                ingredients.append(entry)
                    for name, values in predictions.items():
                        assert values.shape == (4, 5) and np.isfinite(values).all() and (values >= 0).all()
                        for photo, prediction in zip(config['photos'], values):
                            rows.append({'photo': photo['id'], 'condition': photo['condition'], 'mode': name, 'seed': seed,
                                         **dict(zip(EVAL_TARGETS, map(float, prediction)))})
            del model, checkpoint, loader, original, crop
            gc.collect()
            torch.cuda.empty_cache()
    assert len(rows) == 36 and len(ingredients) == 12
    with (args.output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(args.output / 'ingredient_predictions.json', ingredients)
    changes = paired_changes(rows, config)
    aggregate = []
    for photo in config['photos']:
        for mode in ['B11', 'B18-auto', 'B18-reviewed-adds']:
            values = [r for r in rows if r['photo'] == photo['id'] and r['mode'] == mode]
            aggregate.append({'photo': photo['id'], 'condition': photo['condition'], 'mode': mode,
                              'mean': {key: float(np.mean([r[key] for r in values])) for key in EVAL_TARGETS},
                              'seed_sd': {key: float(np.std([r[key] for r in values], ddof=1)) for key in EVAL_TARGETS}})
    write(args.output / 'comparison.json', {'aggregation': 'Three fixed-seed mean predictions for each photo; spread is seed SD, not a confidence interval.',
          'accuracy_measured': False, 'same_plate_status': config['same_plate_status'],
          'vocabulary_mapping': config['review_mapping_note'], 'aggregate': aggregate, 'paired_changes': changes})
    for path, expected in protected.items():
        if digest(path) != expected:
            raise ValueError('Protected weight changed during inference: ' + path)
    write(args.output / 'run_receipt.json', {'status': 'completed', 'start_utc': start, 'end_utc': datetime.now(timezone.utc).isoformat(),
          'elapsed_seconds': time.perf_counter() - clock, 'model_training': False, 'checkpoint_selection': False,
          'ground_truth_nutrition_available': False, 'n_photos': 4, 'seeds': config['seeds'], 'prediction_rows': len(rows),
          'weight_sha256_before_and_after': protected, 'protocol_sha256': digest(EXP / 'protocol.json'),
          'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in Path(__file__).parent.glob('*.py')},
          'environment': {'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
                          'open_clip_torch': importlib.metadata.version('open_clip_torch'), 'platform': platform.platform(),
                          'gpu': torch.cuda.get_device_name(0), 'autocast': 'float16', 'batch_size': 4},
          'checks': {'photo_hashes_verified': True, 'runtime_source_hashes_verified': True, 'weights_unchanged': True,
                     'all_predictions_finite_and_nonnegative': True, 'add_only_mass_unchanged': True,
                     'ingredient_grams_sum_to_predicted_mass': True}})
    print('Completed four-photo inference and verification:', args.output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['sam', 'decoder', 'b11-dir', 'b18-dir', 'clip-cache', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    run(parser.parse_args())
