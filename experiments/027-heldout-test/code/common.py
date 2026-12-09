"""Fixed protocol, integrity guards, and plate-group uncertainty helpers."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parents[1]
TARGETS = ['mass_g', 'energy_kcal', 'protein_g', 'carbohydrate_g', 'fat_g']
SPLIT_HASHES = {
    'train': '0fe38b0f6ff50e7031dea091da19675a76adfba533e44e2bff3276cd9e5b9fbd',
    'dev': 'c6462b3444676502915de5606891b4fbe162e248e186c3df7d7bd4d7ee179a31',
    'test': '2fc67f6693e91c285ad23220c5d3469bbf957529633800f385aab44216a13c66',
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def protocol():
    p = json.loads((EXPERIMENT / 'protocol.json').read_text())
    if p['training'] or p['status'] != 'frozen_before_first_test_prediction':
        raise ValueError('Expected the frozen inference-only test protocol')
    return p


def checked_split(name):
    path = ROOT / 'data/splits' / (name + '.csv')
    if sha256(path) != SPLIT_HASHES[name]:
        raise ValueError('Formal split checksum mismatch: ' + name)
    rows = read_csv(path)
    expected = {'train': (2135, 746), 'dev': (538, 182), 'test': (506, 204)}[name]
    if (len(rows), len({r['plate_group'] for r in rows})) != expected:
        raise ValueError('Formal split size/group mismatch')
    if len({r['dish_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate dish IDs')
    return rows


def check_disjoint(splits):
    names = list(splits)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            for key in ('dish_id', 'plate_group'):
                if {r[key] for r in splits[name]} & {r[key] for r in splits[other]}:
                    raise ValueError(f'{key} overlaps: {name}/{other}')


def group_interval(values, groups, iterations=1000, seed=539):
    """Dish-weighted mean; resample whole plate groups with replacement."""
    values = np.asarray(values, dtype=np.float64)
    unique = sorted(set(groups))
    if len(values) != len(groups) or not len(values):
        raise ValueError('Incompatible values/groups')
    index = {g: i for i, g in enumerate(unique)}
    ids = np.asarray([index[g] for g in groups])
    totals = np.bincount(ids, weights=values, minlength=len(unique))
    counts = np.bincount(ids, minlength=len(unique))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(iterations, len(unique)))
    estimates = totals[draws].sum(1) / counts[draws].sum(1)
    return {'mean': float(values.mean()),
            'ci95': [float(x) for x in np.quantile(estimates, [.025, .975])],
            'n_dishes': len(values), 'n_plate_groups': len(unique),
            'bootstrap_resamples': iterations, 'rng_seed': seed, 'unit': 'plate_group'}


def normalized_errors(truth, pred, scales):
    return np.mean(np.abs(np.asarray(pred, dtype=np.float64) - truth)[:, 1:] /
                   np.asarray(scales, dtype=np.float64)[1:], axis=1)


def automatic_masks(probabilities, menu, own, hidden, threshold=.3):
    """Match the historical menu65 rule, including retained false positives."""
    eligible = np.where(menu & ~hidden, probabilities, 0.)
    selected = eligible >= threshold
    selected[np.arange(len(selected)), eligible.argmax(axis=1)] = True
    return selected | hidden, selected | (own & ~hidden) | hidden


def full_masks(probabilities, own, hidden, threshold=.3):
    eligible = np.where(~hidden, probabilities, -np.inf)
    selected = (~hidden) & (probabilities >= threshold)
    empty = ~selected.any(axis=1)
    selected[np.flatnonzero(empty), eligible[empty].argmax(axis=1)] = True
    return selected | hidden, selected | (own & ~hidden) | hidden
