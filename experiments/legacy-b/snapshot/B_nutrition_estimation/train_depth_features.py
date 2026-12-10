"""Does depth help? Add simple height and volume numbers from Nutrition5k's overhead depth images (experiment 020).

Usage:
    python B_nutrition_estimation/download_depth.py                       # depth_raw.png for train + dev only
    python B_nutrition_estimation/train_depth_features.py --inputs clip   --name 020-depth-volume/D0-clip-only
    python B_nutrition_estimation/train_depth_features.py --inputs both   --name 020-depth-volume/D1-clip-plus-depth
    python B_nutrition_estimation/train_depth_features.py --inputs depth  --name 020-depth-volume/D2-depth-only
    python B_nutrition_estimation/train_ingredient_head.py --compare <run A> <run B>

Depth image: depth_raw.png, 16-bit, distance from the camera in units of 0.1 mm (checked: the table is about
419 mm away, the paper on the scale about 373 mm). The plate stands on a raised scale covered with paper, so heights
are measured from the paper surface, found as the largest peak of depth values (2 mm bins) in the central part of
the image; the reference is the median depth within 2 mm of that peak. Height = reference - depth (mm), clipped to
0-150 mm; pixels without a reading count as 0.

16 depth numbers per photo (fixed before looking at results): share of the image higher than 3, 10, 20, 30 and
50 mm; log volume (sum of heights) above 3 mm and of the part above 10 mm; median, 90th and 99th percentile and
maximum height of the pixels above 3 mm; number of pixels above 3 mm (log); reference distance; share of pixels
without a reading; height spread (standard deviation) above 3 mm; share above 10 mm in the central box. All are
standardized with training statistics. A pixel covers roughly the same table area in every photo, because the
camera was fixed.

Network and settings: experiment 018's direct head (same as 016's P0): 512 (+16) -> 128 (ReLU, dropout 0.5) -> 5,
AdamW, learning rate 0.001, weight decay 0.001, batch 32, 30 epochs, best development epoch, seeds 0, 1, 2. With
--inputs clip it reproduces P0 exactly. The test split is never read (its depth images are not downloaded).
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import TARGETS, evaluate, load_split, write_predictions
from B_nutrition_estimation.train_sequence_pairs import train_one_seed

SPLITS = REPO_ROOT / "data" / "splits"
DEPTH_NAMES = ["area_above_3mm", "area_above_10mm", "area_above_20mm", "area_above_30mm", "area_above_50mm",
               "log_volume_above_3mm", "log_volume_part_above_10mm", "height_median", "height_p90", "height_p99",
               "height_max", "log_pixels_above_3mm", "reference_mm", "missing_share", "height_std",
               "central_area_above_10mm"]


def depth_features(path):
    raw = np.array(Image.open(path)).astype(np.float64) / 10.0          # mm from the camera
    valid = raw > 0
    h, w = raw.shape
    centre = raw[h // 8: 7 * h // 8, w // 4: 3 * w // 4]
    values = centre[centre > 0]
    hist, edges = np.histogram(values, bins=np.arange(values.min(), values.max() + 2, 2.0))
    peak = edges[np.argmax(hist)] + 1.0
    reference = float(np.median(values[np.abs(values - peak) <= 2.0]))
    height = np.where(valid, np.clip(reference - raw, 0, 150), 0.0)
    above = height > 3
    food = height[above] if above.any() else np.zeros(1)
    central = height[h // 8: 7 * h // 8, w // 4: 3 * w // 4]
    return np.array([
        (height > 3).mean(), (height > 10).mean(), (height > 20).mean(), (height > 30).mean(), (height > 50).mean(),
        np.log1p(height[above].sum()), np.log1p(np.clip(height - 10, 0, None).sum()),
        np.median(food), np.percentile(food, 90), np.percentile(food, 99), food.max(),
        np.log1p(above.sum()), reference, 1 - valid.mean(), food.std(), (central > 10).mean()])


def load_depth(ids, image_root, cache):
    if cache.exists():
        data = np.load(cache)
        if list(data["dish_ids"]) == list(ids):
            return data["features"]
    rows = []
    for d in ids:
        path = Path(image_root) / d / "depth_raw.png"
        # One training dish (dish_1564159636) has an empty depth file in the dataset: marked missing here and
        # given the training median of each depth number in main(), so every condition uses the same dishes.
        rows.append(depth_features(path) if path.exists() and path.stat().st_size > 1000
                    else np.full(len(DEPTH_NAMES), np.nan))
    features = np.array(rows)
    np.savez_compressed(cache, dish_ids=np.array(ids), features=features, names=np.array(DEPTH_NAMES))
    return features


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", choices=["clip", "both", "depth"], required=True)
    p.add_argument("--data-root", default=str(REPO_ROOT.parent / "data" / "nutrition5k"))
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--name", required=True)
    args = p.parse_args()
    # Settings expected by train_one_seed (no pair training).
    args.difference_weight = args.order_weight = args.added_weight = 0.0
    args.plate_balanced = False

    root = Path(args.data_root)
    train_ids, _, y_train = load_split(SPLITS / "train.csv")
    dev_ids, dev_groups, y_dev = load_split(SPLITS / "dev.csv")
    parts_train, parts_dev = [], []
    if args.inputs in ("clip", "both"):
        npz = np.load(root / "features" / "clip_vitb32_original.npz")
        row_of = {d: i for i, d in enumerate(npz["dish_ids"])}
        clip = npz["features"].astype(np.float32)
        parts_train.append(clip[[row_of[d] for d in train_ids]])
        parts_dev.append(clip[[row_of[d] for d in dev_ids]])
    if args.inputs in ("both", "depth"):
        ids = train_ids + dev_ids
        depth = load_depth(ids, root / "imagery" / "realsense_overhead",
                           root / "features" / "depth_features_train_dev.npz").astype(np.float32)
        missing = np.isnan(depth).any(axis=1)
        print(f"depth missing for {int(missing.sum())} dish(es): "
              f"{[ids[i] for i in np.flatnonzero(missing)]}; filled with training medians", flush=True)
        depth = np.where(np.isnan(depth), np.nanmedian(depth[:len(train_ids)], axis=0), depth).astype(np.float32)
        parts_train.append(depth[:len(train_ids)])
        parts_dev.append(depth[len(train_ids):])
    x_train, x_dev = np.concatenate(parts_train, axis=1), np.concatenate(parts_dev, axis=1)
    mu, sigma = x_train.mean(axis=0), x_train.std(axis=0) + 1e-6
    target_mean = y_train.mean(axis=0)
    tm = torch.tensor(target_mean, dtype=torch.float32)
    data = {"x_train": torch.tensor((x_train - mu) / sigma), "x_dev": torch.tensor((x_dev - mu) / sigma),
            "y_train": torch.tensor(y_train, dtype=torch.float32),
            "y_train_scaled": torch.tensor(y_train, dtype=torch.float32) / tm, "y_dev": y_dev,
            "target_mean": tm, "pairs": torch.zeros((1, 2), dtype=torch.long), "added_share": torch.zeros((1, 1)),
            "pair_plate": np.zeros(1, dtype=np.int64)}

    out = REPO_ROOT / "experiments" / args.name
    out.mkdir(parents=True, exist_ok=True)
    per_seed, logs = {}, []
    for seed in args.seeds:
        _, best, log = train_one_seed(seed, args, data, 1)
        logs += log
        per_seed[seed] = {"best_epoch": best["epoch"], "dev": evaluate(y_dev, best["pred"], dev_groups, target_mean)}
        write_predictions(out / f"dev_predictions_seed{seed}.csv", dev_ids, dev_groups, y_dev, best["pred"])
        print(f"seed {seed}: best epoch {best['epoch']}, normalized nutrient error "
              f"{per_seed[seed]['dev']['normalized_nutrient_mae']:.4f}", flush=True)
    scores = np.array([s["dev"]["normalized_nutrient_mae"] for s in per_seed.values()])
    summary = {"normalized_nutrient_mae_mean": round(float(scores.mean()), 4),
               "normalized_nutrient_mae_std": round(float(scores.std(ddof=1)), 4)}
    for t in TARGETS:
        summary[f"mae_{t}_mean"] = round(float(np.mean([s["dev"]["mae"][t] for s in per_seed.values()])), 2)
    metrics = {"settings": vars(args), "n_inputs": int(x_train.shape[1]),
               "depth_feature_names": DEPTH_NAMES if args.inputs != "clip" else None,
               "split_files_sha256_first16": {f: hashlib.sha256((SPLITS / f).read_bytes()).hexdigest()[:16]
                                              for f in ("train.csv", "dev.csv")},
               "n_train": len(train_ids), "n_dev": len(dev_ids), "torch": torch.__version__,
               "train_mean": {t: round(float(v), 4) for t, v in zip(TARGETS, target_mean)},
               "per_seed": per_seed, "summary": summary}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with open(out / "training_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(logs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(logs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
