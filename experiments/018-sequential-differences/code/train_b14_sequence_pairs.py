"""Train B14: B11 plus an extra training signal from before-and-after photos of the same plate (experiment 018).

B14 keeps B11's model, inputs, settings and final layer unchanged (imported from B11's training module
train_vitb16_clip.py). Only the training adds, at every step, a batch of checked "before -> after" pairs:

    change   |(prediction after - prediction before) - (true after - true before)|, each target divided by its
             training mean (the same scale as B11's loss).                                weight --difference-weight
    added    From the difference of the two photos' fused 128 features (the input of B11's final layer), a new
             linear layer predicts which ingredients were added (softmax over the training ingredients);
             cross-entropy with the true added grams' shares (d2l.ai chapter 4). Pairs where nothing was
             added (under 1 g) train the change term only.                               weight --added-weight

loss = B11's L1 on the five totals + difference_weight x change + added_weight x added.

Pairs: read from the pair list data/splits/train_sequence_pairs.csv, made by B_nutrition_estimation/plate_sequences.py
with calorie-lens's method (each photo linked to the photo it was built from: within 30 minutes, fewer ingredients,
every ingredient carried over within 1 g, most complete match). Every earlier -> later photo along a chain within
the training split: 2,312 pairs from 503 chains, all with food added. Labels and capture times only, never model
errors. Each step samples chains evenly, then a random pair within the chain, so long sequences do not dominate.
Prediction still uses one photo.

Where to run: inside the restored B11 workspace (experiments/013-b-clip-vitb16/code/prepare_workspace.py), with
this file copied to <workspace>/B_nutrition_estimation/. Requires a CUDA GPU, like B11. Each step processes the
usual 8 dishes plus 8 pairs (16 more photos, each as original + crop), so training takes about 2-3 times B11's.

Usage (same inputs and settings as B11, plus the Nutrition5k metadata and the pair list):
    python -u -B B_nutrition_estimation/train_b14_sequence_pairs.py \
        --image-root <B11 input root> --artifact-root <B11 features root> \
        --clip-cache <B/16 cache> --reference-clip-cache <B/32 cache> \
        --metadata <nutrition5k>/metadata/dish_metadata_cafe1.csv \
        --pairs <repository>/data/splits/train_sequence_pairs.csv \
        --output-root <fresh output folder> --batch-size 8 --accumulation-steps 4 \
        --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 \
        --epochs 30 --warmup-epochs 3 --seeds 0 1 2 --difference-weight 0.3 --added-weight 0.1

Self-test without a GPU or images (pairs, losses and gradients on a small stand-in for B11's model):
    python B_nutrition_estimation/train_b14_sequence_pairs.py --self-test --metadata <...>/dish_metadata_cafe1.csv \
        --pairs <repository>/data/splits/train_sequence_pairs.csv

Outputs in <output-root>/B14/: metrics.json, training_log.csv, dev_predictions_seed<N>.csv, pairs.csv,
checkpoints/seed<N>.pt. The test split is never read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, Sampler


def find_root():
    """The B11 workspace (script copied to B_nutrition_estimation/) or this repository."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "src/evaluate.py").exists() and (parent / "data/splits/train.csv").exists():
            return parent
    raise FileNotFoundError("Could not find a folder with src/evaluate.py and data/splits/train.csv")


ROOT = find_root()
sys.path.insert(0, str(ROOT))
from src.evaluate import TARGETS, evaluate, load_split, normalized_nutrient_mae, write_predictions

EXPECTED_PAIRS = 2312


# ---------------------------------------------------------------- labels and pairs (training dishes only)

def read_ingredients(metadata_path):
    """dish_id -> {ingredient name: grams}."""
    dishes = {}
    with open(metadata_path, encoding="utf-8") as stream:
        for row in csv.reader(stream):
            grams = {}
            for i in range(6, len(row), 7):
                grams[row[i + 1]] = grams.get(row[i + 1], 0.0) + float(row[i + 2])
            dishes[row[0]] = grams
    return dishes


def read_pairs(path, train_ids):
    """Pair list from plate_sequences.py -> (before, after) training row indices and a chain number per pair."""
    row = {d: i for i, d in enumerate(train_ids)}
    with open(path, encoding="utf-8") as stream:
        listed = list(csv.DictReader(stream))
    missing = [r for r in listed if r["before_dish_id"] not in row or r["after_dish_id"] not in row]
    if missing:
        raise ValueError(f"{len(missing)} listed pairs use dishes outside the training split")
    pairs = np.array([(row[r["before_dish_id"]], row[r["after_dish_id"]]) for r in listed], dtype=np.int64)
    chains = [r["chain"] for r in listed]
    if chains != sorted(chains):
        raise ValueError("pair list must be ordered by chain")
    return pairs, np.unique(chains, return_inverse=True)[1].astype(np.int64)


def neighbouring_pairs(ids, groups):
    """Every neighbouring pair on the same plate (development diagnostic, unchecked)."""
    order = sorted(range(len(ids)), key=lambda i: (groups[i], int(ids[i].replace("dish_", ""))))
    return np.array([(a, b) for a, b in zip(order, order[1:]) if groups[a] == groups[b]], dtype=np.int64)


def added_shares(train_ids, dishes, pairs):
    """Training ingredient list and, per pair, the shares of the added grams (zero row if under 1 g added)."""
    totals = {}
    for d in train_ids:
        for name, grams in dishes[d].items():
            totals[name] = totals.get(name, 0.0) + grams
    vocab = sorted(totals, key=lambda name: -totals[name])
    index = {name: k for k, name in enumerate(vocab)}
    grams = np.zeros((len(train_ids), len(vocab)), dtype=np.float32)
    for r, d in enumerate(train_ids):
        for name, value in dishes[d].items():
            grams[r, index[name]] += value
    added = np.clip(grams[pairs[:, 1]] - grams[pairs[:, 0]], 0, None)
    added[added.sum(axis=1) < 1.0] = 0
    return vocab, added / np.maximum(added.sum(axis=1, keepdims=True), 1e-6)


class PlateBalancedSampler(Sampler):
    """Pick plates evenly, then a random pair within the plate. Pairs must be ordered by plate."""

    def __init__(self, pair_plate, n_samples, generator):
        _, first, count = np.unique(pair_plate, return_index=True, return_counts=True)
        self.first, self.count = torch.tensor(first), torch.tensor(count)
        self.n_samples, self.generator = n_samples, generator

    def __len__(self):
        return self.n_samples

    def __iter__(self):
        plate = torch.randint(len(self.first), (self.n_samples,), generator=self.generator)
        offset = (torch.rand(self.n_samples, generator=self.generator) * self.count[plate]).long()
        return iter((self.first[plate] + offset).tolist())


class PairPhotos(Dataset):
    """Both photos of a pair, each as B11's original + crop."""

    def __init__(self, dishes_dataset, pairs):
        self.dishes, self.pairs = dishes_dataset, pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k):
        before, after = (int(i) for i in self.pairs[k])
        original_b, crop_b, _, _ = self.dishes[before]
        original_a, crop_a, _, _ = self.dishes[after]
        return original_b, crop_b, original_a, crop_a, k


# ---------------------------------------------------------------- the extra loss terms

def pair_losses(model, added_layer, fused_store, original_b, crop_b, original_a, crop_a, tune_clip,
                y_before, y_after, share):
    """Change and added-ingredient losses for one batch of pairs (both photos in one forward pass)."""
    n = len(original_b)
    with torch.autocast(device_type=original_b.device.type, dtype=torch.float16,
                        enabled=original_b.device.type == "cuda"):
        out = model(torch.cat([original_b, original_a]), torch.cat([crop_b, crop_a]), tune_clip)
    fused = fused_store["fused"].float()
    out = out.float()
    change = torch.abs((out[n:] - out[:n]) - (y_after - y_before)).mean()
    has_added = share.sum(dim=1) > 0
    added = torch.zeros((), device=out.device)
    if has_added.any():
        with torch.autocast(device_type=out.device.type, enabled=False):
            log_share = torch.log_softmax(added_layer(fused[n:] - fused[:n]), dim=1)
        added = -(share * log_share).sum(dim=1)[has_added].mean()
    return change, added


def record_fused(model):
    """Keep the input of B11's final layer (fused 128 features after dropout) without changing the model."""
    store = {}
    model.output.register_forward_pre_hook(lambda module, inputs: store.__setitem__("fused", inputs[0]))
    return store


def pair_diagnostics(y, pred, pairs, target_mean):
    b, a = pairs[:, 0], pairs[:, 1]
    true_change, pred_change = y[a] - y[b], pred[a] - pred[b]
    change_error = np.abs(pred_change - true_change).mean(axis=0) / target_mean
    return {"n_pairs": int(len(pairs)),
            "change_error_pct_of_mean": {t: round(float(100 * v), 1) for t, v in zip(TARGETS, change_error)},
            "after_predicted_lighter_pct": round(float(100 * np.mean(pred_change[:, 0] < 0)), 1),
            "after_truly_lighter_pct": round(float(100 * np.mean(true_change[:, 0] < 0)), 1)}


# ---------------------------------------------------------------- self-test (CPU, no images)

def self_test(metadata, pairs_path):
    train_ids, train_groups, y_train = load_split(ROOT / "data/splits/train.csv")
    dishes = read_ingredients(metadata)
    pairs, pair_plate = read_pairs(pairs_path, train_ids)
    vocab, share = added_shares(train_ids, dishes, pairs)
    n_added = int((share.sum(axis=1) > 0).sum())
    assert len(pairs) == EXPECTED_PAIRS, f"expected {EXPECTED_PAIRS} pairs, found {len(pairs)}"
    assert (np.diff(pair_plate) >= 0).all(), "pairs must be ordered by chain"
    assert all(train_groups[b] == train_groups[a] for b, a in pairs), "a pair crosses plate groups"
    assert all(int(train_ids[a][5:]) > int(train_ids[b][5:]) for b, a in pairs), "'after' must be later"
    sampler = PlateBalancedSampler(pair_plate, 4000, torch.Generator().manual_seed(0))
    drawn = np.array(list(sampler))
    plates_drawn = np.bincount(pair_plate[drawn], minlength=pair_plate.max() + 1)[np.unique(pair_plate)]

    # A small stand-in with the same structure as B11's model: two branches -> fused 128 -> dropout -> output.
    class StandIn(nn.Module):
        def __init__(self):
            super().__init__()
            self.original_branch = nn.Sequential(nn.Linear(12, 64), nn.ReLU())
            self.crop_branch = nn.Sequential(nn.Linear(12, 64), nn.ReLU())
            self.dropout = nn.Dropout(0.5)
            self.output = nn.Sequential(nn.Linear(128, 5), nn.Softplus())

        def forward(self, original, crop, tune_clip):
            return self.output(self.dropout(torch.cat([self.original_branch(original),
                                                       self.crop_branch(crop)], dim=1)))

    torch.manual_seed(0)
    model, added_layer = StandIn(), nn.Linear(128, len(vocab))
    store = record_fused(model)
    target_scale = torch.tensor(y_train.mean(axis=0), dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.float32) / target_scale
    photos = torch.randn(len(train_ids), 12)
    optimizer = torch.optim.AdamW([*model.parameters(), *added_layer.parameters()], lr=0.01)
    p = torch.arange(32)
    b, a = torch.tensor(pairs[:32, 0]), torch.tensor(pairs[:32, 1])
    losses = []
    for _ in range(100):
        optimizer.zero_grad()
        change, added = pair_losses(model, added_layer, store, photos[b], photos[b], photos[a], photos[a], True,
                                    y[b], y[a], torch.tensor(share)[p])
        loss = 0.3 * change + 0.1 * added
        loss.backward()
        optimizer.step()
        losses.append([change.item(), added.item()])
    assert added_layer.weight.grad is not None and model.original_branch[0].weight.grad is not None
    assert losses[-1][0] < losses[0][0] and losses[-1][1] < losses[0][1], "pair losses did not decrease"
    print(json.dumps({"self_test": "passed", "train_dishes": len(train_ids), "pairs": int(len(pairs)),
                      "pairs_file_sha256": sha256(pairs_path),
                      "pairs_with_food_added": n_added, "chains": int(len(np.unique(pair_plate))),
                      "n_ingredients": len(vocab),
                      "plate_balanced_draws_per_plate_min_max": [int(plates_drawn.min()), int(plates_drawn.max())],
                      "change_loss_first_last": [round(losses[0][0], 4), round(losses[-1][0], 4)],
                      "added_loss_first_last": [round(losses[0][1], 4), round(losses[-1][1], 4)]}, indent=2))


# ---------------------------------------------------------------- training (B11 protocol)

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True, help="data/splits/train_sequence_pairs.csv")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--clip-cache", type=Path)
    parser.add_argument("--reference-clip-cache", type=Path)
    parser.add_argument("--difference-weight", type=float, default=0.3)
    parser.add_argument("--added-weight", type=float, default=0.1)
    parser.add_argument("--pairs-per-step", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--head-lr", type=float, default=0.001)
    parser.add_argument("--clip-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    if args.self_test:
        self_test(args.metadata, args.pairs)
        return
    for name in ("image_root", "artifact_root", "output_root", "clip_cache", "reference_clip_cache"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required for training")
    if not torch.cuda.is_available():
        parser.error("B14 requires a CUDA GPU (as B11)")
    if args.warmup_epochs < 0 or args.warmup_epochs >= args.epochs:
        parser.error("warmup epochs must be >=0 and less than total epochs")

    # B11's own components, imported unchanged.
    from B_nutrition_estimation.train_input_comparison import load_feature
    from B_nutrition_estimation.train_vitb16_clip import (PairedImages, build_seeded_model, parameter_fingerprint,
                                                          predict, selected_visual_parameters)
    from torch.utils.data import DataLoader

    train_ids, train_groups, y_train = load_split(ROOT / "data/splits/train.csv")
    dev_ids, dev_groups, y_dev = load_split(ROOT / "data/splits/dev.csv")
    ids, n_train = train_ids + dev_ids, len(train_ids)
    original = load_feature(args.artifact_root / "clip_original.npz", ids, 512)
    crop = load_feature(args.artifact_root / "clip_crop.npz", ids, 512)
    original_mean, original_std = original[:n_train].mean(0), original[:n_train].std(0) + 1e-6
    crop_mean, crop_std = crop[:n_train].mean(0), crop[:n_train].std(0) + 1e-6
    target_scale_np = y_train.mean(axis=0).astype(np.float32)
    target_scale = torch.tensor(target_scale_np, device="cuda")
    y_train_scaled = y_train / target_scale_np
    y_train_gpu = torch.tensor(y_train_scaled, dtype=torch.float32, device="cuda")

    dishes = read_ingredients(args.metadata)
    pairs, pair_plate = read_pairs(args.pairs, train_ids)
    if len(pairs) != EXPECTED_PAIRS:
        raise ValueError(f"expected {EXPECTED_PAIRS} pairs, found {len(pairs)}")
    vocab, share_np = added_shares(train_ids, dishes, pairs)
    share_gpu = torch.tensor(share_np, device="cuda")
    pairs_gpu = torch.tensor(pairs, device="cuda")
    dev_pairs = neighbouring_pairs(dev_ids, dev_groups)

    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    out = args.output_root / "B14"
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["before_dish_id", "after_dish_id", "plate_group", "food_added"])
        for (b, a), has in zip(pairs, share_np.sum(axis=1) > 0):
            writer.writerow([train_ids[b], train_ids[a], train_groups[b], int(has)])
    all_logs, per_seed = [], {}
    started_all = time.perf_counter()

    for seed in args.seeds:
        clip_model, model, preprocess, head_digest = build_seeded_model(
            seed, original_mean, original_std, crop_mean, crop_std, args.clip_cache, args.reference_clip_cache)
        # Only addition to B11's model: the "added ingredients" layer, initialized from a separate seeded
        # generator inside fork_rng so the random state B11 restores after building its head is unchanged.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(20_000 + seed)
            added_layer = nn.Linear(128, len(vocab)).to("cuda")
        fused_store = record_fused(model)
        selected = selected_visual_parameters(model.visual)
        selected_names = [name for name, _ in selected]
        selected_count = sum(parameter.numel() for _, parameter in selected)
        if selected_count != 14570496:
            raise AssertionError("B11 selected visual parameter count changed")
        all_visual_before = parameter_fingerprint(model.visual.named_parameters())
        frozen_before = parameter_fingerprint((n, p) for n, p in model.visual.named_parameters() if n not in selected_names)
        text_before = parameter_fingerprint((n, p) for n, p in clip_model.named_parameters() if not n.startswith("visual."))
        selected_before = parameter_fingerprint(selected)
        optimizer = torch.optim.AdamW([
            {"params": list(model.head_parameters()) + list(added_layer.parameters()), "lr": args.head_lr},
            {"params": [parameter for _, parameter in selected], "lr": args.clip_lr},
        ], weight_decay=args.weight_decay)
        scaler = torch.amp.GradScaler("cuda")
        train_dataset = PairedImages(train_ids, y_train_scaled, args.image_root, preprocess)
        dev_dataset = PairedImages(dev_ids, y_dev / target_scale_np, args.image_root, preprocess)
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
                                  num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
        dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size * 2, num_workers=args.workers,
                                pin_memory=True, persistent_workers=args.workers > 0)
        pair_sampler = PlateBalancedSampler(pair_plate, len(train_loader) * args.pairs_per_step,
                                            torch.Generator().manual_seed(1000 + seed))
        pair_loader = DataLoader(PairPhotos(train_dataset, pairs), batch_size=args.pairs_per_step,
                                 sampler=pair_sampler, num_workers=args.workers, pin_memory=True,
                                 persistent_workers=args.workers > 0)
        best = {"score": float("inf")}
        warmup_verified = True
        started = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            tune_clip = epoch > args.warmup_epochs
            model.set_clip_trainable(tune_clip)
            model.train()
            added_layer.train()
            optimizer.zero_grad(set_to_none=True)
            sums = {"loss": 0.0, "totals": 0.0, "change": 0.0, "added": 0.0}
            for step, ((original_batch, crop_batch, labels, _), (original_b, crop_b, original_a, crop_a, k)) \
                    in enumerate(zip(train_loader, pair_loader), 1):
                original_batch = original_batch.to("cuda", non_blocking=True)
                crop_batch = crop_batch.to("cuda", non_blocking=True)
                labels = labels.to("cuda", non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(original_batch, crop_batch, tune_clip)
                totals_loss = nn.functional.l1_loss(output.float(), labels)
                k = k.to("cuda")
                change_loss, added_loss = pair_losses(
                    model, added_layer, fused_store,
                    original_b.to("cuda", non_blocking=True), crop_b.to("cuda", non_blocking=True),
                    original_a.to("cuda", non_blocking=True), crop_a.to("cuda", non_blocking=True), tune_clip,
                    y_train_gpu[pairs_gpu[k, 0]], y_train_gpu[pairs_gpu[k, 1]], share_gpu[k])
                loss = totals_loss + args.difference_weight * change_loss + args.added_weight * added_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss / args.accumulation_steps).backward()
                if step % args.accumulation_steps == 0 or step == len(train_loader):
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                n = len(labels)
                sums["loss"] += loss.item() * n
                sums["totals"] += totals_loss.item() * n
                sums["change"] += change_loss.item() * n
                sums["added"] += added_loss.item() * n
            if epoch == args.warmup_epochs:
                warmup_verified = parameter_fingerprint(model.visual.named_parameters()) == all_visual_before
                if not warmup_verified:
                    raise AssertionError("Visual parameters changed during head-only warmup")
            dev_prediction = predict(model, dev_loader, "cuda", target_scale, tune_clip)
            score = normalized_nutrient_mae(y_dev, dev_prediction, target_scale_np)
            if not np.isfinite(dev_prediction).all() or (dev_prediction < 0).any():
                raise ValueError("Invalid development prediction")
            row = {"seed": seed, "epoch": epoch, "phase": "partial_clip" if tune_clip else "head_warmup",
                   "train_loss": round(sums["loss"] / n_train, 6),
                   "train_totals_loss": round(sums["totals"] / n_train, 6),
                   "train_change_loss": round(sums["change"] / n_train, 6),
                   "train_added_cross_entropy": round(sums["added"] / n_train, 6),
                   "epoch_seconds": round(time.perf_counter() - epoch_started, 3),
                   "dev_normalized_nutrient_mae": round(score, 6)}
            all_logs.append(row)
            with (out / "training_log.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(all_logs[0]))
                writer.writeheader(); writer.writerows(all_logs)
            print(f"B14 seed {seed} epoch {epoch}/{args.epochs}: {score:.4f}", flush=True)
            if score < best["score"]:
                best = {"score": score, "epoch": epoch, "prediction": dev_prediction.copy(),
                        "head_state": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                                       if not name.startswith("visual.")},
                        "added_state": {name: value.detach().cpu().clone()
                                        for name, value in added_layer.state_dict().items()},
                        "visual_state": {name: parameter.detach().cpu().clone() for name, parameter in selected}}
        frozen_after = parameter_fingerprint((n, p) for n, p in model.visual.named_parameters() if n not in selected_names)
        text_after = parameter_fingerprint((n, p) for n, p in clip_model.named_parameters() if not n.startswith("visual."))
        selected_after = parameter_fingerprint(selected)
        if frozen_before != frozen_after or text_before != text_after:
            raise AssertionError("Frozen visual/text parameters changed")
        if args.epochs > args.warmup_epochs and selected_before == selected_after:
            raise AssertionError("Selected visual parameters did not update")
        torch.save({"condition": "B14", "selected_visual_state": best["visual_state"],
                    "non_visual_state": best["head_state"], "added_layer_state": best["added_state"],
                    "target_scale": target_scale.cpu(), "targets": TARGETS, "ingredients": vocab,
                    "settings": settings, "seed": seed, "best_epoch": best["epoch"]},
                   out / "checkpoints" / f"seed{seed}.pt")
        write_predictions(out / f"dev_predictions_seed{seed}.csv", dev_ids, dev_groups, y_dev, best["prediction"])
        checkpoint = torch.load(out / "checkpoints" / f"seed{seed}.pt", map_location="cpu", weights_only=False)
        state = model.state_dict()
        state.update(checkpoint["non_visual_state"])
        state.update({"visual." + key: value for key, value in checkpoint["selected_visual_state"].items()})
        model.load_state_dict(state, strict=True)
        restored = predict(model, dev_loader, "cuda", target_scale, best["epoch"] > args.warmup_epochs)
        np.testing.assert_allclose(restored, best["prediction"], rtol=1e-5, atol=1e-4)
        per_seed[str(seed)] = {"checkpoint_reload_verified": True, "best_epoch": best["epoch"],
                               "seconds": time.perf_counter() - started,
                               "dev": evaluate(y_dev, best["prediction"], dev_groups, target_scale_np),
                               "dev_pairs": pair_diagnostics(y_dev, best["prediction"], dev_pairs, target_scale_np),
                               "initial_branch_sha256_B6_recipe": head_digest,
                               "parameter_checks": {"head_only_warmup_verified": warmup_verified,
                                                    "frozen_visual_unchanged": frozen_before == frozen_after,
                                                    "text_tower_unchanged": text_before == text_after,
                                                    "selected_visual_updated": selected_before != selected_after}}
        del model, clip_model, added_layer, optimizer, scaler, train_loader, dev_loader, pair_loader, selected
        torch.cuda.empty_cache()

    scores = np.array([entry["dev"]["normalized_nutrient_mae"] for entry in per_seed.values()])
    metrics = {"status": "completed", "condition": "B14", "changed_from": "B11 (extra pair losses only)",
               "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "script_sha256": sha256(Path(__file__)), "model": "ViT-B-16", "pretrained": "openai",
               "settings": settings, "n_train": n_train, "n_dev": len(dev_ids), "target_order": TARGETS,
               "train_mean": {t: float(v) for t, v in zip(TARGETS, target_scale_np)},
               "n_train_pairs": int(len(pairs)), "n_train_pairs_food_added": int((share_np.sum(axis=1) > 0).sum()),
               "n_dev_pairs": int(len(dev_pairs)), "n_ingredients": len(vocab),
               "parameter_counts": {"selected_visual": selected_count},
               "inputs_sha256": {"original": sha256(args.artifact_root / "clip_original.npz"),
                                 "crop": sha256(args.artifact_root / "clip_crop.npz"),
                                 "metadata": sha256(args.metadata), "pairs": sha256(args.pairs)},
               "environment": {"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "platform": platform.platform(),
                               "cuda_device": torch.cuda.get_device_name(0)},
               "per_seed": per_seed,
               "summary": {"normalized_nutrient_mae_mean": float(scores.mean()),
                           "normalized_nutrient_mae_std": float(scores.std(ddof=1)) if len(scores) > 1 else None,
                           "after_predicted_lighter_pct_mean": float(np.mean(
                               [s["dev_pairs"]["after_predicted_lighter_pct"] for s in per_seed.values()])),
                           "seconds": time.perf_counter() - started_all}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
