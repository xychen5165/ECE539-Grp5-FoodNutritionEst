"""Train B15-B17 (experiment 021): B11 (013) with depth numbers, alone and with the ingredient answer or pairs.

Variants (everything else is B11 unchanged: inputs, CLIP ViT-B/16 with blocks 10-11 + post-LN + projection trainable
after 3 head-only epochs, the two 512 -> 64 branches with B6-recipe initialization, dropout 0.5, AdamW, learning
rates, batch 8 x 4 accumulation, mixed precision, 30 epochs, seeds, best development epoch):

    B15  + depth: 16 height and volume numbers per photo (experiment 020, file train_dev_depth_features.csv),
           standardized with training statistics, pass through a small branch (16 -> 32, ReLU) and are joined to
           B11's two 64-number branches; final layer 160 -> 5 totals (Softplus).
    B16  B15 + the ingredient answer of experiments 016/017: final layer 160 -> total mass and the share of each
           training ingredient (softmax); nutrients = grams x per-gram table from training dishes;
           loss + 0.1 x cross-entropy of the shares.
    B17  B15 + the before -> after pair training of experiment 018 (pair file train_sequence_pairs.csv,
           8 pairs per step, chains sampled evenly; loss + 0.3 x change + 0.1 x added ingredients).

The new layers are initialized from separate seeded generators (inside fork_rng), so B11's own random state is not
disturbed. The depth numbers of one training dish with an empty depth file are set to the training median.

After training, each seed's best model writes features_seed<N>.npz: for every training and development dish the
160 numbers entering the final layer, the prediction and (B16) the predicted grams per ingredient. These are used
on a laptop for the similar-dish lookup (experiment 019) and the ingredient + lookup combination.

Where to run: inside the restored B11 workspace, with this file copied to <workspace>/B_nutrition_estimation/.
Requires a CUDA GPU, like B11.

Usage:
    python -u -B B_nutrition_estimation/train_b15_depth.py --variant B15 \
        --image-root <B11 input root> --artifact-root <B11 features root> \
        --clip-cache <B/16 cache> --reference-clip-cache <B/32 cache> \
        --metadata <nutrition5k>/metadata/dish_metadata_cafe1.csv \
        --depth <repository>/data/splits/train_dev_depth_features.csv \
        --pairs <repository>/data/splits/train_sequence_pairs.csv \
        --output-root <fresh output folder> --batch-size 8 --accumulation-steps 4 \
        --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 \
        --epochs 30 --warmup-epochs 3 --seeds 0 1 2

Self-test without a GPU or images (all three variants on a small stand-in for B11's model):
    python B_nutrition_estimation/train_b15_depth.py --self-test --metadata <...> --depth <...> --pairs <...>

Outputs in <output-root>/<variant>/: metrics.json, training_log.csv, dev_predictions_seed<N>.csv,
features_seed<N>.npz, checkpoints/seed<N>.pt. The test split is never read (its depth numbers are not in the file).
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
    for parent in Path(__file__).resolve().parents:
        if (parent / "src/evaluate.py").exists() and (parent / "data/splits/train.csv").exists():
            return parent
    raise FileNotFoundError("Could not find a folder with src/evaluate.py and data/splits/train.csv")


ROOT = find_root()
sys.path.insert(0, str(ROOT))
from src.evaluate import TARGETS, evaluate, load_split, normalized_nutrient_mae, write_predictions

EXPECTED_DEPTH_SHA256 = "5cfce1a9d156e9211701536e7e266a0c48adc76c5da55f0ce90c0c299762fa05"
EXPECTED_PAIRS = 2312
DEPTH_HIDDEN = 32
FUSED = 128 + DEPTH_HIDDEN


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- inputs from files (training statistics only)

def read_depth(path, train_ids, dev_ids):
    with open(path, encoding="utf-8") as stream:
        reader = csv.reader(stream)
        names = next(reader)[1:]
        rows = {r[0]: [float(v) if v != "" else np.nan for v in r[1:]] for r in reader}
    missing = [d for d in train_ids + dev_ids if d not in rows]
    if missing:
        raise ValueError(f"{len(missing)} dishes have no depth row")
    train = np.array([rows[d] for d in train_ids])
    dev = np.array([rows[d] for d in dev_ids])
    median = np.nanmedian(train, axis=0)
    train, dev = np.where(np.isnan(train), median, train), np.where(np.isnan(dev), median, dev)
    mu, sd = train.mean(axis=0), train.std(axis=0) + 1e-6
    return ((train - mu) / sd).astype(np.float32), ((dev - mu) / sd).astype(np.float32), names


def read_ingredients(metadata_path):
    """dish_id -> list of (ingredient name, grams, kcal, protein, carbohydrate, fat)."""
    dishes = {}
    with open(metadata_path, encoding="utf-8") as stream:
        for row in csv.reader(stream):
            items = []
            for i in range(6, len(row), 7):
                grams, kcal, fat, carb, prot = (float(x) for x in row[i + 2:i + 7])
                items.append((row[i + 1], grams, kcal, prot, carb, fat))
            dishes[row[0]] = items
    return dishes


def ingredient_table(train_ids, dishes):
    """Ingredient list and per-gram table (energy, protein, carbohydrate, fat) from training dishes only."""
    totals = {}
    for d in train_ids:
        for name, *values in dishes[d]:
            totals[name] = totals.get(name, np.zeros(5)) + values
    vocab = sorted(totals, key=lambda n: -totals[n][0])
    per_gram = np.array([totals[n][1:] / max(totals[n][0], 1e-9) for n in vocab], dtype=np.float32)
    return vocab, per_gram


def gram_matrix(ids, dishes, vocab):
    index = {n: k for k, n in enumerate(vocab)}
    grams = np.zeros((len(ids), len(vocab)), dtype=np.float32)
    for r, d in enumerate(ids):
        for name, g, *_ in dishes[d]:
            if name in index:
                grams[r, index[name]] += g
    return grams


def read_pairs(path, train_ids):
    row = {d: i for i, d in enumerate(train_ids)}
    with open(path, encoding="utf-8") as stream:
        listed = list(csv.DictReader(stream))
    pairs = np.array([(row[r["before_dish_id"]], row[r["after_dish_id"]]) for r in listed], dtype=np.int64)
    chains = [r["chain"] for r in listed]
    if chains != sorted(chains):
        raise ValueError("pair list must be ordered by chain")
    return pairs, np.unique(chains, return_inverse=True)[1].astype(np.int64)


class PlateBalancedSampler(Sampler):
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
    def __init__(self, dishes_dataset, pairs):
        self.dishes, self.pairs = dishes_dataset, pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k):
        before, after = (int(i) for i in self.pairs[k])
        original_b, crop_b, _, _ = self.dishes[before]
        original_a, crop_a, _, _ = self.dishes[after]
        return original_b, crop_b, original_a, crop_a, k


# ---------------------------------------------------------------- model: B11 + depth branch (+ ingredient answer)

class CompositionOutput(nn.Module):
    """FUSED -> total mass and ingredient shares -> five totals divided by the training means (as in 017)."""

    def __init__(self, n_in, per_gram, target_scale):
        super().__init__()
        self.mass = nn.Sequential(nn.Linear(n_in, 1), nn.Softplus())
        self.share_logits = nn.Linear(n_in, len(per_gram))
        self.register_buffer("per_gram", torch.as_tensor(per_gram, dtype=torch.float32))
        self.register_buffer("target_scale", torch.as_tensor(target_scale, dtype=torch.float32))
        self.last_log_share = self.last_grams = None

    def forward(self, fused):
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused = fused.float()
            mass = self.mass(fused) * self.target_scale[0]
            log_share = torch.log_softmax(self.share_logits(fused), dim=1)
            grams = mass * log_share.exp()
            self.last_log_share, self.last_grams = log_share, grams
            return torch.cat([mass, grams @ self.per_gram], dim=1) / self.target_scale


class DepthModel(nn.Module):
    """B11's encoder and branches, unchanged, plus a depth branch; B11's own final layer is not used."""

    def __init__(self, b11, n_depth, seed, composition=None, n_added=0):
        super().__init__()
        self.b11 = b11
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
            torch.manual_seed(30_000 + seed)
            self.depth_branch = nn.Sequential(nn.Linear(n_depth, DEPTH_HIDDEN), nn.ReLU())
            self.head = (CompositionOutput(FUSED, *composition) if composition is not None
                         else nn.Sequential(nn.Linear(FUSED, 5), nn.Softplus()))
            self.added = nn.Linear(FUSED, n_added) if n_added else None
        self.last_fused = None

    def trained_head_parameters(self):
        for module in (self.b11.original_branch, self.b11.crop_branch, self.depth_branch, self.head, self.added):
            if module is not None:
                yield from module.parameters()

    def forward(self, original, crop, depth, tune_clip):
        b = self.b11
        if tune_clip:
            original_feature, crop_feature = b.visual(original), b.visual(crop)
        else:
            with torch.no_grad():
                original_feature, crop_feature = b.visual(original), b.visual(crop)
        original_z = (original_feature.float() - b.original_mean) / b.original_std
        crop_z = (crop_feature.float() - b.crop_mean) / b.crop_std
        fused = torch.cat([b.original_branch(original_z), b.crop_branch(crop_z), self.depth_branch(depth)], dim=1)
        fused = b.dropout(fused)
        self.last_fused = fused
        return self.head(fused)


def share_cross_entropy(log_share, true_grams):
    true_share = true_grams / true_grams.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return -(true_share * log_share).sum(dim=1).mean()


def pair_losses(model, original_b, crop_b, original_a, crop_a, depth_b, depth_a, tune_clip, y_b, y_a, share):
    n = len(original_b)
    with torch.autocast(device_type=original_b.device.type, dtype=torch.float16,
                        enabled=original_b.device.type == "cuda"):
        out = model(torch.cat([original_b, original_a]), torch.cat([crop_b, crop_a]),
                    torch.cat([depth_b, depth_a]), tune_clip)
    out, fused = out.float(), model.last_fused.float()
    change = torch.abs((out[n:] - out[:n]) - (y_a - y_b)).mean()
    has_added = share.sum(dim=1) > 0
    added = torch.zeros((), device=out.device)
    if has_added.any():
        with torch.autocast(device_type=out.device.type, enabled=False):
            log_share = torch.log_softmax(model.added(fused[n:] - fused[:n]), dim=1)
        added = -(share * log_share).sum(dim=1)[has_added].mean()
    return change, added


def run_model(model, loader, depth, device, tune_clip):
    """Predictions (grams/kcal, before scaling back), fused features and grams for a loader in file order."""
    model.eval()
    n = len(loader.dataset)
    outputs = np.empty((n, 5), dtype=np.float32)
    fused = np.empty((n, FUSED), dtype=np.float32)
    grams = None
    with torch.inference_mode():
        for original, crop, _, index in loader:
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                out = model(original.to(device), crop.to(device), depth[index].to(device), tune_clip)
            rows = index.numpy()
            outputs[rows] = out.float().clamp(min=0).cpu().numpy()
            fused[rows] = model.last_fused.float().cpu().numpy()
            if isinstance(model.head, CompositionOutput):
                if grams is None:
                    grams = np.empty((n, model.head.per_gram.shape[0]), dtype=np.float32)
                grams[rows] = model.head.last_grams.float().cpu().numpy()
    return outputs, fused, grams


# ---------------------------------------------------------------- self-test (CPU, no images)

def self_test(args):
    train_ids, train_groups, y_train = load_split(ROOT / "data/splits/train.csv")
    dev_ids, _, _ = load_split(ROOT / "data/splits/dev.csv")
    depth_train, depth_dev, names = read_depth(args.depth, train_ids, dev_ids)
    assert sha256(args.depth) == EXPECTED_DEPTH_SHA256, "depth file differs from the one in the plan"
    assert depth_train.shape == (len(train_ids), 16) and np.isfinite(depth_train).all() and np.isfinite(depth_dev).all()
    dishes = read_ingredients(args.metadata)
    vocab, per_gram = ingredient_table(train_ids, dishes)
    g_train = gram_matrix(train_ids, dishes, vocab)
    pairs, pair_plate = read_pairs(args.pairs, train_ids)
    assert len(pairs) == EXPECTED_PAIRS
    target_scale = y_train.mean(axis=0).astype(np.float32)

    class StandInB11(nn.Module):  # same attributes and order of operations as B11Model, tiny "visual"
        def __init__(self):
            super().__init__()
            self.visual = nn.Linear(12, 512)
            self.original_branch = nn.Sequential(nn.Linear(512, 64), nn.ReLU())
            self.crop_branch = nn.Sequential(nn.Linear(512, 64), nn.ReLU())
            self.dropout = nn.Dropout(0.5)
            self.output = nn.Sequential(nn.Linear(128, 5), nn.Softplus())
            for name in ("original_mean", "crop_mean"):
                self.register_buffer(name, torch.zeros(512))
            for name in ("original_std", "crop_std"):
                self.register_buffer(name, torch.ones(512))

    report = {"depth_numbers": len(names), "depth_sha256_ok": True, "pairs": int(len(pairs)),
              "n_ingredients": len(vocab)}
    torch.manual_seed(0)
    photos = torch.randn(len(train_ids), 12)
    y = torch.tensor(y_train / target_scale, dtype=torch.float32)
    depth = torch.tensor(depth_train)
    share = np.clip(g_train[pairs[:, 1]] - g_train[pairs[:, 0]], 0, None)
    share = torch.tensor(share / np.maximum(share.sum(axis=1, keepdims=True), 1e-6))
    for variant in ("B15", "B16", "B17"):
        model = DepthModel(StandInB11(), 16, seed=0,
                           composition=(per_gram, target_scale) if variant == "B16" else None,
                           n_added=len(vocab) if variant == "B17" else 0)
        optimizer = torch.optim.AdamW([*model.trained_head_parameters(), *model.b11.visual.parameters()], lr=0.01)
        idx, p = torch.arange(32), torch.arange(16)
        b, a = torch.tensor(pairs[:16, 0]), torch.tensor(pairs[:16, 1])
        losses = []
        for _ in range(60):
            optimizer.zero_grad()
            out = model(photos[idx], photos[idx], depth[idx], True)
            loss = nn.functional.l1_loss(out, y[idx])
            if variant == "B16":
                loss = loss + 0.1 * share_cross_entropy(model.head.last_log_share, torch.tensor(g_train[:32]))
            if variant == "B17":
                change, added = pair_losses(model, photos[b], photos[b], photos[a], photos[a], depth[b], depth[a],
                                            True, y[b], y[a], share[p])
                loss = loss + 0.3 * change + 0.1 * added
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        assert out.shape == (32, 5) and torch.isfinite(out).all() and (out >= 0).all()
        assert model.depth_branch[0].weight.grad is not None and model.depth_branch[0].weight.grad.abs().sum() > 0
        assert model.b11.output[0].weight.grad is None, "B11's unused final layer must not train"
        if variant == "B16":
            assert torch.allclose(model.head.last_log_share.exp().sum(1), torch.ones(32), atol=1e-5)
        if variant == "B17":
            assert model.added.weight.grad is not None
        assert losses[-1] < losses[0], f"{variant}: loss did not decrease"
        report[variant] = {"loss_first_last": [round(losses[0], 4), round(losses[-1], 4)],
                           "fused_size": int(model.last_fused.shape[1])}
    print(json.dumps({"self_test": "passed", **report}, indent=2))


# ---------------------------------------------------------------- training (B11 protocol)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=["B15", "B16", "B17"])
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--clip-cache", type=Path)
    parser.add_argument("--reference-clip-cache", type=Path)
    parser.add_argument("--ingredient-weight", type=float, default=0.1)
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
        self_test(args)
        return
    for name in ("variant", "image_root", "artifact_root", "output_root", "clip_cache", "reference_clip_cache"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required for training")
    if not torch.cuda.is_available():
        parser.error("requires a CUDA GPU (as B11)")
    if sha256(args.depth) != EXPECTED_DEPTH_SHA256:
        parser.error("depth file differs from the one in the plan (SHA-256 mismatch)")

    from B_nutrition_estimation.train_input_comparison import load_feature
    from B_nutrition_estimation.train_vitb16_clip import (PairedImages, build_seeded_model, parameter_fingerprint,
                                                          selected_visual_parameters)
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
    depth_train_np, depth_dev_np, depth_names = read_depth(args.depth, train_ids, dev_ids)
    depth_train, depth_dev = torch.tensor(depth_train_np), torch.tensor(depth_dev_np)
    depth_train_gpu = depth_train.to("cuda")

    dishes = read_ingredients(args.metadata)
    vocab, per_gram = ingredient_table(train_ids, dishes)
    g_train = torch.tensor(gram_matrix(train_ids, dishes, vocab), device="cuda")
    if args.variant == "B17":
        pairs, pair_plate = read_pairs(args.pairs, train_ids)
        if len(pairs) != EXPECTED_PAIRS:
            raise ValueError(f"expected {EXPECTED_PAIRS} pairs, found {len(pairs)}")
        added = np.clip(g_train.cpu().numpy()[pairs[:, 1]] - g_train.cpu().numpy()[pairs[:, 0]], 0, None)
        added[added.sum(axis=1) < 1.0] = 0
        share_gpu = torch.tensor(added / np.maximum(added.sum(axis=1, keepdims=True), 1e-6), device="cuda")
        pairs_gpu = torch.tensor(pairs, device="cuda")

    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    out = args.output_root / args.variant
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    all_logs, per_seed = [], {}
    started_all = time.perf_counter()

    for seed in args.seeds:
        clip_model, b11, preprocess, head_digest = build_seeded_model(
            seed, original_mean, original_std, crop_mean, crop_std, args.clip_cache, args.reference_clip_cache)
        model = DepthModel(b11, len(depth_names), seed,
                           composition=(per_gram, target_scale_np) if args.variant == "B16" else None,
                           n_added=len(vocab) if args.variant == "B17" else 0).to("cuda")
        selected = selected_visual_parameters(b11.visual)
        selected_names = [name for name, _ in selected]
        selected_count = sum(parameter.numel() for _, parameter in selected)
        if selected_count != 14570496:
            raise AssertionError("B11 selected visual parameter count changed")
        all_visual_before = parameter_fingerprint(b11.visual.named_parameters())
        frozen_before = parameter_fingerprint((n, p) for n, p in b11.visual.named_parameters() if n not in selected_names)
        text_before = parameter_fingerprint((n, p) for n, p in clip_model.named_parameters() if not n.startswith("visual."))
        selected_before = parameter_fingerprint(selected)
        head_parameters = list(model.trained_head_parameters())
        optimizer = torch.optim.AdamW([
            {"params": head_parameters, "lr": args.head_lr},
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
        export_train_loader = DataLoader(train_dataset, batch_size=args.batch_size * 2, shuffle=False,
                                         num_workers=args.workers, pin_memory=True)
        if args.variant == "B17":
            pair_loader = DataLoader(PairPhotos(train_dataset, pairs), batch_size=args.pairs_per_step,
                                     sampler=PlateBalancedSampler(pair_plate, len(train_loader) * args.pairs_per_step,
                                                                  torch.Generator().manual_seed(1000 + seed)),
                                     num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
        best = {"score": float("inf")}
        warmup_verified = True
        started = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            tune_clip = epoch > args.warmup_epochs
            b11.set_clip_trainable(tune_clip)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            sums = {"loss": 0.0, "totals": 0.0, "extra": 0.0}
            pair_iter = iter(pair_loader) if args.variant == "B17" else None
            for step, (original_batch, crop_batch, labels, index) in enumerate(train_loader, 1):
                original_batch = original_batch.to("cuda", non_blocking=True)
                crop_batch = crop_batch.to("cuda", non_blocking=True)
                labels = labels.to("cuda", non_blocking=True)
                index_gpu = index.to("cuda")
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(original_batch, crop_batch, depth_train_gpu[index_gpu], tune_clip)
                totals_loss = nn.functional.l1_loss(output.float(), labels)
                extra = torch.zeros((), device="cuda")
                if args.variant == "B16":
                    extra = args.ingredient_weight * share_cross_entropy(model.head.last_log_share, g_train[index_gpu])
                elif args.variant == "B17":
                    original_b, crop_b, original_a, crop_a, k = next(pair_iter)
                    k = k.to("cuda")
                    b_rows, a_rows = pairs_gpu[k, 0], pairs_gpu[k, 1]
                    change, added_loss = pair_losses(
                        model, original_b.to("cuda", non_blocking=True), crop_b.to("cuda", non_blocking=True),
                        original_a.to("cuda", non_blocking=True), crop_a.to("cuda", non_blocking=True),
                        depth_train_gpu[b_rows], depth_train_gpu[a_rows], tune_clip,
                        y_train_gpu[b_rows], y_train_gpu[a_rows], share_gpu[k])
                    extra = args.difference_weight * change + args.added_weight * added_loss
                loss = totals_loss + extra
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss / args.accumulation_steps).backward()
                if step % args.accumulation_steps == 0 or step == len(train_loader):
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                n = len(labels)
                sums["loss"] += loss.item() * n
                sums["totals"] += totals_loss.item() * n
                sums["extra"] += extra.item() * n
            if epoch == args.warmup_epochs:
                warmup_verified = parameter_fingerprint(b11.visual.named_parameters()) == all_visual_before
                if not warmup_verified:
                    raise AssertionError("Visual parameters changed during head-only warmup")
            dev_out, _, _ = run_model(model, dev_loader, depth_dev, "cuda", tune_clip)
            dev_prediction = dev_out * target_scale_np
            score = normalized_nutrient_mae(y_dev, dev_prediction, target_scale_np)
            if not np.isfinite(dev_prediction).all():
                raise ValueError("Invalid development prediction")
            row = {"seed": seed, "epoch": epoch, "phase": "partial_clip" if tune_clip else "head_warmup",
                   "train_loss": round(sums["loss"] / n_train, 6), "train_totals_loss": round(sums["totals"] / n_train, 6),
                   "train_extra_loss": round(sums["extra"] / n_train, 6),
                   "epoch_seconds": round(time.perf_counter() - epoch_started, 3),
                   "dev_normalized_nutrient_mae": round(score, 6)}
            all_logs.append(row)
            with (out / "training_log.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(all_logs[0]))
                writer.writeheader(); writer.writerows(all_logs)
            print(f"{args.variant} seed {seed} epoch {epoch}/{args.epochs}: {score:.4f}", flush=True)
            if score < best["score"]:
                best = {"score": score, "epoch": epoch, "prediction": dev_prediction.copy(),
                        "non_visual_state": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                                             if not name.startswith("b11.visual.")},
                        "visual_state": {name: parameter.detach().cpu().clone() for name, parameter in selected}}
        frozen_after = parameter_fingerprint((n, p) for n, p in b11.visual.named_parameters() if n not in selected_names)
        text_after = parameter_fingerprint((n, p) for n, p in clip_model.named_parameters() if not n.startswith("visual."))
        selected_after = parameter_fingerprint(selected)
        if frozen_before != frozen_after or text_before != text_after:
            raise AssertionError("Frozen visual/text parameters changed")
        if args.epochs > args.warmup_epochs and selected_before == selected_after:
            raise AssertionError("Selected visual parameters did not update")
        torch.save({"condition": args.variant, "selected_visual_state": best["visual_state"],
                    "non_visual_state": best["non_visual_state"], "target_scale": target_scale.cpu(),
                    "targets": TARGETS, "depth_names": depth_names, "ingredients": vocab, "settings": settings,
                    "seed": seed, "best_epoch": best["epoch"]}, out / "checkpoints" / f"seed{seed}.pt")
        write_predictions(out / f"dev_predictions_seed{seed}.csv", dev_ids, dev_groups, y_dev, best["prediction"])
        checkpoint = torch.load(out / "checkpoints" / f"seed{seed}.pt", map_location="cpu", weights_only=False)
        state = model.state_dict()
        state.update(checkpoint["non_visual_state"])
        state.update({"b11.visual." + key: value for key, value in checkpoint["selected_visual_state"].items()})
        model.load_state_dict(state, strict=True)
        best_tuned = best["epoch"] > args.warmup_epochs
        restored, dev_fused, dev_grams = run_model(model, dev_loader, depth_dev, "cuda", best_tuned)
        np.testing.assert_allclose(restored * target_scale_np, best["prediction"], rtol=1e-5, atol=1e-4)
        train_out, train_fused, train_grams = run_model(model, export_train_loader, depth_train, "cuda", best_tuned)
        export = {"dish_ids": np.array(ids), "split": np.array(["train"] * n_train + ["dev"] * len(dev_ids)),
                  "fused": np.concatenate([train_fused, dev_fused]),
                  "prediction": np.concatenate([train_out, restored]) * target_scale_np}
        if dev_grams is not None:
            export["grams"] = np.concatenate([train_grams, dev_grams]).astype(np.float16)
            export["ingredients"] = np.array(vocab)
        np.savez_compressed(out / f"features_seed{seed}.npz", **export)
        per_seed[str(seed)] = {"checkpoint_reload_verified": True, "best_epoch": best["epoch"],
                               "seconds": time.perf_counter() - started,
                               "dev": evaluate(y_dev, best["prediction"], dev_groups, target_scale_np),
                               "initial_branch_sha256_B6_recipe": head_digest,
                               "parameter_checks": {"head_only_warmup_verified": warmup_verified,
                                                    "frozen_visual_unchanged": frozen_before == frozen_after,
                                                    "text_tower_unchanged": text_before == text_after,
                                                    "selected_visual_updated": selected_before != selected_after}}
        del model, b11, clip_model, optimizer, scaler, train_loader, dev_loader, export_train_loader, selected
        torch.cuda.empty_cache()

    scores = np.array([entry["dev"]["normalized_nutrient_mae"] for entry in per_seed.values()])
    metrics = {"status": "completed", "condition": args.variant,
               "changed_from": {"B15": "B11 + depth branch", "B16": "B11 + depth + ingredient answer",
                                "B17": "B11 + depth + before/after pairs"}[args.variant],
               "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "script_sha256": sha256(Path(__file__)), "model": "ViT-B-16", "pretrained": "openai",
               "settings": settings, "n_train": n_train, "n_dev": len(dev_ids), "target_order": TARGETS,
               "train_mean": {t: float(v) for t, v in zip(TARGETS, target_scale_np)},
               "depth_names": depth_names, "n_ingredients": len(vocab),
               "parameter_counts": {"selected_visual": selected_count, "head": sum(p.numel() for p in head_parameters)},
               "inputs_sha256": {"original": sha256(args.artifact_root / "clip_original.npz"),
                                 "crop": sha256(args.artifact_root / "clip_crop.npz"),
                                 "metadata": sha256(args.metadata), "depth": sha256(args.depth),
                                 "pairs": sha256(args.pairs)},
               "environment": {"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "platform": platform.platform(),
                               "cuda_device": torch.cuda.get_device_name(0)},
               "per_seed": per_seed,
               "summary": {"normalized_nutrient_mae_mean": float(scores.mean()),
                           "normalized_nutrient_mae_std": float(scores.std(ddof=1)) if len(scores) > 1 else None,
                           "seconds": time.perf_counter() - started_all}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
