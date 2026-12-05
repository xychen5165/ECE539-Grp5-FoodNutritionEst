"""Train B18-B19 (experiment 024): B11 (013) and B15 (021, + depth) with the list of foods on the plate.

Pilot: experiment 023 (frozen CLIP ViT-B/32). There, knowing the visible foods on the plate (the user taps them,
without amounts) lowered the error from 0.338 to 0.290; the model judges amounts and hidden ingredients itself.
This runs the same on B11's adapted ViT-B/16 (everything else is B11 unchanged: inputs, CLIP ViT-B/16 with blocks
10-11 + post-LN + projection trainable after 3 head-only epochs, the two 512 -> 64 branches with B6-recipe
initialization, dropout 0.5, AdamW, learning rates, batch 8 x 4 accumulation, mixed precision, 30 epochs, seeds,
best development epoch):

    B18  B11 + food list: final layer 128 -> total mass and the share of each training ingredient, shares only over
           the plate's list (softmax over the list); nutrients = grams x per-gram table from training dishes;
           loss + 0.1 x cross-entropy of the shares (as 016/017/B16).
    B19  B15 (B11 + 021's 16 depth numbers through a 16 -> 32 branch) + the same food list; final layer 160 -> ...

List used for training and the main score ("tapped"): the dish's visible ingredients (what a user can tap) plus every
hidden-type ingredient (names containing oil, salt, pepper, vinegar, water, sugar, spice, seasoning, butter, garlic)
on every plate, so the model must judge whether and how much of them there is (023's C5).

Food guess: a separate output (one yes/no per ingredient, binary cross-entropy, weight 1) learns which visible
ingredients are on the plate from a detached copy of the same 128/160 numbers, so it cannot change the main model.

Scores written for every seed at its best epoch (lists fixed in advance; menus drawn once with seed 0):
    <variant>                 tapped list (main; best epoch chosen on this)
    <variant>-auto            fully automatic: guessed visible foods (on the day's 65-item menu, probability >= 0.3,
                              at least the most likely one) + hidden-type ingredients
    <variant>-auto-adds       the model proposes, the user adds the visible foods it missed (wrong guesses stay)
    <variant>-menu65          the 65-item menu only (the dish's ingredients plus common others), no tapping
    <variant>-all             no list (all ingredients)

Where to run: inside the restored B11 workspace, with this file copied to <workspace>/B_nutrition_estimation/.
Requires a CUDA GPU, like B11.

Usage:
    python -u -B B_nutrition_estimation/train_b18_tapped.py --variant B18 \
        --image-root <B11 input root> --artifact-root <B11 features root> \
        --clip-cache <B/16 cache> --reference-clip-cache <B/32 cache> \
        --metadata <nutrition5k>/metadata/dish_metadata_cafe1.csv \
        --depth <repository>/data/splits/train_dev_depth_features.csv \
        --output-root <fresh output folder> --batch-size 8 --accumulation-steps 4 \
        --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 \
        --epochs 30 --warmup-epochs 3 --seeds 0 1 2

Self-test without a GPU or images (both variants on a small stand-in for B11's model):
    python B_nutrition_estimation/train_b18_tapped.py --self-test --metadata <...> --depth <...>

Outputs in <output-root>/<variant>[-<list>]/: metrics.json, dev_predictions_seed<N>.csv; in <variant>/ also
training_log.csv, features_seed<N>.npz and checkpoints/seed<N>.pt. The test split is never read.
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


def find_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "src/evaluate.py").exists() and (parent / "data/splits/train.csv").exists():
            return parent
    raise FileNotFoundError("Could not find a folder with src/evaluate.py and data/splits/train.csv")


ROOT = find_root()
sys.path.insert(0, str(ROOT))
from src.evaluate import TARGETS, evaluate, load_split, normalized_nutrient_mae, write_predictions

EXPECTED_DEPTH_SHA256 = "5cfce1a9d156e9211701536e7e266a0c48adc76c5da55f0ce90c0c299762fa05"
DEPTH_HIDDEN = 32
HIDDEN_WORDS = ("oil", "salt", "pepper", "vinegar", "water", "sugar", "spice", "seasoning", "butter", "garlic")
MENU_SIZE, AUTO_THRESHOLD = 65, 0.3
SHARE_WEIGHT, PRESENCE_WEIGHT = 0.1, 1.0
LISTS = ("tapped", "auto", "auto-adds", "menu65", "all")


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


def hidden_mask(vocab):
    return np.array([any(w in n.lower() for w in HIDDEN_WORDS) for n in vocab])


def tapped_lists(grams, hidden):
    """Visible own ingredients + every hidden-type ingredient; a dish with no known ingredient gets all items."""
    own = grams > 0
    lists = (own & ~hidden) | hidden
    lists[~own.any(axis=1)] = True
    return lists


def draw_menus(grams, freq, rng):
    """The dish's ingredients plus common others (probability ~ number of training dishes using them), MENU_SIZE."""
    menus = grams > 0
    for r in range(len(grams)):
        p = freq * ~menus[r]
        p = p / p.sum()
        menus[r, rng.choice(len(freq), size=max(0, MENU_SIZE - menus[r].sum()), replace=False, p=p)] = True
    return menus


def automatic_lists(presence_prob, menus, hidden, grams):
    """Guessed visible foods on the menu (>= AUTO_THRESHOLD, at least the most likely one) + hidden-type items;
    and the same after the user adds the visible foods the guess missed."""
    prob = np.where(menus & ~hidden, presence_prob, 0.0)
    chosen = prob >= AUTO_THRESHOLD
    chosen[np.arange(len(prob)), prob.argmax(axis=1)] = True
    visible_true = (grams > 0) & ~hidden
    stats = {"items_kept_median": float(np.median(chosen.sum(1))),
             "true_visible_items_found": round(float((chosen & visible_true).sum() / max(visible_true.sum(), 1)), 4),
             "kept_items_that_are_true": round(float((chosen & visible_true).sum() / chosen.sum()), 4)}
    return chosen | hidden, chosen | visible_true | hidden, stats


# ---------------------------------------------------------------- model: B11 (+ depth) + food-list answer

class ListCompositionOutput(nn.Module):
    """Fused numbers -> total mass and shares over the plate's list -> five totals divided by the training means."""

    def __init__(self, n_in, per_gram, target_scale):
        super().__init__()
        self.mass = nn.Sequential(nn.Linear(n_in, 1), nn.Softplus())
        self.share_logits = nn.Linear(n_in, len(per_gram))
        self.presence = nn.Linear(n_in, len(per_gram))     # food guess, trained on a detached copy
        self.register_buffer("per_gram", torch.as_tensor(per_gram, dtype=torch.float32))
        self.register_buffer("target_scale", torch.as_tensor(target_scale, dtype=torch.float32))
        self.last_log_share = self.last_grams = self.last_presence_logits = None

    def forward(self, fused, lists):
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused = fused.float()
            mass = self.mass(fused) * self.target_scale[0]
            logits = self.share_logits(fused).masked_fill(~lists, float("-inf"))
            log_share = torch.log_softmax(logits, dim=1)
            grams = mass * log_share.exp()
            self.last_log_share, self.last_grams = log_share, grams
            self.last_presence_logits = self.presence(fused.detach())
            return torch.cat([mass, grams @ self.per_gram], dim=1) / self.target_scale


class ListModel(nn.Module):
    """B11's encoder and branches, unchanged, optionally a depth branch; B11's own final layer is not used."""

    def __init__(self, b11, n_depth, seed, per_gram, target_scale):
        super().__init__()
        self.b11 = b11
        self.use_depth = n_depth > 0
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
            torch.manual_seed(40_000 + seed)
            self.depth_branch = nn.Sequential(nn.Linear(n_depth, DEPTH_HIDDEN), nn.ReLU()) if self.use_depth else None
            self.fused_size = 128 + (DEPTH_HIDDEN if self.use_depth else 0)
            self.head = ListCompositionOutput(self.fused_size, per_gram, target_scale)
        self.last_fused = None

    def trained_head_parameters(self):
        for module in (self.b11.original_branch, self.b11.crop_branch, self.depth_branch, self.head):
            if module is not None:
                yield from module.parameters()

    def forward(self, original, crop, depth, lists, tune_clip):
        b = self.b11
        if tune_clip:
            original_feature, crop_feature = b.visual(original), b.visual(crop)
        else:
            with torch.no_grad():
                original_feature, crop_feature = b.visual(original), b.visual(crop)
        original_z = (original_feature.float() - b.original_mean) / b.original_std
        crop_z = (crop_feature.float() - b.crop_mean) / b.crop_std
        parts = [b.original_branch(original_z), b.crop_branch(crop_z)]
        if self.use_depth:
            parts.append(self.depth_branch(depth))
        fused = b.dropout(torch.cat(parts, dim=1))
        self.last_fused = fused
        return self.head(fused, lists)


def losses(model, output, labels, true_grams, visible_true):
    totals = nn.functional.l1_loss(output.float(), labels)
    true_share = true_grams / true_grams.sum(dim=1, keepdim=True).clamp(min=1e-6)
    share = -(true_share * model.head.last_log_share.clamp(min=-1e4)).sum(dim=1).mean()
    presence = nn.functional.binary_cross_entropy_with_logits(model.head.last_presence_logits, visible_true)
    return totals, share, presence


def run_model(model, loader, depth, lists, device, tune_clip):
    """Predictions (divided by training means), fused numbers, grams and food-guess probabilities in file order."""
    model.eval()
    n = len(loader.dataset)
    k = model.head.per_gram.shape[0]
    outputs = np.empty((n, 5), dtype=np.float32)
    fused = np.empty((n, model.fused_size), dtype=np.float32)
    grams = np.empty((n, k), dtype=np.float32)
    presence = np.empty((n, k), dtype=np.float32)
    with torch.inference_mode():
        for original, crop, _, index in loader:
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                out = model(original.to(device), crop.to(device), depth[index].to(device), lists[index].to(device),
                            tune_clip)
            rows = index.numpy()
            outputs[rows] = out.float().clamp(min=0).cpu().numpy()
            fused[rows] = model.last_fused.float().cpu().numpy()
            grams[rows] = model.head.last_grams.float().cpu().numpy()
            presence[rows] = torch.sigmoid(model.head.last_presence_logits).float().cpu().numpy()
    return outputs, fused, grams, presence


# ---------------------------------------------------------------- self-test (CPU, no images)

def self_test(args):
    train_ids, _, y_train = load_split(ROOT / "data/splits/train.csv")
    dev_ids, _, _ = load_split(ROOT / "data/splits/dev.csv")
    depth_train, depth_dev, names = read_depth(args.depth, train_ids, dev_ids)
    assert sha256(args.depth) == EXPECTED_DEPTH_SHA256, "depth file differs from the one in the plan"
    dishes = read_ingredients(args.metadata)
    vocab, per_gram = ingredient_table(train_ids, dishes)
    hidden = hidden_mask(vocab)
    g_train = gram_matrix(train_ids, dishes, vocab)
    g_dev = gram_matrix(dev_ids, dishes, vocab)
    lists_train = tapped_lists(g_train, hidden)
    freq = (g_train > 0).sum(axis=0).astype(float) + 1.0
    menus = draw_menus(g_dev, freq, np.random.default_rng(0))
    target_scale = y_train.mean(axis=0).astype(np.float32)
    assert menus.sum(axis=1).min() >= MENU_SIZE and ((g_dev > 0) <= menus).all()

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

    report = {"depth_numbers": len(names), "depth_sha256_ok": True, "n_ingredients": len(vocab),
              "hidden_type_ingredients": int(hidden.sum()),
              "tapped_list_items_median": float(np.median(lists_train.sum(1))),
              "menu_size": MENU_SIZE}
    torch.manual_seed(0)
    photos = torch.randn(len(train_ids), 12)
    y = torch.tensor(y_train / target_scale, dtype=torch.float32)
    depth = torch.tensor(depth_train)
    idx = torch.arange(32)
    lists = torch.tensor(lists_train[:32])
    true_g = torch.tensor(g_train[:32])
    visible = torch.tensor(((g_train[:32] > 0) & ~hidden).astype(np.float32))
    for variant, n_depth in (("B18", 0), ("B19", 16)):
        model = ListModel(StandInB11(), n_depth, 0, per_gram, target_scale)
        optimizer = torch.optim.AdamW([*model.trained_head_parameters(), *model.b11.visual.parameters()], lr=0.01)
        history = []
        for _ in range(60):
            optimizer.zero_grad()
            out = model(photos[idx], photos[idx], depth[idx], lists, True)
            totals, share, presence = losses(model, out, y[idx], true_g, visible)
            loss = totals + SHARE_WEIGHT * share + PRESENCE_WEIGHT * presence
            loss.backward()
            optimizer.step()
            history.append(loss.item())
        shares = model.head.last_log_share.exp()
        assert out.shape == (32, 5) and torch.isfinite(out).all() and (out >= 0).all()
        assert torch.allclose(shares.sum(1), torch.ones(32), atol=1e-5)
        assert float(shares[~lists].max()) == 0.0, "share outside the list"
        assert model.b11.output[0].weight.grad is None, "B11's unused final layer must not train"
        assert model.head.presence.weight.grad is not None and model.head.presence.weight.grad.abs().sum() > 0
        # The food guess must not change the main model: its loss alone gives no gradient to the branches.
        optimizer.zero_grad()
        model(photos[idx], photos[idx], depth[idx], lists, True)
        nn.functional.binary_cross_entropy_with_logits(model.head.last_presence_logits, visible).backward()
        branch_grad = model.b11.original_branch[0].weight.grad
        assert branch_grad is None or float(branch_grad.abs().sum()) == 0.0, "food guess reaches the main model"
        assert history[-1] < history[0], f"{variant}: loss did not decrease"
        report[variant] = {"loss_first_last": [round(history[0], 4), round(history[-1], 4)],
                           "fused_size": int(model.fused_size)}
    print(json.dumps({"self_test": "passed", **report}, indent=2))


# ---------------------------------------------------------------- training (B11 protocol)

def save_list_run(folder, dev_ids, dev_groups, y_dev, target_scale_np, per_seed_pred, extra):
    folder.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    for seed, pred in per_seed_pred.items():
        write_predictions(folder / f"dev_predictions_seed{seed}.csv", dev_ids, dev_groups, y_dev, pred)
        per_seed[seed] = {"dev": evaluate(y_dev, pred, dev_groups, target_scale_np), **extra.get(seed, {})}
    scores = np.array([v["dev"]["normalized_nutrient_mae"] for v in per_seed.values()])
    metrics = {"train_mean": {t: float(v) for t, v in zip(TARGETS, target_scale_np)}, "per_seed": per_seed,
               "summary": {"normalized_nutrient_mae_mean": float(scores.mean()),
                           "normalized_nutrient_mae_std": float(scores.std(ddof=1)) if len(scores) > 1 else None}}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics["summary"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=["B18", "B19"])
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--clip-cache", type=Path)
    parser.add_argument("--reference-clip-cache", type=Path)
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
    depth_train_np, depth_dev_np, depth_names = read_depth(args.depth, train_ids, dev_ids)
    depth_train, depth_dev = torch.tensor(depth_train_np), torch.tensor(depth_dev_np)
    depth_train_gpu = depth_train.to("cuda")
    n_depth = len(depth_names) if args.variant == "B19" else 0

    dishes = read_ingredients(args.metadata)
    vocab, per_gram = ingredient_table(train_ids, dishes)
    hidden = hidden_mask(vocab)
    g_train_np, g_dev_np = gram_matrix(train_ids, dishes, vocab), gram_matrix(dev_ids, dishes, vocab)
    g_train = torch.tensor(g_train_np, device="cuda")
    visible_train = torch.tensor(((g_train_np > 0) & ~hidden).astype(np.float32), device="cuda")
    lists_train = torch.tensor(tapped_lists(g_train_np, hidden))
    lists_train_gpu = lists_train.to("cuda")
    lists_dev = {"tapped": tapped_lists(g_dev_np, hidden),
                 "menu65": draw_menus(g_dev_np, (g_train_np > 0).sum(axis=0).astype(float) + 1.0,
                                      np.random.default_rng(0)),
                 "all": np.ones_like(g_dev_np, dtype=bool)}
    lists_dev_tensor = {k: torch.tensor(v) for k, v in lists_dev.items()}

    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    out = args.output_root / args.variant
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    all_logs, per_seed = [], {}
    list_predictions = {name: {} for name in LISTS}
    list_extra = {name: {} for name in LISTS}
    started_all = time.perf_counter()

    for seed in args.seeds:
        clip_model, b11, preprocess, head_digest = build_seeded_model(
            seed, original_mean, original_std, crop_mean, crop_std, args.clip_cache, args.reference_clip_cache)
        model = ListModel(b11, n_depth, seed, per_gram, target_scale_np).to("cuda")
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
        best = {"score": float("inf")}
        warmup_verified = True
        started = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            tune_clip = epoch > args.warmup_epochs
            b11.set_clip_trainable(tune_clip)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            sums = {"loss": 0.0, "totals": 0.0, "share": 0.0, "presence": 0.0}
            for step, (original_batch, crop_batch, labels, index) in enumerate(train_loader, 1):
                original_batch = original_batch.to("cuda", non_blocking=True)
                crop_batch = crop_batch.to("cuda", non_blocking=True)
                labels = labels.to("cuda", non_blocking=True)
                index_gpu = index.to("cuda")
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(original_batch, crop_batch, depth_train_gpu[index_gpu], lists_train_gpu[index_gpu],
                                   tune_clip)
                totals, share, presence = losses(model, output, labels, g_train[index_gpu], visible_train[index_gpu])
                loss = totals + SHARE_WEIGHT * share + PRESENCE_WEIGHT * presence
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss / args.accumulation_steps).backward()
                if step % args.accumulation_steps == 0 or step == len(train_loader):
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                n = len(labels)
                for key, value in (("loss", loss), ("totals", totals), ("share", share), ("presence", presence)):
                    sums[key] += value.item() * n
            if epoch == args.warmup_epochs:
                warmup_verified = parameter_fingerprint(b11.visual.named_parameters()) == all_visual_before
                if not warmup_verified:
                    raise AssertionError("Visual parameters changed during head-only warmup")
            dev_out, _, _, _ = run_model(model, dev_loader, depth_dev, lists_dev_tensor["tapped"], "cuda", tune_clip)
            dev_prediction = dev_out * target_scale_np
            score = normalized_nutrient_mae(y_dev, dev_prediction, target_scale_np)
            if not np.isfinite(dev_prediction).all():
                raise ValueError("Invalid development prediction")
            row = {"seed": seed, "epoch": epoch, "phase": "partial_clip" if tune_clip else "head_warmup",
                   **{f"train_{k}_loss": round(v / n_train, 6) for k, v in sums.items()},
                   "epoch_seconds": round(time.perf_counter() - epoch_started, 3),
                   "dev_normalized_nutrient_mae_tapped": round(score, 6)}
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

        # Scores with every list, from the restored best model.
        restored, dev_fused, dev_grams, dev_presence = run_model(model, dev_loader, depth_dev,
                                                                 lists_dev_tensor["tapped"], "cuda", best_tuned)
        np.testing.assert_allclose(restored * target_scale_np, best["prediction"], rtol=1e-5, atol=1e-4)
        auto, auto_adds, auto_stats = automatic_lists(dev_presence, lists_dev["menu65"], hidden, g_dev_np)
        seed_lists = {"auto": torch.tensor(auto), "auto-adds": torch.tensor(auto_adds),
                      "menu65": lists_dev_tensor["menu65"], "all": lists_dev_tensor["all"]}
        list_predictions["tapped"][str(seed)] = best["prediction"]
        list_extra["tapped"][str(seed)] = {"best_epoch": best["epoch"]}
        for name, lists in seed_lists.items():
            pred, _, _, _ = run_model(model, dev_loader, depth_dev, lists, "cuda", best_tuned)
            list_predictions[name][str(seed)] = pred * target_scale_np
            list_extra[name][str(seed)] = {"best_epoch": best["epoch"],
                                           **({"automatic_list": auto_stats} if name.startswith("auto") else {})}
        train_out, train_fused, train_grams, train_presence = run_model(model, export_train_loader, depth_train,
                                                                        lists_train, "cuda", best_tuned)
        np.savez_compressed(out / f"features_seed{seed}.npz",
                            dish_ids=np.array(ids), split=np.array(["train"] * n_train + ["dev"] * len(dev_ids)),
                            fused=np.concatenate([train_fused, dev_fused]),
                            prediction=np.concatenate([train_out, restored]) * target_scale_np,
                            grams=np.concatenate([train_grams, dev_grams]).astype(np.float16),
                            food_guess=np.concatenate([train_presence, dev_presence]).astype(np.float16),
                            ingredients=np.array(vocab))
        per_seed[str(seed)] = {"checkpoint_reload_verified": True, "best_epoch": best["epoch"],
                               "seconds": time.perf_counter() - started,
                               "dev": evaluate(y_dev, best["prediction"], dev_groups, target_scale_np),
                               "automatic_list": auto_stats,
                               "initial_branch_sha256_B6_recipe": head_digest,
                               "parameter_checks": {"head_only_warmup_verified": warmup_verified,
                                                    "frozen_visual_unchanged": frozen_before == frozen_after,
                                                    "text_tower_unchanged": text_before == text_after,
                                                    "selected_visual_updated": selected_before != selected_after}}
        del model, b11, clip_model, optimizer, scaler, train_loader, dev_loader, export_train_loader, selected
        torch.cuda.empty_cache()

    list_summaries = {}
    for name in LISTS[1:]:
        list_summaries[name] = save_list_run(args.output_root / f"{args.variant}-{name}", dev_ids, dev_groups, y_dev,
                                             target_scale_np, list_predictions[name], list_extra[name])
    scores = np.array([entry["dev"]["normalized_nutrient_mae"] for entry in per_seed.values()])
    metrics = {"status": "completed", "condition": args.variant,
               "changed_from": {"B18": "B11 + food list (tapped visible foods + hidden-type items)",
                                "B19": "B15 (B11 + depth) + food list"}[args.variant],
               "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "script_sha256": sha256(Path(__file__)), "model": "ViT-B-16", "pretrained": "openai",
               "settings": settings, "n_train": n_train, "n_dev": len(dev_ids), "target_order": TARGETS,
               "train_mean": {t: float(v) for t, v in zip(TARGETS, target_scale_np)},
               "depth_names": depth_names if n_depth else [], "n_ingredients": len(vocab),
               "hidden_type_ingredients": [v for v, h in zip(vocab, hidden) if h],
               "parameter_counts": {"selected_visual": selected_count, "head": sum(p.numel() for p in head_parameters)},
               "inputs_sha256": {"original": sha256(args.artifact_root / "clip_original.npz"),
                                 "crop": sha256(args.artifact_root / "clip_crop.npz"),
                                 "metadata": sha256(args.metadata), "depth": sha256(args.depth)},
               "environment": {"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "platform": platform.platform(),
                               "cuda_device": torch.cuda.get_device_name(0)},
               "per_seed": per_seed,
               "summary": {"normalized_nutrient_mae_mean": float(scores.mean()),
                           "normalized_nutrient_mae_std": float(scores.std(ddof=1)) if len(scores) > 1 else None,
                           "other_lists": list_summaries,
                           "seconds": time.perf_counter() - started_all}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
