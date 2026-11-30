"""Train B13: B11 with the ingredient-composition head from experiment 016.

B13 changes only B11's final layer and loss. Everything else is imported unchanged from B11's own
training module (train_vitb16_clip.py): paired original + crop images, official CLIP ViT-B/16 with
visual blocks 10-11 + post-LN + projection trainable after a 3-epoch head-only warmup, the
B6-recipe initialization of the two 512 -> 64 branches, AdamW, mixed precision, gradient
accumulation, seeds, best-development-epoch selection and the shared evaluation.

B11 final layer:  fused 128 -> 5 totals (Softplus), loss = L1 on totals / training means.
B13 final layer:  fused 128 -> total mass (Softplus) and each ingredient's share of the plate
                  (softmax over the K ingredients seen in training dishes; shares add up to 1).
                  grams = mass x share; totals = [sum grams, grams @ per-gram table].
                  loss = the same L1 on totals / training means
                         + ingredient_weight x cross-entropy(true shares, predicted shares).
The per-gram table is computed from training dishes only (total nutrient / total grams per ingredient).
The head runs in float32 (outside autocast) so the softmax is numerically stable.

Where to run: inside the restored B11 workspace (experiments/013-b-clip-vitb16/code/prepare_workspace.py),
with this file copied to <workspace>/B_nutrition_estimation/. Requires a CUDA GPU, like B11.

Usage (same inputs as B11, plus the Nutrition5k metadata):
    python -u -B B_nutrition_estimation/train_b13_composition.py \
        --image-root <B11 input root> --artifact-root <B11 features root> \
        --clip-cache <B/16 cache> --reference-clip-cache <B/32 cache> \
        --metadata <nutrition5k>/metadata/dish_metadata_cafe1.csv \
        --output-root <fresh output folder> --batch-size 8 --accumulation-steps 4 \
        --head-lr 0.001 --clip-lr 0.00001 --weight-decay 0.001 --workers 2 \
        --epochs 30 --warmup-epochs 3 --seeds 0 1 2 --ingredient-weight 0.1

Self-test without a GPU or images (checks labels, head shapes, loss and gradients on random features):
    python B_nutrition_estimation/train_b13_composition.py --self-test --metadata <...>/dish_metadata_cafe1.csv

Outputs in <output-root>/B13/: metrics.json, training_log.csv, dev_predictions_seed<N>.csv,
dev_ingredients_seed<N>.csv, ingredient_table.csv, checkpoints/seed<N>.pt. The test split is never read.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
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
    """The B11 workspace (script copied to B_nutrition_estimation/) or this repository."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "src/evaluate.py").exists() and (parent / "data/splits/train.csv").exists():
            return parent
    raise FileNotFoundError("Could not find a folder with src/evaluate.py and data/splits/train.csv")


ROOT = find_root()
sys.path.insert(0, str(ROOT))
from src.evaluate import TARGETS, evaluate, load_split, normalized_nutrient_mae, write_predictions


# ---------------------------------------------------------------- ingredient labels (training dishes only)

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


def build_vocabulary(train_ids, dishes):
    totals = defaultdict(lambda: np.zeros(5))  # grams, kcal, protein, carbohydrate, fat
    for dish_id in train_ids:
        for name, *values in dishes[dish_id]:
            totals[name] += values
    vocab = sorted(totals, key=lambda name: -totals[name][0])
    per_gram = np.array([totals[n][1:] / max(totals[n][0], 1e-9) for n in vocab], dtype=np.float32)
    return vocab, per_gram


def gram_matrix(ids, dishes, index):
    grams = np.zeros((len(ids), len(index)), dtype=np.float32)
    for row, dish_id in enumerate(ids):
        for name, value, *_ in dishes[dish_id]:
            if name in index:
                grams[row, index[name]] += value
    return grams


# ---------------------------------------------------------------- composition head

class CompositionOutput(nn.Module):
    """fused 128 -> mass and ingredient shares -> five totals divided by the training means."""

    def __init__(self, per_gram, target_scale):
        super().__init__()
        self.mass = nn.Sequential(nn.Linear(128, 1), nn.Softplus())
        self.share_logits = nn.Linear(128, len(per_gram))
        self.register_buffer("per_gram", torch.as_tensor(per_gram, dtype=torch.float32))
        self.register_buffer("target_scale", torch.as_tensor(target_scale, dtype=torch.float32))
        self.last_log_share = None
        self.last_grams = None

    def forward(self, fused):
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused = fused.float()
            mass = self.mass(fused) * self.target_scale[0]                       # grams
            log_share = torch.log_softmax(self.share_logits(fused), dim=1)
            grams = mass * log_share.exp()
            totals = torch.cat([mass, grams @ self.per_gram], dim=1)             # TARGETS order
            self.last_log_share, self.last_grams = log_share, grams
            return totals / self.target_scale                                    # same scale as B11's output


def share_cross_entropy(log_share, true_grams):
    true_share = true_grams / true_grams.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return -(true_share * log_share).sum(dim=1).mean()


def ingredient_metrics(true_g, pred_g):
    has_food = true_g.sum(axis=1) > 0
    overlap = np.minimum(pred_g, true_g).sum(axis=1)[has_food] / true_g.sum(axis=1)[has_food]
    return {"correct_share_pct": round(float(100 * overlap.mean()), 1),
            "largest_ingredient_correct_pct": round(float(100 * np.mean(
                pred_g.argmax(axis=1)[has_food] == true_g.argmax(axis=1)[has_food])), 1)}


def write_ingredients(path, ids, vocab, true_g, pred_g, top=5):
    def fmt(row):
        return "; ".join(f"{vocab[k]} {row[k]:.0f}" for k in np.argsort(-row)[:top] if row[k] >= 0.5)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dish_id", "true_top_ingredients_g", "predicted_top_ingredients_g"])
        for i, dish_id in enumerate(ids):
            writer.writerow([dish_id, fmt(true_g[i]), fmt(pred_g[i])])


# ---------------------------------------------------------------- self-test (CPU, no images)

def self_test(metadata):
    train_ids, _, y_train = load_split(ROOT / "data/splits/train.csv")
    dev_ids, _, _ = load_split(ROOT / "data/splits/dev.csv")
    dishes = read_ingredients(metadata)
    vocab, per_gram = build_vocabulary(train_ids, dishes)
    index = {name: k for k, name in enumerate(vocab)}
    g_train = gram_matrix(train_ids, dishes, index)
    target_scale = y_train.mean(axis=0).astype(np.float32)
    # 1. With the true grams, the table reproduces the training labels almost exactly.
    totals = np.concatenate([g_train.sum(1, keepdims=True), g_train @ per_gram], axis=1)
    floor = normalized_nutrient_mae(y_train, totals, target_scale)
    assert floor < 0.01, f"per-gram table does not reproduce labels: {floor}"
    # 2. Head shapes, shares, loss and gradients on random fused features.
    torch.manual_seed(0)
    head = CompositionOutput(per_gram, target_scale)
    fused = torch.randn(16, 128)
    labels = torch.tensor(y_train[:16] / target_scale)
    true_g = torch.tensor(g_train[:16])
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01)
    losses = []
    for _ in range(50):
        optimizer.zero_grad()
        out = head(fused)
        loss = nn.functional.l1_loss(out, labels) + 0.1 * share_cross_entropy(head.last_log_share, true_g)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert out.shape == (16, 5) and torch.isfinite(out).all() and (out >= 0).all()
    assert torch.allclose(head.last_log_share.exp().sum(1), torch.ones(16), atol=1e-5)
    assert losses[-1] < losses[0], "loss did not decrease"
    print(json.dumps({"self_test": "passed", "n_ingredients": len(vocab), "train_dishes": len(train_ids),
                      "dev_dishes": len(dev_ids), "label_reproduction_error": round(float(floor), 5),
                      "loss_first_last": [round(losses[0], 4), round(losses[-1], 4)]}, indent=2))


# ---------------------------------------------------------------- training (B11 protocol)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--clip-cache", type=Path)
    parser.add_argument("--reference-clip-cache", type=Path)
    parser.add_argument("--ingredient-weight", type=float, default=0.1)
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
        self_test(args.metadata)
        return
    for name in ("image_root", "artifact_root", "output_root", "clip_cache", "reference_clip_cache"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required for training")
    if not torch.cuda.is_available():
        parser.error("B13 requires a CUDA GPU (as B11)")
    if args.warmup_epochs < 0 or args.warmup_epochs >= args.epochs:
        parser.error("warmup epochs must be >=0 and less than total epochs")

    # B11's own components, imported unchanged.
    from B_nutrition_estimation.train_input_comparison import load_feature
    from B_nutrition_estimation.train_vitb16_clip import (PairedImages, build_seeded_model, parameter_fingerprint,
                                                          predict, selected_visual_parameters, sha256)
    from torch.utils.data import DataLoader

    train_ids, _, y_train = load_split(ROOT / "data/splits/train.csv")
    dev_ids, dev_groups, y_dev = load_split(ROOT / "data/splits/dev.csv")
    ids, n_train = train_ids + dev_ids, len(train_ids)
    original = load_feature(args.artifact_root / "clip_original.npz", ids, 512)
    crop = load_feature(args.artifact_root / "clip_crop.npz", ids, 512)
    original_mean, original_std = original[:n_train].mean(0), original[:n_train].std(0) + 1e-6
    crop_mean, crop_std = crop[:n_train].mean(0), crop[:n_train].std(0) + 1e-6
    target_scale_np = y_train.mean(axis=0).astype(np.float32)
    target_scale = torch.tensor(target_scale_np, device="cuda")
    y_train_scaled = y_train / target_scale_np

    dishes = read_ingredients(args.metadata)
    vocab, per_gram = build_vocabulary(train_ids, dishes)
    index = {name: k for k, name in enumerate(vocab)}
    g_train = torch.tensor(gram_matrix(train_ids, dishes, index), device="cuda")
    g_dev = gram_matrix(dev_ids, dishes, index)

    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    out = args.output_root / "B13"
    out.mkdir(parents=True, exist_ok=False)
    (out / "checkpoints").mkdir()
    with (out / "ingredient_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ingredient", "energy_kcal_per_gram", "protein_g_per_gram",
                         "carbohydrate_g_per_gram", "fat_g_per_gram"])
        for k, name in enumerate(vocab):
            writer.writerow([name, *[round(float(v), 5) for v in per_gram[k]]])
    all_logs, per_seed = [], {}
    started_all = time.perf_counter()

    for seed in args.seeds:
        clip_model, model, preprocess, head_digest = build_seeded_model(
            seed, original_mean, original_std, crop_mean, crop_std, args.clip_cache, args.reference_clip_cache)
        # Only change from B11: replace the final layer. Its initial weights come from a separate seeded
        # generator inside fork_rng, so the random state B11 restores after building the head (dropout,
        # later draws) is left exactly as in B11.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(10_000 + seed)
            model.output = CompositionOutput(per_gram, target_scale_np).to("cuda")
        selected = selected_visual_parameters(model.visual)
        selected_names = [name for name, _ in selected]
        selected_count = sum(parameter.numel() for _, parameter in selected)
        head_count = sum(p.numel() for p in model.head_parameters())
        if selected_count != 14570496:
            raise AssertionError("B11 selected visual parameter count changed")
        all_visual_before = parameter_fingerprint(model.visual.named_parameters())
        frozen_before = parameter_fingerprint((n, p) for n, p in model.visual.named_parameters() if n not in selected_names)
        text_before = parameter_fingerprint((n, p) for n, p in clip_model.named_parameters() if not n.startswith("visual."))
        selected_before = parameter_fingerprint(selected)
        optimizer = torch.optim.AdamW([
            {"params": list(model.head_parameters()), "lr": args.head_lr},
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
        best = {"score": float("inf")}
        warmup_verified = True
        started = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            epoch_started = time.perf_counter()
            tune_clip = epoch > args.warmup_epochs
            model.set_clip_trainable(tune_clip)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            sums = {"loss": 0.0, "totals": 0.0, "shares": 0.0}
            for step, (original_batch, crop_batch, labels, indices) in enumerate(train_loader, 1):
                original_batch = original_batch.to("cuda", non_blocking=True)
                crop_batch = crop_batch.to("cuda", non_blocking=True)
                labels = labels.to("cuda", non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output = model(original_batch, crop_batch, tune_clip)
                totals_loss = nn.functional.l1_loss(output.float(), labels)
                share_loss = share_cross_entropy(model.output.last_log_share, g_train[indices.to("cuda")])
                loss = totals_loss + args.ingredient_weight * share_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                scaler.scale(loss / args.accumulation_steps).backward()
                if step % args.accumulation_steps == 0 or step == len(train_loader):
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                k = len(labels)
                sums["loss"] += loss.item() * k
                sums["totals"] += totals_loss.item() * k
                sums["shares"] += share_loss.item() * k
            if epoch == args.warmup_epochs:
                warmup_verified = parameter_fingerprint(model.visual.named_parameters()) == all_visual_before
                if not warmup_verified:
                    raise AssertionError("Visual parameters changed during head-only warmup")
            dev_prediction, dev_grams = predict_with_grams(model, dev_loader, target_scale, tune_clip, predict)
            score = normalized_nutrient_mae(y_dev, dev_prediction, target_scale_np)
            if not np.isfinite(dev_prediction).all() or (dev_prediction < 0).any():
                raise ValueError("Invalid development prediction")
            row = {"seed": seed, "epoch": epoch, "phase": "partial_clip" if tune_clip else "head_warmup",
                   "train_loss": round(sums["loss"] / n_train, 6),
                   "train_totals_loss": round(sums["totals"] / n_train, 6),
                   "train_share_cross_entropy": round(sums["shares"] / n_train, 6),
                   "epoch_seconds": round(time.perf_counter() - epoch_started, 3),
                   "dev_normalized_nutrient_mae": round(score, 6)}
            all_logs.append(row)
            with (out / "training_log.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(all_logs[0]))
                writer.writeheader(); writer.writerows(all_logs)
            print(f"B13 seed {seed} epoch {epoch}/{args.epochs}: {score:.4f}", flush=True)
            if score < best["score"]:
                best = {"score": score, "epoch": epoch, "prediction": dev_prediction.copy(), "grams": dev_grams.copy(),
                        "head_state": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                                       if not name.startswith("visual.")},
                        "visual_state": {name: parameter.detach().cpu().clone() for name, parameter in selected}}
        frozen_after = parameter_fingerprint((n, p) for n, p in model.visual.named_parameters() if n not in selected_names)
        text_after = parameter_fingerprint((n, p) for n, p in clip_model.named_parameters() if not n.startswith("visual."))
        selected_after = parameter_fingerprint(selected)
        if frozen_before != frozen_after or text_before != text_after:
            raise AssertionError("Frozen visual/text parameters changed")
        if args.epochs > args.warmup_epochs and selected_before == selected_after:
            raise AssertionError("Selected visual parameters did not update")
        torch.save({"condition": "B13", "selected_visual_state": best["visual_state"],
                    "non_visual_state": best["head_state"], "target_scale": target_scale.cpu(), "targets": TARGETS,
                    "ingredients": vocab, "settings": settings, "seed": seed, "best_epoch": best["epoch"]},
                   out / "checkpoints" / f"seed{seed}.pt")
        write_predictions(out / f"dev_predictions_seed{seed}.csv", dev_ids, dev_groups, y_dev, best["prediction"])
        write_ingredients(out / f"dev_ingredients_seed{seed}.csv", dev_ids, vocab, g_dev, best["grams"])
        checkpoint = torch.load(out / "checkpoints" / f"seed{seed}.pt", map_location="cpu", weights_only=False)
        state = model.state_dict()
        state.update(checkpoint["non_visual_state"])
        state.update({"visual." + key: value for key, value in checkpoint["selected_visual_state"].items()})
        model.load_state_dict(state, strict=True)
        restored, _ = predict_with_grams(model, dev_loader, target_scale, best["epoch"] > args.warmup_epochs, predict)
        np.testing.assert_allclose(restored, best["prediction"], rtol=1e-5, atol=1e-4)
        per_seed[str(seed)] = {"checkpoint_reload_verified": True, "best_epoch": best["epoch"],
                               "seconds": time.perf_counter() - started,
                               "dev": evaluate(y_dev, best["prediction"], dev_groups, target_scale_np),
                               "ingredients": ingredient_metrics(g_dev, best["grams"]),
                               "initial_branch_sha256_B6_recipe": head_digest,
                               "parameter_checks": {"head_only_warmup_verified": warmup_verified,
                                                    "frozen_visual_unchanged": frozen_before == frozen_after,
                                                    "text_tower_unchanged": text_before == text_after,
                                                    "selected_visual_updated": selected_before != selected_after}}
        del model, clip_model, optimizer, scaler, train_loader, dev_loader, selected
        torch.cuda.empty_cache()

    scores = np.array([entry["dev"]["normalized_nutrient_mae"] for entry in per_seed.values()])
    metrics = {"status": "completed", "condition": "B13", "changed_from": "B11 (final layer and loss only)",
               "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "script_sha256": sha256(Path(__file__)), "model": "ViT-B-16", "pretrained": "openai",
               "settings": settings, "n_train": n_train, "n_dev": len(dev_ids), "target_order": TARGETS,
               "train_mean": {t: float(v) for t, v in zip(TARGETS, target_scale_np)},
               "n_ingredients": len(vocab),
               "parameter_counts": {"head": head_count, "selected_visual": selected_count},
               "inputs_sha256": {"original": sha256(args.artifact_root / "clip_original.npz"),
                                 "crop": sha256(args.artifact_root / "clip_crop.npz"),
                                 "metadata": sha256(args.metadata)},
               "environment": {"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "platform": platform.platform(),
                               "cuda_device": torch.cuda.get_device_name(0)},
               "per_seed": per_seed,
               "summary": {"normalized_nutrient_mae_mean": float(scores.mean()),
                           "normalized_nutrient_mae_std": float(scores.std(ddof=1)) if len(scores) > 1 else None,
                           "seconds": time.perf_counter() - started_all}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def predict_with_grams(model, loader, target_scale, tune_clip, b11_predict):
    """B11's prediction loop, also collecting the predicted grams of each ingredient."""
    collected = {}
    original_forward = model.output.forward

    def recording_forward(fused):
        result = original_forward(fused)
        collected.setdefault("grams", []).append(model.output.last_grams.detach().float().cpu())
        return result

    model.output.forward = recording_forward
    try:
        predictions = b11_predict(model, loader, "cuda", target_scale, tune_clip)
    finally:
        model.output.forward = original_forward
    grams = torch.cat(collected["grams"]).numpy()
    return predictions, grams  # the dev loader is not shuffled, so rows follow dev order


if __name__ == "__main__":
    main()
