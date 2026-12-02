"""Export B11's (013's) or B13's (017's) trained features for every training and development photo (experiments 019, 021).

With --model B13, the checkpoint's ingredient layer (mass x shares) is rebuilt before loading, and the predicted grams
per ingredient are also saved. Example: run once with --model B11 --checkpoints <B11 run>/results/B11/checkpoints
--saved-predictions <B11 run>/results/B11, and once with --model B13 and B13's checkpoints and saved predictions,
into the same --output folder.


For each of B11's three trained models (seeds 0, 1, 2), this loads the saved checkpoint and records, per photo,
the 128 numbers B11 feeds into its final layer (the fused original + crop features, after CLIP's adapted blocks)
and B11's prediction. No training; the test split is never read.

Check: the recomputed development predictions must match B11's saved dev_predictions_seed<N>.csv (saved to 3
decimals) within 0.05 g or kcal; otherwise the script stops. The largest difference is recorded per seed.

Where to run: inside the B11 workspace used for 013 (it imports B11's own code), with this file copied to
<workspace>/B_nutrition_estimation/. Requires a CUDA GPU. Takes a few minutes.

Usage:
    python -u -B B_nutrition_estimation/export_b11_features.py \
        --image-root <B11 input root> --artifact-root <B11 features root> \
        --clip-cache <B/16 cache> --reference-clip-cache <B/32 cache> \
        --checkpoints <B11 run>/results/B11/checkpoints \
        --saved-predictions <B11 run>/results/B11 \
        --output <fresh folder>/b11_features

Outputs: b11_features_seed<N>.npz with dish_ids, split ("train"/"dev"), fused (n x 128, float32), prediction
(n x 5, grams/kcal), plus export_check.json (prediction match per seed, checkpoint SHA-256).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def find_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "src/evaluate.py").exists() and (parent / "data/splits/train.csv").exists():
            return parent
    raise FileNotFoundError("Could not find a folder with src/evaluate.py and data/splits/train.csv")


ROOT = find_root()
sys.path.insert(0, str(ROOT))
from src.evaluate import TARGETS, load_split


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class CompositionOutput(torch.nn.Module):
    """B13's final layer (experiment 017), rebuilt so its checkpoint can be loaded: mass x ingredient shares."""

    def __init__(self, n_ingredients, target_scale):
        super().__init__()
        self.mass = torch.nn.Sequential(torch.nn.Linear(128, 1), torch.nn.Softplus())
        self.share_logits = torch.nn.Linear(128, n_ingredients)
        self.register_buffer("per_gram", torch.zeros(n_ingredients, 4))           # filled from the checkpoint
        self.register_buffer("target_scale", torch.as_tensor(target_scale, dtype=torch.float32))
        self.last_grams = None

    def forward(self, fused):
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused = fused.float()
            mass = self.mass(fused) * self.target_scale[0]
            grams = mass * torch.softmax(self.share_logits(fused), dim=1)
            self.last_grams = grams
            return torch.cat([mass, grams @ self.per_gram], dim=1) / self.target_scale


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["B11", "B13"], default="B11",
                        help="B11 (013) or B13 (017, ingredient answer); the output files are named after it")
    for name in ("image-root", "artifact-root", "clip-cache", "reference-clip-cache", "checkpoints",
                 "saved-predictions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("requires a CUDA GPU (as B11)")
    args.output.mkdir(parents=True, exist_ok=True)
    existing = [p.name for p in args.output.glob(f"{args.model.lower()}_features_seed*.npz")]
    if existing:
        parser.error(f"{args.output} already has {existing}; use a fresh folder or remove them")

    from B_nutrition_estimation.train_input_comparison import load_feature
    from B_nutrition_estimation.train_vitb16_clip import PairedImages, build_seeded_model
    from torch.utils.data import DataLoader

    train_ids, _, y_train = load_split(ROOT / "data/splits/train.csv")
    dev_ids, _, y_dev = load_split(ROOT / "data/splits/dev.csv")
    ids, n_train = train_ids + dev_ids, len(train_ids)
    split = np.array(["train"] * n_train + ["dev"] * len(dev_ids))
    original = load_feature(args.artifact_root / "clip_original.npz", ids, 512)
    crop = load_feature(args.artifact_root / "clip_crop.npz", ids, 512)
    original_mean, original_std = original[:n_train].mean(0), original[:n_train].std(0) + 1e-6
    crop_mean, crop_std = crop[:n_train].mean(0), crop[:n_train].std(0) + 1e-6
    target_scale_np = y_train.mean(axis=0).astype(np.float32)
    labels = np.concatenate([y_train, y_dev]) / target_scale_np

    check = {}
    for seed in args.seeds:
        clip_model, model, preprocess, _ = build_seeded_model(
            seed, original_mean, original_std, crop_mean, crop_std, args.clip_cache, args.reference_clip_cache)
        path = args.checkpoints / f"seed{seed}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if args.model == "B13":
            model.output = CompositionOutput(len(checkpoint["ingredients"]), target_scale_np).to("cuda")
        state = model.state_dict()
        state.update(checkpoint["non_visual_state"])
        state.update({"visual." + key: value for key, value in checkpoint["selected_visual_state"].items()})
        model.load_state_dict(state, strict=True)
        model.eval()

        store = {}
        model.output.register_forward_pre_hook(lambda module, inputs: store.__setitem__("fused", inputs[0]))
        fused = np.empty((len(ids), 128), dtype=np.float32)
        prediction = np.empty((len(ids), 5), dtype=np.float32)
        grams = (np.empty((len(ids), len(checkpoint["ingredients"])), dtype=np.float32)
                 if args.model == "B13" else None)
        scale = torch.tensor(target_scale_np, device="cuda")
        # Training and development photos separately, in file order, batches of 16 as in B11's own development
        # predictions, so the development check compares like with like.
        for offset, part_ids in ((0, train_ids), (n_train, dev_ids)):
            loader = DataLoader(PairedImages(part_ids, labels[offset:offset + len(part_ids)], args.image_root,
                                             preprocess), batch_size=args.batch_size, shuffle=False,
                                num_workers=args.workers, pin_memory=True)
            with torch.inference_mode():
                for original_batch, crop_batch, _, index in loader:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        output = model(original_batch.to("cuda"), crop_batch.to("cuda"), True)
                    rows = offset + index.numpy()
                    prediction[rows] = (output.float().clamp(min=0) * scale).cpu().numpy()
                    fused[rows] = store["fused"].float().cpu().numpy()
                    if grams is not None:
                        grams[rows] = model.output.last_grams.float().cpu().numpy()

        with open(args.saved_predictions / f"dev_predictions_seed{seed}.csv", encoding="utf-8") as stream:
            saved = {r["dish_id"]: r for r in csv.DictReader(stream)}
        saved_dev = np.array([[float(saved[d][f"pred_{t}"]) for t in TARGETS] for d in dev_ids])
        largest_difference = float(np.abs(prediction[n_train:] - saved_dev).max())
        check[str(seed)] = {"checkpoint": str(path), "checkpoint_sha256": sha256(path),
                            "best_epoch": checkpoint.get("best_epoch"),
                            "largest_dev_prediction_difference": largest_difference}
        print(f"seed {seed}: largest difference from saved dev predictions {largest_difference:.5f}", flush=True)
        if largest_difference > 0.05:
            (args.output / "export_check.json").write_text(json.dumps(check, indent=2) + "\n")
            raise SystemExit(f"seed {seed}: recomputed predictions do not match B11's saved predictions")
        extra = {"grams": grams.astype(np.float16), "ingredients": np.array(checkpoint["ingredients"])} \
            if grams is not None else {}
        np.savez_compressed(args.output / f"{args.model.lower()}_features_seed{seed}.npz", dish_ids=np.array(ids),
                            split=split, fused=fused, prediction=prediction, **extra)
        del model, clip_model
        torch.cuda.empty_cache()
    (args.output / f"export_check_{args.model.lower()}.json").write_text(json.dumps(check, indent=2) + "\n")
    print("done:", args.output)


if __name__ == "__main__":
    main()
