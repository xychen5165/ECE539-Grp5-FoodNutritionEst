"""Checkpoint inference primitives reused unchanged from the verified dev evaluator.

No split selection, fitting, checkpoint selection, or evaluation runs at import.
"""
from pathlib import Path
import csv
import hashlib
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
EVAL_TARGETS = ["mass_g", "energy_kcal", "protein_g", "carbohydrate_g", "fat_g"]


def eval_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class EvalB11(nn.Module):
    def __init__(self, visual, non_visual):
        super().__init__()
        self.visual = visual
        self.original_branch = nn.Sequential(nn.Linear(512, 64), nn.ReLU())
        self.crop_branch = nn.Sequential(nn.Linear(512, 64), nn.ReLU())
        self.dropout = nn.Dropout(0.5)
        self.output = nn.Sequential(nn.Linear(128, 5), nn.Softplus())
        for key in ("original_mean", "original_std", "crop_mean", "crop_std"):
            self.register_buffer(key, non_visual[key].detach().cpu().clone())

    def encode(self, original, crop):
        a = (self.visual(original).float() - self.original_mean) / self.original_std
        b = (self.visual(crop).float() - self.crop_mean) / self.crop_std
        return self.dropout(torch.cat([self.original_branch(a), self.crop_branch(b)], dim=1))

    def forward(self, original, crop):
        return self.output(self.encode(original, crop))


class EvalComposition(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.mass = nn.Sequential(nn.Linear(128, 1), nn.Softplus())
        self.share_logits = nn.Linear(128, 191)
        self.presence = nn.Linear(128, 191)
        self.register_buffer("per_gram", state["head.per_gram"].detach().cpu().clone())
        self.register_buffer("target_scale", state["head.target_scale"].detach().cpu().clone())

    def forward(self, fused, allowed):
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused = fused.float()
            mass = self.mass(fused) * self.target_scale[0]
            shares = torch.log_softmax(self.share_logits(fused).masked_fill(~allowed, float("-inf")), dim=1).exp()
            grams = mass * shares
            return torch.cat([mass, grams @ self.per_gram], dim=1) / self.target_scale


class EvalB18(nn.Module):
    def __init__(self, visual, state):
        super().__init__()
        branch_state = {key.removeprefix("b11."): value for key, value in state.items() if key.startswith("b11.")}
        self.b11 = EvalB11(visual, branch_state)
        self.head = EvalComposition(state)


def load_eval_model(kind, checkpoint_path, clip_cache, device, vocab, train_mean):
    import open_clip
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("targets") != EVAL_TARGETS:
        raise ValueError("Checkpoint target order is incompatible: " + str(checkpoint_path))
    np.testing.assert_allclose(checkpoint["target_scale"].numpy(), train_mean, rtol=0, atol=1e-6)
    if kind == "B18" and list(checkpoint["ingredients"]) != vocab:
        raise ValueError("Checkpoint ingredient order differs from the manifest.")
    # The original OpenAI ViT-B/16 loader already applies the correct QuickGELU architecture.
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="openai", cache_dir=str(clip_cache)
    )
    state = checkpoint["non_visual_state"]
    model = EvalB11(clip_model.visual, state) if kind == "B11" else EvalB18(clip_model.visual, state)
    combined = dict(model.state_dict())
    combined.update(state)
    prefix = "visual." if kind == "B11" else "b11.visual."
    combined.update({prefix + key: value for key, value in checkpoint["selected_visual_state"].items()})
    model.load_state_dict(combined, strict=True)
    del clip_model, combined, state
    return model.to(device).eval().requires_grad_(False), preprocess, checkpoint


class EvalImages(Dataset):
    def __init__(self, samples, root, preprocess):
        self.samples, self.root, self.preprocess = samples, Path(root), preprocess

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        images = []
        for key in ("orig_path", "crop_path"):
            with Image.open(self.root / self.samples[index][key]) as source:
                image = source.convert("RGB")
                side = max(image.size)
                square = Image.new("RGB", (side, side), (122, 116, 104))
                square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
                images.append(self.preprocess(square))
        return images[0], images[1]


def eval_metric_record(y_true, prediction, scale):
    if prediction.shape != y_true.shape or not np.isfinite(prediction).all():
        raise ValueError("Incomplete or non-finite predictions.")
    mae = np.abs(prediction.astype(np.float64) - y_true).mean(axis=0)
    return {"mae": dict(zip(EVAL_TARGETS, map(float, mae))),
            "normalized_nutrient_mae": float(np.mean(mae[1:] / scale[1:]))}


def write_eval_predictions(path, samples, prediction):
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dish_id", "plate_group"] + ["true_" + t for t in EVAL_TARGETS] + ["pred_" + t for t in EVAL_TARGETS])
        for row, pred in zip(samples, prediction):
            writer.writerow([row["dish_id"], row["plate_group"]] + row["gt_targets"] + list(map(float, pred)))
