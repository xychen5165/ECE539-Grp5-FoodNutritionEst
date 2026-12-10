"""Current B18 inference model, extracted from the final notebook.

Historical experiment sources remain frozen. Inputs are an RGB photo and the
natural crop supplied by A; food review changes shares, never predicted mass.
"""
from pathlib import Path
import hashlib
import torch
from torch import nn
from PIL import Image

TARGETS = ["mass_g", "energy_kcal", "protein_g", "carbohydrate_g", "fat_g"]
HIDDEN_WORDS = ("oil", "salt", "pepper", "vinegar", "water", "sugar", "spice", "seasoning", "butter", "garlic")

class B11Branches(nn.Module):
    def __init__(self, visual, non_visual=None):
        super().__init__()
        self.visual = visual
        self.original_branch = nn.Sequential(nn.Linear(512, 64), nn.ReLU())
        self.crop_branch = nn.Sequential(nn.Linear(512, 64), nn.ReLU())
        self.dropout = nn.Dropout(0.5)
        self.output = nn.Sequential(nn.Linear(128, 5), nn.Softplus())
        for name, val in [("original_mean", 0.0), ("crop_mean", 0.0), ("original_std", 1.0), ("crop_std", 1.0)]:
            buf = non_visual[name].detach().cpu().clone() if (non_visual and name in non_visual) else torch.full((512,), val)
            self.register_buffer(name, buf)

    def encode_fused_128(self, original, crop):
        a = (self.visual(original).float() - self.original_mean) / self.original_std
        b = (self.visual(crop).float() - self.crop_mean) / self.crop_std
        return torch.cat([self.original_branch(a), self.crop_branch(b)], dim=1)

    def predict_from_fused(self, fused_128):
        return self.output(self.dropout(fused_128))

class B18CompositionOutput(nn.Module):
    def __init__(self, per_gram, target_scale):
        super().__init__()
        self.mass = nn.Sequential(nn.Linear(128, 1), nn.Softplus())
        self.share_logits = nn.Linear(128, len(per_gram))
        self.presence = nn.Linear(128, len(per_gram))
        self.register_buffer("per_gram", per_gram.detach().float().clone())
        self.register_buffer("target_scale", target_scale.detach().float().clone())
        self.last_grams = self.last_presence_logits = None

    def forward(self, fused, allowed):
        with torch.autocast(device_type=fused.device.type, enabled=False):
            fused = fused.float()
            mass = self.mass(fused) * self.target_scale[0]
            logits = self.share_logits(fused).masked_fill(~allowed, float("-inf"))
            grams = mass * torch.log_softmax(logits, dim=1).exp()
            self.last_grams = grams
            self.last_presence_logits = self.presence(fused.detach())
            return torch.cat([mass, grams @ self.per_gram], dim=1) / self.target_scale

class B18Model(nn.Module):
    def __init__(self, visual, per_gram, target_scale):
        super().__init__()
        self.b11 = B11Branches(visual)
        self.head = B18CompositionOutput(per_gram, target_scale)

    def encode_inputs(self, original, crop):
        fused_128 = self.b11.encode_fused_128(original, crop)
        return self.b11.dropout(fused_128)

    def forward(self, original, crop, allowed):
        return self.head(self.encode_inputs(original, crop), allowed)

def pad_to_square(image):
    side = max(image.size)
    sq = Image.new("RGB", (side, side), (122, 116, 104))
    sq.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return sq


def load_b18(checkpoint_path, clip_cache, device="cpu", expected_sha256=None):
    """Load trusted team weights and the official CLIP base; no training occurs.

    Supply the recorded SHA256 to verify the file before deserialization.
    Returns (model, image_preprocess, checkpoint_metadata).
    """
    import open_clip
    path = Path(checkpoint_path)
    if expected_sha256 is not None:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected_sha256:
            raise ValueError("B18 checkpoint checksum mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("targets") != TARGETS or len(checkpoint["ingredients"]) != 191:
        raise ValueError("Incompatible B18 checkpoint targets or vocabulary")
    visual, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="openai", cache_dir=str(clip_cache))
    state = checkpoint["non_visual_state"]
    model = B18Model(visual.visual, state["head.per_gram"], state["head.target_scale"])
    expected_nonvisual = {k for k in model.state_dict() if not k.startswith("b11.visual.")}
    if set(state) != expected_nonvisual:
        raise ValueError("Incomplete B18 nonvisual checkpoint state")
    combined = model.state_dict()
    combined.update(state)
    combined.update({"b11.visual." + k: v for k, v in checkpoint["selected_visual_state"].items()})
    model.load_state_dict(combined, strict=True)
    return model.to(device).eval().requires_grad_(False), preprocess, checkpoint


def predict_reviewed(model, preprocess, original, crop, vocabulary, additions=()):
    """Propose foods and apply add-only review using names or 1-based IDs.

    Returns proposals, full ingredient grams, and whole-plate predictions before
    and after review. The caller must obtain confirmation before logging in C.
    """
    names = {name.casefold(): i for i, name in enumerate(vocabulary)}
    if len(vocabulary) != model.head.share_logits.out_features:
        raise ValueError("Vocabulary does not match the model")
    ids = set()
    for item in additions:
        token = str(item).strip()
        index = int(token) - 1 if token.isdigit() else names.get(token.casefold(), -1)
        if not 0 <= index < len(vocabulary):
            raise ValueError("Unsupported food name or ID: " + token)
        ids.add(index)
    device = next(model.parameters()).device
    hidden = torch.tensor([any(w in n.lower() for w in HIDDEN_WORDS) for n in vocabulary], device=device)
    if hidden.all():
        raise ValueError("Vocabulary needs a visible food")
    model.eval()
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        fused = model.encode_inputs(preprocess(pad_to_square(original.convert("RGB")))[None].to(device),
                                    preprocess(pad_to_square(crop.convert("RGB")))[None].to(device)).float()
        probabilities = torch.sigmoid(model.head.presence(fused))[0]
        visible = (~hidden) & (probabilities >= 0.3)
        if not visible.any():
            visible[probabilities.masked_fill(hidden, float("-inf")).argmax()] = True
        allowed = visible | hidden
        before = (model.head(fused, allowed[None])[0] * model.head.target_scale).cpu().tolist()
        reviewed = allowed.clone()
        for index in ids:
            reviewed[index] = True
        after = (model.head(fused, reviewed[None])[0] * model.head.target_scale).cpu().tolist()
        grams = model.head.last_grams[0].cpu().tolist()
    return {"auto_proposals": [vocabulary[i] for i in visible.nonzero().flatten().tolist()],
            "manual_additions": [vocabulary[i] for i in sorted(ids)],
            "before_review": dict(zip(TARGETS, before)), "prediction": dict(zip(TARGETS, after)),
            "ingredient_grams": dict(zip(vocabulary, grams))}


def load_b11(b11_dir, clip_cache, device="cpu", seed=0):
    """Load the notebook's B11 skip-review fallback from trusted team assets.

    b11_dir contains checkpoints/seedN.pt and optionally pretrained/ViT-B-16.pt.
    Missing weights raise instead of substituting unreviewed B18 predictions.
    """
    import open_clip
    directory = Path(b11_dir)
    checkpoint_path = directory / "checkpoints" / f"seed{seed}.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError("B11 fallback checkpoint unavailable: " + str(checkpoint_path))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    local_base = directory / "pretrained/ViT-B-16.pt"
    cache = directory / "pretrained" if local_base.is_file() else Path(clip_cache)
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16-quickgelu", pretrained="openai", cache_dir=str(cache))
    model = B11Branches(clip_model.visual, checkpoint.get("non_visual_state"))
    state = model.state_dict()
    state.update(checkpoint["non_visual_state"])
    state.update({"visual." + k: v for k, v in checkpoint["selected_visual_state"].items()})
    model.load_state_dict(state, strict=True)
    scale = checkpoint["target_scale"].float().to(device)
    return model.to(device).eval().requires_grad_(False), preprocess, scale


def predict_b11(model, preprocess, target_scale, original, crop):
    """Whole-plate prediction using the notebook's FP32 B11 fallback math."""
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        original_tensor = preprocess(pad_to_square(original.convert("RGB")))[None].to(device)
        crop_tensor = preprocess(pad_to_square(crop.convert("RGB")))[None].to(device)
        fused = model.encode_fused_128(original_tensor, crop_tensor)
        normalized = model.predict_from_fused(fused)
        scale = torch.as_tensor(target_scale, dtype=torch.float32, device=device)
        values = (normalized[0].float().clamp(min=0) * scale).cpu()
        if not torch.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid B11 prediction")
    return dict(zip(TARGETS, values.tolist()))


def predict_meal(original, crop, *, review, b18=None, b11=None):
    """Select the same B18/review or B11/skip path as notebook Part 3.

    review=None or '/skip': explicitly skip review and use b11's loader tuple.
    review=[] or '': confirm B18 suggestions without adding foods (NOT a skip).
    Other strings are comma-separated food names/1-based IDs; iterables also work.
    b18 and b11 are tuples returned by load_b18 and load_b11, respectively.
    This API selects a prediction; it never applies consumption or logs to C.
    """
    skip = review is None or (isinstance(review, str) and review.strip().casefold() == "/skip")
    if skip:
        if b11 is None:
            raise FileNotFoundError("B11 fallback requested but no B11 model was supplied")
        model, preprocess, scale = b11
        return {"mode": "B11 Fallback (Food Review Skipped)", "used_b11_fallback": True,
                "food_review_skipped": True, "manual_additions": [], "ingredient_grams": None,
                "prediction": predict_b11(model, preprocess, scale, original, crop)}
    if b18 is None:
        raise ValueError("B18 model required for confirmed food review")
    additions = [v.strip() for v in review.split(",") if v.strip()] if isinstance(review, str) else review
    model, preprocess, metadata = b18
    result = predict_reviewed(model, preprocess, original, crop, metadata["ingredients"], additions)
    result.update(used_b11_fallback=False, food_review_skipped=False,
                  mode="B18 + Additions" if result["manual_additions"] else "B18 (List Confirmed, No Additions)")
    return result
