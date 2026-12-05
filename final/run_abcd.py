"""Run SAM, trained B11, intake tracking and meal planning on a fresh image.

From the repository root: python -m final.run_abcd --help
The checkpoints must be supplied locally. Uses an illustrative fixed menu.
"""
import argparse
from datetime import date, datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from C_daily_tracking import DailyTracker, IntakeEntry, Profile, calculate_reference_targets
from D_meal_planning import plan_from_component_c

ROOT = Path(__file__).resolve().parents[1]
DEMO_DAY = date(2026, 11, 22)
NUTRIENT_KEYS = ("energy_kcal", "protein_g", "carbohydrate_g", "fat_g")


def segment_meal(args, workspace):
    """Run the food decoder and return the original image and natural crop."""
    import numpy as np
    from PIL import Image
    from B_nutrition_estimation.prepare_crop_comparison import crop_from_mask

    artifacts = workspace / "segmentation"
    subprocess.run([
        sys.executable, str(ROOT / "A_food_segmentation/segment_food.py"),
        "--image", str(args.image), "--sam-checkpoint", str(args.sam_checkpoint),
        "--decoder-checkpoint", str(args.decoder_checkpoint),
        "--output-dir", str(artifacts), "--device", args.device,
    ], cwd=ROOT, stdout=sys.stderr, check=True)
    with Image.open(args.image) as image:
        original = image.convert("RGB")
    with Image.open(artifacts / "mask.png") as image:
        mask = np.asarray(image) > 0
    crop, box = crop_from_mask(np.asarray(original), mask)
    return original, Image.fromarray(crop), [int(value) for value in box]


def estimate_nutrition(args, workspace, original, crop):
    """Run the original B11 checkpoint on both views of the meal."""
    import open_clip
    import torch

    archived = ROOT / "experiments/013-b-clip-vitb16/code/B_nutrition_estimation/train_vitb16_clip.py"
    spec = spec_from_file_location("archived_b11", archived)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    B11Model, pad_to_square, targets_order = module.B11Model, module.pad_to_square, module.TARGETS

    # The saved model contains the learned head and the original normalization buffers.
    checkpoint = torch.load(args.b11_checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["condition"] != "B11" or tuple(checkpoint["targets"]) != tuple(targets_order):
        raise ValueError("Expected the team's B11 checkpoint and target order")
    # Select the official preset so OpenCLIP enables the original QuickGELU.
    digest = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
    if module.sha256(args.clip_weights) != digest:
        raise ValueError("Expected the official OpenAI ViT-B/16 weight file")
    clip_cache = workspace / "clip-cache"
    clip_cache.mkdir()
    (clip_cache / "ViT-B-16.pt").symlink_to(args.clip_weights)
    clip, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="openai", cache_dir=str(clip_cache))
    head = checkpoint["non_visual_state"]
    visual = {f"visual.{key}": value for key, value in checkpoint["selected_visual_state"].items()}
    model = B11Model(clip.visual, *(head[key].numpy() for key in (
        "original_mean", "original_std", "crop_mean", "crop_std")))
    state = model.state_dict()
    if set(head) != {key for key in state if not key.startswith("visual.")} or not visual:
        raise ValueError("B11 checkpoint is missing trained weights or normalization buffers")
    state.update(head)
    state.update(visual)
    model.load_state_dict(state, strict=True)
    model = model.eval().to(args.device)
    inputs = [preprocess(pad_to_square(image)).unsqueeze(0).to(args.device)
              for image in (original, crop)]
    with torch.inference_mode():
        output = model(*inputs, tune_clip=True).cpu()[0] * checkpoint["target_scale"]
    if not torch.isfinite(output).all():
        raise ValueError("B11 produced a non-finite estimate")
    return dict(zip(targets_order, output.tolist()))


def summarize_intake(workspace, estimate, confirmed_fraction):
    """Add the predicted meal to the example intake log."""
    targets = calculate_reference_targets(Profile(23, 168, 66, "female", "low_active"), overrides={
        "energy_kcal": 2000.0, "protein_g": 80.0,
        "carbohydrate_range_g": (225.0, 325.0), "fat_range_g": (44.0, 78.0),
    })
    tracker = DailyTracker(workspace / "intake.sqlite3")
    tracker.upsert(IntakeEntry("prior", datetime(2026, 11, 22, 14, tzinfo=timezone.utc),
                               "breakfast", dict(zip(NUTRIENT_KEYS, (1450, 52, 167, 40)))))
    tracker.upsert(IntakeEntry("photo", datetime(2026, 11, 22, 18, tzinfo=timezone.utc),
                               "lunch", {key: estimate[key] for key in NUTRIENT_KEYS},
                               consumed_fraction=confirmed_fraction, source="live B11"))
    return tracker.daily_summary(DEMO_DAY, targets)


def recommend_meal(summary):
    """Rank dinner portions from the fixed example menu."""
    menu = {"date": str(DEMO_DAY), "meal": "dinner", "items": [
        {"id": identifier, "name": name, "station": "Illustrative menu",
         "serving_size": {"amount": "1", "unit": "serving"},
         "nutrients": dict(zip(NUTRIENT_KEYS, values)), "complete_for_planning": True}
        for identifier, name, values in [
            ("rice-bowl", "Rice bowl", (420, 24, 49, 14)),
            ("oat-cup", "Oat cup", (130, 3, 22, 3)),
            ("chicken", "Grilled chicken", (230, 28, 10, 8)),
        ]
    ]}
    return plan_from_component_c(menu, summary, energy_ceiling_kcal=2000, top_k=1)


def run(args):
    with TemporaryDirectory() as temp:
        workspace = Path(temp)
        original, crop, box = segment_meal(args, workspace)
        estimate = estimate_nutrition(args, workspace, original, crop)
        summary = summarize_intake(workspace, estimate, args.confirmed_fraction)
        plan = recommend_meal(summary)
    return {
        "A_crop_xyxy": box,
        "B_B11_estimate": estimate,
        "C_intake_summary": summary,
        "D_plan": plan,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "sam-checkpoint", "decoder-checkpoint", "clip-weights", "b11-checkpoint"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--confirmed-fraction", type=float, required=True)
    args = parser.parse_args()
    if not 0 < args.confirmed_fraction <= 1:
        parser.error("--confirmed-fraction must be greater than 0 and at most 1")
    for name in ("image", "sam_checkpoint", "decoder_checkpoint", "clip_weights", "b11_checkpoint"):
        path = getattr(args, name).resolve()
        if not path.is_file():
            parser.error(f"Missing {name}: {path}")
        setattr(args, name, path)
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
