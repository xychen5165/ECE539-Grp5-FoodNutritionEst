"""One training-batch B7 memory/update check; never load development labels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import sys
import time
import numpy as np
import open_clip
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from B_nutrition_estimation.train_full_visual_clip import (
    B7Model, PairedImages, parameter_fingerprint, selected_visual_parameters)
from src.evaluate import load_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--clip-cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, required=True)
    args = parser.parse_args()
    report = {'batch_size': args.batch_size, 'development_labels_read': False,
              'final_test_accessed': False, 'status': 'started'}
    started = time.perf_counter()
    try:
        random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        ids, _, labels = load_split(ROOT / 'data/splits/train.csv')
        assert len(ids) == 2135
        with np.load(args.input_root/'clip_original.npz', allow_pickle=False) as f:
            original = f['features'][:len(ids)].copy()
        with np.load(args.input_root/'clip_crop.npz', allow_pickle=False) as f:
            crop = f['features'][:len(ids)].copy()
        base, _, preprocess = open_clip.create_model_and_transforms(
            'ViT-B-32', pretrained='openai', cache_dir=str(args.clip_cache))
        for p in base.parameters():
            p.requires_grad = False
        model = B7Model(base.visual, original.mean(0), original.std(0)+1e-6,
                        crop.mean(0), crop.std(0)+1e-6).cuda()
        selected = selected_visual_parameters(model.visual)
        assert sum(p.numel() for _, p in selected) == 87849216
        text = [(n, p) for n, p in base.named_parameters() if not n.startswith('visual.')]
        text_before = parameter_fingerprint(text)
        visual_before = {n: parameter_fingerprint([(n, p)]) for n, p in selected}
        model.set_clip_trainable(True)
        assert all(p.requires_grad for p in model.visual.parameters())
        assert all(not p.requires_grad for _, p in text)
        optimizer = torch.optim.AdamW([
            {'params': list(model.head_parameters()), 'lr': 1e-3},
            {'params': [p for _, p in selected], 'lr': 1e-6}], weight_decay=1e-3)
        opt_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
        assert not opt_ids.intersection(id(p) for _, p in text)
        dataset = PairedImages(ids[:args.batch_size], labels[:args.batch_size]/labels.mean(0),
                               args.input_root, preprocess)
        original_batch, crop_batch, truth, _ = next(iter(DataLoader(dataset, batch_size=args.batch_size)))
        torch.cuda.reset_peak_memory_stats()
        scaler = torch.amp.GradScaler('cuda')
        model.train()
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            output = model(original_batch.cuda(), crop_batch.cuda(), True)
            loss = torch.nn.functional.l1_loss(output, truth.cuda())
        assert torch.isfinite(loss) and torch.isfinite(output).all() and (output >= 0).all()
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update()
        torch.cuda.synchronize()
        changed = [n for n, p in selected if parameter_fingerprint([(n, p)]) != visual_before[n]]
        assert changed and all(any(n.startswith(f'transformer.resblocks.{i}.') for n in changed)
                               for i in range(12))
        assert parameter_fingerprint(text) == text_before
        report.update(status='passed', selected_visual_parameters=87849216, head_parameters=66309,
                      changed_visual_parameter_names=changed, text_tower_unchanged=True,
                      optimizer_excludes_text=True, both_views_share_visual=True,
                      output_shape=list(output.shape), loss=float(loss.detach()),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      gpu=torch.cuda.get_device_name(0))
    except torch.cuda.OutOfMemoryError as error:
        report.update(status='out_of_memory', error=str(error))
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        report['seconds'] = time.perf_counter()-started
        args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    if report['status'] != 'passed':
        sys.exit(42 if report['status']=='out_of_memory' else 1)


if __name__ == '__main__':
    main()
