"""Learn from plates photographed before and after food was added.

Usage:
    python B_nutrition_estimation/train_sequence_pairs.py --name 018-sequential-differences/S0-direct
    python B_nutrition_estimation/train_sequence_pairs.py --difference-weight 1 --name 018-sequential-differences/S2-difference-w1
    python B_nutrition_estimation/train_sequence_pairs.py --compare <run dir A> <run dir B>

Idea: Nutrition5k photographed most plates several times while ingredients were added. In the training split,
1,911 of 2,135 dishes belong to such a sequence, giving 1,389 consecutive "before -> after" pairs. Within a pair
the plate, bowl, lighting and earlier food are the same, so the change in the labels is caused only by the
added food. The pairs are used as an extra training signal; prediction still uses one photo.

Extra loss terms (each optional, added to the usual loss on the five totals):
    difference   |(prediction after - prediction before) - (true after - true before)|, each target divided
                 by its training mean (same scale as the totals loss).
    order        max(0, prediction before - prediction after) / training mean: adding food should not lower
                 any prediction.
    added        From the difference of the two photos' hidden features (after - before), a linear layer
                 predicts which ingredients were added (softmax over the training ingredients); cross-entropy
                 with the true added grams' shares (d2l.ai chapter 4). Teaches the network to represent what
                 changed between the photos.

The network and settings match experiment 016's direct head (P0): frozen CLIP ViT-B/32 features, 512 -> 128
(ReLU, dropout 0.5) -> 5 (Softplus), AdamW, learning rate 0.001, weight decay 0.001, batch 32, 30 epochs, best
development epoch, seeds 0, 1, 2. With all weights 0 the training is identical to P0. Each training step uses one
batch of dishes and, when a pair term is on, one batch of 32 pairs. Pairs come from training plates only; the
test split is never read.

Also reported on the development pairs (diagnostic, not used for selection): error of the predicted change and
how often a later photo is predicted lighter than the earlier one.
"""

import argparse
import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import TARGETS, evaluate, load_split, normalized_nutrient_mae, write_predictions
from B_nutrition_estimation.train_ingredient_head import (build_vocabulary, gram_matrix, paired_compare,
                                                         read_ingredients)

SPLITS = REPO_ROOT / "data" / "splits"


def consecutive_pairs(ids, groups):
    """(before, after) row indices of consecutive dishes on the same plate; dish ids are capture times."""
    order = sorted(range(len(ids)), key=lambda i: (groups[i], int(ids[i].replace("dish_", ""))))
    return np.array([(a, b) for a, b in zip(order, order[1:]) if groups[a] == groups[b]], dtype=np.int64)


def contains(before, after):
    """True if every ingredient on the earlier plate is still on the later one (within 5% or 1 g)."""
    return all(after.get(name, 0.0) >= grams * 0.95 - 1.0 for name, grams in before.items())


def checked_pairs(ids, groups, dishes, jumps, max_gap_seconds=120):
    """Before -> after pairs that are clean additions on the same plate, with the plate of each pair.

    A neighbouring step is clean if the photos are at most max_gap_seconds apart and every earlier ingredient
    is still there. jumps="short": clean neighbouring steps only. jumps="all": also every longer jump within a
    plate (first -> third photo and so on) whose steps are all clean and whose earlier ingredients are all
    still on the later plate. Uses only labels and capture times, never model errors.
    """
    plates = {}
    for i, g in enumerate(groups):
        plates.setdefault(g, []).append(i)
    grams = []
    for d in ids:
        totals = {}
        for name, g, *_ in dishes[d]:
            totals[name] = totals.get(name, 0.0) + g
        grams.append(totals)
    time = [int(d.replace("dish_", "")) for d in ids]
    pairs, plate_of = [], []
    for k, (g, rows) in enumerate(sorted(plates.items())):
        rows = sorted(rows, key=lambda i: time[i])
        step_ok = [time[b] - time[a] <= max_gap_seconds and contains(grams[a], grams[b])
                   for a, b in zip(rows, rows[1:])]
        for s in range(len(rows) - 1):
            last = s + 2 if jumps == "short" else len(rows)
            for e in range(s + 1, last):
                if not step_ok[e - 1]:
                    break  # a broken step also breaks every longer jump across it
                if contains(grams[rows[s]], grams[rows[e]]):
                    pairs.append((rows[s], rows[e]))
                    plate_of.append(k)
    return np.array(pairs, dtype=np.int64), np.array(plate_of, dtype=np.int64)


class PairHead(nn.Module):
    def __init__(self, n_in, hidden, dropout, n_ingredients):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.out = nn.Sequential(nn.Linear(hidden, len(TARGETS)), nn.Softplus())
        # Used only by the "added" loss. Initialized from its own generator so the global random state (and
        # therefore every dropout mask) is the same as in 016's direct head.
        with torch.random.fork_rng():
            torch.manual_seed(2000)
            self.added = nn.Linear(hidden, n_ingredients)

    def forward(self, x):
        h = self.body(x)
        return self.out(h), h  # outputs are totals divided by training means


def train_one_seed(seed, args, data, n_ingredients):
    torch.manual_seed(seed)
    model = PairHead(data["x_train"].shape[1], args.hidden, args.dropout, n_ingredients)
    if args.added_weight == 0:  # keep the parameter count of P0 when the layer is unused
        model.added.requires_grad_(False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(seed)
    pair_generator = torch.Generator().manual_seed(1000 + seed)  # separate, so P0's batches are unchanged
    y = data["y_train_scaled"]
    pairs, added_share = data["pairs"], data["added_share"]
    use_pairs = args.difference_weight > 0 or args.order_weight > 0 or args.added_weight > 0
    pair_order, pair_pos = torch.randperm(len(pairs), generator=pair_generator), 0
    if args.plate_balanced:  # pick plates evenly, then a random pair within the plate
        _, first, count = np.unique(data["pair_plate"], return_index=True, return_counts=True)
        first, count = torch.tensor(first), torch.tensor(count)

    def next_pairs():
        nonlocal pair_order, pair_pos
        if args.plate_balanced:
            plate = torch.randint(len(first), (args.batch_size,), generator=pair_generator)
            offset = (torch.rand(args.batch_size, generator=pair_generator) * count[plate]).long()
            return first[plate] + offset
        if pair_pos + args.batch_size > len(pairs):
            pair_order, pair_pos = torch.randperm(len(pairs), generator=pair_generator), 0
        pair_pos += args.batch_size
        return pair_order[pair_pos - args.batch_size:pair_pos]

    best, log, n = {"score": float("inf")}, [], len(data["x_train"])
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = dict.fromkeys(["total", "totals_part", "difference_part", "order_part", "added_part"], 0.0)
        for idx in torch.randperm(n, generator=generator).split(args.batch_size):
            optimizer.zero_grad()
            out, _ = model(data["x_train"][idx])
            totals_loss = (torch.abs(out * data["target_mean"] - data["y_train"][idx]) / data["target_mean"]).mean()
            parts = {"difference_part": torch.tensor(0.0), "order_part": torch.tensor(0.0),
                     "added_part": torch.tensor(0.0)}
            if use_pairs:
                p = next_pairs()
                before, after = pairs[p, 0], pairs[p, 1]
                out_b, h_b = model(data["x_train"][before])
                out_a, h_a = model(data["x_train"][after])
                parts["difference_part"] = torch.abs((out_a - out_b) - (y[after] - y[before])).mean()
                parts["order_part"] = torch.relu(out_b - out_a).mean()
                share = added_share[p]
                has_added = share.sum(dim=1) > 0
                if has_added.any():
                    log_share = torch.log_softmax(model.added(h_a - h_b), dim=1)
                    parts["added_part"] = -(share * log_share).sum(dim=1)[has_added].mean()
            loss = (totals_loss + args.difference_weight * parts["difference_part"]
                    + args.order_weight * parts["order_part"] + args.added_weight * parts["added_part"])
            loss.backward()
            optimizer.step()
            k = len(idx)
            sums["total"] += loss.item() * k
            sums["totals_part"] += totals_loss.item() * k
            for name, value in parts.items():
                sums[name] += value.item() * k
        model.eval()
        with torch.no_grad():
            pred = (model(data["x_dev"])[0] * data["target_mean"]).numpy()
        score = normalized_nutrient_mae(data["y_dev"], pred, data["target_mean"].numpy())
        log.append({"seed": seed, "epoch": epoch, **{f"train_{k}": round(v / n, 5) for k, v in sums.items()},
                    "dev_score": round(score, 5)})
        if score < best["score"]:
            best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict()), "pred": pred}
    model.load_state_dict(best["state"])
    return model, best, log


def pair_diagnostics(y, pred, pairs, target_mean):
    """On development pairs: error of the predicted change, and how often 'after' is predicted lighter."""
    b, a = pairs[:, 0], pairs[:, 1]
    true_change, pred_change = y[a] - y[b], pred[a] - pred[b]
    change_error = np.abs(pred_change - true_change).mean(axis=0) / target_mean
    return {
        "n_pairs": int(len(pairs)),
        "change_error_pct_of_mean": {t: round(float(100 * v), 1) for t, v in zip(TARGETS, change_error)},
        "after_predicted_lighter_pct": round(float(100 * np.mean(pred_change[:, 0] < 0)), 1),
        "after_truly_lighter_pct": round(float(100 * np.mean(true_change[:, 0] < 0)), 1),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default=str(REPO_ROOT.parent / "data" / "nutrition5k" / "features"
                                             / "clip_vitb32_original.npz"))
    p.add_argument("--data-root", default=str(REPO_ROOT.parent / "data" / "nutrition5k"))
    p.add_argument("--difference-weight", type=float, default=0.0)
    p.add_argument("--order-weight", type=float, default=0.0)
    p.add_argument("--jumps", choices=["neighbours-unchecked", "short", "all", "calorie-lens"],
                   default="neighbours-unchecked",
                   help="neighbours-unchecked: every neighbouring pair (S1-S5); short: checked neighbouring "
                        "pairs; all: checked neighbouring pairs and longer jumps within a plate (S6, S7); "
                        "calorie-lens: the pair list from plate_sequences.py (S8)")
    p.add_argument("--pairs-file", default=str(SPLITS / "train_sequence_pairs.csv"))
    p.add_argument("--plate-balanced", action="store_true",
                   help="sample plates evenly, then a random pair within the plate")
    p.add_argument("--added-weight", type=float, default=0.0)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--name", default=None)
    p.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"))
    args = p.parse_args()

    if args.compare:
        print(json.dumps(paired_compare(*args.compare), indent=2))
        return

    feat_path = Path(args.features)
    npz = np.load(feat_path)
    row_of = {d: i for i, d in enumerate(npz["dish_ids"])}
    features = npz["features"].astype(np.float32)
    dishes = read_ingredients(Path(args.data_root) / "metadata" / "dish_metadata_cafe1.csv")

    train_ids, train_groups, y_train = load_split(SPLITS / "train.csv")
    dev_ids, dev_groups, y_dev = load_split(SPLITS / "dev.csv")
    vocab, _, _ = build_vocabulary(train_ids, dishes)
    g_train = gram_matrix(train_ids, dishes, {n: k for k, n in enumerate(vocab)})

    if args.jumps == "neighbours-unchecked":  # experiment 018 S1-S5
        pairs = consecutive_pairs(train_ids, train_groups)
        pair_plate = np.zeros(len(pairs), dtype=np.int64)
    elif args.jumps == "calorie-lens":  # pair list from plate_sequences.py (calorie-lens method)
        row = {d: i for i, d in enumerate(train_ids)}
        with open(args.pairs_file, encoding="utf-8") as stream:
            listed = list(csv.DictReader(stream))  # ordered by chain
        pairs = np.array([(row[r["before_dish_id"]], row[r["after_dish_id"]]) for r in listed], dtype=np.int64)
        pair_plate = np.unique([r["chain"] for r in listed], return_inverse=True)[1].astype(np.int64)
    else:
        pairs, pair_plate = checked_pairs(train_ids, train_groups, dishes, args.jumps)
    dev_pairs = consecutive_pairs(dev_ids, dev_groups)
    added = np.clip(g_train[pairs[:, 1]] - g_train[pairs[:, 0]], 0, None)
    if args.jumps != "neighbours-unchecked":
        added[added.sum(axis=1) < 1.0] = 0  # nothing added: used for the change only, not for "what was added"
    added_share = added / np.maximum(added.sum(axis=1, keepdims=True), 1e-6)
    print(f"training pairs: {len(pairs)} ({args.jumps}), with food added: {int((added.sum(axis=1) > 0).sum())}",
          flush=True)

    x_train = features[[row_of[d] for d in train_ids]]
    x_dev = features[[row_of[d] for d in dev_ids]]
    mu, sigma = x_train.mean(axis=0), x_train.std(axis=0) + 1e-6
    target_mean = y_train.mean(axis=0)
    tm = torch.tensor(target_mean, dtype=torch.float32)

    data = {"x_train": torch.tensor((x_train - mu) / sigma), "x_dev": torch.tensor((x_dev - mu) / sigma),
            "y_train": torch.tensor(y_train, dtype=torch.float32),
            "y_train_scaled": torch.tensor(y_train, dtype=torch.float32) / tm, "y_dev": y_dev,
            "target_mean": tm, "pairs": torch.tensor(pairs), "added_share": torch.tensor(added_share),
            "pair_plate": pair_plate}

    name = args.name or "sequence-pairs"
    out = REPO_ROOT / "experiments" / name
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    per_seed, logs = {}, []
    for seed in args.seeds:
        model, best, log = train_one_seed(seed, args, data, len(vocab))
        logs += log
        per_seed[seed] = {"best_epoch": best["epoch"],
                          "dev": evaluate(y_dev, best["pred"], dev_groups, target_mean),
                          "dev_pairs": pair_diagnostics(y_dev, best["pred"], dev_pairs, target_mean)}
        torch.save({"state_dict": model.state_dict(), "input_mean": mu, "input_std": sigma, "args": vars(args)},
                   out / "checkpoints" / f"seed{seed}.pt")
        write_predictions(out / f"dev_predictions_seed{seed}.csv", dev_ids, dev_groups, y_dev, best["pred"])
        print(f"seed {seed}: best epoch {best['epoch']}, normalized nutrient error "
              f"{per_seed[seed]['dev']['normalized_nutrient_mae']:.4f}", flush=True)

    scores = np.array([s["dev"]["normalized_nutrient_mae"] for s in per_seed.values()])
    summary = {"normalized_nutrient_mae_mean": round(float(scores.mean()), 4),
               "normalized_nutrient_mae_std": round(float(scores.std(ddof=1)), 4) if len(scores) > 1 else None}
    for t in TARGETS:
        summary[f"mae_{t}_mean"] = round(float(np.mean([s["dev"]["mae"][t] for s in per_seed.values()])), 2)
    summary["after_predicted_lighter_pct_mean"] = round(float(np.mean(
        [s["dev_pairs"]["after_predicted_lighter_pct"] for s in per_seed.values()])), 1)
    metrics = {
        "settings": vars(args),
        "n_train_pairs": int(len(pairs)), "n_dev_pairs": int(len(dev_pairs)), "n_ingredients": len(vocab),
        "features_sha256_first16": hashlib.sha256(feat_path.read_bytes()).hexdigest()[:16],
        "split_files_sha256_first16": {f: hashlib.sha256((SPLITS / f).read_bytes()).hexdigest()[:16]
                                       for f in ("train.csv", "dev.csv")},
        "n_train": len(train_ids), "n_dev": len(dev_ids), "torch": torch.__version__,
        "train_mean": {t: round(float(v), 4) for t, v in zip(TARGETS, target_mean)},
        "per_seed": per_seed, "summary": summary,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with open(out / "training_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(logs[0]))
        w.writeheader()
        w.writerows(logs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
