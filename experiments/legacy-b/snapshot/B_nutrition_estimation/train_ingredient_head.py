"""Predict nutrients through ingredients: estimate the grams of each ingredient, then calculate the totals.

Usage:
    python B_nutrition_estimation/train_ingredient_head.py --mode direct     --name 016-ingredient-composition/P0-direct
    python B_nutrition_estimation/train_ingredient_head.py --mode ingredient --name 016-ingredient-composition/P1-ingredient
    python B_nutrition_estimation/train_ingredient_head.py --mode ingredient --ingredient-weight 0 --name ...
    python B_nutrition_estimation/train_ingredient_head.py --compare <run dir A> <run dir B>

Idea: a dish's nutrients are the sum over its ingredients of grams x nutrients per gram. In Nutrition5k the
dish labels are computed exactly this way. If the model predicts how many grams of each ingredient are on the
plate, the five totals follow from a fixed table instead of being guessed directly:
    mass      = sum_k grams_k
    nutrient  = sum_k grams_k * per_gram[k, nutrient]      (energy, protein, carbohydrate, fat)

Modes (same features, splits, seeds, optimizer, budget and evaluation code):
    direct       512 -> 128 (ReLU, dropout) -> 5 (Softplus): the existing head, as the matched baseline.
    ingredient   512 -> 128 (ReLU, dropout) -> K (Softplus) grams per ingredient -> fixed table -> 5 totals.
                 Ingredient loss: absolute error on each ingredient's grams. Most ingredients are absent from
                 a given dish, so this loss pulls every prediction toward 0 g (see experiment 016, P1).
    composition  512 -> 128 (ReLU, dropout) -> two outputs: total mass (Softplus) and the share of each
                 ingredient (softmax over K, shares add up to 1). grams = mass x share -> fixed table ->
                 5 totals. Ingredient loss: cross-entropy between true and predicted shares
                 (d2l.ai chapter 4, softmax regression), which does not reward predicting nothing.

Vocabulary and per-gram table: every ingredient that appears in a training dish (K = 191 for the current
splits). Per-gram values are total nutrient / total grams of that ingredient over training dishes only. An
ingredient seen only outside training uses the training-wide average per gram (affects 10 development rows).

Loss (ingredient and composition modes): L1 on the five totals, each divided by its training mean (as in train_head.py), plus
--ingredient-weight x the ingredient loss of the mode (ingredient: grams placed on the wrong ingredients as a
fraction of a typical dish; composition: cross-entropy of shares). Weight 0 keeps the ingredient structure but trains
only on the totals.

Model selection, seeds and outputs follow train_head.py (d2l.ai 3.6: keep the lowest development error epoch).
Outputs in experiments/<name>/: metrics.json, training_log.csv, dev_predictions_seed<N>.csv,
dev_ingredients_seed<N>.csv (ingredient mode: true and predicted grams of the largest ingredients per dish),
checkpoints/ (ignored by Git). The test split is never read.

--compare A B: paired plate-group bootstrap of the normalized nutrient error difference (A minus B) per seed,
using the saved development predictions. Negative values favor A.
"""

import argparse
import copy
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluate import TARGETS, evaluate, load_split, normalized_nutrient_mae, write_predictions

SPLITS = REPO_ROOT / "data" / "splits"
NUTRIENT_ORDER = ["energy_kcal", "protein_g", "carbohydrate_g", "fat_g"]  # TARGETS[1:]


def read_ingredients(metadata_path):
    """dish_id -> list of (ingredient name, grams, kcal, protein, carbohydrate, fat)."""
    dishes = {}
    with open(metadata_path, encoding="utf-8") as f:
        for row in csv.reader(f):
            items = []
            for i in range(6, len(row), 7):
                grams, kcal, fat, carb, prot = (float(x) for x in row[i + 2:i + 7])
                items.append((row[i + 1], grams, kcal, prot, carb, fat))
            dishes[row[0]] = items
    return dishes


def build_vocabulary(train_ids, dishes):
    """Ingredient list (by total training grams) and per-gram table, from training dishes only."""
    totals = defaultdict(lambda: np.zeros(5))  # grams, kcal, protein, carbohydrate, fat
    for d in train_ids:
        for name, *values in dishes[d]:
            totals[name] += values
    vocab = sorted(totals, key=lambda n: -totals[n][0])
    per_gram = np.array([totals[n][1:] / max(totals[n][0], 1e-9) for n in vocab], dtype=np.float32)
    overall = sum(totals.values())
    return vocab, per_gram, (overall[1:] / overall[0]).astype(np.float32)


def gram_matrix(ids, dishes, index):
    g = np.zeros((len(ids), len(index)), dtype=np.float32)
    for r, d in enumerate(ids):
        for name, grams, *_ in dishes[d]:
            if name in index:
                g[r, index[name]] += grams
    return g


class IngredientHead(nn.Module):
    def __init__(self, n_in, hidden, dropout, per_gram, gram_scale):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, len(per_gram)), nn.Softplus())
        self.register_buffer("per_gram", torch.tensor(per_gram))      # K x 4
        self.register_buffer("gram_scale", torch.tensor(gram_scale))  # K, typical grams per ingredient

    def forward(self, x):
        grams = self.net(x) * self.gram_scale
        totals = torch.cat([grams.sum(dim=1, keepdim=True), grams @ self.per_gram], dim=1)  # TARGETS order
        return totals, grams


class CompositionHead(nn.Module):
    """How much food (total mass) and what it is (share of each ingredient), predicted separately."""

    def __init__(self, n_in, hidden, dropout, per_gram, mean_mass):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.mass = nn.Sequential(nn.Linear(hidden, 1), nn.Softplus())
        self.share_logits = nn.Linear(hidden, len(per_gram))
        self.register_buffer("per_gram", torch.tensor(per_gram))
        self.mean_mass = mean_mass

    def forward(self, x):
        h = self.body(x)
        mass = self.mass(h) * self.mean_mass                           # n x 1, grams
        log_share = torch.log_softmax(self.share_logits(h), dim=1)     # n x K, shares add up to 1
        grams = mass * log_share.exp()
        totals = torch.cat([mass, grams @ self.per_gram], dim=1)       # TARGETS order
        return totals, (grams, log_share)


class DirectHead(nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, len(TARGETS)), nn.Softplus())

    def forward(self, x):
        return self.net(x), None  # outputs are totals divided by training means


def train_one_seed(seed, args, data, target_mean, per_gram, gram_scale, mean_mass):
    torch.manual_seed(seed)
    n_in = data["x_train"].shape[1]
    if args.mode == "ingredient":
        model = IngredientHead(n_in, args.hidden, args.dropout, per_gram, gram_scale)
    elif args.mode == "composition":
        model = CompositionHead(n_in, args.hidden, args.dropout, per_gram, mean_mass)
    else:
        model = DirectHead(n_in, args.hidden, args.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(seed)
    tm = torch.tensor(target_mean, dtype=torch.float32)

    def totals_in_units(out):
        return out * tm if args.mode == "direct" else out

    best, log, n = {"score": float("inf")}, [], len(data["x_train"])
    for epoch in range(1, args.epochs + 1):
        model.train()
        sums = {"total": 0.0, "totals_part": 0.0, "ingredient_part": 0.0}
        for idx in torch.randperm(n, generator=generator).split(args.batch_size):
            optimizer.zero_grad()
            out, grams = model(data["x_train"][idx])
            totals_loss = (torch.abs(totals_in_units(out) - data["y_train"][idx]) / tm).mean()
            loss = totals_loss
            ing_loss = torch.tensor(0.0)
            if args.mode == "ingredient":
                ing_loss = torch.abs(grams - data["g_train"][idx]).sum(dim=1).mean() / mean_mass
            elif args.mode == "composition":
                true_g = data["g_train"][idx]
                true_share = true_g / true_g.sum(dim=1, keepdim=True).clamp(min=1e-6)
                ing_loss = -(true_share * grams[1]).sum(dim=1).mean()  # cross-entropy with the true shares
            loss = totals_loss + args.ingredient_weight * ing_loss
            loss.backward()
            optimizer.step()
            k = len(idx)
            sums["total"] += loss.item() * k
            sums["totals_part"] += totals_loss.item() * k
            sums["ingredient_part"] += ing_loss.item() * k
        model.eval()
        with torch.no_grad():
            out, grams = model(data["x_dev"])
            pred = totals_in_units(out).numpy()
            if args.mode == "composition":
                grams = grams[0]
        score = normalized_nutrient_mae(data["y_dev_np"], pred, target_mean)
        log.append({"seed": seed, "epoch": epoch, **{f"train_{k}": round(v / n, 5) for k, v in sums.items()},
                    "dev_score": round(score, 5)})
        if score < best["score"]:
            best = {"score": score, "epoch": epoch, "state": copy.deepcopy(model.state_dict()), "pred": pred,
                    "grams": None if grams is None else grams.numpy()}
    model.load_state_dict(best["state"])
    return model, best, log


def ingredient_metrics(true_g, pred_g):
    """How well the grams are placed on the right ingredients (development set).

    correct_share_pct: per dish, the share of the true food weight that the prediction assigns to the right
    ingredient (sum over ingredients of min(predicted, true) / true total), averaged over dishes.
    largest_ingredient_correct_pct: how often the ingredient with the most predicted grams is the dish's
    heaviest true ingredient.
    """
    has_food = true_g.sum(axis=1) > 0
    overlap = np.minimum(pred_g, true_g).sum(axis=1)[has_food] / true_g.sum(axis=1)[has_food]
    top_true = true_g.argmax(axis=1)
    return {
        "correct_share_pct": round(float(100 * overlap.mean()), 1),
        "largest_ingredient_correct_pct": round(float(100 * np.mean(pred_g.argmax(axis=1)[has_food] == top_true[has_food])), 1),
    }


def write_ingredients(path, ids, vocab, true_g, pred_g, top=5):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dish_id", "true_top_ingredients_g", "predicted_top_ingredients_g"])
        for i, d in enumerate(ids):
            def fmt(row):
                order = np.argsort(-row)[:top]
                return "; ".join(f"{vocab[k]} {row[k]:.0f}" for k in order if row[k] >= 0.5)
            w.writerow([d, fmt(true_g[i]), fmt(pred_g[i])])


def paired_compare(run_a, run_b, n_boot=1000):
    """Paired plate-group bootstrap of normalized nutrient error, run A minus run B, per seed."""
    a_metrics = json.loads((Path(run_a) / "metrics.json").read_text(encoding="utf-8"))
    target_mean = np.array([a_metrics["train_mean"][t] for t in TARGETS])
    result = {}
    for seed in a_metrics["per_seed"]:
        def load(run):
            with open(Path(run) / f"dev_predictions_seed{seed}.csv", encoding="utf-8") as f:
                rows = sorted(csv.DictReader(f), key=lambda r: r["dish_id"])
            ids = [r["dish_id"] for r in rows]
            groups = [r["plate_group"] for r in rows]
            y = np.array([[float(r[f"true_{t}"]) for t in TARGETS] for r in rows])
            p = np.array([[float(r[f"pred_{t}"]) for t in TARGETS] for r in rows])
            return ids, groups, y, p
        ids_a, groups, y, pa = load(run_a)
        ids_b, _, _, pb = load(run_b)
        assert ids_a == ids_b, "runs must use the same development dishes"
        rng = np.random.default_rng(0)
        names = sorted(set(groups))
        rows_of = defaultdict(list)
        for i, g in enumerate(groups):
            rows_of[g].append(i)
        deltas = []
        for _ in range(n_boot):
            idx = np.concatenate([rows_of[names[k]] for k in rng.choice(len(names), len(names), replace=True)])
            deltas.append(normalized_nutrient_mae(y[idx], pa[idx], target_mean)
                          - normalized_nutrient_mae(y[idx], pb[idx], target_mean))
        point = normalized_nutrient_mae(y, pa, target_mean) - normalized_nutrient_mae(y, pb, target_mean)
        low, high = np.percentile(deltas, [2.5, 97.5])
        result[seed] = {"delta": round(float(point), 4), "ci95": [round(float(low), 4), round(float(high), 4)],
                        "favors_a": bool(high < 0)}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", default=str(REPO_ROOT.parent / "data" / "nutrition5k" / "features"
                                             / "clip_vitb32_original.npz"))
    p.add_argument("--data-root", default=str(REPO_ROOT.parent / "data" / "nutrition5k"))
    p.add_argument("--mode", choices=["direct", "ingredient", "composition"], default="composition")
    p.add_argument("--ingredient-weight", type=float, default=1.0)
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
    data_npz = np.load(feat_path)
    row_of = {d: i for i, d in enumerate(data_npz["dish_ids"])}
    features = data_npz["features"].astype(np.float32)
    dishes = read_ingredients(Path(args.data_root) / "metadata" / "dish_metadata_cafe1.csv")

    train_ids, _, y_train = load_split(SPLITS / "train.csv")
    dev_ids, dev_groups, y_dev = load_split(SPLITS / "dev.csv")
    vocab, per_gram, _ = build_vocabulary(train_ids, dishes)
    index = {n: k for k, n in enumerate(vocab)}
    g_train, g_dev = gram_matrix(train_ids, dishes, index), gram_matrix(dev_ids, dishes, index)

    x_train = features[[row_of[d] for d in train_ids]]
    x_dev = features[[row_of[d] for d in dev_ids]]
    mu, sigma = x_train.mean(axis=0), x_train.std(axis=0) + 1e-6
    target_mean = y_train.mean(axis=0)
    mean_mass = float(target_mean[0])
    gram_scale = (g_train.mean(axis=0) + 1.0).astype(np.float32)  # typical grams per ingredient (+1 g)

    data = {"x_train": torch.tensor((x_train - mu) / sigma), "x_dev": torch.tensor((x_dev - mu) / sigma),
            "y_train": torch.tensor(y_train, dtype=torch.float32), "y_dev_np": y_dev,
            "g_train": torch.tensor(g_train)}

    name = args.name or f"ingredient-{args.mode}"
    out = REPO_ROOT / "experiments" / name
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)

    per_seed, logs = {}, []
    for seed in args.seeds:
        model, best, log = train_one_seed(seed, args, data, target_mean, per_gram, gram_scale, mean_mass)
        logs += log
        entry = {"best_epoch": best["epoch"], "dev": evaluate(y_dev, best["pred"], dev_groups, target_mean)}
        if best["grams"] is not None:
            entry["ingredients"] = ingredient_metrics(g_dev, best["grams"])
            write_ingredients(out / f"dev_ingredients_seed{seed}.csv", dev_ids, vocab, g_dev, best["grams"])
        per_seed[seed] = entry
        torch.save({"state_dict": model.state_dict(), "input_mean": mu, "input_std": sigma, "vocab": vocab,
                    "args": vars(args)}, out / "checkpoints" / f"seed{seed}.pt")
        write_predictions(out / f"dev_predictions_seed{seed}.csv", dev_ids, dev_groups, y_dev, best["pred"])
        print(f"seed {seed}: best epoch {best['epoch']}, normalized nutrient error "
              f"{entry['dev']['normalized_nutrient_mae']:.4f}", flush=True)

    scores = np.array([s["dev"]["normalized_nutrient_mae"] for s in per_seed.values()])
    summary = {"normalized_nutrient_mae_mean": round(float(scores.mean()), 4),
               "normalized_nutrient_mae_std": round(float(scores.std(ddof=1)), 4) if len(scores) > 1 else None}
    for t in TARGETS:
        summary[f"mae_{t}_mean"] = round(float(np.mean([s["dev"]["mae"][t] for s in per_seed.values()])), 2)
    metrics = {
        "settings": vars(args),
        "n_ingredients": len(vocab),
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
    if args.mode != "direct":
        with open(out / "ingredient_table.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ingredient", "train_mean_grams_per_dish", *[f"{n}_per_gram" for n in NUTRIENT_ORDER]])
            for k, n in enumerate(vocab):
                w.writerow([n, round(float(g_train[:, k].mean()), 3), *[round(float(v), 5) for v in per_gram[k]]])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
