"""Photo-only food list: can the model's own food guess help, without any user input? (pilot, frozen features)

Usage (repository root): .venv/Scripts/python.exe experiments/025-automatic-food-list/code/train_auto_list.py

023 showed that a correct list of the visible foods lowers the error a lot (0.338 -> 0.290), but a hard yes/no list
guessed by a model makes it much worse (0.458): one wrong guess sends the grams to the wrong food. Here everything is
photo-only (no tapping); the matched photo-only references are 023's C1 (0.338, all 191 ingredients) and C2 (0.337,
the day's 65-item menu, which the app knows without asking the user).

Food guess: one yes/no output per ingredient (binary cross-entropy), frozen CLIP ViT-B/32 features, same settings as
023. For training dishes the guesses are made by 5 models that never saw the dish (5-fold split by plate group;
"cross-fitting"), so the main model trains on guesses as good as it will get on new photos. Development dishes use a
guess model trained on all training dishes.

Conditions (settings, features, lists and seeds as 023; hidden-type ingredients always on the list):
- A1 soft list: share score of each visible food + log(its guessed probability) (a weak guess shrinks the food's share
  smoothly instead of removing it); no menu.
- A2 soft list + menu: as A1, foods off the day's 65-item menu removed.
- A3 hard list, trained on its own guesses: the list is the guessed foods (probability >= 0.3, at least one; on the
  menu), trained with the cross-fitted guesses so the model learns how far to trust them.
- A4 soft list + menu, trained on the true list half the time and on its guesses the other half.
Output: experiments/025-automatic-food-list/<condition>/ (same format as other runs) and summary.json.
"""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location(
    "menu023", ROOT / "experiments/023-menu-aware-composition/code/train_menu_head.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
from src.evaluate import load_split
from B_nutrition_estimation.train_ingredient_head import (build_vocabulary, gram_matrix, ingredient_metrics,
                                                          paired_compare, read_ingredients)

OUT = ROOT / "experiments" / "025-automatic-food-list"
REF = ROOT / "experiments" / "023-menu-aware-composition"
FOLDS, THRESHOLD = 5, 0.3


def guess_model(x, target, x_eval, seed):
    """Food guess (one yes/no per ingredient); fixed 30 epochs (no development data used to choose)."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], m.HIDDEN), nn.ReLU(), nn.Dropout(m.DROPOUT),
                        nn.Linear(m.HIDDEN, target.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=m.LR, weight_decay=m.WD)
    gen = torch.Generator().manual_seed(seed)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(m.EPOCHS):
        net.train()
        for idx in torch.randperm(len(x), generator=gen).split(m.BATCH):
            opt.zero_grad()
            loss_fn(net(x[idx]), target[idx]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(x_eval)).numpy()


class SoftHead(nn.Module):
    """023's composition head; share score + log(food guess) for visible foods, list mask for the rest."""

    def __init__(self, n_in, per_gram, mean_mass):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, m.HIDDEN), nn.ReLU(), nn.Dropout(m.DROPOUT))
        self.mass = nn.Sequential(nn.Linear(m.HIDDEN, 1), nn.Softplus())
        self.share_logits = nn.Linear(m.HIDDEN, len(per_gram))
        self.register_buffer("per_gram", torch.tensor(per_gram))
        self.mean_mass = mean_mass

    def forward(self, x, lists, log_guess=None):
        h = self.body(x)
        mass = self.mass(h) * self.mean_mass
        logits = self.share_logits(h)
        if log_guess is not None:
            logits = logits + log_guess
        logits = logits.masked_fill(~lists, float("-inf"))
        log_share = torch.log_softmax(logits, dim=1)
        grams = mass * log_share.exp()
        return torch.cat([mass, grams @ self.per_gram], dim=1), grams, log_share


def main():
    npz = np.load(m.FEATURES)
    row = {k: i for i, k in enumerate(npz["dish_ids"])}
    feats = npz["features"].astype(np.float32)
    dishes = read_ingredients(m.DATA / "metadata" / "dish_metadata_cafe1.csv")
    train_ids, train_groups, y_train = load_split(m.SPLITS / "train.csv")
    dev_ids, dev_groups, y_dev = load_split(m.SPLITS / "dev.csv")
    vocab, per_gram, _ = build_vocabulary(train_ids, dishes)
    index = {n: k for k, n in enumerate(vocab)}
    g_train, g_dev = gram_matrix(train_ids, dishes, index), gram_matrix(dev_ids, dishes, index)
    x_train, x_dev = feats[[row[i] for i in train_ids]], feats[[row[i] for i in dev_ids]]
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-6
    xt, xd = torch.tensor((x_train - mu) / sd), torch.tensor((x_dev - mu) / sd)
    hidden = np.array([any(w in n.lower() for w in m.HIDDEN_WORDS) for n in vocab])
    freq = (g_train > 0).sum(0).astype(float) + 1.0
    target_mean = y_train.mean(0)
    vis_train = torch.tensor(((g_train > 0) & ~hidden).astype(np.float32))

    # Cross-fitted guesses for training dishes (folds by plate group), full-training guesses for development dishes.
    groups = np.array(train_groups)
    names = np.unique(groups)
    fold_of_group = dict(zip(np.random.default_rng(0).permutation(names), np.arange(len(names)) % FOLDS))
    fold = np.array([fold_of_group[g] for g in groups])
    guess_train = np.zeros_like(g_train)
    for f in range(FOLDS):
        guess_train[fold == f] = guess_model(xt[fold != f], vis_train[fold != f], xt[fold == f], seed=100 + f)
    guess_dev = guess_model(xt, vis_train, xd, seed=100)
    menus_dev = m.draw_menus(g_dev, freq, np.random.default_rng(0))         # same development menus as 023

    def lists_from(guess, menus, hard):
        visible_ok = (menus if menus is not None else np.ones_like(guess, dtype=bool)) & ~hidden
        if not hard:
            return visible_ok | hidden
        p = np.where(visible_ok, guess, 0.0)
        chosen = p >= THRESHOLD
        chosen[np.arange(len(p)), p.argmax(axis=1)] = True
        return chosen | hidden

    def log_guess(guess):
        return torch.tensor(np.where(hidden, 0.0, np.log(np.clip(guess, 1e-4, 1.0))).astype(np.float32))

    true_lists_train = m.tapped_lists(g_train, hidden) if hasattr(m, "tapped_lists") else ((g_train > 0) & ~hidden) | hidden
    stats = {}
    for name, guess, menus in (("train (cross-fitted)", guess_train, None), ("dev", guess_dev, menus_dev)):
        visible = (g_train if name.startswith("train") else g_dev) > 0
        visible &= ~hidden
        chosen = lists_from(guess, menus, True) & ~hidden
        stats[name] = {"true_visible_found": round(float((chosen & visible).sum() / visible.sum()), 3),
                       "kept_that_are_true": round(float((chosen & visible).sum() / chosen.sum()), 3)}

    conditions = {
        "A1-soft-list": dict(menu=False, hard=False, mix=False),
        "A2-soft-list-menu": dict(menu=True, hard=False, mix=False),
        "A3-hard-list-trained-on-guesses": dict(menu=True, hard=True, mix=False),
        "A4-soft-list-menu-mixed-training": dict(menu=True, hard=False, mix=True),
    }
    tm = torch.tensor(target_mean, dtype=torch.float32)
    summary = {"guess_quality": stats, "runs": {}}
    rng_menus = np.random.default_rng(7)
    for cname, c in conditions.items():
        preds, extra = {}, {}
        for seed in m.SEEDS:
            torch.manual_seed(seed)
            model = SoftHead(xt.shape[1], per_gram, float(target_mean[0]))
            opt = torch.optim.AdamW(model.parameters(), lr=m.LR, weight_decay=m.WD)
            gen = torch.Generator().manual_seed(seed)
            rng = np.random.default_rng(1000 + seed)
            dev_lists = torch.tensor(lists_from(guess_dev, menus_dev if c["menu"] else None, c["hard"]))
            dev_log = None if c["hard"] else log_guess(guess_dev)
            best = {"score": float("inf")}
            for epoch in range(1, m.EPOCHS + 1):
                model.train()
                for idx in torch.randperm(len(xt), generator=gen).split(m.BATCH):
                    i = idx.numpy()
                    menus = m.draw_menus(g_train[i], freq, rng) if c["menu"] else None
                    lists = torch.tensor(lists_from(guess_train[i], menus, c["hard"]))
                    lg = None if c["hard"] else log_guess(guess_train[i])
                    if c["mix"] and rng.random() < 0.5:                   # half the batches: the true list
                        lists, lg = torch.tensor(true_lists_train[i]), None
                    opt.zero_grad()
                    out, _, log_share = model(xt[idx], lists, lg)
                    true_g = torch.tensor(g_train[i])
                    share = true_g / true_g.sum(dim=1, keepdim=True).clamp(min=1e-6)
                    loss = (torch.abs(out - torch.tensor(y_train[i], dtype=torch.float32)) / tm).mean() \
                        - m.SHARE_WEIGHT * (share * log_share.clamp(min=-1e4)).sum(dim=1).mean()
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    out, grams, _ = model(xd, dev_lists, dev_log)
                s = m.score(y_dev, out.numpy(), target_mean)
                if s < best["score"]:
                    best = {"score": s, "epoch": epoch, "pred": out.numpy(), "grams": grams.numpy()}
            preds[seed] = best["pred"]
            extra[seed] = {"best_epoch": best["epoch"], "ingredients": ingredient_metrics(g_dev, best["grams"])}
            print(f"{cname} seed {seed}: epoch {best['epoch']}, {best['score']:.4f}", flush=True)
        d = {"dev_ids": dev_ids, "dev_groups": dev_groups, "y_dev": y_dev, "target_mean": target_mean}
        m.OUT = OUT
        summary["runs"][cname] = m.save_run(cname, preds, extra, d)
        summary[f"paired_{cname}_vs_C1"] = paired_compare(OUT / cname, REF / "C1-composition")
        summary[f"paired_{cname}_vs_C2"] = paired_compare(OUT / cname, REF / "C2-composition-menu")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"guess_quality": stats, **{k: v["normalized_nutrient_mae_mean"]
                                                 for k, v in summary["runs"].items()}}, indent=1))


if __name__ == "__main__":
    main()
