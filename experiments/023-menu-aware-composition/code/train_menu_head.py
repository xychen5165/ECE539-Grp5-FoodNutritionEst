"""Menu-aware composition: predict grams of each item on the day's menu, nutrients from the items' known values.

Usage (repository root, .venv for open_clip):
    .venv/Scripts/python.exe experiments/023-menu-aware-composition/code/train_menu_head.py
    python B_nutrition_estimation/train_ingredient_head.py --compare <run A> <run B>

Idea: at Gordon the app knows the day's menu (~65 items, with nutrition), so the model only has to choose among
those items and judge their amounts; how rich each item is (oil, dressing) comes from the menu. Gordon photos have no
weighed labels, so the method is trained and measured on Nutrition5k, where each dish lists its weighed ingredients
and their nutrition: a "menu" for a dish = its own ingredients plus other ingredients drawn by how common they are
(probability proportional to the number of training dishes that use them), up to 65 items (the size of Gordon's
lunch menu on 2026-12-04). A real menu also always contains what is on the plate. Development menus are drawn once
with a fixed seed before training; training menus are drawn again for every batch.

Conditions (frozen CLIP ViT-B/32 features of the original photo, experiment 002; settings of 016's best, P5):
- C0 direct: the five totals directly (016 P0).
- C1 composition: total mass x shares of all 191 ingredients (016 P5, share cross-entropy weight 0.1).
- C2 composition + menu: as C1, but the shares are only over the dish's menu (other items get share 0).
- C3 menu-aware: each item's score is the match between the photo and the item's description, made from its name
  (CLIP text features of "a photo of <name>, a type of food") and its nutrition per gram (scaled dot product,
  d2l.ai 11.3); shares over the menu. No per-item parameters, so it also applies to items never seen in training,
  such as Gordon's dishes.
- C4 tapped items: as C1, trained and evaluated with only the dish's own ingredients as the list (the user taps
  which items are on the plate; the model judges the amounts). Optimistic: the list also names hidden ingredients.
- C5 tapped visible items (fair version of C4): the list is the dish's visible ingredients plus every hidden-type
  ingredient (oil, salt, pepper, vinegar, water, sugar, spices, seasoning, butter, garlic) on every plate, so the model
  must judge whether and how much of them there is.
- C5 with automatic lists ("auto-items", fully automatic): a separate model predicts which visible items are on the
  plate (from the day's 65-item menu, probability >= 0.3, at least one); hidden-type ingredients always offered.
- C5 with corrected automatic lists: the user only adds the missing visible items (wrong guesses stay), or only
  removes the wrong ones (missing items stay missing).
Evaluation lists for C2 and C3: the fixed 65-item menus (main), all 191 ingredients (no menu), and the 65-item menus
with each true ingredient missing with probability 0.1 (replaced by another item), and "own items": only the dish's
own ingredients (the user taps which items are on the plate, without amounts; also applied to C1 at test time).
All lists are fixed in advance.
Training-only statistics: ingredient list, per-gram table, input standardization, frequencies. The test split is
never read. Outputs: experiments/023-menu-aware-composition/<condition>[-<list>]/ (same format as other runs, so
train_ingredient_head.py --compare works) and summary.json.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.evaluate import TARGETS, evaluate, load_split, write_predictions
from B_nutrition_estimation.train_ingredient_head import (build_vocabulary, gram_matrix, ingredient_metrics,
                                                          paired_compare, read_ingredients)

DATA = ROOT.parent / "data" / "nutrition5k"
FEATURES = DATA / "features" / "clip_vitb32_original.npz"
TEXT_CACHE = DATA / "features" / "ingredient_names_clip_vitb32_text.npz"
OUT = ROOT / "experiments" / "023-menu-aware-composition"
SPLITS = ROOT / "data" / "splits"
MENU_SIZE, MISSING_RATE = 65, 0.1
# Ingredients a user cannot see or would not tap (cooking oil, salt, ...). In C5 they are offered on every plate.
HIDDEN_WORDS = ("oil", "salt", "pepper", "vinegar", "water", "sugar", "spice", "seasoning", "butter", "garlic")
HIDDEN, DROPOUT, LR, WD, BATCH, EPOCHS, SHARE_WEIGHT, SEEDS = 128, 0.5, 1e-3, 1e-3, 32, 30, 0.1, [0, 1, 2]


def name_features(vocab):
    if TEXT_CACHE.exists():
        z = np.load(TEXT_CACHE, allow_pickle=True)
        if list(z["names"]) == list(vocab):
            return z["features"]
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        f = model.encode_text(tokenizer([f"a photo of {n}, a type of food" for n in vocab])).float()
    f = (f / f.norm(dim=1, keepdim=True)).numpy()
    np.savez(TEXT_CACHE, names=np.array(vocab), features=f)
    return f


def draw_menus(true_g, freq, rng, missing_rate=0.0):
    """Boolean n x K: each dish's own ingredients (each missing with missing_rate) plus common others, MENU_SIZE."""
    n, k = true_g.shape
    menus = np.zeros((n, k), dtype=bool)
    for r in range(n):
        own = np.flatnonzero(true_g[r] > 0)
        if missing_rate:
            own = own[rng.random(len(own)) >= missing_rate]
        menus[r, own] = True
        p = freq * ~menus[r]
        p = p / p.sum()
        extra = rng.choice(k, size=max(0, MENU_SIZE - len(own)), replace=False, p=p)
        menus[r, extra] = True
    return menus


class Head(nn.Module):
    """C1/C2: one share score per ingredient. C3: score = match between the photo and the item description."""

    def __init__(self, n_in, per_gram, mean_mass, item_features=None):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT))
        self.mass = nn.Sequential(nn.Linear(HIDDEN, 1), nn.Softplus())
        self.register_buffer("per_gram", torch.tensor(per_gram))
        self.mean_mass = mean_mass
        self.aware = item_features is not None
        if self.aware:
            self.register_buffer("items", torch.tensor(item_features))
            self.query = nn.Linear(HIDDEN, HIDDEN)
            self.key = nn.Sequential(nn.Linear(item_features.shape[1], HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN))
        else:
            self.share_logits = nn.Linear(HIDDEN, len(per_gram))

    def forward(self, x, menus=None):
        h = self.body(x)
        mass = self.mass(h) * self.mean_mass
        if self.aware:
            logits = self.query(h) @ self.key(self.items).T / HIDDEN ** 0.5
        else:
            logits = self.share_logits(h)
        if menus is not None:
            logits = logits.masked_fill(~menus, float("-inf"))
        log_share = torch.log_softmax(logits, dim=1)
        grams = mass * log_share.exp()
        return torch.cat([mass, grams @ self.per_gram], dim=1), grams, log_share


class Direct(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
                                 nn.Linear(HIDDEN, len(TARGETS)), nn.Softplus())

    def forward(self, x, menus=None):
        return self.net(x), None, None


def presence_lists(d, hidden, menus65, threshold=0.3, seed=0):
    """Fully automatic item list: a separate model predicts which visible items are on the plate (one yes/no output
    per ingredient, binary cross-entropy; d2l.ai 4.1), epoch chosen by development loss like the other models.
    Kept: items on the day's menu with probability >= threshold (fixed in advance), always at least the most likely
    one; hidden-type ingredients are always offered, as in C5."""
    torch.manual_seed(seed)
    target = torch.tensor(((d["g_train_np"] > 0) & ~hidden).astype(np.float32))
    dev_target = torch.tensor(((d["g_dev_np"] > 0) & ~hidden).astype(np.float32))
    net = nn.Sequential(nn.Linear(d["x_train"].shape[1], HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
                        nn.Linear(HIDDEN, target.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    gen = torch.Generator().manual_seed(seed)
    loss_fn = nn.BCEWithLogitsLoss()
    best = (float("inf"), None)
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(target), generator=gen).split(BATCH):
            opt.zero_grad()
            loss_fn(net(d["x_train"][idx]), target[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            dev_loss = loss_fn(net(d["x_dev"]), dev_target).item()
        if dev_loss < best[0]:
            best = (dev_loss, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[1])
    net.eval()
    with torch.no_grad():
        prob = torch.sigmoid(net(d["x_dev"])).numpy()
    prob = np.where(menus65 & ~hidden, prob, 0.0)
    chosen = prob >= threshold
    chosen[np.arange(len(prob)), prob.argmax(axis=1)] = True
    visible_true = (d["g_dev_np"] > 0) & ~hidden
    stats = {"items_kept_median": float(np.median(chosen.sum(1))),
             "true_visible_items_found": round(float((chosen & visible_true).sum() / visible_true.sum()), 3),
             "kept_items_that_are_true": round(float((chosen & visible_true).sum() / chosen.sum()), 3)}
    return chosen | hidden, stats


def score(y, pred, mean):
    return float((np.abs(pred[:, 1:] - y[:, 1:]) / mean[1:]).mean())


def train(cond, seed, d):
    torch.manual_seed(seed)
    rng = np.random.default_rng(1000 + seed)
    n_in = d["x_train"].shape[1]
    model = Direct(n_in) if cond == "C0" else Head(n_in, d["per_gram"], d["mean_mass"],
                                                   d["item_features"] if cond == "C3" else None)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    gen = torch.Generator().manual_seed(seed)
    tm = torch.tensor(d["target_mean"], dtype=torch.float32)
    use_menu = cond in ("C2", "C3", "C4", "C5")
    best = {"score": float("inf")}
    n = len(d["x_train"])
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for idx in torch.randperm(n, generator=gen).split(BATCH):
            if cond in ("C4", "C5"):   # trained with the items the user would tap
                own = d["g_train_np"][idx.numpy()] > 0
                if cond == "C5":
                    own = (own & ~d["hidden"]) | d["hidden"]
                menus = torch.tensor(own | ~own.any(axis=1, keepdims=True))
            else:
                menus = torch.tensor(draw_menus(d["g_train_np"][idx.numpy()], d["freq"], rng)) if use_menu else None
            opt.zero_grad()
            out, grams, log_share = model(d["x_train"][idx], menus)
            totals = out * tm if cond == "C0" else out
            loss = (torch.abs(totals - d["y_train"][idx]) / tm).mean()
            if cond != "C0":
                true_g = d["g_train"][idx]
                share = true_g / true_g.sum(dim=1, keepdim=True).clamp(min=1e-6)
                loss = loss - SHARE_WEIGHT * (share * log_share.clamp(min=-1e4)).sum(dim=1).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            dev_list = d["dev_own"] if cond == "C4" else d["dev_visible"] if cond == "C5" else d["dev_menus"]
            out, _, _ = model(d["x_dev"], dev_list if use_menu else None)
            pred = (out * tm if cond == "C0" else out).numpy()
        s = score(d["y_dev"], pred, d["target_mean"])
        if s < best["score"]:
            best = {"score": s, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    model.eval()
    return model, best["epoch"]


def save_run(name, preds, extra, d):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    per_seed = {}
    for s, pred in preds.items():
        write_predictions(out / f"dev_predictions_seed{s}.csv", d["dev_ids"], d["dev_groups"], d["y_dev"], pred)
        per_seed[str(s)] = {"dev": evaluate(d["y_dev"], pred, d["dev_groups"], d["target_mean"]), **extra.get(s, {})}
    scores = [v["dev"]["normalized_nutrient_mae"] for v in per_seed.values()]
    metrics = {"condition": name, "menu_size": MENU_SIZE, "train_mean": {t: float(v) for t, v in
                                                                         zip(TARGETS, d["target_mean"])},
               "per_seed": per_seed, "summary": {"normalized_nutrient_mae_mean": round(float(np.mean(scores)), 4),
                                                 "normalized_nutrient_mae_std": round(float(np.std(scores, ddof=1)), 4),
                                                 **{f"mae_{t}_mean": round(float(np.mean(
                                                     [v["dev"]["mae"][t] for v in per_seed.values()])), 2)
                                                    for t in TARGETS}}}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics["summary"]


def main():
    npz = np.load(FEATURES)
    row = {k: i for i, k in enumerate(npz["dish_ids"])}
    feats = npz["features"].astype(np.float32)
    dishes = read_ingredients(DATA / "metadata" / "dish_metadata_cafe1.csv")
    train_ids, _, y_train = load_split(SPLITS / "train.csv")
    dev_ids, dev_groups, y_dev = load_split(SPLITS / "dev.csv")
    vocab, per_gram, _ = build_vocabulary(train_ids, dishes)
    index = {n: k for k, n in enumerate(vocab)}
    g_train, g_dev = gram_matrix(train_ids, dishes, index), gram_matrix(dev_ids, dishes, index)
    x_train, x_dev = feats[[row[i] for i in train_ids]], feats[[row[i] for i in dev_ids]]
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-6
    freq = (g_train > 0).sum(0).astype(float) + 1.0                       # dishes using each ingredient (+1)
    # Item description: name (CLIP text, unit length) + nutrition per gram divided by its training average.
    pg_scaled = per_gram / per_gram.mean(axis=0, keepdims=True)
    item_features = np.hstack([name_features(vocab), pg_scaled]).astype(np.float32)
    target_mean = y_train.mean(0)
    hidden = np.array([any(w in n.lower() for w in HIDDEN_WORDS) for n in vocab])
    rng = np.random.default_rng(0)
    lists = {"menu65": draw_menus(g_dev, freq, rng),
             "all191": np.ones_like(g_dev, dtype=bool),
             "menu65-missing10": draw_menus(g_dev, freq, np.random.default_rng(1), MISSING_RATE),
             # The user taps which items are on the plate (no amounts): the list is the dish's own ingredients.
             "own-items": (g_dev > 0) | ~(g_dev > 0).any(axis=1, keepdims=True),   # no known item: all items
             # Fair version: only the visible own items are tapped; hidden ones (oil, salt, ...) offered on every plate.
             "visible-items": ((g_dev > 0) & ~hidden) | hidden}
    d = {"x_train": torch.tensor((x_train - mu) / sd), "x_dev": torch.tensor((x_dev - mu) / sd),
         "y_train": torch.tensor(y_train, dtype=torch.float32), "y_dev": y_dev, "g_train": torch.tensor(g_train),
         "g_train_np": g_train, "per_gram": per_gram, "mean_mass": float(target_mean[0]), "freq": freq,
         "item_features": item_features, "target_mean": target_mean, "dev_ids": dev_ids, "dev_groups": dev_groups,
         "dev_menus": torch.tensor(lists["menu65"]), "dev_own": torch.tensor(lists["own-items"]),
         "dev_visible": torch.tensor(lists["visible-items"]), "hidden": hidden, "g_dev_np": g_dev}
    lists["auto-items"], auto_stats = presence_lists(d, hidden, lists["menu65"])
    # The model proposes, the user corrects. Partial corrections (fixed in advance):
    visible_true = (g_dev > 0) & ~hidden
    auto_visible = lists["auto-items"] & ~hidden
    lists["auto-user-adds-missing"] = auto_visible | visible_true | hidden          # wrong guesses kept
    removed = auto_visible & visible_true                                            # missing items not added
    removed[~removed.any(axis=1)] = auto_visible[~removed.any(axis=1)]               # nothing right: keep the guess
    lists["auto-user-removes-wrong"] = removed | hidden
    true_in_list = {k: float(np.mean([(g_dev[r] > 0)[v[r]].sum() / max((g_dev[r] > 0).sum(), 1)
                                      for r in range(len(dev_ids))])) for k, v in lists.items()}

    summary = {"menu_size": MENU_SIZE, "share_of_true_ingredients_on_the_list": true_in_list,
               "automatic_item_lists": auto_stats, "runs": {}}
    for cond in ["C0", "C1", "C2", "C3", "C4", "C5"]:
        names = {"C0": "C0-direct", "C1": "C1-composition", "C2": "C2-composition-menu", "C3": "C3-menu-aware",
                 "C4": "C4-composition-tapped-items", "C5": "C5-composition-tapped-visible-items"}
        preds = {k: {} for k in lists}
        extra = {k: {} for k in lists}
        for seed in SEEDS:
            model, epoch = train(cond, seed, d)
            for lname, menus in lists.items():
                if (cond == "C0" and lname != "menu65" or cond == "C1" and lname not in ("menu65", "own-items")
                        or cond == "C4" and lname != "own-items"
                        or cond == "C5" and lname not in ("visible-items", "auto-items", "auto-user-adds-missing",
                                                          "auto-user-removes-wrong")
                        or cond in ("C1", "C2", "C3") and lname in ("visible-items", "auto-items",
                                                                    "auto-user-adds-missing",
                                                                    "auto-user-removes-wrong")):
                    continue
                with torch.no_grad():
                    use = cond in ("C2", "C3", "C4", "C5") or lname == "own-items"
                    out, grams, _ = model(d["x_dev"], torch.tensor(menus) if use else None)
                tm = torch.tensor(target_mean, dtype=torch.float32)
                preds[lname][seed] = (out * tm if cond == "C0" else out).numpy()
                extra[lname][seed] = {"best_epoch": epoch}
                if grams is not None:
                    extra[lname][seed]["ingredients"] = ingredient_metrics(g_dev, grams.numpy())
            main_list = {"C4": "own-items", "C5": "visible-items"}.get(cond, "menu65")
            print(f"{names[cond]} seed {seed}: epoch {epoch}, {main_list} "
                  f"{score(y_dev, preds[main_list][seed], target_mean):.4f}", flush=True)
        for lname in lists:
            if preds[lname]:
                run = (names[cond] if lname == "menu65" or cond == "C4" or (cond == "C5" and lname == "visible-items")
                       else f"{names[cond]}-{lname}")
                summary["runs"][run] = save_run(run, preds[lname], extra[lname], d)
    for a, b in [("C2-composition-menu", "C1-composition"), ("C3-menu-aware", "C1-composition"),
                 ("C3-menu-aware", "C0-direct"), ("C3-menu-aware", "C2-composition-menu"),
                 ("C3-menu-aware-all191", "C1-composition"), ("C2-composition-menu-own-items", "C1-composition"),
                 ("C1-composition-own-items", "C1-composition"), ("C4-composition-tapped-items", "C1-composition"),
                 ("C4-composition-tapped-items", "C0-direct"),
                 ("C5-composition-tapped-visible-items", "C1-composition"),
                 ("C5-composition-tapped-visible-items", "C0-direct"),
                 ("C5-composition-tapped-visible-items-auto-items", "C1-composition"),
                 ("C5-composition-tapped-visible-items-auto-items", "C0-direct")]:
        summary[f"paired_{a}_vs_{b}"] = paired_compare(OUT / a, OUT / b)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v["normalized_nutrient_mae_mean"] for k, v in summary["runs"].items()}, indent=1))


if __name__ == "__main__":
    main()
