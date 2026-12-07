"""Records-only FT-Transformer (Gorishniy et al. 2021) on data/features.parquet.

Usage (from the repo root):
    python src/train_ftt.py --name "FT-Transformer records-only"
    python src/train_ftt.py --name "FT-Transformer no location" --no-location
    python src/train_ftt.py --name "..." --device cpu        # if Apple GPU (mps) errors

Same rules as train_gbdt.py: random search with a fixed budget (--trials,
default 30), each trial trained on split_spatial train with early stopping on
val AUPRC, the best val trial scores test once through evaluate.py, and the
budget goes into the results row.

Model: every feature becomes a token (numbers through a per-feature linear
map, categories through an embedding table), a [CLS] token is added, a few
pre-norm transformer layers mix the tokens, and the [CLS] output gives the
K+A score.

Preprocessing is fitted on the train split only, never on val or test:
  - numbers: missing -> train median, plus a 0/1 "was missing" column for
    any column with gaps; then a quantile transform to a normal shape
    (fitted on train), as in the FT-Transformer paper.
  - 0/1 flags and categoricals: category codes, with missing as its own code.
"""
import argparse
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from build_features import LOCATION_CONTROLS  # noqa: E402
from train_gbdt import FEATURES, RESULTS, REPO_ROOT, SEED, select_features  # noqa: E402

MAX_EPOCHS = 30
PATIENCE = 4

SPACE = {
    "d_token": [64, 96, 128, 192],
    "n_layers": [1, 2, 3],
    "n_heads": [4, 8],
    "attn_dropout": [0.0, 0.1, 0.2],
    "ffn_dropout": [0.0, 0.1, 0.2],
    "residual_dropout": [0.0, 0.1],
    "lr": [1e-4, 3e-4, 1e-3],
    "weight_decay": [1e-5, 1e-4, 1e-3],
    "batch_size": [256, 512, 1024],
    "pos_weight": ["none", "sqrt"],
}


# ---------------------------------------------------------------- preprocessing
class Prep:
    """Turns the feature frame into (numeric float matrix, categorical code matrix)."""

    def fit(self, X):
        self.cat_cols = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        num = [c for c in X.columns if c not in self.cat_cols]
        # 0/1 flags (few distinct values) are treated as categories.
        self.flag_cols = [c for c in num if X[c].dropna().isin([0, 1]).all()
                          and X[c].nunique(dropna=True) <= 2]
        self.num_cols = [c for c in num if c not in self.flag_cols]
        self.median = X[self.num_cols].median()
        self.miss_cols = [c for c in self.num_cols if X[c].isna().any()]
        self.qt = QuantileTransformer(output_distribution="normal", random_state=SEED,
                                      n_quantiles=min(1000, len(X)), subsample=10**9)
        self.qt.fit(X[self.num_cols].fillna(self.median).to_numpy())
        # Category cardinalities: codes 0..k-1 from the shared category dtype, +1 slot for missing.
        self.cards = [len(X[c].cat.categories) + 1 for c in self.cat_cols] + [3] * len(self.flag_cols)
        return self

    def transform(self, X):
        num = self.qt.transform(X[self.num_cols].fillna(self.median).to_numpy())
        miss = X[self.miss_cols].isna().to_numpy().astype("float32")
        xn = np.concatenate([num, miss], axis=1).astype("float32")
        codes = [X[c].cat.codes.to_numpy() for c in self.cat_cols]  # -1 if missing
        codes = [np.where(k < 0, len(X[c].cat.categories), k)
                 for k, c in zip(codes, self.cat_cols)]
        codes += [X[c].fillna(2).to_numpy().astype("int64") for c in self.flag_cols]
        xc = np.stack(codes, axis=1).astype("int64") if codes else np.zeros((len(X), 0), "int64")
        return xn, xc

    @property
    def n_num(self):
        return len(self.num_cols) + len(self.miss_cols)


# ---------------------------------------------------------------- model
class Tokenizer(nn.Module):
    def __init__(self, n_num, cards, d):
        super().__init__()
        self.num_w = nn.Parameter(torch.empty(n_num, d))
        self.num_b = nn.Parameter(torch.empty(n_num, d))
        offsets = torch.tensor([0] + list(np.cumsum(cards)[:-1]), dtype=torch.long)
        self.register_buffer("offsets", offsets)
        self.cat_emb = nn.Embedding(int(sum(cards)), d)
        self.cat_b = nn.Parameter(torch.empty(len(cards), d))
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        for p in (self.num_w, self.num_b, self.cat_b, self.cls):
            nn.init.uniform_(p, -d ** -0.5, d ** -0.5)
        nn.init.uniform_(self.cat_emb.weight, -d ** -0.5, d ** -0.5)

    def forward(self, xn, xc):
        toks = [xn.unsqueeze(-1) * self.num_w + self.num_b]
        if xc.shape[1]:
            toks.append(self.cat_emb(xc + self.offsets) + self.cat_b)
        t = torch.cat(toks, dim=1)
        return torch.cat([self.cls.expand(len(t), -1, -1), t], dim=1)


class Block(nn.Module):
    def __init__(self, d, heads, attn_do, ffn_do, res_do):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=attn_do, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(ffn_do),
                                 nn.Linear(2 * d, d))
        self.drop = nn.Dropout(res_do)

    def forward(self, x):
        h = self.n1(x)
        x = x + self.drop(self.attn(h, h, h, need_weights=False)[0])
        return x + self.drop(self.ffn(self.n2(x)))


class FTTransformer(nn.Module):
    def __init__(self, n_num, cards, d_token, n_layers, n_heads, attn_dropout, ffn_dropout,
                 residual_dropout):
        super().__init__()
        self.tok = Tokenizer(n_num, cards, d_token)
        self.blocks = nn.ModuleList(Block(d_token, n_heads, attn_dropout, ffn_dropout,
                                          residual_dropout) for _ in range(n_layers))
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, xn, xc):
        x = self.tok(xn, xc)
        for b in self.blocks:
            x = b(x)
        return self.head(x[:, 0]).squeeze(-1)


# ---------------------------------------------------------------- training
def predict(model, xn, xc, device, bs=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(xn), bs):
            out.append(torch.sigmoid(model(xn[i:i + bs].to(device), xc[i:i + bs].to(device))).cpu())
    return torch.cat(out).numpy()


def train_trial(params, data, ratio, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    p = dict(params)
    lr, wd, bs = p.pop("lr"), p.pop("weight_decay"), p.pop("batch_size")
    pw = float(np.sqrt(ratio)) if p.pop("pos_weight") == "sqrt" else 1.0
    if p["d_token"] % p["n_heads"]:
        p["n_heads"] = 4
    (xn_tr, xc_tr, y_tr), (xn_va, xc_va, y_va), n_num, cards = data
    model = FTTransformer(n_num, cards, **p).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=device))
    yt = torch.tensor(y_tr, dtype=torch.float32)
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    g = torch.Generator().manual_seed(seed)
    for epoch in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(xn_tr[idx].to(device), xc_tr[idx].to(device)), yt[idx].to(device))
            loss.backward()
            opt.step()
        ap = average_precision_score(y_va, predict(model, xn_va, xc_va, device))
        if ap > best:
            best, best_epoch, bad = ap, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, best_epoch


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, help='e.g. "FT-Transformer records-only"')
    ap.add_argument("--trials", type=int, default=30, help="tuning budget (default 30)")
    ap.add_argument("--drop-groups", nargs="*", default=[], help="feature groups to remove")
    ap.add_argument("--no-location", action="store_true", help="remove is_urban, dist_trauma_km")
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--scores", default=None, help="default <results-dir>/scores.csv")
    ap.add_argument("--clean", default=str(ev.CLEAN), help=argparse.SUPPRESS)
    ap.add_argument("--seed", type=int, default=SEED, help="random search and training seed (default 476)")
    args = ap.parse_args()
    device = pick_device(args.device)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    df = pd.read_parquet(args.features)
    df["Crash ID"] = df["Crash ID"].astype(str)
    X, cols, dropped = select_features(df, args.drop_groups, args.no_location)
    y = df["y_ka"].to_numpy()
    split = df["split_spatial"].to_numpy()
    tr, va, te = split == "train", split == "val", split == "test"
    ratio = (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)

    prep = Prep().fit(X[tr])
    t = lambda m: [torch.from_numpy(a) for a in prep.transform(X[m])]  # noqa: E731
    (xn_tr, xc_tr), (xn_va, xc_va), (xn_te, xc_te) = t(tr), t(va), t(te)
    data = ((xn_tr, xc_tr, y[tr]), (xn_va, xc_va, y[va]), prep.n_num, prep.cards)
    print(f"{args.name} [FT-Transformer, {device}]: {len(cols)} features -> "
          f"{prep.n_num} numeric + {len(prep.cards)} categorical tokens; "
          f"train {tr.sum():,} / val {va.sum():,} / test {te.sum():,}")
    print(f"  dropped: {dropped or 'none'}")
    missing_loc = [c for c in LOCATION_CONTROLS if c not in df.columns]
    if missing_loc and not args.no_location:
        print(f"  note: {missing_loc} not in features.parquet yet")

    rng = np.random.default_rng(args.seed)
    trials, best = [], None
    t0 = time.time()
    for i in range(args.trials):
        params = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        ts = time.time()
        model, val_ap, epochs = train_trial(params, data, ratio, device, args.seed + i)
        trials.append({"trial": i, **params, "best_epoch": epochs, "val_auprc": round(val_ap, 6)})
        if best is None or val_ap > best[0]:
            best = (val_ap, i, model)
        print(f"  trial {i + 1:3d}/{args.trials}  val AUPRC {val_ap:.4f}  "
              f"(best at epoch {epochs}, {time.time() - ts:.0f}s){'  *' if best[1] == i else ''}")
    val_ap, best_i, model = best
    print(f"Best trial {best_i} (val AUPRC {val_ap:.4f}), {(time.time() - t0) / 60:.1f} min tuning")

    slug = re.sub(r"[^a-z0-9]+", "_", args.name.lower()).strip("_")
    out = Path(args.results_dir) / slug
    scores = args.scores or str(Path(args.results_dir) / "scores.csv")
    out.mkdir(parents=True, exist_ok=True)
    ids = df["Crash ID"].to_numpy()
    for name, mask, xn, xc in [("val", va, xn_va, xc_va), ("test", te, xn_te, xc_te)]:
        pd.DataFrame({"Crash ID": ids[mask], "score": predict(model, xn, xc, device)}) \
            .to_csv(out / f"{name}_preds.csv", index=False)
    pd.DataFrame(trials).to_csv(out / "trials.csv", index=False)

    groups = args.drop_groups + (["location"] if args.no_location else [])
    notes = (f"FT-Transformer records-only; features={len(cols)}; dropped={'+'.join(groups) or 'none'}; "
             f"budget={args.trials} random-search trials, early stopping on val "
             f"(max {MAX_EPOCHS} epochs, patience {PATIENCE}); best trial {best_i} val_auprc={val_ap:.4f}; seed={args.seed}; "
             f"device={device.type}")
    (out / "notes.txt").write_text(notes)  # a cluster run is scored on the Mac with these notes
    test_file = out / "test_preds.csv"
    res = ev.evaluate(pd.read_csv(test_file), clean_path=args.clean)
    print(f"\n{args.name}")
    print(ev.report(res, ev.PRECISIONS))
    pred_path = test_file.resolve().relative_to(REPO_ROOT) if test_file.resolve().is_relative_to(REPO_ROOT) \
        else test_file
    ev.append_row(scores, res, SimpleNamespace(name=args.name, preds=str(pred_path),
                                               compare=None, notes=notes))
    print(f"\nSaved predictions in {out}; appended to {scores}")
    (out / "DONE").touch()


if __name__ == "__main__":
    main()
