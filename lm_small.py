"""Target-first row language model, compact and trained from scratch (sized for a 4 GB GPU).

Recipe (Chris Deotte S6E10 / GReaT, as used by public S6E11 LM members): write each row as
  [label] <col_a> v v v <col_b> v v ...   with the columns in a fresh random order every time,
train a causal transformer on it, then score a held-out row under both labels and use Bayes:
  logit = logsumexp_k ll(row | True) - logsumexp_k ll(row | False) + prior log-odds.
Numbers are tokenised digit by digit ('6','1','.','1','6'), so digit-level artefacts are visible to the model.
Column tokens are inputs only (their order is our own shuffle); after a value's last token the target is END.

usage: python lm_small.py bench | run [--folds 0,1,2,3,4] [--epochs N]
On Kaggle: add the competition data, enable a GPU (T4/P100), and run `!python lm_small.py run` in a notebook cell.
writes oof/lm_small_oof.npy, oof/lm_small_test.npy when all 5 folds are done (per-fold files in lm_out/).
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

dev = "cuda"
# On Kaggle: DATA is found automatically under /kaggle/input; outputs go to /kaggle/working.
KAGGLE = os.path.exists("/kaggle/input")
DATA = os.environ.get("DATA") or (
    next((r for r, _, f in os.walk("/kaggle/input") if "train.csv" in f), ".") if KAGGLE else "."
)
WORK = "/kaggle/working" if KAGGLE else "."
OUT = os.path.join(WORK, "lm_out")
os.makedirs(OUT, exist_ok=True)
OOFDIR = os.path.join(WORK, "oof")
os.makedirs(OOFDIR, exist_ok=True)
AMP = torch.float16 if os.environ.get("AMP", "1") == "1" else None  # AMP=0 on GPUs with slow fp16 (e.g. GTX 1650)
LMAX = 9  # column token + up to 8 value tokens
D, NL, NH = int(os.environ.get("D", 256)), int(os.environ.get("NL", 4)), 4
BATCH, LR = int(os.environ.get("BATCH", 256)), float(os.environ.get("LR", 1e-3))
K_OOF, K_TEST = int(os.environ.get("K_OOF", 8)), int(os.environ.get("K_TEST", 4))


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a))
    print(s, flush=True)
    with open(f"{OUT}/run.log", "a") as fh:
        fh.write(s + "\n")


# ------------------------------------------------------------------ tokenisation
def build():
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    tr, te = rd(os.path.join(DATA, "train.csv")), rd(os.path.join(DATA, "test.csv"))
    cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
    allv = pd.concat([tr[cols], te[cols]], ignore_index=True)
    PAD, END, LAB0 = 0, 1, 2  # LAB0, LAB0+1 = label False / True
    COL0 = 4
    NC = len(cols)
    CH0 = COL0 + NC
    CHARS = "0123456789.-"  # shared digit tokens
    nxt = CH0 + len(CHARS)
    toks = np.full((len(allv), NC, LMAX), -1, np.int16)
    for j, c in enumerate(cols):
        codes, uniq = pd.factorize(allv[c])
        numeric = all(ch in CHARS for u in uniq for ch in u) and len(uniq) > 40
        blk = np.full((len(uniq), LMAX), -1, np.int16)
        blk[:, 0] = COL0 + j
        for i, u in enumerate(uniq):
            if numeric:
                ids = [CH0 + CHARS.index(ch) for ch in u][: LMAX - 1]
            else:  # categorical / small-int / bool: one token per (column, value)
                ids = [nxt + i]
            blk[i, 1 : 1 + len(ids)] = ids
        if not numeric:
            nxt += len(uniq)
        toks[:, j, :] = blk[codes]
    y = np.r_[tr.is_fraud.astype(float).astype(int).values, np.full(len(te), -1)].astype(np.int64)
    return dict(toks=toks, y=y, ntr=len(tr), nte=len(te), NC=NC, V=nxt, PAD=PAD, END=END, LAB0=LAB0, COL0=COL0)


class Rows:
    def __init__(self, g):
        self.g, self.toks = g, torch.from_numpy(g["toks"]).to(dev)
        self.seq_len = int((g["toks"] >= 0).sum((1, 2)).max()) + 1

    def perm(self, n, gen):
        return torch.rand(n, self.g["NC"], device=dev, generator=gen).argsort(1)

    def assemble(self, idx, lab, perm):
        g, T, B = self.g, self.seq_len, idx.numel()
        seg = self.toks[idx].long().gather(1, perm[:, :, None].expand(-1, -1, LMAX)).reshape(B, -1)
        valid = seg >= 0
        pos = torch.where(valid, valid.cumsum(1), torch.full_like(seg, T + 1))  # position 0 = label
        buf = torch.full((B, T + 2), g["PAD"], dtype=torch.long, device=dev)
        buf.scatter_(1, pos, seg.clamp_min(0))
        buf = buf[:, : T + 1]
        buf[:, 0] = g["LAB0"] + lab
        cur, nx = buf[:, :-1], buf[:, 1:]
        is_val = lambda t: t >= g["COL0"] + g["NC"]  # digit/category tokens
        tgt = torch.where(is_val(nx), nx, torch.full_like(nx, g["END"]))  # col token / pad -> END
        tgt = torch.where(is_val(cur) | is_val(nx), tgt, torch.full_like(tgt, -100))  # only inside / at end of a value
        tgt[:, 0] = -100
        return cur.contiguous(), tgt


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.proj = nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.fc, self.out = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.l1(x)).split(D, 2)
        sh = lambda t: t.view(B, T, NH, D // NH).transpose(1, 2)
        a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v), is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.out(F.gelu(self.fc(self.l2(x))))


class LM(nn.Module):
    def __init__(self, V, T):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(V, D), nn.Embedding(T, D)
        self.h = nn.ModuleList(Block() for _ in range(NL))
        self.ln = nn.LayerNorm(D)

    def forward(self, x):
        h = self.wte(x) + self.wpe.weight[: x.shape[1]]
        for b in self.h:
            h = b(h)
        return self.ln(h) @ self.wte.weight.T


def train(m, R, ytr, rows, epochs, seed, max_steps=None):
    per = len(rows) // BATCH
    total = per * epochs
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=AMP is not None)
    gen = torch.Generator(device=dev)
    rs = np.random.RandomState(seed)
    t0, step = time.time(), 0
    m.train()
    for ep in range(epochs):
        gen.manual_seed(seed * 100 + ep)
        order = torch.as_tensor(rs.permutation(rows)[: per * BATCH].reshape(per, BATCH), device=dev)
        run = 0.0
        for s_ in range(per):
            for grp in opt.param_groups:
                grp["lr"] = LR * min(1.0, (step + 1) / 300) * max(0.02, 1 - step / total)
            idx = order[s_]
            inp, tgt = R.assemble(idx, ytr[idx], R.perm(BATCH, gen))
            with torch.autocast("cuda", dtype=AMP or torch.float32, enabled=AMP is not None):
                lg = m(inp)
            loss = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if s_ % 500 == 0:
                run = loss.item()
            if max_steps and step >= max_steps:
                torch.cuda.synchronize()
                return step * BATCH / (time.time() - t0)
        log(f"  epoch {ep + 1}/{epochs} loss~{run:.4f} {(time.time() - t0) / 60:.1f} min")
    return None


@torch.no_grad()
def score(m, R, rows, K, seed, bs=1024):
    """log-likelihood under label False / True for K random column orders: [n, K, 2]"""
    m.eval()
    out = np.zeros((len(rows), K, 2), np.float32)
    gen = torch.Generator(device=dev).manual_seed(seed)
    rows_t = torch.as_tensor(rows, device=dev)
    for k in range(K):
        for s in range(0, len(rows), bs):
            idx = rows_t[s : s + bs]
            n = idx.numel()
            perm = R.perm(n, gen)
            for lab in (0, 1):
                inp, tgt = R.assemble(idx, torch.full((n,), lab, device=dev), perm)
                with torch.autocast("cuda", dtype=AMP or torch.float32, enabled=AMP is not None):
                    lg = m(inp)
                nll = (
                    F.cross_entropy(
                        lg.float().view(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100, reduction="none"
                    )
                    .view(n, -1)
                    .sum(1)
                )
                out[s : s + n, k, lab] = (-nll).cpu().numpy()
    return out


def bayes(ll, prior):
    t = np.logaddexp.reduce(ll[:, :, 1].astype(np.float64), axis=1)
    f = np.logaddexp.reduce(ll[:, :, 0].astype(np.float64), axis=1)
    return t - f + np.log(prior / (1 - prior))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["bench", "run"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=6)
    a = ap.parse_args()
    torch.manual_seed(0)
    g = build()
    R = Rows(g)
    y = g["y"]
    ntr, nte = g["ntr"], g["nte"]
    ydev = torch.as_tensor(np.maximum(y, 0), device=dev)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(ntr), y[:ntr]))
    log(f"V {g['V']} T {R.seq_len} D {D} NL {NL} batch {BATCH} lr {LR}")
    if a.mode == "bench":
        m = LM(g["V"], R.seq_len + 1).to(dev)
        log(f"params {sum(p.numel() for p in m.parameters()) / 1e6:.2f}M")
        r = train(m, R, ydev, folds[0][0], 1, 0, max_steps=200)
        log(
            f"train {r:.0f} rows/s -> {len(folds[0][0]) / r / 60:.1f} min/epoch; "
            f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
        )
        t = time.time()
        score(m, R, folds[0][1][:20000], 1, 0)
        dt = time.time() - t
        log(f"score {20000 / dt:.0f} rows/s per order")
    else:
        for f in map(int, a.folds.split(",")):
            if os.path.exists(f"{OUT}/test_{f}.npy"):
                log(f"fold {f} done already")
                continue
            a_, b_ = folds[f]
            m = LM(g["V"], R.seq_len + 1).to(dev)
            log(f"fold {f}: training on {len(a_)} rows")
            train(m, R, ydev, a_, a.epochs, 10 + f)
            ll = score(m, R, b_, K_OOF, 100 + f)
            z = bayes(ll, y[a_].mean())
            log(f"fold {f}: AUC {roc_auc_score(y[b_], z):.5f}")
            np.save(f"{OUT}/oof_{f}.npy", z)
            np.save(f"{OUT}/test_{f}.npy", bayes(score(m, R, np.arange(ntr, ntr + nte), K_TEST, 200 + f), y[a_].mean()))
            del m
            torch.cuda.empty_cache()
        if all(os.path.exists(f"{OUT}/test_{f}.npy") for f in range(5)):
            oof = np.zeros(ntr)
            for f in range(5):
                oof[folds[f][1]] = np.load(f"{OUT}/oof_{f}.npy")
            from scipy.stats import rankdata

            te_ = np.mean([rankdata(np.load(f"{OUT}/test_{f}.npy")) for f in range(5)], 0) / nte
            np.save(f"{OOFDIR}/lm_small_oof.npy", oof)
            np.save(f"{OOFDIR}/lm_small_test.npy", te_)
            log(f"lm_small OOF AUC {roc_auc_score(y[:ntr], oof):.5f}")
