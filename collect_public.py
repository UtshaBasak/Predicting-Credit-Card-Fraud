"""Collect public OOF/test prediction pairs (all on the shared StratifiedKFold(5, shuffle, 42) split) plus our own
oof/ members into bank.npz, after sanity checks. Board-steered anchors and stacks/blends are excluded.
Run with: python -P -E collect_public.py"""

import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

NTR, NTE = 699960, 299984
y = pd.read_csv("train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
ref_test = np.load("oof/te_glmb_art_test.npy")  # our best member, for a test-order sanity check
EXCLUDE = re.compile(r"anchor|stack|blend|ladder|board|steer", re.I)
L = lambda p: np.load(p, allow_pickle=False)
M: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def add(name, o, t):
    o, t = np.asarray(o, np.float64).ravel(), np.asarray(t, np.float64).ravel()
    if EXCLUDE.search(name):
        print(f"skip (excluded)  {name}")
        return
    if len(o) != NTR or len(t) != NTE:
        print(f"skip (shape {len(o)},{len(t)}) {name}")
        return
    if not (np.isfinite(o).all() and np.isfinite(t).all()):
        print(f"skip (non-finite) {name}")
        return
    rho = spearmanr(t, ref_test).statistic
    if rho < 0.5:
        print(f"skip (test order? rho={rho:.2f}) {name}")
        return
    M[name] = (o, t)


# our own members
for p in sorted(glob.glob("oof/*_oof.npy")):
    n = os.path.basename(p)[:-8]
    add("own:" + n, L(p), L(f"oof/{n}_test.npy"))
# goodpjw2008 OOF bank
for n in pd.read_csv("public/oof-bank/manifest.csv").name:
    po, pt = f"public/oof-bank/oof_{n}.npy", f"public/oof-bank/test_{n}.npy"
    if os.path.exists(po) and os.path.exists(pt):
        add("bank:" + n, L(po), L(pt))
# Aman Atar q17 bundle
z = np.load("public/q17/rank1_q17_streams.npz", allow_pickle=False)
for k in z.files:
    if k.startswith("oof_") and "test_" + k[4:] in z.files:
        add("q17:" + k[4:], z[k], z["test_" + k[4:]])
# mathsonchain 17, weni pack: oof_<n>.npy / test_<n>.npy
for d in ["math17", "weni"]:
    for po in sorted(glob.glob(f"public/{d}/oof_*.npy")):
        pt = po.replace("oof_", "test_", 1).replace(f"{d}{os.sep}test_", f"{d}{os.sep}test_")
        pt = os.path.join(os.path.dirname(po), "test_" + os.path.basename(po)[4:])
        if os.path.exists(pt):
            add(f"{d}:" + os.path.basename(po)[4:-4], L(po), L(pt))
# busyaprime 33: matrix + manifest
bo, bt = L("public/busya33/oof.npy"), L("public/busya33/test.npy")
bm = pd.read_csv("public/busya33/manifest.csv")
names = bm.name.tolist() if len(bm) == bo.shape[1] else [f"c{j}" for j in range(bo.shape[1])]
for j, n in enumerate(names):
    add("busya:" + str(n), bo[:, j], bt[:, j])
add("busya:tabm", L("public/busya33/tabm_oof.npy"), L("public/busya33/tabm_test.npy"))
# LMs
add("gpt2:masaya", L("public/gpt2/oof.npy"), L("public/gpt2/test.npy"))
add("lm:megayak", L("public/megayak-lm/lm_oof.npy"), L("public/megayak-lm/lm_test.npy"))
add("lm:seed7", L("public/lm-seed7/lm7_oof_5fold.npy"), L("public/lm-seed7/lm7_test_5fold.npy"))
add("lm:gpt2_2026", L("public/gpt2-2026/gpt2_s2026_oof_5fold.npy"), L("public/gpt2-2026/gpt2_s2026_test_5fold.npy"))

names = list(M)
auc = np.array([roc_auc_score(y, M[n][0]) for n in names])
keep = auc > 0.90
names = [n for n, k in zip(names, keep, strict=True) if k]
print(f"{len(M)} members collected, {len(names)} with OOF AUC > 0.90")
O = np.column_stack([M[n][0] for n in names]).astype(np.float32)
T = np.column_stack([M[n][1] for n in names]).astype(np.float32)
np.savez("bank.npz", names=np.array(names), O=O, T=T)
s = pd.Series(auc[keep], index=names).sort_values(ascending=False)
print(s.head(25).round(5).to_string())
print("...")
print(s.groupby(lambda n: n.split(":")[0]).agg(["count", "max"]).round(5))
