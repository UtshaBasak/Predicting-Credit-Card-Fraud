"""One-fold learning check for lm_small: train N epochs on fold 0, score a fixed 20k held-out sample after each."""

import os
import sys

import numpy as np
import torch

os.environ.setdefault("AMP", "0")
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import lm_small as L

EP = int(sys.argv[1]) if len(sys.argv) > 1 else 1
g = L.build()
R = L.Rows(g)
y = g["y"]
ntr = g["ntr"]
ydev = torch.as_tensor(np.maximum(y, 0), device="cuda")
a, b = next(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(ntr), y[:ntr]))
rs = np.random.RandomState(0)
ev = np.r_[b[y[b] == 1], rs.choice(b[y[b] == 0], 18000, replace=False)]
m = L.LM(g["V"], R.seq_len + 1).to("cuda")
for e in range(EP):
    L.train(m, R, ydev, a, 1, 10 + e)
    ll = L.score(m, R, ev, 4, 0, bs=1024)
    z = L.bayes(ll, y[a].mean())
    L.log(
        f"check: after epoch {e + 1}: eval AUC {roc_auc_score(y[ev], z):.5f} "
        f"(one order {roc_auc_score(y[ev], ll[:, 0, 1] - ll[:, 0, 0]):.5f})"
    )
