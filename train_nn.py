"""RealMLP / TabM (pytabkit) on raw features + digit-key categoricals, same 5 folds as everything else, CPU.
usage: python train_nn.py realmlp|tabm [--epochs N] [--folds 0,1,2,3,4] [--bench]
writes oof/nn_<model>_oof.npy / _test.npy (per-fold parts in nn_out/ so a run can resume)."""

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
os.makedirs("nn_out", exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=["realmlp", "tabm"])
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--bench", action="store_true")
ap.add_argument("--threads", type=int, default=10)
ap.add_argument("--lr", type=float, default=None)
a = ap.parse_args()
torch.set_num_threads(a.threads)

tr = pd.read_csv("train.csv")
te = pd.read_csv("test.csv")
y = tr.pop("is_fraud").astype(int).values
ntr = len(tr)
D = pd.concat([tr, te], ignore_index=True).drop(columns="id")
CATS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
    "txn_count_last_24h",
    "cvv_retry_count",
    "prior_disputes",
    "time_of_day_hour",
    "day_of_week",
]
DIGIT = [
    "merchant_risk_score",
    "velocity_score",
    "hours_since_last_txn",
    "amount_usd",
    "distance_from_home_km",
    "account_balance_usd",
]
for c in D.columns:
    if D[c].dtype == bool:
        D[c] = D[c].astype(int)
X = D.copy()
for c in DIGIT:
    s = D[c].map(lambda v: f"{v:.2f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v)))
    X[f"{c}_cents"] = (np.rint(D[c] * 100).astype(np.int64) % 100).astype(str)
    X[f"{c}_lead2"] = s.str.replace(".", "", regex=False).str.lstrip("0").str[:2]
    X[f"{c}_len"] = s.str.len().astype(str)
for c in ["amount_usd", "account_balance_usd"]:
    X[c] = np.log1p(X[c])
CATCOLS = CATS + [c for c in X.columns if c.endswith(("_cents", "_lead2", "_len"))]
for c in CATCOLS:
    X[c] = X[c].astype(str).astype("category")
Xtr, Xte = X.iloc[:ntr].reset_index(drop=True), X.iloc[ntr:].reset_index(drop=True)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(Xtr, y))


def make():
    from pytabkit import RealMLP_TD_Classifier, TabM_D_Classifier

    common = dict(
        device="cpu",
        random_state=0,
        n_epochs=a.epochs,
        batch_size=1024,
        verbosity=1,
        val_metric_name="1-auc_ovr",
        n_threads=a.threads,
    )
    if a.model == "realmlp":
        return RealMLP_TD_Classifier(**common, use_ls=False, lr=a.lr or 0.04)
    return TabM_D_Classifier(**common, tabm_k=16, lr=a.lr or 2e-3)


def log(*s):
    m = time.strftime("%H:%M:%S ") + " ".join(map(str, s))
    print(m, flush=True)
    with open(f"nn_out/{a.model}.log", "a") as fh:
        fh.write(m + "\n")


if a.bench:
    b_, v_ = folds[0]
    rs = np.random.RandomState(0)
    sub = rs.choice(b_, 100000, replace=False)
    t = time.time()
    m = make()
    m.fit(Xtr.iloc[sub], y[sub], Xtr.iloc[v_[:30000]], y[v_[:30000]])
    dt = time.time() - t
    p = m.predict_proba(Xtr.iloc[v_[30000:60000]])[:, 1]
    log(
        f"bench {a.model}: {a.epochs} epochs on 100k rows in {dt / 60:.1f} min -> "
        f"~{dt * 5.6 / 60:.0f} min per full fold; "
        f"AUC {roc_auc_score(y[v_[30000:60000]], p):.4f}"
    )
else:
    for f in map(int, a.folds.split(",")):
        if os.path.exists(f"nn_out/{a.model}_test_{f}.npy"):
            log(f"fold {f} already done")
            continue
        b_, v_ = folds[f]
        t = time.time()
        m = make()
        m.fit(Xtr.iloc[b_], y[b_], Xtr.iloc[v_], y[v_])
        po = m.predict_proba(Xtr.iloc[v_])[:, 1]
        pt = m.predict_proba(Xte)[:, 1]
        np.save(f"nn_out/{a.model}_oof_{f}.npy", po)
        np.save(f"nn_out/{a.model}_test_{f}.npy", pt)
        log(f"{a.model} fold {f}: AUC {roc_auc_score(y[v_], po):.5f} ({(time.time() - t) / 60:.1f} min)")
    if all(os.path.exists(f"nn_out/{a.model}_test_{f}.npy") for f in range(5)):
        oof = np.zeros(ntr)
        for f in range(5):
            oof[folds[f][1]] = np.load(f"nn_out/{a.model}_oof_{f}.npy")
        from scipy.stats import rankdata

        pt = np.mean([rankdata(np.load(f"nn_out/{a.model}_test_{f}.npy")) for f in range(5)], 0) / len(Xte)
        np.save(f"oof/nn_{a.model}_oof.npy", oof)
        np.save(f"oof/nn_{a.model}_test.npy", pt)
        log(f"nn_{a.model} OOF AUC {roc_auc_score(y, oof):.5f}")
