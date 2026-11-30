"""Stack bank.npz members (logit-rank scale) with L2 logistic regression.

Nested CV on a split independent of the members' folds gives an honest score. Writes submission.csv
(or $OUT) from the best honest configuration. Run: python -P -E stack_bank.py
"""

import os

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

y = pd.read_csv("train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
z = np.load("bank.npz", allow_pickle=False)
names = list(z["names"])
lr_ = lambda v: logit((rankdata(v) - 0.5) / len(v))
O = np.column_stack([lr_(c) for c in z["O"].T]).astype(np.float32)
T = np.column_stack([lr_(c) for c in z["T"].T]).astype(np.float32)
mu, sd = O.mean(0), O.std(0)
O = (O - mu) / sd
T = (T - mu) / sd
outer = list(StratifiedKFold(5, shuffle=True, random_state=7).split(O, y))


def nested(cols, C):
    oof = np.zeros(len(y))
    for a, b in outer:
        oof[b] = LogisticRegression(C=C, max_iter=3000).fit(O[a][:, cols], y[a]).decision_function(O[b][:, cols])
    return roc_auc_score(y, oof), oof


single = np.array([roc_auc_score(y, O[:, j]) for j in range(O.shape[1])])
print(f"best single: {names[single.argmax()]} {single.max():.5f}")
res = {}
for C in [1e-2, 3e-2, 1e-1, 1.0]:
    s, _ = nested(list(range(O.shape[1])), C)
    res[("all", C)] = s
    print(f"all {O.shape[1]} members, C={C}: nested CV {s:.5f}", flush=True)

os.makedirs("results", exist_ok=True)
pd.DataFrame(
    {"C": [k[1] for k in res], "members": O.shape[1], "nested_cv_auc": [round(v, 5) for v in res.values()]}
).to_csv("results/stack_cv.csv", index=False)
key = max(res, key=lambda k: res[k])
print("best config", key, f"{res[key]:.5f}")
cols = list(range(O.shape[1]))
m = LogisticRegression(C=key[1], max_iter=3000).fit(O[:, cols], y)
w = pd.Series(m.coef_[0], index=[names[c] for c in cols]).sort_values(key=abs, ascending=False)
print(w.head(20).round(3).to_string())
p = m.predict_proba(T[:, cols])[:, 1]
pd.DataFrame({"id": pd.read_csv("test.csv", usecols=["id"]).id, "is_fraud": p}).to_csv(
    os.environ.get("OUT", "submission.csv"), index=False
)
print("wrote", os.environ.get("OUT", "submission.csv"))
