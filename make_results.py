"""Score every model in oof/ and the stack, and write the README results table.

Reads oof/<name>_oof.npy (our own models), results/stack_cv.csv (written by stack_bank.py) and
results/kaggle_submissions.csv (`kaggle competitions submissions -c playground-series-s6e11 --csv`),
writes results/model_scores.csv, and replaces the table between the results markers in README.md.
Run: python make_results.py
"""

import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

LABELS = {
    "te_cglmb_art": "CatBoost GLM-boost (depth 4)",
    "te_glmb_art": "LightGBM GLM-boost (4 leaves)",
    "te_xglmb_art": "XGBoost GLM-boost (depth 2)",
    "te_glm_art": "Spline GLM + target-encoded keys",
    "nn_tabm": "TabM",
    "nn_realmlp": "RealMLP",
    "lm_small": "Row language model (from scratch)",
    "lgb_d2": "LightGBM, depth 2",
    "lgb": "LightGBM",
    "xgb": "XGBoost",
    "cb": "CatBoost",
    "lr": "Spline logistic regression",
}

y = pd.read_csv("train.csv", usecols=["is_fraud"]).is_fraud.astype(int).values
rows = []
for path in sorted(glob.glob("oof/*_oof.npy")):
    name = os.path.basename(path)[: -len("_oof.npy")]
    rows.append({"model": name, "oof_auc": round(roc_auc_score(y, np.load(path, allow_pickle=False)), 5)})
scores = pd.DataFrame(rows).sort_values("oof_auc", ascending=False)
os.makedirs("results", exist_ok=True)
scores.to_csv("results/model_scores.csv", index=False)

stack = pd.read_csv("results/stack_cv.csv")
best = stack.loc[stack.nested_cv_auc.idxmax()]
lines = ["| Model | Out-of-fold AUC |", "| --- | --- |"]
for r in scores[scores.model.isin(LABELS)].itertuples():
    lines.append(f"| {LABELS[r.model]} (`{r.model}`) | {r.oof_auc:.5f} |")
lines.append(
    f"| **Final stack** ({int(best.members)} members, C={best.C:g}, nested CV) | **{best.nested_cv_auc:.5f}** |"
)
subs = pd.read_csv("results/kaggle_submissions.csv").dropna(subset=["publicScore"])
lines += ["", "| Kaggle submission | Date (UTC) | Public leaderboard AUC |", "| --- | --- | --- |"]
for r in subs.sort_values("date").itertuples():
    lines.append(f"| `{r.fileName}` | {r.date[:16]} | {r.publicScore:.5f} |")
table = "\n".join(lines)

with open("README.md", encoding="utf-8") as fh:
    readme = fh.read()
start, end = "<!-- results:start -->", "<!-- results:end -->"
new = re.sub(f"{re.escape(start)}.*?{re.escape(end)}", lambda _: f"{start}\n\n{table}\n\n{end}", readme, flags=re.S)
with open("README.md", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(new)
print(table)
