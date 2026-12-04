"""5-fold CV GBDT ensemble (LightGBM / XGBoost / CatBoost) for is_fraud. Writes OOF + test preds to oof/."""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

os.makedirs("oof", exist_ok=True)
tr = pd.read_csv("train.csv")
te = pd.read_csv("test.csv")
y = tr.pop("is_fraud").astype(int).values
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


def prep(df):
    df = df.drop(columns="id").copy()
    for c in BOOLS:
        df[c] = df[c].astype(int)
    df["amt_over_bal"] = df.amount_usd / (df.account_balance_usd + 1)
    df["log_amt"] = np.log1p(df.amount_usd)
    df["n_flags"] = df[BOOLS].sum(1) + (df.cvv_retry_count > 0)
    return df


X, XT = prep(tr), prep(te)
ORIG = os.environ.get("ORIG", "") == "1"
orig = pd.read_csv("credit_card_fraud_2026.csv").rename(columns={"transaction_id": "id"})[
    tr.columns.tolist() + ["is_fraud"]
]
yo = orig.pop("is_fraud").astype(int).values
XO = prep(orig)
X["is_generated"] = 1
XT["is_generated"] = 1
XO["is_generated"] = 0
FE = os.environ.get("FE", "")
TAG = os.environ.get("TAG", "")
if "freq" in FE:  # value-frequency over train+test (synthetic generator artifacts)
    for c in [
        "amount_usd",
        "hours_since_last_txn",
        "distance_from_home_km",
        "account_balance_usd",
        "velocity_score",
        "merchant_risk_score",
    ]:
        vc = pd.concat([X[c], XT[c]]).value_counts()
        for d in (X, XT, XO):
            d[c + "_cnt"] = d[c].map(vc).fillna(0).values
if "origte" in FE:  # smoothed fraud rate per value in the ORIGINAL data (floats quantile-binned on orig)
    prior, k = yo.mean(), 50
    for c in CATS + [
        "txn_count_last_24h",
        "cvv_retry_count",
        "prior_disputes",
        "time_of_day_hour",
        "day_of_week",
        "card_age_months",
        "customer_age",
        "amount_usd",
        "hours_since_last_txn",
        "distance_from_home_km",
        "account_balance_usd",
        "velocity_score",
        "merchant_risk_score",
    ]:
        edges = np.unique(np.quantile(XO[c], np.linspace(0, 1, 21)[1:-1])) if X[c].dtype == float else None

        def key(s: pd.Series, e: np.ndarray | None = edges) -> np.ndarray:
            return np.searchsorted(e, s.values) if e is not None else s.astype(str).values

        g = pd.DataFrame({"k": key(XO[c]), "y": yo}).groupby("k").y.agg(["sum", "count"])
        te_map = (g["sum"] + prior * k) / (g["count"] + k)
        for d in (X, XT, XO):
            d[c + "_ote"] = pd.Series(key(d[c])).map(te_map).fillna(prior).values
if "numcat" in FE:  # low-cardinality numerics duplicated as categoricals
    for c in [
        "txn_count_last_24h",
        "cvv_retry_count",
        "prior_disputes",
        "time_of_day_hour",
        "day_of_week",
        "card_age_months",
        "customer_age",
    ]:
        for d in (X, XT, XO):
            d[c + "_c"] = d[c].astype(str)
        CATS.append(c + "_c")
for c in CATS:
    cat = pd.CategoricalDtype(sorted(set(X[c]) | set(XT[c]) | set(XO[c])))
    X[c] = X[c].astype(cat)
    XT[c] = XT[c].astype(cat)
    XO[c] = XO[c].astype(cat)

skf = StratifiedKFold(5, shuffle=True, random_state=42)
folds = list(skf.split(X, y))


def run(name, fit_pred):
    oof = np.zeros(len(X))
    pt = np.zeros(len(XT))
    for i, (a, b) in enumerate(folds):
        Xa, ya = X.iloc[a], y[a]
        if ORIG:  # original rows on the training side only; validation stays competition-only
            Xa = pd.concat([Xa, XO], ignore_index=True)
            ya = np.concatenate([ya, yo])
        po, ptt = fit_pred(Xa, ya, X.iloc[b], y[b], XT)
        oof[b] = po
        pt += ptt / len(folds)
        print(f"{name} fold{i} {roc_auc_score(y[b], po):.5f}", flush=True)
    print(f"{name} OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
    np.save(f"oof/{name}{TAG}_oof.npy", oof)
    np.save(f"oof/{name}{TAG}_test.npy", pt)


def lgb_fp(Xa, ya, Xb, yb, XT):
    import lightgbm as lgb

    m = lgb.LGBMClassifier(
        n_estimators=5000,
        learning_rate=0.02,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=5,
        cat_smooth=20,
        verbose=-1,
        n_jobs=12,
    )
    m.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="auc", callbacks=[lgb.early_stopping(200, verbose=False)])
    return m.predict_proba(Xb)[:, 1], m.predict_proba(XT)[:, 1]


def xgb_fp(Xa, ya, Xb, yb, XT):
    import xgboost as xgb

    m = xgb.XGBClassifier(
        n_estimators=5000,
        learning_rate=0.02,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=5,
        tree_method="hist",
        enable_categorical=True,
        max_cat_to_onehot=1,
        eval_metric="auc",
        early_stopping_rounds=200,
        n_jobs=12,
    )
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(XT)[:, 1]


def cb_fp(Xa, ya, Xb, yb, XT):
    from catboost import CatBoostClassifier

    conv = lambda d: d.assign(**{c: d[c].astype(str) for c in CATS})
    m = CatBoostClassifier(
        iterations=5000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=5,
        eval_metric="AUC",
        od_type="Iter",
        od_wait=200,
        cat_features=CATS,
        verbose=0,
        thread_count=12,
    )
    m.fit(conv(Xa), ya, eval_set=(conv(Xb), yb), use_best_model=True)
    return m.predict_proba(conv(Xb))[:, 1], m.predict_proba(conv(XT))[:, 1]


def lgb_d2_fp(Xa, ya, Xb, yb, XT):
    import lightgbm as lgb

    m = lgb.LGBMClassifier(
        n_estimators=20000,
        learning_rate=0.03,
        max_depth=2,
        num_leaves=4,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        reg_lambda=5,
        cat_smooth=20,
        verbose=-1,
        n_jobs=12,
    )
    m.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric="auc", callbacks=[lgb.early_stopping(400, verbose=False)])
    return m.predict_proba(Xb)[:, 1], m.predict_proba(XT)[:, 1]


MODELS = {"lgb": lgb_fp, "xgb": xgb_fp, "cb": cb_fp, "lgb_d2": lgb_d2_fp}
for n in sys.argv[1:] or MODELS:
    run(n, MODELS[n])
