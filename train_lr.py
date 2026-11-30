"""GAM-style logistic regression: spline numerics + one-hot categoricals/low-card ints. Same folds as train.py."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

tr = pd.read_csv("train.csv")
te = pd.read_csv("test.csv")
y = tr.pop("is_fraud").astype(int).values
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
BOOLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
NUMS = [
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
]


def prep(df):
    df = df.copy()
    for c in BOOLS:
        df[c] = df[c].astype(int)
    df["amount_usd"] = np.log1p(df.amount_usd)
    df["account_balance_usd"] = np.log1p(df.account_balance_usd)
    for c in CATS:
        df[c] = df[c].astype(str)
    return df


X, XT = prep(tr), prep(te)

ct = ColumnTransformer(
    [
        ("sp", make_pipeline(StandardScaler(), SplineTransformer(n_knots=8, degree=3, extrapolation="linear")), NUMS),
        ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATS),
        ("b", "passthrough", BOOLS),
    ]
)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
oof = np.zeros(len(X))
pt = np.zeros(len(XT))
for i, (a, b) in enumerate(folds):
    m = make_pipeline(ct, LogisticRegression(C=1.0, max_iter=2000))
    m.fit(X.iloc[a], y[a])
    oof[b] = m.predict_proba(X.iloc[b])[:, 1]
    pt += m.predict_proba(XT)[:, 1] / 5
    print(f"lr fold{i} {roc_auc_score(y[b], oof[b]):.5f}", flush=True)
print(f"lr OOF AUC {roc_auc_score(y, oof):.5f}")
np.save("oof/lr_oof.npy", oof)
np.save("oof/lr_test.npy", pt)
