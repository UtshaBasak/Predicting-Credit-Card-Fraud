"""Target-encoded exact-value / digit-key features + spline GLM + GLM-boost (shallow LGB on GLM logit).

Synthetic generators leave label signal in exact values and digit patterns (cents, leading digits, ...).
Keys are built on train+test; target encoders are fit inside each outer fold (sklearn TargetEncoder
cross-fits the training rows internally), so OOF stays honest. Same outer folds as train.py.
Usage: python train_te.py [glm] [glmb]   -> oof/te_glm_*.npy, oof/te_glmb_*.npy
"""

import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore")
NTHR = int(os.environ.get("THREADS", 12))
SEED = int(os.environ.get("SEED", 0))  # varies TE inner folds, row/column sampling and tree randomness

tr = pd.read_csv("train.csv")
te = pd.read_csv("test.csv")
y = tr.pop("is_fraud").astype(int).values
ntr = len(tr)
D = pd.concat([tr, te], ignore_index=True).drop(columns="id")
CATS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOLS = [c for c in D.columns if D[c].dtype == bool]
for c in BOOLS:
    D[c] = D[c].astype(int)
NUMS = [c for c in D.columns if c not in CATS + BOOLS]
DIGIT = [
    "merchant_risk_score",
    "velocity_score",
    "hours_since_last_txn",
    "amount_usd",
    "distance_from_home_km",
    "account_balance_usd",
]
CONT = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]

# ---- keys (built on train+test) ----
K = pd.DataFrame(index=D.index)
for c in D.columns:
    K[f"k_{c}"] = D[c].astype(str)
for c in CONT:
    K[f"k_{c}_int"] = np.rint(D[c]).astype(int)
    K[f"k_{c}_r10"] = np.rint(D[c] / 10).astype(int)
for c in ["merchant_risk_score", "velocity_score"]:
    K[f"k_{c}_int"] = np.rint(D[c]).astype(int)
for c in DIGIT:
    s = D[c].map(lambda v: f"{v:.2f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v)))
    digits = s.str.replace(".", "", regex=False).str.lstrip("0")
    K[f"k_{c}_end"] = np.rint(D[c] * 100).astype(np.int64) % 100
    K[f"k_{c}_floor"] = np.floor(D[c]).astype(int)
    K[f"k_{c}_ten"] = np.floor(D[c] / 10).astype(int)
    K[f"k_{c}_dec"] = np.floor(D[c] * 10 + 1e-9).astype(np.int64)
    K[f"k_{c}_lead1"] = digits.str[:1]
    K[f"k_{c}_lead2"] = digits.str[:2]
    K[f"k_{c}_len"] = s.str.len()
K = K.astype(str)

# ---- pooled artefacts: exact-value counts over train+test, and presence in the original dataset ----
O = pd.read_csv("credit_card_fraud_2026.csv")
ART = pd.DataFrame(index=D.index)
for c in NUMS:
    if D[c].nunique() > 100:
        ART[f"cnt_{c}"] = np.log1p(D[c].map(D[c].value_counts()))
    ART[f"in_orig_{c}"] = D[c].isin(set(O[c])).astype(int)
for c1, c2 in itertools.combinations(DIGIT, 2):
    op = set(zip(O[c1], O[c2], strict=True))
    ART[f"pair_{c1}_{c2}"] = [int(p in op) for p in zip(D[c1], D[c2], strict=True)]
ART = ART.to_numpy().astype(np.float32)
print("art", ART.shape[1], flush=True)
print("keys", K.shape[1], flush=True)

# ---- dense base: one-hot cats, bools, quantile+spline numerics; plus raw for trees ----
oh = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit_transform(D[CATS])
qs = QuantileTransformer(n_quantiles=1000, random_state=0).fit_transform(D[NUMS])
sp = SplineTransformer(n_knots=8, degree=3).fit_transform(qs)
BASE = np.hstack([oh, D[BOOLS].values, sp, StandardScaler().fit_transform(ART)]).astype(np.float32)
RAW = D.copy()
for j in range(ART.shape[1]):
    RAW[f"art{j}"] = ART[:, j]
for c in CATS:
    RAW[c] = RAW[c].astype("category")
Ktr, Kte = K.iloc[:ntr], K.iloc[ntr:]
BASEtr, BASEte = BASE[:ntr], BASE[ntr:]
RAWtr, RAWte = RAW.iloc[:ntr].reset_index(drop=True), RAW.iloc[ntr:].reset_index(drop=True)

folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y))
SMOOTH = [5.0, 20.0, 100.0]
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))

want = sys.argv[1:] or ["glm", "glmb"]
oof = {m: np.zeros(ntr) for m in want}
pt = {m: np.zeros(len(te)) for m in want}
for i, (a, b) in enumerate(folds):
    TEa, TEb, TEt = [], [], []
    for sm in SMOOTH:
        enc = TargetEncoder(target_type="binary", smooth=sm, cv=5, random_state=SEED)
        TEa.append(enc.fit_transform(Ktr.iloc[a], y[a]))
        TEb.append(enc.transform(Ktr.iloc[b]))
        TEt.append(enc.transform(Kte))
    TEa, TEb, TEt = (lg(np.hstack(t)).astype(np.float32) for t in (TEa, TEb, TEt))
    sc = StandardScaler().fit(TEa)
    Ga, Gb, Gt = (
        np.hstack([BASEtr[a] if j == 0 else BASEtr[b] if j == 1 else BASEte, sc.transform(t)])
        for j, t in enumerate((TEa, TEb, TEt))
    )
    glm = LogisticRegression(C=0.01, max_iter=3000).fit(Ga, y[a])
    za, zb, zt = (glm.decision_function(g) for g in (Ga, Gb, Gt))
    if "glm" in want:
        oof["glm"][b] = zb
        pt["glm"] += zt / 5
        print(f"glm  fold{i} {roc_auc_score(y[b], zb):.5f}", flush=True)
    if "glmb" in want:
        import lightgbm as lgb

        names = [f"te{j}" for j in range(TEa.shape[1])]
        Xa = pd.concat([RAWtr.iloc[a].reset_index(drop=True), pd.DataFrame(TEa, columns=names)], axis=1)
        Xb = pd.concat([RAWtr.iloc[b].reset_index(drop=True), pd.DataFrame(TEb, columns=names)], axis=1)
        Xt = pd.concat([RAWte, pd.DataFrame(TEt, columns=names)], axis=1)
        mdl = lgb.LGBMClassifier(
            n_estimators=10000,
            learning_rate=0.03,
            num_leaves=4,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_lambda=5,
            cat_smooth=20,
            verbose=-1,
            n_jobs=NTHR,
            random_state=SEED,
        )
        mdl.fit(
            Xa,
            y[a],
            init_score=za,
            eval_set=[(Xb, y[b])],
            eval_init_score=[zb],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(200, verbose=False)],
        )
        pb = mdl.predict(Xb, raw_score=True) + zb
        ptt = mdl.predict(Xt, raw_score=True) + zt
        oof["glmb"][b] = pb
        pt["glmb"] += ptt / 5
        print(f"glmb fold{i} {roc_auc_score(y[b], pb):.5f} iters={mdl.best_iteration_}", flush=True)
    if "cglmb" in want:  # CatBoost depth 4 started from the GLM logit (baseline)
        from catboost import CatBoostClassifier, Pool

        names = [f"te{j}" for j in range(TEa.shape[1])]
        cs = lambda d: d.assign(**{c: d[c].astype(str) for c in CATS})
        Xa = cs(pd.concat([RAWtr.iloc[a].reset_index(drop=True), pd.DataFrame(TEa, columns=names)], axis=1))
        Xb = cs(pd.concat([RAWtr.iloc[b].reset_index(drop=True), pd.DataFrame(TEb, columns=names)], axis=1))
        Xt = cs(pd.concat([RAWte, pd.DataFrame(TEt, columns=names)], axis=1))
        cb = CatBoostClassifier(
            iterations=5000,
            learning_rate=0.05,
            depth=4,
            l2_leaf_reg=5,
            eval_metric="AUC",
            od_type="Iter",
            od_wait=200,
            verbose=0,
            thread_count=NTHR,
            random_seed=SEED,
        )
        cb.fit(
            Pool(Xa, y[a], cat_features=CATS, baseline=za),
            eval_set=Pool(Xb, y[b], cat_features=CATS, baseline=zb),
            use_best_model=True,
        )
        # raw tree output on pools without baseline, plus the GLM logit = the full margin
        pb = cb.predict(Pool(Xb, cat_features=CATS), prediction_type="RawFormulaVal") + zb
        ptt = cb.predict(Pool(Xt, cat_features=CATS), prediction_type="RawFormulaVal") + zt
        oof["cglmb"][b] = pb
        pt["cglmb"] += ptt / 5
        print(f"cglmb fold{i} {roc_auc_score(y[b], pb):.5f} iters={cb.get_best_iteration()}", flush=True)
    if "xglmb" in want:
        import xgboost as xgb

        names = [f"te{j}" for j in range(TEa.shape[1])]
        Xa = pd.concat([RAWtr.iloc[a].reset_index(drop=True), pd.DataFrame(TEa, columns=names)], axis=1)
        Xb = pd.concat([RAWtr.iloc[b].reset_index(drop=True), pd.DataFrame(TEb, columns=names)], axis=1)
        Xt = pd.concat([RAWte, pd.DataFrame(TEt, columns=names)], axis=1)
        da = xgb.DMatrix(Xa, y[a], base_margin=za, enable_categorical=True)
        db = xgb.DMatrix(Xb, y[b], base_margin=zb, enable_categorical=True)
        dt = xgb.DMatrix(Xt, base_margin=zt, enable_categorical=True)
        bst = xgb.train(
            dict(
                objective="binary:logistic",
                eval_metric="auc",
                eta=0.03,
                max_depth=2,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.5,
                reg_lambda=5,
                tree_method="hist",
                nthread=NTHR,
                max_cat_to_onehot=1,
                seed=SEED,
            ),
            da,
            10000,
            evals=[(db, "v")],
            early_stopping_rounds=200,
            verbose_eval=False,
        )
        it = (0, bst.best_iteration + 1)
        pb = bst.predict(db, output_margin=True, iteration_range=it)
        ptt = bst.predict(dt, output_margin=True, iteration_range=it)
        oof["xglmb"][b] = pb
        pt["xglmb"] += ptt / 5
        print(f"xglmb fold{i} {roc_auc_score(y[b], pb):.5f} iters={it[1]}", flush=True)
for m in want:
    print(f"te_{m} OOF AUC {roc_auc_score(y, oof[m]):.5f}", flush=True)
    tag = os.environ.get("TAG", "")
    np.save(f"oof/te_{m}{tag}_oof.npy", oof[m])
    np.save(f"oof/te_{m}{tag}_test.npy", pt[m])
