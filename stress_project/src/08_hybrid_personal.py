"""Hibrit modelin ADİL testi: kişi-merkezli özellikler + doğrusal (LR) küme modelleri + güçlü düzenlileştirme.
Çıktı: results/hybrid_personal.csv
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from config import RESULTS, LABEL
from ema_data import load_ema_z
from hybrid import HybridStress

warnings.filterwarnings("ignore")
df, ZSET = load_ema_z()
y, g = df[LABEL].to_numpy(), df.user_id.to_numpy()
X = df[ZSET]


def per_user_auc(users, yt, p):
    a = [roc_auc_score(yt[users == u], p[users == u]) for u in np.unique(users)
         if (users == u).sum() >= 8 and len(np.unique(yt[users == u])) == 2]
    return float(np.mean(a)) if a else np.nan


def lr(c):
    return make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", C=c))


rows = []
for seed in range(3):
    for fold, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g)):
        res = {f"LR C={c}": lr(c).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1] for c in (1.0, 0.05)}
        for mode in ("prob", "prob2", "raw"):
            for k in (2, 3):
                h = HybridStress(mode=mode, k=k, final="lr", c=0.05, seed=seed).fit(X.iloc[tr], y[tr], g[tr])
                res[f"Hibrit {mode} K={k} (LR, C=0.05)"] = h.predict_proba(X.iloc[te])[0]
        for n, p in res.items():
            rows.append((n, seed, fold, per_user_auc(g[te], y[te], p), roc_auc_score(y[te], p)))
    print("seed", seed, "bitti")
r = pd.DataFrame(rows, columns=["model", "seed", "fold", "user_auc", "pooled_auc"])
s = r.groupby("model")[["user_auc", "pooled_auc"]].agg(["mean", "std"]).round(3)
s.columns = ["user_auc", "user_sd", "pooled", "pooled_sd"]
ref = r[r.model == "LR C=0.05"].set_index(["seed", "fold"]).user_auc
pv = {}
for m in s.index:
    d = r[r.model == m].set_index(["seed", "fold"]).user_auc - ref
    pv[m] = wilcoxon(d).pvalue if (d != 0).sum() >= 6 else np.nan
s["p_vs_LR0.05"] = pd.Series(pv).round(3)
s = s.sort_values("user_auc", ascending=False)
RESULTS.mkdir(exist_ok=True); s.to_csv(RESULTS / "hybrid_personal.csv")
print("\n", s.to_string())
print("\np_vs_LR0.05: güçlü düzenlileştirilmiş LR tabanına karşı Wilcoxon (kişi-başı AUC, kat bazında).")
