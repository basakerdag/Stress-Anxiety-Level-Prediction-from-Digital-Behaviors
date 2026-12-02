"""Kişi-merkezli özellikler + KİŞİ-BAŞI AUC. Etiket kişiye göreli olduğu için doğru ölçüt kişi içi ayrımdır.
Çıktı: results/personal_eval.csv        Önkoşul: python src/01b_build_ema_windows.py
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from config import OUT, RESULTS, FEATURES_EMA, LABEL
from hybrid import HybridStress

warnings.filterwarnings("ignore")
df = pd.read_csv(OUT / "studentlife_ema.csv").sort_values(["user_id", "t"]).reset_index(drop=True)
beh = [f for f in FEATURES_EMA if f in df.columns and f not in ("hour", "is_weekend")]
for f in beh:                                         # kişi-merkezli z-skor
    g = df.groupby("user_id")[f]
    df["z_" + f] = ((df[f] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0)
ZSET = ["z_" + f for f in beh] + ["hour", "is_weekend"]
ASET = beh + ["hour", "is_weekend"]
y, g = df[LABEL].to_numpy(), df.user_id.to_numpy()
print(f"{len(df)} satır, {df.user_id.nunique()} kullanıcı, etiket={LABEL}, pozitif={y.mean():.2f}")


def per_user_auc(users, yt, p):
    a = []
    for u in np.unique(users):
        m = users == u
        if m.sum() >= 8 and len(np.unique(yt[m])) == 2:
            a.append(roc_auc_score(yt[m], p[m]))
    return float(np.mean(a)) if a else np.nan


def pipe(m):
    return make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), m)


def models(seed):
    return {
        "LR": lambda: pipe(LogisticRegression(max_iter=1000, class_weight="balanced")),
        "RF": lambda: pipe(RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced", random_state=seed, n_jobs=-1)),
    }


rows = []
for seed in range(3):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, g):
        for fs_name, fs in {"mutlak": ASET, "kişi-merkezli": ZSET}.items():
            res = {n: mk().fit(df.loc[tr, fs], y[tr]).predict_proba(df.loc[te, fs])[:, 1] for n, mk in models(seed).items()}
            res["Hibrit prob2 K=3"] = HybridStress(mode="prob2", k=3, seed=seed).fit(df.loc[tr, fs], y[tr], g[tr]).predict_proba(df.loc[te, fs])[0]
            for n, p in res.items():
                rows.append((fs_name, n, per_user_auc(g[te], y[te], p), roc_auc_score(y[te], p)))
r = pd.DataFrame(rows, columns=["özellikler", "model", "kişi_başı_auc", "havuz_auc"])
s = r.groupby(["özellikler", "model"])[["kişi_başı_auc", "havuz_auc"]].agg(["mean", "std"]).round(3)
print("\nYeni kullanıcılara genelleme (kullanıcı bazlı CV):\n", s.to_string())

# Kişiselleştirilmiş ölçüt: her kullanıcının kendi ilk %60'ı ile eğit, son %40'ını test et
pa = []
for u, d in df.groupby("user_id"):
    k = int(len(d) * .6)
    if k < 15 or len(np.unique(d[LABEL].iloc[:k])) < 2 or len(np.unique(d[LABEL].iloc[k:])) < 2:
        continue
    m = pipe(LogisticRegression(max_iter=1000, class_weight="balanced")).fit(d[ZSET].iloc[:k], d[LABEL].iloc[:k])
    pa.append(roc_auc_score(d[LABEL].iloc[k:], m.predict_proba(d[ZSET].iloc[k:])[:, 1]))
print(f"\nKişiselleştirilmiş LR (kendi verisiyle, zaman bölmeli): ortalama AUC={np.mean(pa):.3f}  ({len(pa)} kullanıcı)")
RESULTS.mkdir(exist_ok=True); s.to_csv(RESULTS / "personal_eval.csv")
print("\nYorum: kişi_başı_auc 0.5'in belirgin üstündeyse (≥0.58) kişi-içi sinyal kullanılabilir.")
