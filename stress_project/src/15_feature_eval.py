"""Özellik + model ensemble deneyleri (kullanıcıya göre 5-kat CV, 3 tohum). Çıktı: results/ozellik_sonuclari.csv"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler
from config import OUT, RESULTS
from feats import load, build

warnings.filterwarnings("ignore")
SEEDS, LABEL = (0, 1, 2), "stress_abs"
df = load(OUT / "ces_daily.csv"); F = build(df)
y, u = df[LABEL].to_numpy(), df.uid.to_numpy()


def per_user_auc(users, yt, p, minn=15):
    return float(np.mean([roc_auc_score(yt[users == k], p[users == k]) for k in np.unique(users)
                          if (users == k).sum() >= minn and len(np.unique(yt[users == k])) == 2]))


def lr(Xtr, ytr, Xte, c=1.0):
    s = MinMaxScaler().fit(Xtr)
    return LogisticRegression(max_iter=2000, class_weight="balanced", C=c).fit(s.transform(Xtr), ytr).predict_proba(s.transform(Xte))[:, 1]


def rf(Xtr, ytr, Xte):
    m = RandomForestClassifier(n_estimators=80, min_samples_leaf=40, max_features=0.3, class_weight="balanced_subsample",
                               n_jobs=-1, random_state=0).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def blend(Xtr, ytr, Xte):                     # LR + RF sıra ortalaması
    a, b = lr(Xtr, ytr, Xte), rf(Xtr, ytr, Xte)
    return (rankdata(a) + rankdata(b)) / (2 * len(a))


def evaluate(X, fn):
    r = []
    for sd in SEEDS:
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(X, y, u):
            p = fn(X[tr], y[tr], X[te])
            r.append((per_user_auc(u[te], y[te], p), roc_auc_score(y[te], p)))
    r = np.array(r); return r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean()


cal = np.hstack([F["M"], F["D"]])
SETS = {
    "D  Z + takvim [mevcut yeni model]": (np.hstack([F["Z"], cal]), lr),
    "E  D + önceki 3 gün": (np.hstack([F["Z"], F["P3"], cal]), lr),
    "F  D + dünle fark (delta)": (np.hstack([F["Z"], F["DELTA"], cal]), lr),
    "G  D + 7 gün değişkenlik (std7)": (np.hstack([F["Z"], F["STD7"], cal]), lr),
    "H  D + dönem içi gün (term_day)": (np.hstack([F["Z"], F["TERM"], cal]), lr),
    "I  E + delta + std7 + term_day": (np.hstack([F["Z"], F["P3"], F["DELTA"], F["STD7"], F["TERM"], cal]), lr),
    "J  I  → LR+RF harman": (np.hstack([F["Z"], F["P3"], F["DELTA"], F["STD7"], F["TERM"], cal]), blend),
    "K  E  → LR+RF harman": (np.hstack([F["Z"], F["P3"], cal]), blend),
}
rows = []
for name, (X, fn) in SETS.items():
    a, s, h = evaluate(X, fn); rows.append((name, round(a, 3), round(s, 3), round(h, 3)))
    print(f"{name:42s} kişi-başı AUC={a:.3f}±{s:.3f}  havuz={h:.3f}", flush=True)
RESULTS.mkdir(exist_ok=True)
pd.DataFrame(rows, columns=["deney", "kisi_basi_auc", "std", "havuz_auc"]).to_csv(RESULTS / "ozellik_sonuclari.csv", index=False)
