"""Hibrit modeli temel modellerle KULLANICI BAZLI çapraz doğrulamada karşılaştırır (ablation).
Hızlı deneme: python src/03_hybrid_cv.py --quick
Çıktı: results/hybrid_results.csv
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"   # joblib işçi süreçlerindeki uyarıları sustur
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from config import DATA_PATH, RESULTS, LABEL, FEATURES
from hybrid import HybridStress

warnings.filterwarnings("ignore")
QUICK = "--quick" in sys.argv
SEEDS = [0] if QUICK else [0, 1, 2]
KS = [3] if QUICK else [2, 3, 4]
MODES = ["prob", "prob2", "raw"]

df = pd.read_csv(DATA_PATH)
feats = [f for f in FEATURES if f in df.columns]
X, y, g = df[feats], df[LABEL].to_numpy(), df.user_id.to_numpy()
print(f"{len(df)} satır, {len(set(g))} kullanıcı, {len(feats)} özellik, etiket={LABEL}, pozitif oranı={y.mean():.2f}")


def base(model):
    return make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), model)


rows = []
for seed in SEEDS:
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(cv.split(X, y, g)):
        res = {}
        for name, m in {"Baz: Lojistik regresyon": base(LogisticRegression(max_iter=1000, class_weight="balanced")),
                        "Baz: Random Forest": base(RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=-1))}.items():
            res[name] = m.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        for mode in MODES:
            for k in KS:
                h = HybridStress(mode=mode, k=k, seed=seed).fit(X.iloc[tr], y[tr], g[tr])
                res[f"Hibrit {mode} K={k}"] = h.predict_proba(X.iloc[te])[0]
        for name, p in res.items():
            rows.append((name, seed, fold, accuracy_score(y[te], p >= .5), f1_score(y[te], p >= .5), roc_auc_score(y[te], p)))
    print(f"seed {seed} bitti")

r = pd.DataFrame(rows, columns=["model", "seed", "fold", "acc", "f1", "auc"])
RESULTS.mkdir(exist_ok=True)
r.to_csv(RESULTS / "hybrid_results_folds.csv", index=False)
s = r.groupby("model")[["acc", "f1", "auc"]].agg(["mean", "std"]).round(3)
s.columns = ["acc", "acc_sd", "f1", "f1_sd", "auc", "auc_sd"]
ref = r[r.model == "Baz: Random Forest"].set_index(["seed", "fold"]).auc
pv = {}
for m in s.index:
    d = r[r.model == m].set_index(["seed", "fold"]).auc - ref
    pv[m] = wilcoxon(d).pvalue if (d != 0).sum() >= 6 else np.nan
s["p_vs_RF"] = pd.Series(pv).round(3)
s = s.sort_values("auc", ascending=False)
s.to_csv(RESULTS / "hybrid_results.csv")
print("\n", s.to_string())
print("\np_vs_RF: Random Forest tabanına karşı eşleştirilmiş Wilcoxon (AUC, kat bazında). <0.05 ise fark anlamlı.")
print("Hibrit tabandan iyi değilse bunu makalede DÜRÜSTÇE raporlayın; açıklanabilirlik katkınız yine geçerlidir.")
