"""Temel modeller: kullanıcı bazlı (grup) çapraz doğrulama. Çıktı: results/baselines.csv"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"   # joblib işçi süreçlerindeki uyarıları sustur
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from config import DATA_PATH, RESULTS, LABEL, FEATURES

try:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, eval_metric="logloss")
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    xgb = HistGradientBoostingClassifier(max_depth=3)

df = pd.read_csv(DATA_PATH)
FEATURES = [f for f in FEATURES if f in df.columns]
X, y, g = df[FEATURES], df[LABEL], df.user_id
print(f"{len(df)} satır, {g.nunique()} kullanıcı, {len(FEATURES)} özellik, stres oranı {y.mean():.2f}")


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), model)


models = {
    "Dummy (çoğunluk)": pipe(DummyClassifier(strategy="prior")),
    "Lojistik regresyon": pipe(LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1)),
    "XGBoost/GB": pipe(xgb),
}
rows = []
for seed in range(5):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in cv.split(X, y, g):
        for name, m in models.items():
            m.fit(X.iloc[tr], y.iloc[tr])
            p = m.predict_proba(X.iloc[te])[:, 1]
            rows.append((name, seed, accuracy_score(y.iloc[te], p >= .5), f1_score(y.iloc[te], p >= .5), roc_auc_score(y.iloc[te], p)))
res = pd.DataFrame(rows, columns=["model", "seed", "acc", "f1", "auc"])
summary = res.groupby("model")[["acc", "f1", "auc"]].agg(["mean", "std"]).round(3)
print(summary.to_string())
RESULTS.mkdir(exist_ok=True)
res.to_csv(RESULTS / "baselines.csv", index=False)
print("\nKontrol: AUC 0.5'e yakınsa özellik/etiket sorunlu olabilir; hibrite geçmeden önce düzeltin.")
