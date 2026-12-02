"""Hangi özellik grubu işe yarıyor? Kullanıcı bazlı CV ile LR ve RF karşılaştırır. Çıktı: results/feature_sets.csv"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"
import warnings
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from config import OUT, RESULTS, LABEL, CORE, DEV, CTX

warnings.filterwarnings("ignore")
df = pd.read_csv(OUT / "studentlife_daily.csv")
y, g = df[LABEL].to_numpy(), df.user_id.to_numpy()
BASE = CORE + ["is_weekend"]
sets = {
    "A) mutlak (mevcut)": BASE,
    "B) kişiye göre sapma": DEV,
    "C) mutlak + sapma": BASE + DEV,
    "D) sapma + dönem (hafta)": DEV + CTX,
    "E) mutlak + sapma + dönem": BASE + DEV + ["week"],
}
mk = {"LR": lambda: LogisticRegression(max_iter=1000, class_weight="balanced"),
      "RF": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1)}
rows = []
for name, feats in sets.items():
    feats = [f for f in dict.fromkeys(feats) if f in df.columns]
    for seed in range(3):
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, g):
            for mn, m in mk.items():
                pipe = make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), m())
                p = pipe.fit(df.loc[tr, feats], y[tr]).predict_proba(df.loc[te, feats])[:, 1]
                rows.append((name, mn, roc_auc_score(y[te], p)))
    print(name, "bitti")
r = pd.DataFrame(rows, columns=["set", "model", "auc"])
s = r.groupby(["set", "model"]).auc.agg(["mean", "std"]).round(3)
RESULTS.mkdir(exist_ok=True); s.to_csv(RESULTS / "feature_sets.csv")
print("\n", s.to_string())
print("\nNOT: 'hafta' davranış değil dönem bağlamıdır; sonuçlarda ayrı belirtin.")
