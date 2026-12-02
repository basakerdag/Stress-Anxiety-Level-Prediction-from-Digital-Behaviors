"""Nihai model (uygulama için): CES verisi, kampüsten bağımsız GÜNLÜK özellikler, kişi-merkezli LR.
Çıktı: models/ces_lr.joblib, results/ces_lr_coefficients.csv/.png"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"
import sys
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import OUT, RESULTS, MODELS
from stress_model import PersonalStressModel

LABEL = "stress_abs"
FEATS = ["unlock_count", "night_unlock_count", "unlock_min", "still_min", "moving_min", "vehicle_min", "steps",
         "loc_dist_km", "loc_visits", "sleep_h", "conv_min", "conv_count"]
df = pd.read_csv(OUT / "ces_daily.csv").rename(columns={"uid": "user_id"})
feats = [f for f in FEATS if f in df.columns]
ROBUST = "--robust" in sys.argv
m = PersonalStressModel(c=1.0, ctx=["is_weekend"], robust=ROBUST).fit(df, feats, LABEL)
print("Dayanıklı mod (kırpma):", ROBUST)
MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
joblib.dump(m, MODELS / "ces_lr.joblib")
co = m.coefficients(); co.to_csv(RESULTS / "ces_lr_coefficients.csv", index=False)
print("Kaydedildi:", MODELS / "ces_lr.joblib", f"| {len(df)} satır, {df.user_id.nunique()} kullanıcı, etiket={LABEL}")
print("\nKatsayılar (+ stresi artırır, - azaltır):\n", co.round(3).to_string(index=False))
print("\nPopülasyon tipik değerleri (kullanıcı ortalamalarının medyanı):\n", m.pop_mean.round(1).to_string())
c = co.sort_values("coef")
plt.figure(figsize=(7, 5)); plt.barh(c.label, c.coef, color=["#ef4f5a" if v > 0 else "#22b07d" for v in c.coef])
plt.axvline(0, color="k", lw=.8); plt.xlabel("LR katsayısı"); plt.tight_layout(); plt.savefig(RESULTS / "ces_lr_coefficients.png", dpi=150)
ex = m.predict({f: float(m.pop_mean[f]) for f in feats} | {"is_weekend": 0})
print("\nÖrnek (ortalama gün) skoru:", ex["score"])
