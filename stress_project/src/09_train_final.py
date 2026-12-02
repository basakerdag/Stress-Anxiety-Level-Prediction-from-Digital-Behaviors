"""Nihai modeli (kişi-merkezli LR) tüm veriyle eğitir ve kaydeder. Çıktı: models/personal_lr.joblib, results/lr_coefficients.*"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import OUT, RESULTS, MODELS, FEATURES_EMA, LABEL
from stress_model import PersonalStressModel

df = pd.read_csv(OUT / "studentlife_ema.csv").sort_values(["user_id", "t"]).reset_index(drop=True)
beh = [f for f in FEATURES_EMA if f in df.columns and f not in ("hour", "is_weekend")]
m = PersonalStressModel(c=1.0).fit(df, beh, LABEL)
MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
joblib.dump(m, MODELS / "personal_lr.joblib")
co = m.coefficients(); co.to_csv(RESULTS / "lr_coefficients.csv", index=False)
print("Kaydedildi:", MODELS / "personal_lr.joblib")
print("\nKatsayılar (min-max ölçekli z-özellikler; + stresi artırır, - azaltır):\n", co.round(3).to_string(index=False))
c = co.sort_values("coef")
plt.figure(figsize=(7, 6)); plt.barh(c.label, c.coef, color=["#ef4f5a" if v > 0 else "#22b07d" for v in c.coef])
plt.axvline(0, color="k", lw=.8); plt.xlabel("LR katsayısı"); plt.tight_layout(); plt.savefig(RESULTS / "lr_coefficients.png", dpi=150)
ex = m.predict({f: df[f].median() for f in beh} | {"hour": 15, "is_weekend": 0})
print("\nÖrnek (ortalama gün):", ex["score"], "| en etkili:", [(f["label"], round(f["contribution"], 3)) for f in ex["factors"][:3]])
