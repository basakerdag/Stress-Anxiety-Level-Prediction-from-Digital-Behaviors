"""Seçilen yapılandırmayla modeli TÜM veriyle eğitir, kaydeder, küme profillerini ve SHAP grafiklerini üretir.
Kullanım: python src/04_train_final.py            (config.py'deki FINAL_MODE / FINAL_K)
          python src/04_train_final.py prob2 3
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"   # joblib işçi süreçlerindeki uyarıları sustur
import sys
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import DATA_PATH, RESULTS, MODELS, LABEL, FEATURES, FINAL_MODE, FINAL_K
from hybrid import HybridStress

warnings.filterwarnings("ignore")
mode = sys.argv[1] if len(sys.argv) > 1 else FINAL_MODE
k = int(sys.argv[2]) if len(sys.argv) > 2 else FINAL_K
df = pd.read_csv(DATA_PATH)
feats = [f for f in FEATURES if f in df.columns]
X, y, g = df[feats], df[LABEL].to_numpy(), df.user_id.to_numpy()

h = HybridStress(mode=mode, k=k).fit(X, y, g)
MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
joblib.dump(h, MODELS / "hybrid_model.joblib")
h.profiles.to_csv(RESULTS / "cluster_profiles.csv", index=False)
print(f"Model kaydedildi: {MODELS / 'hybrid_model.joblib'}  (mode={mode}, K={k})")
print("\nKüme profilleri:\n", h.profiles.to_string(index=False))

p, c, S = h.explain(X)
fig, axes = plt.subplots(1, k, figsize=(4.2 * k, 4), sharex=True)
axes = np.atleast_1d(axes)
for i, ax in zip(sorted(np.unique(c)), axes):
    imp = pd.Series(np.abs(S[c == i]).mean(axis=0), index=feats).sort_values()
    ax.barh(imp.index, imp.values, color="#6366f1")
    ax.set_title(f"Küme {i} (n={int((c == i).sum())})")
    ax.set_xlabel("ort. |SHAP| (olasılık)")
plt.tight_layout(); plt.savefig(RESULTS / "shap_by_cluster.png", dpi=150)
print("\nSHAP grafiği:", RESULTS / "shap_by_cluster.png")

row = X.iloc[[0]]
p0, c0, s0 = h.explain(row)
top = pd.Series(s0[0], index=feats).sort_values(key=abs, ascending=False).head(3)
print(f"\nÖrnek: stres olasılığı={p0[0]:.2f}, küme={c0[0]}, en etkili 3 özellik:\n{top.round(3).to_string()}")
