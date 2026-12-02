"""Teşhis: hangi özellik, aynı kişinin stresiyle ilişkili? (kişi-içi Spearman, kullanıcılar arası özet)
Çıktı: results/diagnose.csv
"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_1samp
from config import DATA_PATH, RESULTS, FEATURES

df = pd.read_csv(DATA_PATH)
feats = [f for f in FEATURES + [c for c in df.columns if c.startswith("dev_")] if f in df.columns]
tgt = "stress_int" if "stress_int" in df.columns else "stress_mean"
print(f"{len(df)} satır, {df.user_id.nunique()} kullanıcı, hedef={tgt}")
cnt = df.groupby("user_id").size()
print("Kullanıcı başına satır: medyan", int(cnt.median()), "| min", int(cnt.min()), "| maks", int(cnt.max()))
rows = []
for f in feats:
    rs = []
    for u, g in df.groupby("user_id"):
        x = g[[f, tgt]].dropna()
        if len(x) >= 15 and x[f].nunique() > 2 and x[tgt].nunique() > 2:
            rs.append(spearmanr(x[f], x[tgt])[0])
    rs = np.array([r for r in rs if not np.isnan(r)])
    if len(rs) >= 5:
        rows.append((f, len(rs), rs.mean(), (rs > 0).mean(), ttest_1samp(rs, 0).pvalue))
r = pd.DataFrame(rows, columns=["feature", "n_users", "mean_r", "share_pos", "p"]).round(3)
r = r.reindex(r.mean_r.abs().sort_values(ascending=False).index)
RESULTS.mkdir(exist_ok=True); r.to_csv(RESULTS / "diagnose.csv", index=False)
print("\nKişi-içi korelasyon (mean_r: kullanıcıların ortalama Spearman'ı, hedef = stres şiddeti):\n")
print(r.to_string(index=False))
print("\n|mean_r| < 0.05 ve p > 0.05 ise o özellik kişinin kendi stresiyle ilişkili görünmüyor.")
