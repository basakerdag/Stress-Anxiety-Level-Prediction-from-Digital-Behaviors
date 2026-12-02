"""CES: kişi-merkezli özelliklerle kişi-başı AUC + kişi-içi korelasyonlar.
Kullanım: python src/11_ces_eval.py [--label stress_abs|stress_high|anx_abs] [--quick] [--hybrid]"""
import os
os.environ["PYTHONWARNINGS"] = "ignore"
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_1samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from config import OUT, RESULTS
from hybrid import HybridStress

warnings.filterwarnings("ignore")
argv = sys.argv[1:]
LABEL = argv[argv.index("--label") + 1] if "--label" in argv else "stress_abs"
QUICK, HYB = "--quick" in argv, "--hybrid" in argv
DROP = argv[argv.index("--drop") + 1].split(",") if "--drop" in argv else []
if "--campus-free" in argv:        # Dartmouth kampüsüne özgü özellikleri çıkar (başka kampüse taşınabilirlik testi)
    DROP += ["campus", "study_h", "food_h", "social_h", "workout_h", "home_h"]
WEEKDAYS = "--weekdays" in argv
ROBUST = "--robust" in argv                   # ham değerleri %1-%99 kırp, z-skorları ±3 kırp
WITHIN_MONTH = "--within-month" in argv      # z-skoru kişi+AY içinde hesapla (tatil/dönem etkisini ayıklar)
df = pd.read_csv(OUT / "ces_daily.csv").sort_values(["uid", "date"]).reset_index(drop=True)
if WEEKDAYS:
    df = df[df.is_weekend == 0].reset_index(drop=True)
meta = {"uid", "date", "day", "stress", "anx_score", "n_ema", "stress_abs", "stress_high", "anx_abs", "is_weekend"}
base = [c for c in df.columns if c not in meta and not c.endswith("_p3")]
allf = base + [c + "_p3" for c in base if c + "_p3" in df]
allf = [f for f in allf if not any(d and d in f for d in DROP)]
df["date"] = pd.to_datetime(df["date"])
if ROBUST:
    for f in allf:
        df[f] = df[f].clip(df[f].quantile(0.01), df[f].quantile(0.99))
KEY = [df.uid, df.date.dt.to_period("M")] if WITHIN_MONTH else [df.uid]
for f in allf:
    g = df.groupby(KEY)[f]
    df["z_" + f] = ((df[f] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0)
    if ROBUST:
        df["z_" + f] = df["z_" + f].clip(-3, 3)
ZSET = ["z_" + f for f in allf] + ["is_weekend"]
y, g = df[LABEL].to_numpy(), df.uid.to_numpy()
print(f"{len(df)} satır, {df.uid.nunique()} kullanıcı, etiket={LABEL}, pozitif={y.mean():.2f}, özellik={len(ZSET)}, çıkarılan={DROP or 'yok'}, yalnızca hafta içi={WEEKDAYS}, ay-içi merkezleme={WITHIN_MONTH}, dayanıklı={ROBUST}")

rows = []
for f in allf:                                    # kişi-içi korelasyon (hedef: stres düzeyi)
    rs = []
    for u, d in df.groupby("uid"):
        x = d[[f, "stress"]].dropna()
        if len(x) >= 30 and x[f].nunique() > 2 and x.stress.nunique() > 2:
            rs.append(spearmanr(x[f], x.stress)[0])
    rs = np.array([r for r in rs if not np.isnan(r)])
    if len(rs) >= 10:
        rows.append((f, len(rs), rs.mean(), (rs > 0).mean(), ttest_1samp(rs, 0).pvalue))
cr = pd.DataFrame(rows, columns=["feature", "n_users", "mean_r", "share_pos", "p"]).round(3)
cr = cr.reindex(cr.mean_r.abs().sort_values(ascending=False).index)
RESULTS.mkdir(exist_ok=True); cr.to_csv(RESULTS / "ces_diagnose.csv", index=False)
print("\nKişi-içi korelasyon (ilk 15):\n", cr.head(15).to_string(index=False))


def pipe(m):
    return make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), m)


def per_user_auc(users, yt, p):
    a = [roc_auc_score(yt[users == u], p[users == u]) for u in np.unique(users)
         if (users == u).sum() >= 15 and len(np.unique(yt[users == u])) == 2]
    return float(np.mean(a)) if a else np.nan


res = []
for seed in range(1 if QUICK else 3):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, g):
        X = df[ZSET]
        out = {"LR C=1": pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
               "LR C=0.05": pipe(LogisticRegression(max_iter=2000, class_weight="balanced", C=0.05)),
               "RF": pipe(RandomForestClassifier(n_estimators=150, min_samples_leaf=20, class_weight="balanced", random_state=seed, n_jobs=-1))}
        pr = {n: m.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1] for n, m in out.items()}
        if HYB:
            for mode in ("prob", "raw"):
                h = HybridStress(mode=mode, k=3, final="lr", seed=seed, svm_max=4000).fit(X.iloc[tr], y[tr], g[tr])
                pr[f"Hibrit {mode} K=3 (LR)"] = h.predict_proba(X.iloc[te])[0]
        for n, p in pr.items():
            res.append((n, per_user_auc(g[te], y[te], p), roc_auc_score(y[te], p)))
    print("seed", seed, "bitti")
r = pd.DataFrame(res, columns=["model", "kişi_başı_auc", "havuz_auc"])
s = r.groupby("model")[["kişi_başı_auc", "havuz_auc"]].agg(["mean", "std"]).round(3)
s.to_csv(RESULTS / f"ces_eval_{LABEL}{'_campusfree' if '--campus-free' in argv else ''}{'_weekdays' if WEEKDAYS else ''}{'_withinmonth' if WITHIN_MONTH else ''}{'_robust' if ROBUST else ''}.csv")
print("\nYeni kullanıcılara genelleme (kullanıcı bazlı CV):\n", s.to_string())
