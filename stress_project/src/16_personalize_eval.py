"""Kişiselleştirme deneyleri: ortak model vs. kişiye özel ince ayar (büzülmeli lojistik) vs. kullanıcı kümeleri.
Protokol: kullanıcıya göre 5-kat CV. Test kullanıcısının ilk N günü 'uyum' verisi (etiketli), kalan günleri değerlendirme.
Her yöntem AYNI kalan günlerde, kişi-başı AUC ile karşılaştırılır. Çıktı: results/kisisellestirme_sonuclari.csv
Çalıştırma: python src/16_personalize_eval.py"""
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler
from config import OUT, RESULTS
from feats import load, build, B12

warnings.filterwarnings("ignore")
SEEDS, LABEL, NS, LAMS, K = (0, 1), "stress_abs", (30, 60), (1, 10, 100), 3
df = load(OUT / "ces_daily.csv"); F = build(df)
X = np.hstack([F["Z"], F["P3"], F["M"], F["D"]])                 # model E (kişi-başı AUC 0.655)
y, u = df[LABEL].to_numpy(), df.uid.to_numpy()
raw = df[B12].clip(df[B12].quantile(.01), df[B12].quantile(.99), axis=1)


def sigmoid(z): return 1 / (1 + np.exp(-z))


def shrunk_lr(Xa, ya, w0, b0, lam):
    """Kişiye özel lojistik regresyon; ağırlıklar ortak modele (w0) doğru L2 büzülür.
    lam büyük -> ortak model, lam küçük -> tamamen kişisel model."""
    wt = np.where(ya == 1, 0.5 / max(ya.mean(), 1e-3), 0.5 / max(1 - ya.mean(), 1e-3))   # class_weight='balanced'
    d = Xa.shape[1]

    def f(theta):
        w, b = theta[:d], theta[d]
        p = np.clip(sigmoid(Xa @ w + b), 1e-9, 1 - 1e-9)
        loss = -(wt * (ya * np.log(p) + (1 - ya) * np.log(1 - p))).sum() + lam * ((w - w0) ** 2).sum()
        g = Xa.T @ (wt * (p - ya)) + 2 * lam * (w - w0)
        return loss, np.r_[g, (wt * (p - ya)).sum()]

    r = minimize(f, np.r_[w0, b0], jac=True, method="L-BFGS-B")
    return r.x[:d], r.x[d]


res = {}                                                         # (yöntem, N) -> {kullanıcı: [auc,...]}
def put(k, uid, v): res.setdefault(k, {}).setdefault(uid, []).append(v)

for sd in SEEDS:
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=sd).split(X, y, u):
        sc = MinMaxScaler().fit(X[tr]); Xs = sc.transform(X)
        g = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xs[tr], y[tr])
        w0, b0 = g.coef_[0], g.intercept_[0]
        # kullanıcı profilleri (kümeleme): ham davranışların kullanıcı ortalaması + std'si
        prof = pd.concat([raw.groupby(df.uid).mean().add_suffix("_m"), raw.groupby(df.uid).std().add_suffix("_s")], axis=1).fillna(0)
        trusers = np.unique(u[tr]); ps = MinMaxScaler().fit(prof.loc[trusers])
        for n in NS:
            km = KMeans(K, n_init=10, random_state=sd).fit(ps.transform(prof.loc[trusers]))
            cl_models = {}
            for c in range(K):
                mem = np.isin(u[tr], trusers[km.labels_ == c])
                ok = mem.sum() > 500 and len(np.unique(y[tr][mem])) == 2
                cl_models[c] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xs[tr][mem], y[tr][mem]) if ok else g
            for k in np.unique(u[te]):
                idx = np.where(u == k)[0]
                a, e = idx[:n], idx[n:]
                if len(e) < 15 or len(np.unique(y[e])) < 2 or len(np.unique(y[a])) < 2:
                    continue
                put(("Ortak model (taban)", n), k, roc_auc_score(y[e], Xs[e] @ w0))
                for lam in LAMS:
                    w, b = shrunk_lr(Xs[a], y[a], w0, b0, lam)
                    put((f"Kişiye özel ince ayar, λ={lam}", n), k, roc_auc_score(y[e], Xs[e] @ w))
                # küme ataması: ilk n günün ham profiline en yakın merkez
                pa = ps.transform(pd.concat([raw.iloc[a].mean(), raw.iloc[a].std()]).fillna(0).to_frame().T.set_axis(prof.columns, axis=1))
                c = int(km.predict(pa)[0])
                put((f"Kullanıcı kümesi modeli (K={K})", n), k, roc_auc_score(y[e], cl_models[c].predict_proba(Xs[e])[:, 1]))

rows = []
for n in NS:
    base = pd.Series({k: np.mean(v) for k, v in res[("Ortak model (taban)", n)].items()})
    for (name, nn), d in res.items():
        if nn != n: continue
        s = pd.Series({k: np.mean(v) for k, v in d.items()}).reindex(base.index).dropna()
        diff = s - base.reindex(s.index)
        p = wilcoxon(diff).pvalue if name != "Ortak model (taban)" and diff.abs().sum() > 0 else np.nan
        rows.append((n, name, len(s), round(s.mean(), 3), round(diff.mean(), 3), round((diff > 0).mean(), 2), p))
out = pd.DataFrame(rows, columns=["uyum_gun", "yontem", "n_kullanici", "kisi_basi_auc", "fark_vs_taban", "iyilesen_orani", "wilcoxon_p"])
print(out.to_string(index=False))
RESULTS.mkdir(exist_ok=True); out.to_csv(RESULTS / "kisisellestirme_sonuclari.csv", index=False)
