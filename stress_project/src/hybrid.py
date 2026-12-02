"""Hibrit stres modeli: olasılık -> K-means -> küme atama (SVM) -> küme bazlı sınıflandırıcı (+ SHAP)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC


class HybridStress:
    """mode: 'prob'  = lojistik regresyon olasılığını kümele (Ataş 2023)
          'prob2' = iki modelin (LR + RF) olasılıklarını birlikte kümele (model uyuşmazlığı bilgisi)
          'raw'   = ham özellikleri kümele (klasik yaklaşım)
    NOT: Etiketi (y) kümeleme uzayına katan 'olasılık + hata' yaklaşımı ikili sınıflandırmada kümeleri
    tek sınıflı yapar (testte stres oranı 0 veya 1 çıktı), bu yüzden kullanılmıyor.
    final: küme bazlı sınıflandırıcı, 'rf' veya 'lr'."""

    def __init__(self, mode="prob", k=3, final="rf", min_cluster=30, inner_folds=5, seed=0, n_estimators=200, c=1.0, svm_max=None):
        self.mode, self.k, self.final = mode, k, final
        self.min_cluster, self.inner_folds, self.seed, self.n_est, self.c, self.svm_max = min_cluster, inner_folds, seed, n_estimators, c, svm_max

    def _make_final(self):
        if self.final == "lr":
            return LogisticRegression(max_iter=1000, class_weight="balanced", C=self.c)
        return RandomForestClassifier(n_estimators=self.n_est, min_samples_leaf=5, class_weight="balanced",
                                      random_state=self.seed, n_jobs=-1)

    def _Z(self, X):
        return self.scaler.transform(self.imp.transform(X))

    def fit(self, X, y, groups):
        X = pd.DataFrame(X); y = np.asarray(y); groups = np.asarray(groups)
        self.features = list(X.columns)
        self.imp = SimpleImputer(strategy="median").fit(X)
        self.scaler = MinMaxScaler().fit(self.imp.transform(X))
        Z = self._Z(X)
        # 1) Aşama: tüm eğitim verisi için OUT-OF-FOLD olasılıklar (aynı kullanıcı aynı katlamada kalır)
        p = np.zeros(len(y))
        gkf = GroupKFold(n_splits=max(2, min(self.inner_folds, len(np.unique(groups)))))
        for tr, te in gkf.split(Z, y, groups):
            m = LogisticRegression(max_iter=1000, class_weight="balanced", C=self.c).fit(Z[tr], y[tr])
            p[te] = m.predict_proba(Z[te])[:, 1]
        p2 = None
        if self.mode == "prob2":
            p2 = np.zeros(len(y))
            for tr, te in gkf.split(Z, y, groups):
                m = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight="balanced",
                                           random_state=self.seed, n_jobs=-1).fit(Z[tr], y[tr])
                p2[te] = m.predict_proba(Z[te])[:, 1]
        self.stage1 = LogisticRegression(max_iter=1000, class_weight="balanced", C=self.c).fit(Z, y)
        # 2) Aşama: kümeleme uzayı
        space = {"prob": p.reshape(-1, 1), "prob2": None if p2 is None else np.c_[p, p2], "raw": Z}[self.mode]
        self.km = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed).fit(space)
        lab = self.km.labels_
        # 3) Aşama: yeni örneklerin kümesini SVM ile tahmin et
        if len(np.unique(lab)) > 1:
            idx = np.arange(len(Z))
            if self.svm_max and len(Z) > self.svm_max:        # büyük veride SVM'i alt örnekle (hız)
                idx = np.random.default_rng(self.seed).choice(len(Z), self.svm_max, replace=False)
            self.assign = SVC(kernel="rbf", gamma="scale").fit(Z[idx], lab[idx])
        else:
            self.assign = None
        self._lab0 = int(lab[0])
        # 4) Aşama: küme bazlı sınıflandırıcılar (yetersiz/tek sınıflı kümelerde genel model)
        self.global_model = self._make_final().fit(Z, y)
        self.cluster_models, rows = {}, []
        for c in np.unique(lab):
            idx = lab == c
            ok = idx.sum() >= self.min_cluster and len(np.unique(y[idx])) == 2
            self.cluster_models[int(c)] = self._make_final().fit(Z[idx], y[idx]) if ok else None
            raw = pd.DataFrame(self.imp.transform(X), columns=self.features)[idx].mean()
            rows.append({"cluster": int(c), "n": int(idx.sum()), "stress_rate": float(y[idx].mean()),
                         "own_model": ok, **raw.round(3).to_dict()})
        self.profiles = pd.DataFrame(rows)
        self.base_rate = float(y.mean())
        return self

    def predict_cluster(self, X):
        if self.assign is None:
            return np.full(len(X), self._lab0)
        return self.assign.predict(self._Z(pd.DataFrame(X, columns=self.features)))

    def predict_proba(self, X):
        X = pd.DataFrame(X, columns=self.features)
        Z, c = self._Z(X), self.predict_cluster(X)
        p = np.zeros(len(X))
        for k in np.unique(c):
            m = self.cluster_models.get(int(k)) or self.global_model
            p[c == k] = m.predict_proba(Z[c == k])[:, 1]
        return p, c

    # ---------- açıklama (SHAP) ----------
    def explain(self, X):
        """Her satır için (olasılık, küme, SHAP katkıları [olasılık birimi]) döndürür."""
        import shap
        X = pd.DataFrame(X, columns=self.features)
        Z, c = self._Z(X), self.predict_cluster(X)
        p = np.zeros(len(X)); S = np.zeros(Z.shape)
        for k in np.unique(c):
            m = self.cluster_models.get(int(k)) or self.global_model
            i = c == k
            p[i] = m.predict_proba(Z[i])[:, 1]
            if isinstance(m, RandomForestClassifier):
                sv = shap.TreeExplainer(m).shap_values(Z[i])
                sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
            else:   # lojistik regresyon: log-odds biriminde tam doğrusal SHAP
                sv = m.coef_[0] * (Z[i] - Z.mean(axis=0))
            S[i] = sv
        return p, c, S
