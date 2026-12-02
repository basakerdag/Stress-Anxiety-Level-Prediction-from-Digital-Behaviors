"""Nihai model: KİŞİ-MERKEZLİ özellikler + lojistik regresyon + tam doğrusal SHAP açıklaması.
Skor, kişinin KENDİ normaline göre stres düzeyidir (olasılık değil)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler

LABELS = {
    "locked_min_24h": "Telefon kilitli süre (24 sa)", "unlock_count_24h": "Kilit açma sayısı (24 sa)",
    "night_unlock_count_24h": "Gece kilit açma (24 sa)", "sleep_proxy_h_24h": "En uzun kesintisiz kilitli süre (uyku proxy)",
    "dark_min_24h": "Karanlık ortam süresi (24 sa)", "charge_min_24h": "Şarjda geçen süre (24 sa)",
    "act_moving_frac_24h": "Hareketli zaman oranı (24 sa)", "aud_voice_frac_24h": "Konuşma sesi oranı (24 sa)",
    "aud_noise_frac_24h": "Gürültülü ortam oranı (24 sa)", "conv_min_24h": "Konuşma süresi (24 sa)",
    "conv_count_24h": "Konuşma sayısı (24 sa)", "locked_min_3h": "Telefon kilitli süre (son 3 sa)",
    "unlock_count_3h": "Kilit açma sayısı (son 3 sa)", "act_moving_frac_3h": "Hareketli zaman oranı (son 3 sa)",
    "aud_voice_frac_3h": "Konuşma sesi oranı (son 3 sa)", "aud_noise_frac_3h": "Gürültülü ortam oranı (son 3 sa)",
    "conv_min_3h": "Konuşma süresi (son 3 sa)", "hour": "Günün saati", "is_weekend": "Hafta sonu",
    # CES (günlük) özellikleri
    "unlock_count": "Kilit açma sayısı", "night_unlock_count": "Gece kilit açma (23:00-06:00)", "unlock_min": "Telefonun açık kaldığı süre",
    "still_min": "Hareketsiz geçirilen süre", "moving_min": "Hareketli geçirilen süre", "vehicle_min": "Araçta geçirilen süre",
    "moving_frac": "Hareketli zaman oranı", "steps": "Adım sayısı", "loc_dist_km": "Kat edilen mesafe", "loc_visits": "Ziyaret edilen yer sayısı",
    "sleep_h": "Uyku süresi", "conv_min": "Konuşma süresi", "conv_count": "Konuşma sayısı", "voice_ratio": "Konuşma sesi oranı",
    "noise_amp": "Ortam gürültüsü", "light_mean": "Ortam ışığı", "calls": "Arama sayısı", "sms": "SMS sayısı",
}
TIPS = {
    "sleep_proxy_h_24h": "Dinlenme ve uyku düzenine biraz özen göstermek iyi gelebilir.",
    "unlock_count_24h": "Telefonu normalden az kullandığın bir gün; kısa bir mola ve sosyal temas iyi gelebilir.",
    "act_moving_frac_24h": "Normalden az hareketlisin; kısa bir yürüyüş iyi gelebilir.",
    "aud_noise_frac_24h": "Sessiz ve sakin bir ortam bulmak iyi gelebilir.",
    "conv_min_24h": "Biriyle sohbet etmek iyi gelebilir.",
    "still_min": "Uzun süre hareketsiz kalmışsın; kısa bir yürüyüş veya mola iyi gelebilir.",
    "loc_dist_km": "Bugün az yer değiştirdin; kısa bir dışarı çıkış iyi gelebilir.",
    "vehicle_min": "Bugün az yer değiştirdin; kısa bir dışarı çıkış iyi gelebilir.",
    "sleep_h": "Uykun normalinin altında; bu akşam erken dinlenmeyi dene.",
    "conv_min": "Bugün az konuşmuşsun; biriyle sohbet etmek iyi gelebilir.",
    "conv_count": "Bugün az konuşmuşsun; biriyle sohbet etmek iyi gelebilir.",
    "night_unlock_count": "Geceleri telefonu sık açmışsın; yatmadan önce ekranı bırakmak uykuya yardımcı olabilir.",
}


class PersonalStressModel:
    def __init__(self, c=1.0, ctx=None, robust=False):
        self.c = c
        self.robust = robust                      # ham değerleri %1-%99'a kırp, z-skorları ±3'e kırp
        self.ctx = list(ctx) if ctx is not None else ["hour", "is_weekend"]

    def fit(self, df, beh, label):
        self.beh = list(beh)
        df = df.copy()
        self.lo = df[self.beh].quantile(0.01) if self.robust else None
        self.hi = df[self.beh].quantile(0.99) if self.robust else None
        if self.robust:
            df[self.beh] = df[self.beh].clip(self.lo, self.hi, axis=1)
        um, us = df.groupby("user_id")[self.beh].mean(), df.groupby("user_id")[self.beh].std()
        self.pop_mean, self.pop_std = um.median(), us.median().replace(0, 1.0)     # soğuk başlangıç için
        Z = np.column_stack([self._z_col(df, f) for f in self.beh] + [df[c].to_numpy(float) for c in self.ctx])
        if self.robust:
            Z[:, :len(self.beh)] = np.clip(Z[:, :len(self.beh)], -3, 3)
        self.names = [f"z_{f}" for f in self.beh] + self.ctx
        self.scaler = MinMaxScaler().fit(Z)
        S = self.scaler.transform(Z)
        self.lr = LogisticRegression(max_iter=1000, class_weight="balanced", C=self.c).fit(S, df[label].to_numpy())
        self.bg = S.mean(axis=0)
        return self

    @staticmethod
    def _z_col(df, f):
        g = df.groupby("user_id")[f]
        z = (df[f] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
        return z.fillna(0).to_numpy(float)

    def coefficients(self):
        return pd.DataFrame({"feature": self.names, "label": [LABELS.get(n.replace("z_", ""), n) for n in self.names],
                             "coef": self.lr.coef_[0]}).sort_values("coef", key=abs, ascending=False)

    def predict(self, x, baseline=None):
        """x: {özellik: değer}. baseline: {"mean": {...}, "std": {...}} (kullanıcının geçmişi); yoksa popülasyon varsayılanı."""
        bm, bs = (baseline or {}).get("mean", {}), (baseline or {}).get("std", {})
        z = []
        for f in self.beh:
            v = x.get(f)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                z.append(0.0)
                continue
            v = float(v)
            if self.robust:
                v = float(np.clip(v, self.lo[f], self.hi[f]))
            m, s = bm.get(f, self.pop_mean[f]), bs.get(f, self.pop_std[f])
            zz = (v - m) / (s if s and s > 0 else 1.0)
            z.append(float(np.clip(zz, -3, 3)) if self.robust else zz)
        z += [float(x.get(c, 12 if c == "hour" else 0)) for c in self.ctx]
        s_row = self.scaler.transform(np.array(z).reshape(1, -1))[0]
        coef = self.lr.coef_[0]
        phi = coef * (s_row - self.bg)                      # log-odds katkıları (tam doğrusal SHAP)
        base = float(self.lr.intercept_[0] + (coef * self.bg).sum())
        p = float(1 / (1 + np.exp(-(base + phi.sum()))))
        tot = np.abs(phi).sum() or 1.0
        fac = [{"feature": n.replace("z_", ""), "label": LABELS.get(n.replace("z_", ""), n), "contribution": float(v),
                "share": float(abs(v) / tot), "direction": "artırıyor" if v > 0 else "azaltıyor"}
               for n, v in zip(self.names, phi)]
        fac.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return {"score": round(p * 100), "base_score": round(float(1 / (1 + np.exp(-base))) * 100), "factors": fac}
