"""EMA-bazlı veri seti: her stres yanıtı için ÖNCEKİ 24 saatin (ve son 3 saatin) TELEFON özellikleri.
Etiket ile özellik zamanı birebir hizalanır (günlük ortalamadan daha doğru). Çıktı: data/processed/studentlife_ema.csv
"""
import json
import re
import numpy as np
import pandas as pd
from config import RAW, OUT, TZ, MAX_INTERVAL_H, MIN_LABELED_DAYS

OUT.mkdir(parents=True, exist_ok=True)
MIN_N = {"24h": 50, "3h": 6}          # pencere başına en az sensör çıkarımı sayısı
MIN_EMA_PER_USER = 30                  # kullanıcı başına en az stres yanıtı


def uid(p):
    return re.search(r"_(u\d+)", p.name).group(1)


def rcsv(p):
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    return df


def load_user(u):
    d, sens = {}, RAW / "sensing"
    for key, folder in [("lock", "phonelock"), ("dark", "dark"), ("charge", "phonecharge")]:
        f = sens / folder / f"{folder}_{u}.csv"
        if f.exists():
            df = rcsv(f)
            s, e = df["start"].to_numpy(float), df["end"].to_numpy(float)
            ok = (e > s) & ((e - s) <= MAX_INTERVAL_H * 3600)
            d[key] = (s[ok], e[ok])
    if "lock" in d:
        d["lock_hour"] = pd.to_datetime(d["lock"][1], unit="s", utc=True).tz_convert(TZ).hour.to_numpy()
    for key in ["activity", "audio"]:
        f = sens / key / f"{key}_{u}.csv"
        if f.exists():
            df = rcsv(f)
            col = [c for c in df.columns if "inference" in c][0]
            d[key] = (df["timestamp"].to_numpy(float), df[col].to_numpy(float))
    f = sens / "conversation" / f"conversation_{u}.csv"
    if f.exists():
        df = rcsv(f)
        d["conv"] = (df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float))
    return d


def overlap_min(iv, a, b):
    s, e = iv
    return float(np.clip(np.minimum(e, b) - np.maximum(s, a), 0, None).sum() / 60)


def frac(d, key, a, b, vals, name):
    ts, x = d[key]
    m = (ts > a) & (ts <= b) & np.isin(x, (0, 1, 2))
    return float(np.isin(x[m], vals).mean()) if m.sum() >= MIN_N[name] else np.nan


def window_features(d, t, hours, name):
    a, f = t - hours * 3600, {}
    nan = np.nan
    if "lock" in d:
        s, e = d["lock"]
        m = (e > a) & (e <= t)
        f[f"locked_min_{name}"] = overlap_min(d["lock"], a, t)
        f[f"unlock_count_{name}"] = int(m.sum())
        if name == "24h":
            hr = d["lock_hour"]
            f["night_unlock_count_24h"] = int((m & ((hr >= 23) | (hr < 6))).sum())
            f["sleep_proxy_h_24h"] = float(min((e[m] - s[m]).max() / 3600, 12)) if m.any() else nan
    if name == "24h":
        for key, out in [("dark", "dark_min_24h"), ("charge", "charge_min_24h")]:
            if key in d:
                f[out] = overlap_min(d[key], a, t)
    if "activity" in d:
        f[f"act_moving_frac_{name}"] = frac(d, "activity", a, t, (1, 2), name)
    if "audio" in d:
        f[f"aud_voice_frac_{name}"] = frac(d, "audio", a, t, (1,), name)
        f[f"aud_noise_frac_{name}"] = frac(d, "audio", a, t, (2,), name)
    if "conv" in d:
        s, e = d["conv"]
        f[f"conv_min_{name}"] = overlap_min(d["conv"], a, t)
        f[f"conv_count_{name}"] = int(((s > a) & (s <= t)).sum())
    return f


def load_stress():
    folders = list((RAW / "EMA").glob("respons*"))
    rows = []
    for p in sorted(folders[0].joinpath("Stress").glob("Stress_u*.json")):
        for r in json.load(open(p, encoding="utf-8")):
            if "level" in r and "resp_time" in r:
                rows.append((uid(p), float(r["resp_time"]), int(r["level"])))
    return pd.DataFrame(rows, columns=["user_id", "t", "level"]).drop_duplicates(["user_id", "t"])


def main():
    st = load_stress()
    print(f"{len(st)} stres yanıtı, {st.user_id.nunique()} kullanıcı")
    rows = []
    for u, g in st.groupby("user_id"):
        d = load_user(u)
        for t, level in zip(g.t, g.level):
            r = {"user_id": u, "t": t, "level": level}
            r.update(window_features(d, t, 24, "24h"))
            r.update(window_features(d, t, 3, "3h"))
            rows.append(r)
    df = pd.DataFrame(rows)
    cnt = df.groupby("user_id")["level"].transform("count")
    df = df[cnt >= MIN_EMA_PER_USER].copy()
    local = pd.to_datetime(df.t, unit="s", utc=True).dt.tz_convert(TZ).dt.tz_localize(None)
    df["date"] = local.dt.normalize()
    df["hour"] = local.dt.hour
    df["is_weekend"] = (local.dt.dayofweek >= 5).astype(int)
    df["week"] = ((df.date - df.date.min()).dt.days // 7).astype(int)
    intensity = {5: 0, 4: 1, 1: 2, 2: 3, 3: 4}       # stres şiddeti sırası (ölçek doğrusal değil)
    df["stress_int"] = df.level.map(intensity)
    df["stress_abs"] = df.level.isin([1, 2, 3]).astype(int)
    med = df.groupby("user_id").stress_int.transform("median")
    df["stress_high"] = (df.stress_int > med).astype(int)
    df = df.sort_values(["user_id", "t"])
    df.to_csv(OUT / "studentlife_ema.csv", index=False)
    print(f"Kaydedildi: {OUT / 'studentlife_ema.csv'}  ({len(df)} satır, {df.user_id.nunique()} kullanıcı)")
    print("Stres oranı: stress_high =", round(df.stress_high.mean(), 3), "| stress_abs =", round(df.stress_abs.mean(), 3))
    print("\nEksik oranları:\n", df.isna().mean().round(2).to_string())
    print("\nHaftalık ortalama stres (dönem ortasında tepe beklenir):")
    print(df.groupby("week").stress_int.mean().round(2).to_string())


if __name__ == "__main__":
    main()
