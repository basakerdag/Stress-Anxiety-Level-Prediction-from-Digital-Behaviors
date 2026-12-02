"""StudentLife ham verisinden kullanıcı-gün tablosu üretir (yalnızca TELEFON sensörleri).
Çıktı: data/processed/studentlife_daily.csv
"""
import json
import re
import numpy as np
import pandas as pd
from config import *

OUT.mkdir(parents=True, exist_ok=True)


def uid(path):
    return re.search(r"_(u\d+)", path.name).group(1)


def read_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def local_naive(sec):
    """Unix saniye -> Doğu saatiyle yerel (saat dilimsiz) tarih-saat."""
    return pd.to_datetime(sec, unit="s", utc=True).dt.tz_convert(TZ).dt.tz_localize(None)


def split_by_day(df, s="start", e="end"):
    """Zaman aralıklarını gün sınırlarında böler. Çok uzun aralıkları atar."""
    st, en = local_naive(df[s]).to_numpy(), local_naive(df[e]).to_numpy()
    rows = []
    for a, b in zip(st, en):
        full = (b - a) / np.timedelta64(1, "h")
        if full <= 0 or full > MAX_INTERVAL_H:
            continue
        d = a.astype("datetime64[D]")
        while d.astype("datetime64[ns]") < b:
            lo = max(a, d.astype("datetime64[ns]"))
            hi = min(b, (d + np.timedelta64(1, "D")).astype("datetime64[ns]"))
            rows.append((pd.Timestamp(d), pd.Timestamp(lo), pd.Timestamp(hi), full))
            d = d + np.timedelta64(1, "D")
    return pd.DataFrame(rows, columns=["date", "lo", "hi", "full_h"])


def minutes_per_day(parts, name):
    if parts.empty:
        return pd.Series(dtype=float, name=name)
    return ((parts.hi - parts.lo).dt.total_seconds() / 60).groupby(parts.date).sum().rename(name)


def inference_daily(df, prefix, known, cats):
    col = [c for c in df.columns if "inference" in c][0]
    d = pd.DataFrame({"date": local_naive(df["timestamp"]).dt.normalize(), "x": df[col]})
    d = d[d.x.isin(known)]
    g = d.groupby("date").x
    out = [g.size().rename(f"{prefix}_n")]
    for name, vals in cats.items():
        out.append(g.apply(lambda s, v=vals: s.isin(v).mean()).rename(f"{prefix}_{name}"))
    res = pd.concat(out, axis=1)
    low = res[f"{prefix}_n"] < MIN_INFERENCES
    res.loc[low, [c for c in res.columns if c != f"{prefix}_n"]] = np.nan
    return res


def user_features(u):
    sens = RAW / "sensing"
    feats = []
    f = sens / "phonelock" / f"phonelock_{u}.csv"
    if f.exists():
        df = read_csv(f)
        parts = split_by_day(df)
        feats.append(minutes_per_day(parts, "locked_min"))
        if not parts.empty:
            m = parts[parts.lo.dt.hour < 10]
            feats.append(m.groupby("date").full_h.max().clip(upper=12).rename("sleep_proxy_h"))
        end = local_naive(df["end"])
        feats.append(end.dt.normalize().value_counts().rename("unlock_count"))
        night = end[(end.dt.hour >= 23) | (end.dt.hour < 6)]
        feats.append(night.dt.normalize().value_counts().rename("night_unlock_count"))
    for folder, name in [("dark", "dark_min"), ("phonecharge", "charge_min")]:
        f = sens / folder / f"{folder}_{u}.csv"
        if f.exists():
            feats.append(minutes_per_day(split_by_day(read_csv(f)), name))
    f = sens / "activity" / f"activity_{u}.csv"
    if f.exists():
        feats.append(inference_daily(read_csv(f), "act", (0, 1, 2), {"moving_frac": (1, 2)}))
    f = sens / "audio" / f"audio_{u}.csv"
    if f.exists():
        feats.append(inference_daily(read_csv(f), "aud", (0, 1, 2), {"voice_frac": (1,), "noise_frac": (2,)}))
    f = sens / "conversation" / f"conversation_{u}.csv"
    if f.exists():
        df = read_csv(f)
        c = df.rename(columns={df.columns[0]: "start", df.columns[1]: "end"})
        feats.append(minutes_per_day(split_by_day(c), "conv_min"))
        feats.append(local_naive(c["start"]).dt.normalize().value_counts().rename("conv_count"))
    if not feats:
        return None
    out = pd.concat(feats, axis=1, sort=True).reset_index().rename(columns={"index": "date"})
    out.insert(0, "user_id", u)
    return out


CORE = ["locked_min", "unlock_count", "night_unlock_count", "sleep_proxy_h", "dark_min", "charge_min",
        "act_moving_frac", "aud_voice_frac", "aud_noise_frac", "conv_min", "conv_count"]


def add_personal(feat, window="14D", min_periods=3):
    """Kişiye göre sapma: bugünkü değer - kişinin önceki 14 günlük ortalaması (geleceği kullanmaz)."""
    out = []
    for u, g in feat.groupby("user_id"):
        g = g.sort_values("date").set_index("date")
        cols = [c for c in CORE if c in g]
        base = g[cols].rolling(window, min_periods=min_periods, closed="left").mean()
        out.append(pd.concat([g, (g[cols] - base).add_prefix("dev_")], axis=1).reset_index())
    return pd.concat(out, ignore_index=True)


def load_stress():
    folders = list((RAW / "EMA").glob("respons*"))
    rows = []
    for p in sorted(folders[0].joinpath("Stress").glob("Stress_u*.json")):
        for r in json.load(open(p, encoding="utf-8")):
            if "level" in r and "resp_time" in r:
                rows.append((uid(p), r["resp_time"], float(r["level"])))
    df = pd.DataFrame(rows, columns=["user_id", "resp_time", "level"])
    df["date"] = local_naive(df.resp_time).dt.normalize()
    # StudentLife stres ölçeği DOĞRUSAL DEĞİL: 1 biraz stresli, 2 kesin stresli, 3 bunalmış, 4 iyi, 5 harika
    intensity = {5: 0, 4: 1, 1: 2, 2: 3, 3: 4}          # stres şiddeti sırası
    df["score"] = df.level.map(intensity)
    df["stressed"] = df.level.isin([1, 2, 3]).astype(int)
    g = df.groupby(["user_id", "date"])
    return pd.concat([g.score.mean().rename("stress_mean"), g.stressed.mean().rename("stress_share"),
                      g.size().rename("n_ema")], axis=1).reset_index()


def main():
    users = sorted({uid(p) for p in (RAW / "sensing" / "phonelock").glob("phonelock_u*.csv")})
    print(f"{len(users)} kullanıcı bulundu")
    parts = [x for x in (user_features(u) for u in users) if x is not None]
    feat = pd.concat(parts, ignore_index=True)
    for c in ["unlock_count", "night_unlock_count", "conv_count"]:
        if c in feat:
            feat[c] = feat[c].fillna(0)
    # Sensör verisi olan günlerde karanlık/şarj aralığı yoksa bu "eksik" değil 0 dakikadır
    has = feat[[c for c in ["locked_min", "act_n", "aud_n"] if c in feat]].notna().any(axis=1)
    for c in ["dark_min", "charge_min"]:
        if c in feat:
            feat.loc[has, c] = feat.loc[has, c].fillna(0)
    feat = add_personal(feat)
    stress = load_stress()
    df = feat.merge(stress, on=["user_id", "date"], how="inner")
    cnt = df.groupby("user_id").stress_mean.transform("count")
    df = df[cnt >= MIN_LABELED_DAYS].copy()
    med = df.groupby("user_id").stress_mean.transform("median")
    df["stress_high"] = (df.stress_mean > med).astype(int)          # kişi içi medyan üstü
    df["stress_abs"] = (df.stress_share >= 0.5).astype(int)          # mutlak etiket
    df["is_weekend"] = (df.date.dt.dayofweek >= 5).astype(int)
    df["week"] = ((df.date - df.date.min()).dt.days // 7).astype(int)
    df = df.sort_values(["user_id", "date"])
    df.to_csv(OUT / "studentlife_daily.csv", index=False)
    print(f"Kaydedildi: {OUT / 'studentlife_daily.csv'}  ({len(df)} satır, {df.user_id.nunique()} kullanıcı)")
    print("Stres oranı: stress_high =", round(df.stress_high.mean(), 3), "| stress_abs =", round(df.stress_abs.mean(), 3))
    print("\nEksik oranları:\n", df.isna().mean().round(2).to_string())
    print("\nDOĞRULAMA - haftalık ortalama stres (dönem ilerledikçe ARTMALI):")
    print(df.groupby("week").stress_mean.mean().round(2).to_string())


if __name__ == "__main__":
    main()
