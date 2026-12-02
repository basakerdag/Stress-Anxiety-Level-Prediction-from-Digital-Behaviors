"""College Experience Study (CES) -> kullanıcı-gün tablosu: TELEFON özellikleri (aynı gün + önceki 3 gün ortalaması)
+ stres ve kaygı (PHQ-4 kaygı maddeleri) etiketleri. Çıktı: data/processed/ces_daily.csv
Beklenen klasör: data/raw/ces/{Sensing, EMA, ...}"""
import numpy as np
import pandas as pd
from config import ROOT, OUT

CES = ROOT / "data" / "raw" / "ces"
SENS, STEPS = CES / "Sensing" / "sensing.csv", CES / "Sensing" / "steps.csv"
EMA, DICT = CES / "EMA" / "general_ema.csv", CES / "EMA" / "Data Dictionary (general EMA).csv"
MIN_DAYS = 30
FULL = ["unlock_num", "unlock_duration", "act_still", "act_in_vehicle", "act_on_bike", "act_on_foot", "act_walking",
        "act_running", "loc_dist", "loc_visit_num", "loc_max_dis_from_campus", "audio_convo_duration", "audio_convo_num",
        "audio_voice", "audio_amp_mean", "call_in_num", "call_out_num", "sms_in_num", "sms_out_num", "light_mean"]
SINGLE = ["sleep_duration", "loc_home_dur", "loc_study_dur", "loc_social_dur", "loc_workout_dur", "loc_food_dur"]
NIGHT = [23, 0, 1, 2, 3, 4, 5]
OUT.mkdir(parents=True, exist_ok=True)

hdr = set(pd.read_csv(SENS, nrows=0).columns)
want = ["uid", "day"] + [f"{f}_ep_0" for f in FULL] + SINGLE + [f"unlock_num_hr_{h}" for h in NIGHT]
missing = [c for c in want if c not in hdr]
print("Eksik sütunlar (atlanacak):", missing if missing else "yok")
df = pd.read_csv(SENS, usecols=[c for c in want if c in hdr], low_memory=False)
df["date"] = pd.to_datetime(df.day.astype(str), format="%Y%m%d")
dups = df.duplicated(["uid", "date"]).sum()
print(f"Sensing: {len(df)} satır, {df.uid.nunique()} kullanıcı, yinelenen kullanıcı-gün: {dups}")
df = df.drop_duplicates(["uid", "date"])

st = pd.read_csv(STEPS, usecols=["uid", "day", "step_ep_0"] + [f"step_hr_{h}" for h in range(24)])
ok = (st.step_ep_0 - st[[f"step_hr_{h}" for h in range(24)]].sum(axis=1)).abs() <= 1
print(f"Doğrulama: step_ep_0 == saatlik toplam oranı = {ok.mean():.2f}  (≈1 ise *_ep_0 'tüm gün' demektir)")
df = df.merge(st[["uid", "day", "step_ep_0"]], on=["uid", "day"], how="left")


def col(n):
    return df[n] if n in df else pd.Series(np.nan, index=df.index)


F = pd.DataFrame({"uid": df.uid, "date": df.date})
F["unlock_count"] = col("unlock_num_ep_0")
F["night_unlock_count"] = df[[f"unlock_num_hr_{h}" for h in NIGHT if f"unlock_num_hr_{h}" in df]].sum(axis=1, min_count=1)
F["unlock_min"] = col("unlock_duration_ep_0") / 60
mv = df[[c for c in ["act_on_foot_ep_0", "act_walking_ep_0", "act_running_ep_0", "act_on_bike_ep_0"] if c in df]].sum(axis=1, min_count=1)
still, veh = col("act_still_ep_0"), col("act_in_vehicle_ep_0")
den = mv.fillna(0) + still.fillna(0) + veh.fillna(0)
F["still_min"], F["moving_min"], F["vehicle_min"] = still / 60, mv / 60, veh / 60
F["moving_frac"] = (mv / den).where(den > 600)
F["steps"] = df.step_ep_0
F["loc_dist_km"], F["loc_visits"] = col("loc_dist_ep_0") / 1000, col("loc_visit_num_ep_0")
F["max_dist_campus_km"] = col("loc_max_dis_from_campus_ep_0") / 1000
F["sleep_h"] = col("sleep_duration")
for c, n in [("loc_home_dur", "home_h"), ("loc_study_dur", "study_h"), ("loc_social_dur", "social_h"),
             ("loc_workout_dur", "workout_h"), ("loc_food_dur", "food_h")]:
    F[n] = col(c)
F["conv_min"], F["conv_count"] = col("audio_convo_duration_ep_0") / 60, col("audio_convo_num_ep_0")
F["voice_ratio"], F["noise_amp"], F["light_mean"] = col("audio_voice_ep_0"), col("audio_amp_mean_ep_0"), col("light_mean_ep_0")
F["calls"] = pd.concat([col("call_in_num_ep_0"), col("call_out_num_ep_0")], axis=1).sum(axis=1, min_count=1)
F["sms"] = pd.concat([col("sms_in_num_ep_0"), col("sms_out_num_ep_0")], axis=1).sum(axis=1, min_count=1)
FEATS = [c for c in F.columns if c not in ("uid", "date")]

parts = []
for u, g in F.sort_values(["uid", "date"]).groupby("uid"):
    g = g.set_index("date")
    p3 = g[FEATS].rolling("3D", min_periods=2, closed="left").mean().add_suffix("_p3")     # önceki 3 gün ortalaması
    parts.append(pd.concat([g, p3], axis=1).reset_index())
F = pd.concat(parts, ignore_index=True)

e = pd.read_csv(EMA, usecols=["uid", "day", "stress", "phq4-1", "phq4-2"], low_memory=False)
e["date"] = pd.to_datetime(e.day.astype(str), format="%Y%m%d")
e = e.dropna(subset=["stress"])
e["anx_score"] = e["phq4-1"] + e["phq4-2"]
lab = e.groupby(["uid", "date"]).agg(stress=("stress", "mean"), anx_score=("anx_score", "mean"), n_ema=("stress", "size")).reset_index()
print(f"Stres etiketli kullanıcı-gün: {len(lab)}, kullanıcı: {lab.uid.nunique()}")
d = F.merge(lab, on=["uid", "date"], how="inner")
d = d[d.groupby("uid").stress.transform("count") >= MIN_DAYS].copy()
d["stress_abs"] = (d.stress >= 3).astype(int)                                  # "Somewhat" ve üzeri
d["stress_high"] = (d.stress > d.groupby("uid").stress.transform("median")).astype(int)   # kişiye göreli
d["anx_abs"] = (d.anx_score >= 3).astype(int)                                  # GAD-2 >= 3 (standart eşik)
d["is_weekend"] = (d.date.dt.dayofweek >= 5).astype(int)
d.to_csv(OUT / "ces_daily.csv", index=False)
print(f"\nKaydedildi: {OUT / 'ces_daily.csv'}  ({len(d)} satır, {d.uid.nunique()} kullanıcı)")
print("Etiket oranları: stress_abs=%.2f  stress_high=%.2f  anx_abs=%.2f" % (d.stress_abs.mean(), d.stress_high.mean(), d.anx_abs.mean()))
print("Kullanıcı başına gün: medyan", int(d.groupby("uid").size().median()))
print("\nEn çok eksik özellikler:\n", d[FEATS].isna().mean().sort_values(ascending=False).head(8).round(2).to_string())
if DICT.exists():
    dd = pd.read_csv(DICT, encoding_errors="replace")
    print("\nPHQ-4 madde metinleri (kaygı maddelerini doğrulayın):")
    for _, r in dd[dd.iloc[:, 0].astype(str).str.startswith("phq4-")].iterrows():
        print(" ", r.iloc[0], "->", str(r.iloc[2])[:230])
