"""Ortak özellik üretimi (15_ ve sonraki deneyler için). 14_improve_eval.py'deki zfull ile aynı yöntem."""
import numpy as np
import pandas as pd

B12 = ["unlock_count", "night_unlock_count", "unlock_min", "still_min", "moving_min", "vehicle_min", "steps",
       "loc_dist_km", "loc_visits", "sleep_h", "conv_min", "conv_count"]


def zfull(d, cols):
    X = d[cols].clip(d[cols].quantile(.01), d[cols].quantile(.99), axis=1)
    g = X.groupby(d.uid)
    return ((X - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0).clip(-3, 3)


def load(path):
    df = pd.read_csv(path, parse_dates=["date"]).sort_values(["uid", "date"]).reset_index(drop=True)
    return df


def build(df):
    """Özellik bloklarını sözlük olarak döndürür (hepsi numpy)."""
    Z = zfull(df, B12)
    Z.columns = B12
    P3 = zfull(df.assign(**{c + "_x": df[c + "_p3"] for c in B12}), [c + "_x" for c in B12])
    g = Z.groupby(df.uid)
    # (1) dünle fark: bugünkü z - dünkü z (ardışık gün değilse 0)
    gap = df.groupby("uid").date.diff().dt.days
    DELTA = (Z - g.shift(1)).where(gap == 1).fillna(0).clip(-3, 3)
    # (2) son 7 günün kayan standart sapması (değişkenlik / düzensizlik; uyku düzenliliği dahil)
    STD7 = g.rolling(7, min_periods=3).std().reset_index(level=0, drop=True).reindex(Z.index).fillna(0)
    # (3) dönem içi konum: bu kullanıcıda >=10 günlük boşluktan (tatil/ayrılık) beri geçen gün
    new_term = (gap.isna() | (gap >= 10)).astype(int)
    term_id = new_term.groupby(df.uid).cumsum()
    first = df.groupby([df.uid, term_id]).date.transform("min")
    td = (df.date - first).dt.days
    TERM = pd.DataFrame({"term_day_log": np.log1p(td), "term_day_frac": (td / 70).clip(0, 1.5)})
    M = pd.get_dummies(df.date.dt.month).astype(float)
    D = pd.get_dummies(df.date.dt.dayofweek).astype(float)
    return dict(Z=Z.to_numpy(), P3=P3.to_numpy(), DELTA=DELTA.to_numpy(), STD7=STD7.to_numpy(),
                TERM=TERM.to_numpy(), M=M.to_numpy(), D=D.to_numpy())
