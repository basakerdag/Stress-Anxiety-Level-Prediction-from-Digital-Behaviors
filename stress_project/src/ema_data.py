"""EMA veri setini yükler ve kişi-merkezli (z-skor) özellikleri ekler."""
import numpy as np
import pandas as pd
from config import OUT, FEATURES_EMA


def load_ema_z():
    df = pd.read_csv(OUT / "studentlife_ema.csv").sort_values(["user_id", "t"]).reset_index(drop=True)
    beh = [f for f in FEATURES_EMA if f in df.columns and f not in ("hour", "is_weekend")]
    for f in beh:
        g = df.groupby("user_id")[f]
        df["z_" + f] = ((df[f] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0)
    zset = ["z_" + f for f in beh] + ["hour", "is_weekend"]
    return df, zset
