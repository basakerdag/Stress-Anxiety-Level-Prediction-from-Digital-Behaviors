from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# StudentLife'ı buraya çıkarın: data/raw/studentlife/dataset/(sensing, EMA, ...)
RAW = ROOT / "data" / "raw" / "studentlife" / "dataset"
OUT = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

TZ = "America/New_York"          # StudentLife zaman damgaları Doğu saat dilimi
MAX_INTERVAL_H = 72              # bundan uzun kilit/karanlık aralıkları (telefon kapalı vb.) atılır
MIN_INFERENCES = 100             # günlük aktivite/ses fraksiyonu için gereken en az çıkarım sayısı
MIN_LABELED_DAYS = 10            # bir kullanıcıyı tutmak için en az etiketli gün sayısı

# Kullanılacak etiket sütunu:
#   "stress_high": kişinin kendi medyanının üstü (kişi-içi, ~dengeli)
#   "stress_abs" : günün raporlarının en az yarısı stresli (seviye 1-3) -> mutlak etiket
LABEL = "stress_high"

# Hangi veri seti kullanılsın?  "daily" = kullanıcı-gün (01_build_features.py)
#                               "ema"   = her stres yanıtı için önceki 24 saatin özellikleri (01b_build_ema_windows.py)
DATASET = "ema"
DATA_PATH = OUT / ("studentlife_ema.csv" if DATASET == "ema" else "studentlife_daily.csv")

FEATURES_DAILY = ["locked_min", "unlock_count", "night_unlock_count", "sleep_proxy_h", "dark_min", "charge_min",
                  "act_moving_frac", "aud_voice_frac", "aud_noise_frac", "conv_min", "conv_count", "is_weekend"]
FEATURES_EMA = ["locked_min_24h", "unlock_count_24h", "night_unlock_count_24h", "sleep_proxy_h_24h", "dark_min_24h",
                "charge_min_24h", "act_moving_frac_24h", "aud_voice_frac_24h", "aud_noise_frac_24h", "conv_min_24h",
                "conv_count_24h", "locked_min_3h", "unlock_count_3h", "act_moving_frac_3h", "aud_voice_frac_3h",
                "aud_noise_frac_3h", "conv_min_3h", "hour", "is_weekend"]
FEATURES = FEATURES_EMA if DATASET == "ema" else FEATURES_DAILY

# 04_train_final.py varsayılanları (03_hybrid_cv.py sonuçlarına bakıp değiştirin)
FINAL_MODE = "prob"      # "prob" | "prob2" | "raw"
FINAL_K = 3
MODELS = ROOT / "models"

# Özellik grupları (05_feature_sets.py bunları karşılaştırır)
CORE = ["locked_min", "unlock_count", "night_unlock_count", "sleep_proxy_h", "dark_min", "charge_min",
        "act_moving_frac", "aud_voice_frac", "aud_noise_frac", "conv_min", "conv_count"]
DEV = ["dev_" + c for c in CORE]            # kişiye göre sapma özellikleri
CTX = ["week", "is_weekend"]                # dönem bağlamı (davranış değil, ayrı raporlayın)
