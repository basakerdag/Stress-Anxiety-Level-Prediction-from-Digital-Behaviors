# Stres tahmini - eğitim hattı (StudentLife)

## Kurulum (Windows, Python 3.10+)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Veri
StudentLife'ı Kaggle'dan (https://www.kaggle.com/datasets/dartweichen/student-life) veya https://studentlife.cs.dartmouth.edu/dataset.html adresinden indirip şu yapıya çıkarın (klasör adları farklıysa src/config.py'deki RAW yolunu düzeltin):
```
data/raw/studentlife/dataset/
    sensing/   (activity, audio, conversation, dark, phonecharge, phonelock, ...)
    EMA/       (EMA_definition.json, response/ veya responses/)
```

## Çalıştırma sırası
```
python src/00_inspect.py          # yapıyı ve Stres EMA ölçeğini yazdırır -> çıktıyı kontrol edin
python src/01_build_features.py   # data/processed/studentlife_daily.csv üretir
python src/02_baselines.py        # kullanıcı bazlı CV ile temel modeller
python src/03_hybrid_cv.py --quick   # hibrit vs. temel modeller (hızlı); tam ablation için --quick'siz
python src/04_train_final.py [mode] [K]  # modeli kaydeder, küme profilleri + SHAP grafiği üretir
```

## Dikkat
- StudentLife stres ölçeği doğrusal değil (1 biraz stresli, 2 kesin stresli, 3 bunalmış, 4 iyi, 5 harika); kod buna göre sıralıyor.
- 01'in sonunda "haftalık ortalama stres" tablosu dönem ilerledikçe ARTMALI. Artmıyorsa 00_inspect çıktısını kontrol edin.
- Veri formatı varsayımları 00_inspect.py çıktısıyla doğrulanmalı (sütun adları, klasör adları).

## Hibrit model (src/hybrid.py)
Aşama 1: lojistik regresyon out-of-fold olasılıkları -> Aşama 2: K-means (prob | prob2 | raw) -> Aşama 3: SVM ile küme atama
-> Aşama 4: küme bazlı Random Forest -> SHAP (olasılık biriminde).
"prob" = Ataş (2023) yaklaşımı. "prob2" = LR + RF olasılıkları birlikte. "raw" = ham özellik kümeleme (klasik).
Etiketi kümeleme uzayına katan "olasılık + hata" yaklaşımı ikili sınıflandırmada tek sınıflı kümeler ürettiği için kaldırıldı.
