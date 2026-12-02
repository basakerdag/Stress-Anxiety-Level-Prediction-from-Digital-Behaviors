"""Veri yapısını inceler: klasörler, dosya sütunları, ilk satırlar, Stres EMA tanımı."""
import json
from config import RAW

print("Kök klasör:", RAW, "| var mı:", RAW.exists())
if not RAW.exists():
    raise SystemExit("Klasör bulunamadı. StudentLife'ı data/raw/studentlife/dataset altına çıkarın.")

print("\n== Üst düzey ==")
for p in sorted(RAW.iterdir()):
    print(" ", p.name)

print("\n== sensing ==")
for d in sorted((RAW / "sensing").iterdir()):
    if not d.is_dir():
        continue
    files = sorted(d.glob("*"))
    print(f"\n[{d.name}] {len(files)} dosya")
    if files:
        print("  örnek:", files[0].name)
        with open(files[0], encoding="utf-8", errors="ignore") as f:
            for _ in range(3):
                print("   ", f.readline().rstrip())

print("\n== EMA ==")
ema = RAW / "EMA"
for p in sorted(ema.iterdir()):
    print(" ", p.name)
defn = ema / "EMA_definition.json"
if defn.exists():
    for item in json.load(open(defn, encoding="utf-8")):
        if str(item.get("name", "")).lower() == "stress":
            print("\nStres tanımı:", json.dumps(item, indent=1, ensure_ascii=False))
for sub in ema.glob("respons*"):
    f = sorted((sub / "Stress").glob("*.json"))
    print(f"\n{sub.name}/Stress: {len(f)} dosya")
    if f:
        print("  ilk 2 kayıt:", json.load(open(f[0], encoding="utf-8"))[:2])
