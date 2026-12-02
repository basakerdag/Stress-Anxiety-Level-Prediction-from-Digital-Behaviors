"""Herhangi bir veri klasörünü KISA özetler (yapı, sütun aileleri, veri sözlüğü, EMA/stres sütunları).
Kullanım:  python src/00c_inspect_any.py data/raw/ces        (Raw klasörlerini de açmak için sonuna --raw ekleyin)
Çıktı ekrana ve results/inspect_<klasör>.txt dosyasına yazılır; ÇIKTININ TAMAMINI bana yapıştırın."""
import re
import sys
from pathlib import Path
import pandas as pd
from config import ROOT, RESULTS

args = [a for a in sys.argv[1:] if not a.startswith("--")]
RAW_FLAG = "--raw" in sys.argv
root = Path(args[0]) if args else ROOT / "data" / "raw" / "ces"
root = root if root.is_absolute() else ROOT / root
lines = []
FAM = re.compile(r"_(ep|hr)_\d+$")


def out(s=""):
    print(s)
    lines.append(str(s))


def read(p, **kw):
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p, low_memory=False, encoding_errors="replace", **kw)


def is_raw(p):
    return "raw" in str(p.relative_to(root)).lower() and not RAW_FLAG


if not root.exists():
    raise SystemExit(f"Klasör yok: {root}")
files = sorted(p for p in root.rglob("*") if p.is_file())
out(f"== {root} ==  ({len(files)} dosya)")
byfolder = {}
for p in files:
    byfolder.setdefault(p.parent.relative_to(root), []).append(p)
for folder, fs in byfolder.items():
    mb = sum(f.stat().st_size for f in fs) / 1e6
    names = "(raw: atlandı)" if "raw" in str(folder).lower() and not RAW_FLAG else ", ".join(f.name for f in fs[:6]) + (" ..." if len(fs) > 6 else "")
    out(f"[{folder}] {len(fs)} dosya, {mb:.1f} MB: {names}")

out("\n== Tablolar ==")
seen = set()
for p in files:
    if p.suffix not in (".csv", ".gz", ".parquet") or is_raw(p):
        continue
    key = (p.parent, p.suffix, re.sub(r"[0-9a-f]{32}", "HASH", p.stem))
    if key in seen:
        continue
    seen.add(key)
    rel = p.relative_to(root)
    is_ema = "ema" in str(rel).lower()
    is_dict = "dictionary" in p.name.lower()
    try:
        df = read(p) if (is_ema or is_dict) and p.stat().st_size < 60e6 else read(p, nrows=3) if p.suffix != ".parquet" else read(p)
    except Exception as e:
        out(f"\n--- {rel}: okunamadı ({e})")
        continue
    out(f"\n--- {rel}  (sütun={df.shape[1]}{', satır=' + str(len(df)) if (is_ema or is_dict) else ''})")
    if is_dict:
        c0 = df.columns[0]
        df["_fam"] = df[c0].astype(str).str.replace(FAM, "", regex=True)
        g = df.drop_duplicates("_fam")
        out(f"{len(g)} özellik ailesi (aile | kullanılabilirlik | açıklama | birim):")
        for _, r in g.iterrows():
            out("  " + " | ".join([r["_fam"]] + [str(r[c])[:70] for c in list(df.columns[1:5]) if str(r[c]) != "nan"])[:230])
        continue
    cols = list(map(str, df.columns))
    if len(cols) > 40:
        fams = pd.Series([FAM.sub("", c) for c in cols]).value_counts(sort=False)
        out(f"geniş tablo: {len(fams)} özellik ailesi -> " + ", ".join(f"{k}({v})" for k, v in fams.items()))
    else:
        out("sütunlar: " + ", ".join(cols))
        out(df.head(2).to_string(max_colwidth=16)[:700])
    if is_ema:
        for c in df.columns:
            if any(k in str(c).lower() for k in ("stress", "pss", "phq", "gad", "anx")):
                out(f"  [{c}] değerler: {df[c].value_counts(dropna=False).head(8).to_dict()}")
RESULTS.mkdir(exist_ok=True)
(RESULTS / f"inspect_{root.name}.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\n(kaydedildi: results/inspect_{root.name}.txt)")
