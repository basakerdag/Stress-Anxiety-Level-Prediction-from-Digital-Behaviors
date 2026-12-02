"""Çalıştırma: uvicorn api.main:app --port 8000   (proje kök klasöründen)"""
import sys
from pathlib import Path
import joblib
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stress_model import LABELS, TIPS, PersonalStressModel  # noqa: E402,F401

import os
_candidates = [os.environ.get("MODEL_PATH"), str(ROOT / "models" / "ces_lr.joblib"), str(ROOT / "models" / "personal_lr.joblib")]
MODEL_FILE = next(p for p in _candidates if p and Path(p).exists())
model = joblib.load(MODEL_FILE)
app = FastAPI(title="Stres tahmini API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Req(BaseModel):
    features: dict[str, float | None]
    baseline: dict | None = None          # {"mean": {...}, "std": {...}} kullanıcının geçmişinden


@app.get("/health")
def health():
    return {"ok": True, "model": Path(MODEL_FILE).name}


@app.get("/features")
def features():
    return [{"id": f, "label": LABELS.get(f, f), "typical": float(model.pop_mean[f]), "spread": float(model.pop_std[f])}
            for f in model.beh]


@app.post("/predict")
def predict(req: Req):
    r = model.predict(req.features, req.baseline)
    s = r["score"]
    level = "normalin altında" if s < 40 else "normal civarında" if s < 60 else "normalin üstünde"
    up = [f for f in r["factors"] if f["contribution"] > 0]
    msg = f"Bugünkü stres düzeyin kendi normaline göre {level} görünüyor (bu bir tanı değildir)."
    if s >= 60 and up and up[0]["feature"] in TIPS:
        msg += " " + TIPS[up[0]["feature"]]
    return {**r, "level": level, "message": msg, "note": "Skor kişinin kendi normaline göredir, olasılık değildir."}
