"""FastAPI inference endpoint for TerraVision AI satellite classification + Grad-CAM."""

import io
import json
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
import torch

from src.config import BASE_DIR, CLASSES, MODELS_DIR
from src.models import build_model
from src.train_eval import get_transforms

app = FastAPI(
    title="TerraVision AI Satellite Land-Cover API",
    version="1.0.0",
    description="Educational Sentinel-2 RGB land-cover classifier (not a real-time survey system).",
)


def _load_ckpt():
    ckpt_path = MODELS_DIR / "best_terravision.pt"
    if not ckpt_path.exists():
        raise HTTPException(status_code=503, detail="Model checkpoint not found")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["arch"], num_classes=len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "terravision-ai"}


@app.get("/models/metrics")
def metrics() -> dict:
    ev_path = BASE_DIR / "evidence.json"
    if not ev_path.exists():
        raise HTTPException(status_code=404, detail="evidence.json not found")
    return json.loads(ev_path.read_text(encoding="utf-8"))


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    try:
        pil_im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    model, ckpt = _load_ckpt()
    _, eval_tf = get_transforms(ckpt["img_size"])
    x = eval_tf(pil_im).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze().numpy()

    top_idx = int(probs.argmax())
    conf = float(probs[top_idx])
    import numpy as np
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))

    return {
        "predicted_class": ckpt["classes"][top_idx],
        "confidence": round(conf, 4),
        "predictive_entropy": round(entropy, 4),
        "low_confidence_warning": conf < 0.60 or entropy > 1.2,
        "ood_disclaimer": "Confidence thresholds flag low-certainty inputs only and do not guarantee out-of-distribution detection.",
        "probabilities": {c: round(float(p), 4) for c, p in zip(ckpt["classes"], probs)},
    }
