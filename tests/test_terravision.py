"""Automated tests for TerraVision AI CNN models, Grad-CAM, ECE, and FastAPI."""

import io
from pathlib import Path
import sys
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from api.main import app
from src.gradcam import GradCAM, overlay_gradcam
from src.models import build_model, get_gradcam_target_layer
from src.train_eval import compute_ece


def test_models_forward_and_gradcam():
    for arch in ["custom_cnn", "resnet18", "efficientnet_b0"]:
        m = build_model(arch, num_classes=10, pretrained=False)
        x = torch.randn(2, 3, 128, 128)
        out = m(x)
        assert out.shape == (2, 10)

    m = build_model("custom_cnn", num_classes=10, pretrained=False)
    gc = GradCAM(m, get_gradcam_target_layer(m, "custom_cnn"))
    hm, pred = gc.generate(torch.randn(1, 3, 128, 128))
    gc.close()
    assert hm.shape == (128, 128)
    assert 0 <= pred < 10
    ov = overlay_gradcam(Image.new("RGB", (64, 64), color=(20, 120, 30)), hm)
    assert ov.size == (64, 64)


def test_ece_calibration():
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.6, 0.4]])
    labels = np.array([0, 0, 1])
    ece, df = compute_ece(probs, labels, n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert not df.empty


def test_fastapi_health_and_bad_image():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    bad = client.post("/predict", files={"file": ("bad.jpg", io.BytesIO(b"notanimage"), "image/jpeg")})
    assert bad.status_code == 400
