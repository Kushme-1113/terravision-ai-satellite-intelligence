# Technical Evaluation Report — TerraVision AI

## 1. Architecture & GPU Preprocessing Optimization
- Stored `18,900` raw `64×64×3` RGB training patches in a compact contiguous `uint8` tensor (`~232 MB`), moving resizing (`96×96` bilinear interpolation), horizontal/vertical flip augmentation, and ImageNet channel normalization onto Apple Silicon `mps` GPU.
- Trained `Custom 3-Block CNN` (`94,762` params, `6` epochs in `131.01s`), `ResNet-18` (`11.18M` params, `4` epochs in `171.07s`), and `EfficientNet-B0` (`4.02M` params, `4` epochs in `355.19s`).

## 2. Quantitative Comparison (Model Selection on Validation Macro F1)
- **Transfer Learning vs Scratch CNN:** Transfer learning improved holdout Test Accuracy by **`+13.11` percentage points** (`98.59%` EfficientNet-B0 / `98.62%` ResNet-18 vs `85.48%` Custom CNN) and lowered Expected Calibration Error from `0.0660` to `0.0042` (`0.0019` for ResNet-18).
- **Per-Class Performance (`EfficientNet-B0`):** Highest F1 on `Forest` (`0.9967`) and `SeaLake` (`0.9967`); lowest F1 on `PermanentCrop` (`0.9666`) and `AnnualCrop` (`0.9767`).
- **Top Confused Class Pairs (`n = 4,050` holdout):** `AnnualCrop -> PermanentCrop` (`7`), `PermanentCrop -> AnnualCrop` (`6`), `PermanentCrop -> HerbaceousVegetation` (`6`), `HerbaceousVegetation -> Pasture` (`4`), and `River -> Highway` (`4` — linear spatial corridor similarity).

## 3. Calibration, Entropy Flagging & Grad-CAM
- `api/main.py` computes Shannon predictive entropy (`-sum(p log p)`) alongside top-class probability and flags `low_confidence_warning` when confidence `< 0.60` or entropy `> 1.2`.
- Explicit disclaimer: high confidence / low entropy flags **in-distribution certainty only** and does **not** constitute calibrated out-of-distribution guarantees on unseen sensor domains or cloudy scenes.
- `GradCAM` hooks the final spatial feature map (`model.features[-1]` for EfficientNet-B0) to inspect road corridors, canopy textures, and building footprints.
