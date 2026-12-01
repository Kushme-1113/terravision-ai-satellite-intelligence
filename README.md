# TerraVision AI — Explainable Satellite Image Classification

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-0074B8?style=for-the-badge)](https://terravision-ai-satellite-intelligence-a5vnbesxyscjpdas5c6rcz.streamlit.app/)

- **Live Public Demo:** [https://terravision-ai-satellite-intelligence-a5vnbesxyscjpdas5c6rcz.streamlit.app/](https://terravision-ai-satellite-intelligence-a5vnbesxyscjpdas5c6rcz.streamlit.app/)
- **Source Repository:** [https://github.com/Kushme-1113/terravision-ai-satellite-intelligence](https://github.com/Kushme-1113/terravision-ai-satellite-intelligence)

> End-to-end Sentinel-2 RGB land-cover classification (`27,000` labeled patches across `10` classes) comparing Custom CNN vs Transfer Learning (`ResNet-18` & `EfficientNet-B0`), Expected Calibration Error (ECE), Grad-CAM spatial explainability, FastAPI serving, and an interactive Streamlit inspection dashboard.

## Verified Quantitative Results (Holdout Test Set: `n = 4,050`, MD5-Grouped 70/15/15 Split)

| Architecture | Parameters | Epochs | Val Acc | Test Acc | Test Macro F1 | Test ECE | CPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **EfficientNet-B0** *(Selected on Val)* | 4,020,358 | 4 | **98.32%** | **98.59%** | **0.9855** | 0.0042 | 91.55 ms/img |
| **ResNet-18** | 11,181,642 | 4 | 97.78% | **98.62%** | **0.9857** | **0.0019** | **5.60 ms/img** |
| **Custom 3-Block CNN** *(Scratch)* | 94,762 | 6 | 84.86% | 85.48% | 0.8461 | 0.0660 | 1.27 ms/img |

- **Best Selected Model (`EfficientNet-B0`, `15.6 MB` checkpoint):** Achieved `98.59%` Test Accuracy and `0.9855` Macro F1 across 10 land-cover classes (`Forest 0.9967`, `SeaLake 0.9967`, `Residential 0.9933`, `Industrial 0.9920`, `River 0.9893`, `Highway 0.9867`, `HerbaceousVegetation 0.9790`, `Pasture 0.9783`, `AnnualCrop 0.9767`, `PermanentCrop 0.9666`).
- **Deployment Trade-Off Finding:** `ResNet-18` matched holdout accuracy (`98.62%`) with better calibration (`ECE = 0.0019`) and **16.3× faster CPU inference (`5.60 ms/img` vs `91.55 ms/img`)**, demonstrating why latency SLAs matter alongside validation F1.
- **Grad-CAM Explainability & Batch Check:** Visualizes final convolutional spatial activations for any sample/uploaded patch; scored `96.7%` accuracy across the 30-patch `demo_data/samples/` gallery.

## Architecture & Visual Results

```mermaid
flowchart LR
    A["EuroSAT RGB (27,000 patches, 10 classes)<br/>0 corrupt, 0 exact MD5 dups, 294 dHash collisions"] --> B["MD5-Grouped Stratified Split<br/>Train 18,900 / Val 4,050 / Test 4,050"]
    B --> C["GPU-Batched Augmentation (mps, 96x96)<br/>Custom CNN vs ResNet-18 vs EfficientNet-B0"]
    C --> D["Validation Macro F1 Selection (EfficientNet-B0 15.6 MB)<br/>+ ECE Calibration & CPU Latency Audit"]
    D --> E["Grad-CAM Spatial Overlays + FastAPI /predict<br/>+ 4-Tab Streamlit Workbench"]
```

| Model Comparison | Confusion Matrix | Grad-CAM Heatmaps | Live Streamlit UI |
|---|---|---|---|
| ![Benchmark](charts/02_model_benchmark.png) | ![CM](charts/03_confusion_matrix.png) | ![GradCAM](charts/05_gradcam_examples.png) | ![Dashboard](charts/06_streamlit_dashboard.png) |

## Statistical Spectral EDA & Model Licenses

- **Statistical Spectral ANOVA (`src/stats_eda.py`, `n = 800` patches):** Excess Green Index (`2G - R - B`) separation ANOVA `F = 46.79` (`p = 1.376e-67`), Kruskal-Wallis `H = 295.85` (`p = 1.983e-58`); Blue channel ANOVA `F = 87.86` (`p = 9.96e-113`).
- **Educational & Methodology Disclosure:** Trained strictly on **EuroSAT RGB** Sentinel-2 imagery (`Copernicus` open data via `phelber/EuroSAT`). Because EuroSAT RGB distributes patches without geographic tile coordinates or acquisition timestamps, evaluation uses MD5-grouped stratified random splitting (`70/15/15`) rather than spatially separated regional holdouts; `294` perceptual dHash near-collisions remain documented across patches.
- **Model & Framework Licenses:** `torchvision` pretrained `EfficientNet-B0` / `ResNet-18` (BSD-3-Clause), PyTorch (BSD-3-Clause), FastAPI (MIT), Streamlit (Apache-2.0). This is an **educational prototype**—not an operational earth-observation or land-survey system.

## Quickstart

```bash
pip install -r requirements.txt
python3 -m src.pipeline
pytest -v
streamlit run app/app.py
uvicorn api.main:app --port 8002
```
