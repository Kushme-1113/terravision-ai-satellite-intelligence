# Model Card — TerraVision AI (`EfficientNet-B0` EuroSAT Classifier)

## Model Summary
- **Selected Architecture:** `EfficientNet-B0` (`4,020,358` parameters, `15.6 MB` serialized PyTorch checkpoint, `96×96` RGB input with ImageNet normalization).
- **Companion Baselines:** `ResNet-18` (`98.62%` test accuracy, `5.60 ms/img` CPU latency, `0.0019` ECE) and scratch `EuroSATNet` (`85.48%` test accuracy, `1.27 ms/img`).

## Intended Use & Out-of-Scope Applications
- **Intended:** Educational satellite land-cover classification portfolio demonstration, Grad-CAM visual saliency interpretation, and calibration analysis across EuroSAT's 10 classes.
- **Out-of-Scope:** Precision agriculture insurance auditing, autonomous drone/Defense targeting, multi-spectral SWIR/NIR soil moisture inference (RGB-only model ignores Sentinel-2 spectral bands B5–B12), or zero-shot deployment across uncalibrated geographical biomes.

## Key Limitations & Failure Modes
1. **No Geographic Split Available:** Random MD5-grouped 70/15/15 split cannot quantify geographic domain generalization across continents or unseen acquisition seasons.
2. **Crop & Linear Corridor Confusion:** `AnnualCrop` vs `PermanentCrop` (`13` combined errors) and `River` vs `Highway` (`4` errors) account for the leading holdout misclassifications.
3. **CPU Serving Trade-off:** `EfficientNet-B0` depthwise convolutions incur `91.55 ms/img` CPU latency vs `5.60 ms/img` for `ResNet-18`. High-throughput CPU microservices should prefer `ResNet-18`.
