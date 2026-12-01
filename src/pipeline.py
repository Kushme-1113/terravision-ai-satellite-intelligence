"""End-to-end training, evaluation, Grad-CAM generation, MLflow tracking, and demo export."""

import json
from pathlib import Path
import pickle
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
import torch

from src.config import (
    BASE_DIR,
    CHARTS_DIR,
    CLASSES,
    DEMO_DIR,
    MLRUNS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    get_logger,
)
from src.data_pipeline import download_and_extract_eurosat, validate_and_split_eurosat
from src.gradcam import GradCAM, overlay_gradcam
from src.models import build_model, get_gradcam_target_layer
from src.train_eval import get_transforms, train_and_evaluate_model

logger = get_logger(__name__)


def _save_charts(results: list[dict], best_res: dict, splits_df: pd.DataFrame) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    vc = splits_df["label"].value_counts()
    sns.barplot(x=vc.values, y=vc.index, color="#163B65", ax=ax)
    ax.set_title("EuroSAT RGB Class Distribution (27,000 Sentinel-2 Patches)")
    ax.set_xlabel("Number of Images")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_class_distribution.png", dpi=160)
    plt.close(fig)

    # 2. Model Comparison (Test Accuracy & Macro F1)
    comp = pd.DataFrame(
        [
            {
                "Architecture": r["arch"],
                "Test Accuracy": r["test_accuracy"],
                "Test Macro F1": r["test_macro_f1"],
            }
            for r in results
        ]
    )
    melted = comp.melt(id_vars="Architecture", var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sns.barplot(data=melted, x="Architecture", y="Score", hue="Metric", ax=ax)
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Model Benchmark on EuroSAT Holdout Test Set (n=4,050)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_model_benchmark.png", dpi=160)
    plt.close(fig)

    # 3. Confusion Matrix (Best Model)
    cm = np.array(best_res["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_title(f"Confusion Matrix — {best_res['arch']} (Holdout Test n=4,050)")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.xticks(rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_confusion_matrix.png", dpi=160)
    plt.close(fig)

    # 4. Calibration Reliability Curve
    cal_df = best_res["calibration_bins"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(cal_df["avg_confidence"], cal_df["avg_accuracy"], marker="o", color="#0074B8", label=f"{best_res['arch']} (ECE={best_res['test_ece']})")
    ax.set_title("Confidence Calibration Reliability Diagram")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_calibration_reliability.png", dpi=160)
    plt.close(fig)


def run_pipeline() -> dict:
    """Execute full TerraVision AI training, evaluation, Grad-CAM, and artifact export."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    eurosat_dir = download_and_extract_eurosat()
    quality = validate_and_split_eurosat(eurosat_dir)
    splits_df = pd.read_csv(PROCESSED_DIR / "eurosat_splits.csv")

    results = []
    img_sz = 96
    for arch in ["custom_cnn", "resnet18", "efficientnet_b0"]:
        cache_p = MODELS_DIR / f"cache_{arch}.pkl"
        if cache_p.exists():
            logger.info("Loading cached result for %s from %s", arch, cache_p)
            with open(cache_p, "rb") as fh:
                res = pickle.load(fh)
        else:
            n_epochs = 6 if arch == "custom_cnn" else 4
            res = train_and_evaluate_model(arch, splits_df, epochs=n_epochs, batch_size=128, img_size=img_sz)
            with open(cache_p, "wb") as fh:
                pickle.dump(res, fh)
        results.append(res)

    # Select best model strictly on validation Macro F1 (never test!)
    results_sorted = sorted(results, key=lambda r: r["val_macro_f1"], reverse=True)
    best_res = results_sorted[0]
    best_arch = best_res["arch"]

    # Save lightweight best checkpoint for CPU/Streamlit inference
    ckpt_path = MODELS_DIR / "best_terravision.pt"
    torch.save(
        {
            "arch": best_arch,
            "classes": CLASSES,
            "img_size": img_sz,
            "state_dict": best_res["state_dict"],
        },
        ckpt_path,
    )
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    # Also save 30 permitted sample test images (3 per class) into demo_data/samples/ + Grad-CAM chart
    samples_dir = DEMO_DIR / "samples"
    if samples_dir.exists():
        shutil.rmtree(samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)
    te_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)
    sample_rows = []
    for cls_name in CLASSES:
        sub = te_df[te_df["label"] == cls_name].head(3)
        for _, r in sub.iterrows():
            src_p = Path(r["abs_path"])
            dst_p = samples_dir / src_p.name
            shutil.copy2(src_p, dst_p)
            sample_rows.append({"filename": src_p.name, "true_label": cls_name})
    pd.DataFrame(sample_rows).to_csv(DEMO_DIR / "sample_manifest.csv", index=False)

    # Generate Grad-CAM visualization strip on 4 sample test images
    best_model = build_model(best_arch, num_classes=len(CLASSES), pretrained=False)
    best_model.load_state_dict(best_res["state_dict"])
    best_model.eval()
    _, eval_tf = get_transforms(img_sz)
    gcam = GradCAM(best_model, get_gradcam_target_layer(best_model, best_arch))
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.5))
    for i, cls_name in enumerate(["Forest", "Highway", "Residential", "River"]):
        s_file = samples_dir / te_df[te_df["label"] == cls_name].iloc[0]["rel_path"].split("/")[-1]
        pil_im = Image.open(s_file).convert("RGB")
        inp = eval_tf(pil_im).unsqueeze(0)
        hm, pred_idx = gcam.generate(inp)
        ov = overlay_gradcam(pil_im.resize((img_sz, img_sz)), hm)
        axes[0, i].imshow(pil_im.resize((img_sz, img_sz)))
        axes[0, i].set_title(f"True: {cls_name}", fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].imshow(ov)
        axes[1, i].set_title(f"Grad-CAM: {CLASSES[pred_idx]}", fontsize=9)
        axes[1, i].axis("off")
    gcam.close()
    fig.suptitle(f"Grad-CAM Spatial Explainability ({best_arch})", fontsize=12)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "05_gradcam_examples.png", dpi=160)
    plt.close(fig)

    _save_charts(results, best_res, splits_df)

    # Misclassification top confused pairs
    cm = np.array(best_res["confusion_matrix"])
    np.fill_diagonal(cm, 0)
    pairs = []
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j] > 0:
                pairs.append({"true": CLASSES[i], "predicted": CLASSES[j], "count": int(cm[i, j])})
    top_confusions = sorted(pairs, key=lambda d: d["count"], reverse=True)[:8]

    # Save demo summaries
    summary_rows = [
        {
            k: r[k]
            for k in [
                "arch",
                "num_params",
                "epochs_ran",
                "train_time_sec",
                "val_accuracy",
                "val_macro_f1",
                "test_accuracy",
                "test_macro_precision",
                "test_macro_recall",
                "test_macro_f1",
                "test_ece",
                "cpu_latency_ms_per_image",
            ]
        }
        for r in results_sorted
    ]
    pd.DataFrame(summary_rows).to_csv(DEMO_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(best_res["history"]).to_csv(DEMO_DIR / "best_model_history.csv", index=False)

    # MLflow logging (SQLite backend)
    mlflow.set_tracking_uri(f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("terravision_ai_eurosat")
    for row in summary_rows:
        with mlflow.start_run(run_name=row["arch"]):
            mlflow.log_param("arch", row["arch"])
            mlflow.log_param("num_params", row["num_params"])
            mlflow.log_metric("val_accuracy", row["val_accuracy"])
            mlflow.log_metric("test_accuracy", row["test_accuracy"])
            mlflow.log_metric("test_macro_f1", row["test_macro_f1"])
            mlflow.log_metric("test_ece", row["test_ece"])

    per_class = {
        c: {k: round(float(v), 4) for k, v in best_res["per_class_report"][c].items() if k != "support"}
        | {"support": int(best_res["per_class_report"][c]["support"])}
        for c in CLASSES
    }

    evidence = {
        "project": "TerraVision AI — Explainable Satellite Image Classification",
        "dataset": quality,
        "selected_model_on_val": best_arch,
        "checkpoint_size_mb": ckpt_mb,
        "model_comparison": summary_rows,
        "best_model_per_class_test": per_class,
        "top_misclassifications": top_confusions,
    }
    (BASE_DIR / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    logger.info("TerraVision AI pipeline complete! Best model: %s (val_f1=%.4f, test_acc=%.4f)", best_arch, best_res["val_macro_f1"], best_res["test_accuracy"])
    return evidence


if __name__ == "__main__":
    ev = run_pipeline()
    print("Best model:", ev["selected_model_on_val"], "| Checkpoint MB:", ev["checkpoint_size_mb"])
    print(pd.DataFrame(ev["model_comparison"]).to_string(index=False))
