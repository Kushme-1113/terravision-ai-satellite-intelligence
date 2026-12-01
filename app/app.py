"""Interactive Streamlit Application for TerraVision AI Satellite Classification."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import streamlit as st
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import CLASSES, DEMO_DIR, MODELS_DIR
from src.gradcam import GradCAM, overlay_gradcam
from src.models import build_model, get_gradcam_target_layer
from src.train_eval import get_transforms

EVIDENCE_PATH = BASE_DIR / "evidence.json"
CKPT_PATH = MODELS_DIR / "best_terravision.pt"
SAMPLES_DIR = DEMO_DIR / "samples"

st.set_page_config(
    page_title="TerraVision AI — Satellite Land-Cover Intelligence",
    page_icon="🛰️",
    layout="wide",
)

st.title("TerraVision AI — Explainable Satellite Image Classification")
st.warning(
    "**Educational Model Disclosure:** Trained on the **EuroSAT RGB** Sentinel-2 dataset "
    "(27,000 labeled 64×64 patches across 10 land-cover classes; Copernicus open data). "
    "This is an educational prototype—**not** a validated real-time land survey or operational "
    "satellite monitoring system. Splits are MD5-grouped stratified random (70/15/15) due to "
    "missing geographic tile coordinates in EuroSAT RGB."
)

if not EVIDENCE_PATH.exists() or not CKPT_PATH.exists():
    st.error("Model checkpoint or `evidence.json` not found. Run `python3 -m src.pipeline` first.")
    st.stop()

evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
manifest = pd.read_csv(DEMO_DIR / "sample_manifest.csv")
comp_df = pd.read_csv(DEMO_DIR / "model_comparison.csv")
hist_df = pd.read_csv(DEMO_DIR / "best_model_history.csv")


@st.cache_resource
def load_inference_model():
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    mdl = build_model(ckpt["arch"], num_classes=len(ckpt["classes"]), pretrained=False)
    mdl.load_state_dict(ckpt["state_dict"])
    mdl.eval()
    return mdl, ckpt


model, ckpt = load_inference_model()
_, eval_tf = get_transforms(ckpt["img_size"])


def predict_single(pil_img: Image.Image) -> dict:
    rgb = pil_img.convert("RGB")
    inp = eval_tf(rgb).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(inp), dim=1).squeeze().numpy()
    pred_idx = int(probs.argmax())
    conf = float(probs[pred_idx])
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))

    # Grad-CAM
    gcam = GradCAM(model, get_gradcam_target_layer(model, ckpt["arch"]))
    hm, _ = gcam.generate(inp, class_idx=pred_idx)
    gcam.close()
    overlay = overlay_gradcam(rgb.resize((256, 256)), hm, alpha=0.45)

    return {
        "predicted_class": ckpt["classes"][pred_idx],
        "confidence": conf,
        "entropy": entropy,
        "low_confidence": conf < 0.60 or entropy > 1.2,
        "probs": probs,
        "overlay": overlay,
        "resized": rgb.resize((256, 256)),
    }


tabs = st.tabs(
    [
        "Single Image & Grad-CAM",
        "Sample Gallery & Batch Classification",
        "Model Benchmark & Calibration",
        "Dataset Explorer & Misclassifications",
    ]
)

with tabs[0]:
    col_left, col_right = st.columns([1, 2])
    with col_left:
        source_mode = st.radio("Input Source", ["Permitted EuroSAT Sample", "Upload Satellite/Land Image"])
        pil_input = None
        true_lbl = None
        if source_mode == "Permitted EuroSAT Sample":
            cls_pick = st.selectbox("Filter Sample Class", ["All"] + CLASSES)
            sub_m = manifest if cls_pick == "All" else manifest[manifest["true_label"] == cls_pick]
            chosen = st.selectbox("Sample Patch", sub_m["filename"].tolist())
            true_lbl = sub_m.loc[sub_m["filename"] == chosen, "true_label"].iloc[0]
            pil_input = Image.open(SAMPLES_DIR / chosen)
        else:
            up = st.file_uploader("Upload JPG/PNG image", type=["jpg", "jpeg", "png"])
            if up is not None:
                pil_input = Image.open(up)

    with col_right:
        if pil_input is not None:
            res = predict_single(pil_input)
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted Class", res["predicted_class"])
            c2.metric("Confidence", f"{res['confidence']*100:.1f}%")
            c3.metric("Predictive Entropy", f"{res['entropy']:.3f}")

            if true_lbl:
                st.caption(f"Ground-truth EuroSAT label: **{true_lbl}** | Model: `{ckpt['arch']}`")
            if res["low_confidence"]:
                st.warning(
                    "Low-confidence / high-entropy warning (<60% confidence or entropy >1.2). "
                    "Note: Confidence thresholds do not guarantee out-of-distribution detection."
                )

            im_c1, im_c2 = st.columns(2)
            im_c1.image(res["resized"], caption="Input Patch (Upscaled 256×256)", use_container_width=True)
            im_c2.image(res["overlay"], caption="Grad-CAM Spatial Activation Overlay", use_container_width=True)

            prob_df = pd.DataFrame({"Class": ckpt["classes"], "Probability": res["probs"]}).sort_values("Probability", ascending=True)
            fig_p = px.bar(prob_df, x="Probability", y="Class", orientation="h", title="Class Probability Distribution")
            st.plotly_chart(fig_p, use_container_width=True)

            report_txt = (
                f"# TerraVision AI Single-Patch Analysis\n\n"
                f"- Architecture: {ckpt['arch']}\n"
                f"- Predicted Class: {res['predicted_class']} ({res['confidence']*100:.2f}%)\n"
                f"- Predictive Entropy: {res['entropy']:.4f}\n"
            )
            st.download_button("Download Analysis Report (MD)", report_txt, file_name="terravision_report.md")

with tabs[1]:
    st.subheader("Batch Classification Across Permitted EuroSAT Sample Gallery")
    if st.button("Run Batch Inference on All 30 Sample Patches"):
        batch_rows = []
        for _, r in manifest.iterrows():
            im = Image.open(SAMPLES_DIR / r["filename"])
            out = predict_single(im)
            batch_rows.append(
                {
                    "filename": r["filename"],
                    "true_label": r["true_label"],
                    "predicted_label": out["predicted_class"],
                    "confidence_pct": round(out["confidence"] * 100.0, 2),
                    "correct": r["true_label"] == out["predicted_class"],
                }
            )
        bdf = pd.DataFrame(batch_rows)
        st.metric("Sample Batch Accuracy (30 patches)", f"{bdf['correct'].mean()*100:.1f}%")
        st.dataframe(bdf, use_container_width=True)
        st.download_button("Download Batch CSV", bdf.to_csv(index=False), file_name="terravision_batch_results.csv")

with tabs[2]:
    st.subheader("Architecture Comparison on Holdout Test Set (n = 4,050)")
    st.dataframe(comp_df, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_h = px.line(hist_df, x="epoch", y=["train_acc", "val_acc"], markers=True, title=f"Training vs Validation Accuracy ({ckpt['arch']})")
        st.plotly_chart(fig_h, use_container_width=True)
    with col_b:
        per_cls_df = pd.DataFrame(evidence["best_model_per_class_test"]).T.reset_index().rename(columns={"index": "Class"})
        st.dataframe(per_cls_df, use_container_width=True)

with tabs[3]:
    st.subheader("EuroSAT Class Distribution & Top Misclassifications")
    cdist = pd.DataFrame(list(evidence["dataset"]["class_distribution"].items()), columns=["Class", "Images"])
    fig_c = px.bar(cdist.sort_values("Images", ascending=True), x="Images", y="Class", orientation="h")
    st.plotly_chart(fig_c, use_container_width=True)

    st.subheader("Top Confused Class Pairs on Test Set")
    st.dataframe(pd.DataFrame(evidence["top_misclassifications"]), use_container_width=True)
