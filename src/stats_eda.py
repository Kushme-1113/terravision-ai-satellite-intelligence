"""Statistical spectral EDA & hypothesis tests for TerraVision AI (EuroSAT RGB)."""

import json
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

from src.config import BASE_DIR, CLASSES, PROCESSED_DIR

def compute_spectral_stats(splits_csv: Path = PROCESSED_DIR / "eurosat_splits.csv", per_class: int = 80) -> Dict[str, object]:
    """Compute per-class RGB intensities + Excess Green Index (2G - R - B) and ANOVA/Kruskal tests."""
    df = pd.read_csv(splits_csv)
    rows = []
    class_exg_groups = []
    class_blue_groups = []

    for cls_name in CLASSES:
        sub = df[df["label"] == cls_name].head(per_class)
        r_vals, g_vals, b_vals, exg_vals = [], [], [], []
        for p in sub["abs_path"]:
            arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            rm, gm, bm = float(arr[:, :, 0].mean()), float(arr[:, :, 1].mean()), float(arr[:, :, 2].mean())
            r_vals.append(rm)
            g_vals.append(gm)
            b_vals.append(bm)
            exg_vals.append(2.0 * gm - rm - bm)
        class_exg_groups.append(exg_vals)
        class_blue_groups.append(b_vals)
        rows.append(
            {
                "class": cls_name,
                "n_sampled": len(sub),
                "mean_R": round(float(np.mean(r_vals)), 4),
                "mean_G": round(float(np.mean(g_vals)), 4),
                "mean_B": round(float(np.mean(b_vals)), 4),
                "mean_excess_green": round(float(np.mean(exg_vals)), 4),
                "std_excess_green": round(float(np.std(exg_vals)), 4),
            }
        )

    f_exg, p_exg = stats.f_oneway(*class_exg_groups)
    kw_exg, pkw_exg = stats.kruskal(*class_exg_groups)
    f_blue, p_blue = stats.f_oneway(*class_blue_groups)

    return {
        "sample_per_class": per_class,
        "total_patches_analyzed": per_class * len(CLASSES),
        "class_spectral_summary": rows,
        "statistical_tests": {
            "excess_green_one_way_anova": {"F_stat": round(float(f_exg), 2), "p_value": float(f"{p_exg:.3e}")},
            "excess_green_kruskal_wallis": {"H_stat": round(float(kw_exg), 2), "p_value": float(f"{pkw_exg:.3e}")},
            "blue_channel_one_way_anova": {"F_stat": round(float(f_blue), 2), "p_value": float(f"{p_blue:.3e}")},
        },
    }


if __name__ == "__main__":
    out = compute_spectral_stats()
    ev_path = BASE_DIR / "evidence.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    ev["statistical_spectral_eda"] = out
    ev_path.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    print("TerraVision Spectral ANOVA F(ExG):", out["statistical_tests"]["excess_green_one_way_anova"])
