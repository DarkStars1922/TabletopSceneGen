"""Run full local benchmark & ablation suite across all 4 real-world tabletop scenes.

Produces:
- Reconstructed interactive 3D scenes (.glb, .obj, .urdf, MuJoCo .xml) for all 4 real scenes
- Side-by-side comparison panels (Real Photo | 3D Digital Twin | Top-View Layout)
- 360-degree turntable GIFs & DRO convergence diagnostic plots
- Aggregated ablation metrics JSON + publication bar chart (`outputs/ablation_summary.png`)
- Updated `outputs/viewer_manifest.json` + ready-to-upload `colab/TabletopSceneGen_Colab_Bundle.zip`
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.colab_bridge import export_colab_bundle, refresh_viewer_manifest
from src.evaluation import plot_ablation_comparison, save_metrics_json
from src.run_pipeline import run_ablation_and_reconstruction_for_scene


def main() -> None:
    t0 = time.time()
    out_root = LAB_ROOT / "outputs" / "local_baseline"
    scenes = ["real_image_1", "real_image_2", "real_image_3", "real_image_4"]

    all_results: List[Dict[str, Any]] = []
    for idx, sid in enumerate(scenes):
        print(f"\n=== [{idx + 1}/{len(scenes)}] Processing {sid} ===")
        res = run_ablation_and_reconstruction_for_scene(
            sid, LAB_ROOT, out_root, render_turntable=True, seed=42 + idx * 17
        )
        all_results.append(res)
        for mkey, vals in res["modes"].items():
            print(
                f"  {mkey:18s} | IoU={vals['silhouette_iou']*100:5.1f}% | "
                f"Col={vals['collision_pairs']} ({vals['max_penetration_mm']:5.2f}mm) | "
                f"Stable={vals['stability_rate']*100:5.1f}%"
            )

    # Aggregate ablation metrics across all 4 real-world scenes
    modes = ["01_raw_init", "02_dro_only", "03_full_pipeline"]
    summary: Dict[str, Dict[str, float]] = {}
    for m in modes:
        summary[m] = {
            "mean_silhouette_iou": round(
                float(np.mean([r["modes"][m]["silhouette_iou"] for r in all_results])), 4
            ),
            "mean_collision_pairs": round(
                float(np.mean([r["modes"][m]["collision_pairs"] for r in all_results])), 3
            ),
            "mean_max_penetration_mm": round(
                float(np.mean([r["modes"][m]["max_penetration_mm"] for r in all_results])), 3
            ),
            "mean_displacement_mm": round(
                float(np.mean([r["modes"][m]["mean_displacement_mm"] for r in all_results])), 3
            ),
            "mean_stability_rate": round(
                float(np.mean([r["modes"][m]["stability_rate"] for r in all_results])), 4
            ),
        }

    report = {
        "scenes": all_results,
        "ablation_summary": summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_metrics_json(report, LAB_ROOT / "outputs" / "benchmark_report.json")
    plot_ablation_comparison(summary, LAB_ROOT / "outputs" / "ablation_summary.png")
    manifest = refresh_viewer_manifest(LAB_ROOT)
    bundle = export_colab_bundle(LAB_ROOT, LAB_ROOT / "colab" / "TabletopSceneGen_Colab_Bundle.zip")

    print("\n=== Aggregated Ablation Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Viewer manifest: {manifest}")
    print(f"Colab upload bundle: {bundle} ({bundle.stat().st_size / 1024:.1f} KB)")
    print(f"Total elapsed: {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
