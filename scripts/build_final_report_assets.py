"""Build final publication figures & quantitative summary tables for the project report.

Generates:
1. `outputs/shaper_eval/shaper_4way_showcase.png` & `shaper_stats.json`
2. `outputs/colab_vlm_ablation.png` (Colab Raw Hunyuan3D-2 vs +GPT VLM Physical Prior)
3. `outputs/final_hero_showcase.png` (All 4 real-world scenes: Real Photo | Hunyuan3D-2+VLM | Top View)
4. `outputs/final_project_summary.json` (Master metrics table for report & slides)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.mesh_io import load_glb


def build_shaper_summary(lab_root: Path) -> Dict[str, Any]:
    sdir = lab_root / "outputs" / "shaper_eval"
    stats: List[Dict[str, Any]] = []
    vis_imgs: List[Image.Image] = []

    for glb in sorted(sdir.glob("*.glb")):
        m = load_glb(glb)
        ext_cm = [round(float(v) * 100.0, 2) for v in m.extents]
        stats.append(
            {
                "sample": glb.stem,
                "vertices": int(len(m.vertices)),
                "faces": int(len(m.faces)),
                "metric_extents_cm": ext_cm,
                "volume_liters": round(m.estimate_volume_m3() * 1000.0, 3),
                "file_size_kb": round(glb.stat().st_size / 1024.0, 1),
            }
        )
        vis_p = sdir / f"VIS__{glb.stem}.jpg"
        if vis_p.exists():
            vis_imgs.append(Image.open(vis_p).convert("RGB"))

    if vis_imgs:
        w = 1360
        resized = []
        for im in vis_imgs:
            h = int(round(im.height * (w / im.width)))
            resized.append(im.resize((w, h), Image.Resampling.LANCZOS))
        pad = 14
        header_h = 44
        total_h = header_h + sum(im.height + pad for im in resized) + pad
        canvas = Image.new("RGB", (w + pad * 2, total_h), (248, 249, 251))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (pad, 12),
            "Meta ShapeR (quality: 16 views / 50 steps) - Multi-View Metric 3D Reconstruction vs Ground Truth",
            fill=(25, 35, 50),
        )
        y = header_h + pad
        for im in resized:
            canvas.paste(im, (pad, y))
            y += im.height + pad
        canvas.save(sdir / "shaper_4way_showcase.png")

    out = {"samples": stats, "config": "quality (16 views, 50 rectified-flow steps, G4 96GB)"}
    (sdir / "shaper_stats.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def build_colab_vlm_ablation_and_hero(lab_root: Path) -> Dict[str, Any]:
    raw_root = lab_root / "outputs" / "colab_runs"
    ref_root = lab_root / "outputs" / "colab_vlm_refined"
    scenes = ["real_image_1", "real_image_2", "real_image_3", "real_image_4"]

    raw_rows, ref_rows = [], []
    hero_panels: List[Image.Image] = []
    before_after_pairs: List[tuple] = []

    for sid in scenes:
        raw_m = json.loads((raw_root / sid / "scene_metrics.json").read_text(encoding="utf-8"))
        ref_m = json.loads((ref_root / sid / "scene_metrics.json").read_text(encoding="utf-8"))
        raw_phys = json.loads((raw_root / sid / "physics_report.json").read_text(encoding="utf-8"))
        ref_phys = json.loads((ref_root / sid / "physics_report.json").read_text(encoding="utf-8"))

        raw_rows.append(
            {
                "scene_id": sid,
                "objects": int(raw_phys["total_objects"]),
                "collisions": int(raw_m.get("collisions_after", raw_phys["collision_pairs"])),
                "max_pen_mm": float(raw_phys.get("max_penetration_mm", 0.0)),
                "stability_rate": float(raw_phys["stability_rate"]),
                "plane_fit_rmse_mm": float(raw_m.get("plane_fit_rmse_mm", 0.0)),
            }
        )
        ref_rows.append(
            {
                "scene_id": sid,
                "objects": int(ref_phys["total_objects"]),
                "rejected_outliers": len(ref_m.get("rejected_outliers", [])),
                "collisions": int(ref_phys["collision_pairs"]),
                "max_pen_mm": float(ref_phys["max_penetration_mm"]),
                "stability_rate": float(ref_phys["stability_rate"]),
                "vlm_notes": ref_m.get("vlm_notes", ""),
            }
        )

        ref_panel = ref_root / sid / "comparison_panel.png"
        raw_panel = raw_root / sid / "comparison_panel.png"
        if ref_panel.exists():
            hero_panels.append(Image.open(ref_panel).convert("RGB"))
        if raw_panel.exists() and ref_panel.exists() and sid in ("real_image_3", "real_image_4"):
            before_after_pairs.append((sid, Image.open(raw_panel).convert("RGB"), Image.open(ref_panel).convert("RGB")))

    # 1) Hero 4-scene montage (Final Hunyuan3D-2 + GPT VLM Refined)
    if hero_panels:
        tw = 1360
        resized = [im.resize((tw, int(round(im.height * tw / im.width))), Image.Resampling.LANCZOS) for im in hero_panels]
        pad = 16
        header_h = 46
        canvas = Image.new("RGB", (tw + pad * 2, header_h + sum(im.height + pad for im in resized) + pad), (244, 246, 250))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (pad, 14),
            "TabletopSceneGen (Hunyuan3D-2 + GPT-6.2-Astra VLM Prior + DRO + Collision-Free TSA) - All 4 Real-World Tabletop Scenes",
            fill=(20, 30, 48),
        )
        y = header_h + pad
        for im in resized:
            canvas.paste(im, (pad, y))
            y += im.height + pad
        canvas.save(lab_root / "outputs" / "final_hero_showcase.png")

    # 2) Before vs After Failure-Case Rescue figure (real_image_3 fridge & real_image_4 transparent bottle)
    if before_after_pairs:
        tw = 1280
        rows_im = []
        for sid, raw_im, ref_im in before_after_pairs:
            r1 = raw_im.resize((tw, int(round(raw_im.height * tw / raw_im.width))), Image.Resampling.LANCZOS)
            r2 = ref_im.resize((tw, int(round(ref_im.height * tw / ref_im.width))), Image.Resampling.LANCZOS)
            rows_im.append((f"{sid} - BEFORE VLM Prior (Raw Monocular Depth & Open-Vocab Detection)", r1))
            rows_im.append((f"{sid} - AFTER GPT-6.2-Astra VLM Prior + Scale Guard + Collision-Free TSA", r2))
        pad = 14
        lbl_h = 26
        total_h = sum(im.height + lbl_h + pad for _, im in rows_im) + pad
        canvas = Image.new("RGB", (tw + pad * 2, total_h), (246, 248, 251))
        draw = ImageDraw.Draw(canvas)
        y = pad
        for title, im in rows_im:
            col = (180, 45, 45) if "BEFORE" in title else (22, 128, 72)
            draw.text((pad + 4, y + 4), title, fill=col)
            y += lbl_h
            canvas.paste(im, (pad, y))
            y += im.height + pad
        canvas.save(lab_root / "outputs" / "vlm_failure_case_rescue.png")

    # 3) Quantitative ablation bar chart: Colab Raw vs +GPT VLM Refined
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), dpi=160)
    x = np.arange(len(scenes))
    w = 0.36

    raw_cols = [r["collisions"] for r in raw_rows]
    ref_cols = [r["collisions"] for r in ref_rows]
    axes[0].bar(x - w / 2, raw_cols, w, label="Colab Raw (No VLM)", color="#E06C75")
    axes[0].bar(x + w / 2, ref_cols, w, label="+GPT VLM + TSA", color="#2E9E6B")
    axes[0].set_title("Collision Pairs per Scene ↓")
    axes[0].set_xticks(x, scenes, rotation=15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    raw_pen = [r["max_pen_mm"] for r in raw_rows]
    ref_pen = [r["max_pen_mm"] for r in ref_rows]
    axes[1].bar(x - w / 2, raw_pen, w, label="Colab Raw (No VLM)", color="#E06C75")
    axes[1].bar(x + w / 2, ref_pen, w, label="+GPT VLM + TSA", color="#2E9E6B")
    axes[1].set_title("Max Interpenetration Depth (mm ↓)")
    axes[1].set_xticks(x, scenes, rotation=15)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    raw_stab = [r["stability_rate"] * 100.0 for r in raw_rows]
    ref_stab = [r["stability_rate"] * 100.0 for r in ref_rows]
    axes[2].bar(x - w / 2, raw_stab, w, label="Colab Raw (No VLM)", color="#E06C75")
    axes[2].bar(x + w / 2, ref_stab, w, label="+GPT VLM + TSA", color="#2E9E6B")
    axes[2].set_title("Physical Stability Rate (% ↑)")
    axes[2].set_ylim(0, 112)
    axes[2].set_xticks(x, scenes, rotation=15)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Neural Hunyuan3D-2 Reconstruction: Raw Monocular Pipeline vs +GPT-6.2-Astra VLM Prior", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(lab_root / "outputs" / "colab_vlm_ablation.png")
    plt.close(fig)

    summary = {
        "colab_raw_mean": {
            "mean_collisions": round(float(np.mean(raw_cols)), 2),
            "mean_max_pen_mm": round(float(np.mean(raw_pen)), 2),
            "mean_stability_rate": round(float(np.mean([r["stability_rate"] for r in raw_rows])), 4),
            "mean_plane_rmse_mm": round(float(np.mean([r["plane_fit_rmse_mm"] for r in raw_rows])), 3),
        },
        "colab_vlm_refined_mean": {
            "mean_collisions": round(float(np.mean(ref_cols)), 2),
            "mean_max_pen_mm": round(float(np.mean(ref_pen)), 2),
            "mean_stability_rate": round(float(np.mean([r["stability_rate"] for r in ref_rows])), 4),
            "total_outliers_removed": int(sum(r["rejected_outliers"] for r in ref_rows)),
        },
        "per_scene_raw": raw_rows,
        "per_scene_refined": ref_rows,
    }
    return summary


def main() -> None:
    shaper = build_shaper_summary(LAB_ROOT)
    vlm_comp = build_colab_vlm_ablation_and_hero(LAB_ROOT)
    master = {"shaper_eval": shaper, "neural_vlm_comparison": vlm_comp}
    out_p = LAB_ROOT / "outputs" / "final_project_summary.json"
    out_p.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Master summary written ->", out_p)
    print(json.dumps(vlm_comp["colab_raw_mean"], indent=2))
    print(json.dumps(vlm_comp["colab_vlm_refined_mean"], indent=2))


if __name__ == "__main__":
    main()
