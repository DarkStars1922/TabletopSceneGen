"""Assemble a clean 2x2 showcase montage & highlight reel GIF across all reconstructed scenes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw

LAB_ROOT = Path(__file__).resolve().parent.parent


def build_showcase_grid(lab_root: Path) -> Path:
    """Create a 2x2 publication showcase montage from the 4 real-world comparison panels."""
    base = lab_root / "outputs" / "local_baseline"
    scene_ids = ["real_image_1", "real_image_2", "real_image_3", "real_image_4"]
    panels: List[Image.Image] = []

    target_w, target_h = 900, 310
    for sid in scene_ids:
        # Prefer GPT-VLM refined Hunyuan3D-2 render, then raw Colab, then local baseline
        vlm_p = lab_root / "outputs" / "colab_vlm_refined" / sid / "comparison_panel.png"
        colab_p = lab_root / "outputs" / "colab_runs" / sid / "comparison_panel.png"
        local_p = base / sid / "comparison_panel.png"
        src = vlm_p if vlm_p.exists() else (colab_p if colab_p.exists() else local_p)
        if src.exists():
            im = Image.open(src).convert("RGB")
            im.thumbnail((target_w, target_h), Image.Resampling.LANCZOS)
            cell = Image.new("RGB", (target_w, target_h), (248, 249, 251))
            ox = (target_w - im.width) // 2
            oy = (target_h - im.height) // 2
            cell.paste(im, (ox, oy))
            panels.append(cell)

    if not panels:
        raise FileNotFoundError("No comparison_panel.png found under outputs/. Run run_local_benchmark.py first.")

    pad = 16
    header_h = 46
    cols = 1
    rows = len(panels)
    canvas = Image.new("RGB", (target_w + pad * 2, header_h + rows * (target_h + pad) + pad), (242, 244, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 14), "TabletopSceneGen — End-to-End Real-World Tabletop Digital Twin Showcase", fill=(20, 28, 42))

    for i, p in enumerate(panels):
        canvas.paste(p, (pad, header_h + pad + i * (target_h + pad)))

    out_path = lab_root / "outputs" / "showcase_all_scenes.png"
    canvas.save(out_path)
    return out_path


def main() -> None:
    out = build_showcase_grid(LAB_ROOT)
    print(f"Saved multi-scene showcase -> {out}")


if __name__ == "__main__":
    main()
