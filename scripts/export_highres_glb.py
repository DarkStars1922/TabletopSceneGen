"""Compose ultra-high-resolution multi-node GLB scenes from original ~500k-face Hunyuan3D-2 meshes
using the GPT-VLM-refined, collision-free 6DoF poses in `outputs/colab_vlm_refined/`.

Useful for offline photorealistic Blender / Isaac Sim rendering alongside the lightweight
3,000-face simulation & interactive WebGL scenes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.mesh_io import TriangleMesh, load_mesh, make_table_mesh, remove_floating_debris, save_scene_glb
from src.pbr_materials import enhance_object_pbr
from src.scene_schema import SceneLayout


def build_highres_scene_glb(scene_id: str, lab_root: Path) -> Path:
    ref_dir = lab_root / "outputs" / "colab_vlm_refined" / scene_id
    hi_dir = lab_root / "outputs" / "colab_runs" / scene_id / "assets_highres_hunyuan"
    layout = SceneLayout.load_json(ref_dir / "scene_layout.json")

    named: List[Tuple[str, TriangleMesh]] = [("table", make_table_mesh(layout.table))]
    for obj in layout.objects:
        hi_mesh_path = hi_dir / f"{obj.instance_id}.glb"
        low_mesh_path = ref_dir / "assets" / f"{obj.instance_id}.glb"
        src_path = hi_mesh_path if hi_mesh_path.exists() else low_mesh_path
        m = load_mesh(src_path).canonicalize(target_extents=obj.canonical_extents_m)
        m, _ = enhance_object_pbr(m, obj.instance_id, obj.name, obj.category, scene_id=scene_id)
        m = m.canonicalize(target_extents=obj.canonical_extents_m)
        wm = m.transformed(obj.pose.matrix())
        wm.name = obj.instance_id
        named.append((obj.instance_id, wm))

    out_glb = ref_dir / "scene_assembled_highres.glb"
    save_scene_glb(named, out_glb, convert_zup_to_yup=True)
    return out_glb


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ultra-high-res GLB from original Hunyuan3D-2 meshes.")
    parser.add_argument("--scene", type=str, default="real_image_2", help="Scene ID (e.g. real_image_2)")
    args = parser.parse_args()
    out = build_highres_scene_glb(args.scene, LAB_ROOT)
    print(f"Exported high-res GLB -> {out} ({out.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
