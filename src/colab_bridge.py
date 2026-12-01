"""Colab <-> Local workspace synchronization bridge.

- `export_colab_bundle`: packages `src/`, `configs/`, and selected `data/raw_images/` into a
  compact zip ready to upload to Google Drive / Colab.
- `import_colab_results`: unpacks a Colab results archive (`TabletopSceneGen_Colab_Results.zip`)
  into `lab/outputs/colab_runs/`, runs local assembly/physics audit if needed, and updates
  `lab/outputs/viewer_manifest.json` so the interactive 3D web viewer shows the new neural scenes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List


def export_colab_bundle(lab_root: Path, out_zip: Path) -> Path:
    """Create a self-contained zip bundle of code, configs, and real-world tabletop photos for Colab."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    include_dirs = [
        lab_root / "src",
        lab_root / "configs",
        lab_root / "data" / "raw_images" / "real_world",
    ]
    include_files = [
        lab_root / "requirements_colab.txt",
        lab_root / "data" / "dataset_manifest.json",
    ]
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in include_files:
            if f.exists():
                zf.write(f, arcname=f.relative_to(lab_root).as_posix())
        for d in include_dirs:
            if not d.exists():
                continue
            for p in d.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    zf.write(p, arcname=p.relative_to(lab_root).as_posix())
    return out_zip


def refresh_viewer_manifest(lab_root: Path) -> Path:
    """Scan `lab/outputs/` for assembled scenes and write `outputs/viewer_manifest.json`."""
    outputs_root = lab_root / "outputs"
    outputs_root.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []

    for layout_file in sorted(outputs_root.rglob("scene_layout.json")):
        scene_dir = layout_file.parent
        glb_file = scene_dir / "scene_assembled.glb"
        if not glb_file.exists():
            continue
        data = json.loads(layout_file.read_text(encoding="utf-8"))
        rel_dir = scene_dir.relative_to(lab_root).as_posix()
        rel_glb = glb_file.relative_to(lab_root).as_posix()
        rel_layout = layout_file.relative_to(lab_root).as_posix()

        comp_img = scene_dir / "comparison_panel.png"
        persp_img = scene_dir / "render_perspective.png"
        top_img = scene_dir / "render_top_view.png"
        gif_img = scene_dir / "turntable.gif"
        phys_file = scene_dir / "physics_report.json"
        bundled_photo = scene_dir / "reference_photo.png"
        source_image = data.get("source_image", "")
        if data.get("pipeline_mode") == "colab_multiview" and bundled_photo.is_file():
            source_image = bundled_photo.relative_to(lab_root).as_posix()

        phys_summary = {}
        if phys_file.exists():
            phys_summary = json.loads(phys_file.read_text(encoding="utf-8"))

        entries.append(
            {
                "id": f"{data.get('pipeline_mode', 'scene')}__{data.get('scene_id', scene_dir.name)}",
                "scene_id": data.get("scene_id", scene_dir.name),
                "label": data.get("metadata", {}).get("display_title", scene_dir.name),
                "pipeline_mode": data.get("pipeline_mode", "full"),
                "source_image": source_image,
                "glb_url": f"/{rel_glb}",
                "layout_url": f"/{rel_layout}",
                "comparison_url": f"/{comp_img.relative_to(lab_root).as_posix()}" if comp_img.exists() else "",
                "perspective_url": f"/{persp_img.relative_to(lab_root).as_posix()}" if persp_img.exists() else "",
                "top_view_url": f"/{top_img.relative_to(lab_root).as_posix()}" if top_img.exists() else "",
                "turntable_url": f"/{gif_img.relative_to(lab_root).as_posix()}" if gif_img.exists() else "",
                "num_objects": len(data.get("objects", [])),
                "stability_rate": phys_summary.get("stability_rate", None),
                "collision_pairs": phys_summary.get("collision_pairs", None),
                "physics_backend": phys_summary.get("backend", None),
                "scene_dir": rel_dir,
            }
        )

    manifest_path = outputs_root / "viewer_manifest.json"
    manifest_path.write_text(
        json.dumps({"scenes": entries}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest_path


def import_colab_results(zip_path: Path, lab_root: Path) -> Path:
    """Extract a Colab results archive into `lab/outputs/colab_runs/` and refresh viewer."""
    target_dir = lab_root / "outputs" / "colab_runs"
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    manifest = refresh_viewer_manifest(lab_root)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab bundle exporter & result importer.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Create upload zip for Google Colab")
    p_exp.add_argument("--out", type=Path, default=None)

    p_imp = sub.add_parser("import", help="Import downloaded Colab results zip into lab/outputs")
    p_imp.add_argument("zip_path", type=Path)

    sub.add_parser("refresh", help="Refresh interactive viewer manifest")

    args = parser.parse_args()
    lab_root = Path(__file__).resolve().parent.parent

    if args.cmd == "export":
        out_zip = args.out or (lab_root / "colab" / "TabletopSceneGen_Colab_Bundle.zip")
        p = export_colab_bundle(lab_root, out_zip)
        print(f"Exported Colab bundle -> {p} ({p.stat().st_size / 1024:.1f} KB)")
    elif args.cmd == "import":
        m = import_colab_results(args.zip_path, lab_root)
        print(f"Imported Colab results and refreshed viewer manifest -> {m}")
    elif args.cmd == "refresh":
        m = refresh_viewer_manifest(lab_root)
        print(f"Refreshed viewer manifest -> {m}")


if __name__ == "__main__":
    main()
