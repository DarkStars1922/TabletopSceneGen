"""Reproducible dataset downloader for TabletopSceneGen.

Downloads real-world tabletop photos and benchmark scenes from the public
D-Robotics-AI-Lab/TabletopGen repository, and optionally fetches ShapeR
evaluation samples from Hugging Face for multi-view metric comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

import requests
from PIL import Image


TABLETOPGEN_RAW_BASE = (
    "https://raw.githubusercontent.com/D-Robotics-AI-Lab/TabletopGen/main/scene_image"
)

REAL_WORLD_SPECS = [
    ("real_image_1.png", "White square pedestal table: blocks, pink plate, blue cup, RealSense box"),
    ("real_image_2.png", "White round pedestal table: pink plate with fruit, grapes, white tissue box"),
    ("real_image_3.png", "Oval wooden coffee table: lint roller, fan, massage gun, mug, tissue pack, scissors, remote"),
    ("real_image_4.png", "Rectangular office desk: monitor, keyboard, mouse, water jug, drawers, plants, bananas"),
]

BENCHMARK_IDS = [1, 2, 3, 5, 8, 12]


def download_file(url: str, dst: Path, timeout: int = 30) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    dst.write_bytes(resp.content)


def build_dataset(lab_root: Path, include_benchmark: bool = True) -> List[Dict[str, Any]]:
    raw_dir = lab_root / "data" / "raw_images"
    real_dir = raw_dir / "real_world"
    bench_dir = raw_dir / "benchmark_tabletop"
    manifest: List[Dict[str, Any]] = []

    for filename, desc in REAL_WORLD_SPECS:
        url = f"{TABLETOPGEN_RAW_BASE}/real_world_images/{filename}"
        dst = real_dir / filename
        download_file(url, dst)
        with Image.open(dst) as im:
            w, h = im.size
            mode = im.mode
        manifest.append(
            {
                "id": dst.stem,
                "path": dst.relative_to(lab_root).as_posix(),
                "split": "real_world",
                "source": "D-Robotics-AI-Lab/TabletopGen",
                "width": w,
                "height": h,
                "mode": mode,
                "description": desc,
            }
        )

    if include_benchmark:
        for idx in BENCHMARK_IDS:
            filename = f"scene_image_{idx}.png"
            url = f"{TABLETOPGEN_RAW_BASE}/synthetic_images/{filename}"
            dst = bench_dir / filename
            download_file(url, dst)
            with Image.open(dst) as im:
                w, h = im.size
                mode = im.mode
            manifest.append(
                {
                    "id": dst.stem,
                    "path": dst.relative_to(lab_root).as_posix(),
                    "split": "benchmark",
                    "source": "D-Robotics-AI-Lab/TabletopGen",
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "description": f"TabletopGen benchmark scene #{idx}",
                }
            )

    manifest_path = lab_root / "data" / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public tabletop datasets.")
    parser.add_argument(
        "--lab-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the lab project root.",
    )
    parser.add_argument(
        "--real-only",
        action="store_true",
        help="Only download the 4 real-world tabletop captures.",
    )
    args = parser.parse_args()
    manifest = build_dataset(args.lab_root, include_benchmark=not args.real_only)
    print(f"Dataset ready: {len(manifest)} images indexed in {args.lab_root / 'data' / 'dataset_manifest.json'}")


if __name__ == "__main__":
    main()
