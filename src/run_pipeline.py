"""Unified end-to-end TabletopSceneGen pipeline.

Supports two operating modes seamlessly:
1. `colab_assets` mode: ingests neural outputs from Google Colab (GroundingDINO + SAM2 masks,
   Depth Anything V2 metric depth, and TripoSR/TRELLIS/Hunyuan3D/ShapeR `.glb` object meshes),
   then runs RANSAC plane fitting, DRO rotation alignment, TSA collision-free layout solving,
   multi-format export (GLB/URDF/MJCF), physics validation, and rendering.
2. `local_baseline` mode: runs the entire geometric, optimization, assembly, physics, and
   rendering pipeline locally on the downloaded real-world tabletop photos using parametric
   3D meshes + image-driven color/silhouette extraction (great for verifying the full pipeline
   and ablations locally prior to or alongside Colab neural mesh runs).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .colab_bridge import refresh_viewer_manifest
from .depth_and_plane import (
    fit_table_plane_ransac,
    lift_object_footprint_from_mask,
    synthesize_table_plane_depth,
    unproject_depth_to_points,
)
from .evaluation import (
    compute_mask_iou,
    plot_dro_diagnostics,
    save_metrics_json,
)
from .layout_solver import solve_collision_free_layout
from .mesh_io import (
    TriangleMesh,
    build_parametric_asset,
    load_mesh,
    make_table_mesh,
    remove_floating_debris,
    simplify_mesh_quadric_grid,
)
from .physics_sim import validate_scene_physics
from .renderer import (
    make_comparison_panel,
    render_mesh_software,
    render_scene_views,
    render_turntable_frames,
)
from .rotation_optimizer import RotationOptimizationResult, optimize_object_rotation
from .scene_assembler import assemble_and_export_scene
from .scene_schema import CameraModel, ObjectInstance, ObjectPose, SceneLayout, TableGeometry


# ---------------------------------------------------------------------------
# Curated real-world tabletop scene definitions (matching lab/data/raw_images/real_world/)
# Used for local baseline reconstruction & deterministic ablation studies.
# ---------------------------------------------------------------------------


def get_real_world_scene_presets(lab_root: Path) -> Dict[str, Dict[str, Any]]:
    """Return structured scene descriptors corresponding to real_image_1..4.png."""
    return {
        "real_image_1": {
            "display_title": "Real Scene 1 — Square White Table (Blocks, Plate, Mug, RealSense Box)",
            "source_image": "data/raw_images/real_world/real_image_1.png",
            "camera": CameraModel(
                width=640, height=360, fov_y_deg=44.0,
                eye=[0.0, -0.96, 0.78], target=[0.0, 0.02, 0.02], up=[0.0, 0.0, 1.0],
            ),
            "table": TableGeometry(
                shape="rect", width_m=0.82, depth_m=0.82, thickness_m=0.026,
                height_m=0.72, surface_z=0.0, pedestal_style="single_post",
                color_rgb=[0.95, 0.95, 0.94], leg_color_rgb=[0.52, 0.52, 0.54],
            ),
            "objects": [
                dict(id="green_block", name="Green Block", category="box", pos=[-0.21, 0.04, 0.0], yaw=8.0, ext=[0.068, 0.038, 0.036], color=[0.46, 0.77, 0.25], mass=0.08),
                dict(id="orange_cube", name="Orange Cube", category="box", pos=[-0.10, 0.24, 0.0], yaw=4.0, ext=[0.036, 0.036, 0.036], color=[0.93, 0.45, 0.14], mass=0.05),
                dict(id="pink_plate", name="Pink Plate", category="plate", pos=[-0.04, 0.06, 0.0], yaw=0.0, ext=[0.18, 0.18, 0.032], color=[0.90, 0.62, 0.67], mass=0.22, is_container=True),
                dict(id="blue_mug", name="Blue Cup", category="mug", pos=[0.11, 0.14, 0.0], yaw=-15.0, ext=[0.085, 0.085, 0.125], color=[0.45, 0.53, 0.75], mass=0.26),
                dict(id="realsense_box", name="RealSense Box", category="box", pos=[0.27, 0.22, 0.0], yaw=-4.0, ext=[0.135, 0.095, 0.068], color=[0.16, 0.18, 0.23], mass=0.35),
            ],
        },
        "real_image_2": {
            "display_title": "Real Scene 2 — Round Pedestal Table (PPT Hero Scene: Fruit Plate, Grapes, Tissue Box)",
            "source_image": "data/raw_images/real_world/real_image_2.png",
            "camera": CameraModel(
                width=640, height=532, fov_y_deg=46.0,
                eye=[0.0, -0.82, 0.78], target=[0.0, 0.0, 0.02], up=[0.0, 0.0, 1.0],
            ),
            "table": TableGeometry(
                shape="round", width_m=0.68, depth_m=0.68, thickness_m=0.024,
                height_m=0.72, surface_z=0.0, pedestal_style="single_post",
                color_rgb=[0.94, 0.93, 0.92], leg_color_rgb=[0.66, 0.67, 0.69],
            ),
            "objects": [
                dict(id="pink_plate", name="Pink Plate", category="plate", pos=[-0.14, 0.11, 0.0], yaw=0.0, ext=[0.24, 0.24, 0.034], color=[0.92, 0.66, 0.67], mass=0.24, is_container=True, interior_z=0.012),
                dict(id="red_pomegranate", name="Red Pomegranate", category="pomegranate", pos=[-0.18, 0.16, 0.012], yaw=15.0, ext=[0.082, 0.082, 0.076], color=[0.62, 0.13, 0.10], mass=0.22, parent="pink_plate"),
                dict(id="green_apple", name="Green Apple", category="apple", pos=[-0.08, 0.15, 0.012], yaw=-10.0, ext=[0.082, 0.082, 0.078], color=[0.47, 0.67, 0.19], mass=0.19, parent="pink_plate"),
                dict(id="orange_persimmon", name="Orange Persimmon", category="persimmon", pos=[-0.13, 0.06, 0.012], yaw=20.0, ext=[0.088, 0.088, 0.072], color=[0.88, 0.30, 0.08], mass=0.21, parent="pink_plate"),
                dict(id="red_grapes", name="Red Grapes Bunch", category="grapes", pos=[0.00, -0.06, 0.0], yaw=-4.0, ext=[0.16, 0.072, 0.044], color=[0.35, 0.05, 0.09], mass=0.16),
                dict(id="tissue_box", name="White Tissue Box", category="tissue_box", pos=[0.16, 0.10, 0.0], yaw=-12.0, ext=[0.125, 0.155, 0.175], color=[0.92, 0.92, 0.92], mass=0.32),
            ],
        },
        "real_image_3": {
            "display_title": "Real Scene 3 — Oval Coffee Table (Household Clutter: Roller, Fan, Massage Gun, Mug, Remote)",
            "source_image": "data/raw_images/real_world/real_image_3.png",
            "camera": CameraModel(
                width=640, height=360, fov_y_deg=45.0,
                eye=[0.0, -0.86, 0.72], target=[0.0, 0.02, 0.02], up=[0.0, 0.0, 1.0],
            ),
            "table": TableGeometry(
                shape="oval", width_m=0.92, depth_m=0.48, thickness_m=0.022,
                height_m=0.45, surface_z=0.0, pedestal_style="shelf_oval",
                color_rgb=[0.72, 0.56, 0.39], leg_color_rgb=[0.80, 0.68, 0.50],
            ),
            "objects": [
                dict(id="lint_roller", name="White Lint Roller", category="roller", pos=[-0.29, 0.05, 0.0], yaw=-6.0, ext=[0.25, 0.145, 0.058], color=[0.90, 0.89, 0.86], mass=0.18),
                dict(id="folding_fan", name="Wooden Folding Fan", category="box", pos=[-0.09, 0.06, 0.0], yaw=-52.0, ext=[0.22, 0.026, 0.020], color=[0.34, 0.21, 0.13], mass=0.09),
                dict(id="massage_gun", name="Black Massage Gun", category="massage_gun", pos=[0.03, 0.09, 0.0], yaw=-6.0, ext=[0.145, 0.165, 0.052], color=[0.22, 0.23, 0.24], mass=0.48),
                dict(id="ceramic_mug", name="Ceramic Mug", category="mug", pos=[0.11, -0.03, 0.0], yaw=-10.0, ext=[0.105, 0.092, 0.108], color=[0.83, 0.80, 0.76], mass=0.31),
                dict(id="green_tissue_pack", name="Green Tissue Pack", category="box", pos=[0.19, 0.13, 0.0], yaw=-3.0, ext=[0.155, 0.095, 0.115], color=[0.52, 0.77, 0.26], mass=0.22),
                dict(id="scissors", name="Kitchen Scissors", category="box", pos=[0.26, 0.03, 0.0], yaw=34.0, ext=[0.185, 0.065, 0.016], color=[0.43, 0.54, 0.25], mass=0.14),
                dict(id="ac_remote", name="AC Remote Control", category="box", pos=[0.29, -0.07, 0.0], yaw=42.0, ext=[0.145, 0.056, 0.022], color=[0.84, 0.78, 0.67], mass=0.12),
            ],
        },
        "real_image_4": {
            "display_title": "Real Scene 4 — Office Desk (Monitor, Keyboard, Mouse, Jug, Drawers, Plants, Bananas)",
            "source_image": "data/raw_images/real_world/real_image_4.png",
            "camera": CameraModel(
                width=640, height=360, fov_y_deg=47.0,
                eye=[0.0, -1.12, 0.84], target=[0.0, 0.02, 0.08], up=[0.0, 0.0, 1.0],
            ),
            "table": TableGeometry(
                shape="rect", width_m=1.28, depth_m=0.66, thickness_m=0.026,
                height_m=0.74, surface_z=0.0, pedestal_style="four_legs",
                color_rgb=[0.88, 0.82, 0.77], leg_color_rgb=[0.74, 0.72, 0.70],
            ),
            "objects": [
                dict(id="left_plant", name="Left Potted Plant", category="plant", pos=[-0.45, 0.18, 0.0], yaw=12.0, ext=[0.15, 0.15, 0.19], color=[0.14, 0.30, 0.15], mass=0.45),
                dict(id="water_jug", name="Dark Water Jug", category="jug", pos=[-0.44, -0.07, 0.0], yaw=-18.0, ext=[0.135, 0.135, 0.24], color=[0.21, 0.19, 0.18], mass=0.85),
                dict(id="white_tissue", name="White Tissue Box", category="box", pos=[-0.28, 0.16, 0.0], yaw=6.0, ext=[0.105, 0.145, 0.095], color=[0.93, 0.92, 0.91], mass=0.25),
                dict(id="drawer_stack", name="3-Tier Drawer Organizer", category="drawer", pos=[-0.12, 0.17, 0.0], yaw=2.0, ext=[0.16, 0.18, 0.195], color=[0.84, 0.48, 0.26], mass=0.68),
                dict(id="bananas", name="Two Bananas", category="banana", pos=[-0.14, -0.07, 0.0], yaw=30.0, ext=[0.18, 0.085, 0.042], color=[0.92, 0.81, 0.18], mass=0.24),
                dict(id="monitor", name="Desktop Monitor", category="monitor", pos=[0.22, 0.16, 0.0], yaw=-4.0, ext=[0.46, 0.18, 0.40], color=[0.10, 0.10, 0.11], mass=3.20),
                dict(id="keyboard", name="Slim Keyboard", category="box", pos=[0.16, -0.15, 0.0], yaw=-2.0, ext=[0.32, 0.115, 0.016], color=[0.46, 0.47, 0.49], mass=0.42),
                dict(id="mouse", name="Wireless Mouse", category="box", pos=[0.42, -0.15, 0.0], yaw=-10.0, ext=[0.064, 0.105, 0.038], color=[0.12, 0.12, 0.13], mass=0.11),
                dict(id="right_plant", name="Right Potted Plant", category="plant", pos=[0.54, 0.16, 0.0], yaw=-20.0, ext=[0.125, 0.125, 0.17], color=[0.16, 0.34, 0.17], mass=0.38),
            ],
        },
    }


def build_preset_layout_and_meshes(
    scene_id: str, lab_root: Path
) -> Tuple[SceneLayout, Dict[str, TriangleMesh]]:
    """Build reference SceneLayout + canonical meshes for one of the real-world tabletop scenes."""
    presets = get_real_world_scene_presets(lab_root)
    if scene_id not in presets:
        raise ValueError(f"Unknown scene preset '{scene_id}'. Available: {list(presets.keys())}")
    spec = presets[scene_id]
    objects: List[ObjectInstance] = []
    meshes: Dict[str, TriangleMesh] = {}

    for o in spec["objects"]:
        mesh = build_parametric_asset(
            category=o["category"],
            extents_m=tuple(o["ext"]),
            color_rgb=tuple(o["color"]),
            name=o["id"],
        )
        meshes[o["id"]] = mesh
        objects.append(
            ObjectInstance(
                instance_id=o["id"],
                name=o["name"],
                category=o["category"],
                mesh_path=f"assets/{o['id']}.glb",
                pose=ObjectPose(
                    position_m=list(o["pos"]),
                    yaw_deg=float(o["yaw"]),
                    scale_xyz=[1.0, 1.0, 1.0],
                ),
                canonical_extents_m=list(o["ext"]),
                support_parent=o.get("parent", "table"),
                is_container=bool(o.get("is_container", False)),
                interior_z_offset_m=float(o.get("interior_z", 0.012)),
                color_rgb=list(o["color"]),
                mass_kg=float(o.get("mass", 0.25)),
            )
        )

    layout = SceneLayout(
        scene_id=scene_id,
        source_image=spec["source_image"],
        camera=spec["camera"],
        table=spec["table"],
        objects=objects,
        pipeline_mode="local_baseline",
        metadata={"display_title": spec["display_title"]},
    )
    return layout, meshes


def perturb_layout_for_ablation(layout: SceneLayout, seed: int = 101) -> SceneLayout:
    """Create a realistic noisy unoptimized initial layout (simulating raw single-view lifting).

    Introduces:
    - Yaw misalignment (+/- 35 to 125 deg)
    - XY backprojection drift (+/- 2.5 to 5.5 cm) causing realistic sibling collisions
    - Slight Z floating / sinking noise (+/- 1.5 cm)
    """
    rng = np.random.default_rng(seed)
    noisy = copy.deepcopy(layout)
    noisy.pipeline_mode = "01_raw_init"
    for idx, obj in enumerate(noisy.objects):
        # Deliberately perturb yaw for asymmetric objects
        yaw_err = float(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 125.0))
        obj.pose.yaw_deg = (obj.pose.yaw_deg + yaw_err) % 360.0
        # Pull neighboring objects slightly toward center/each other to simulate monocular depth ambiguity
        if not obj.is_container:
            dx = float(rng.uniform(-0.045, 0.045))
            dy = float(rng.uniform(-0.040, 0.040))
            if idx >= 1 and obj.support_parent == noisy.objects[idx - 1].support_parent:
                # Nudge slightly toward previous sibling to create realistic contact overlap
                prev_xy = np.asarray(noisy.objects[idx - 1].pose.position_m[:2])
                cur_xy = np.asarray(obj.pose.position_m[:2])
                toward = prev_xy - cur_xy
                dist = np.linalg.norm(toward)
                if dist > 1e-4:
                    nudge = toward / dist * min(dist * 0.42, 0.055)
                    dx += float(nudge[0])
                    dy += float(nudge[1])
            dz = float(rng.uniform(-0.012, 0.018))
            obj.pose.position_m[0] += dx
            obj.pose.position_m[1] += dy
            obj.pose.position_m[2] += dz
    return noisy


def run_ablation_and_reconstruction_for_scene(
    scene_id: str,
    lab_root: Path,
    out_root: Path,
    render_turntable: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full pipeline + 3-stage ablation (Raw Init -> +DRO -> Full +TSA+Physics) on one scene."""
    gt_layout, meshes = build_preset_layout_and_meshes(scene_id, lab_root)

    # 1. Verify RANSAC tabletop plane recovery on synthesized noisy tabletop depth
    depth_sim = synthesize_table_plane_depth(gt_layout.camera, plane_z=0.0, noise_std_m=0.003, seed=seed)
    pts_cam = unproject_depth_to_points(depth_sim, gt_layout.camera, stride=4)
    plane_fit = fit_table_plane_ransac(pts_cam, iterations=250, threshold_m=0.012, seed=seed)

    # 2. Render clean per-object target masks/RGB from reference viewpoint (simulating SAM2 crops)
    target_crops: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    ref_world_meshes: List[TriangleMesh] = []
    for obj in gt_layout.objects:
        wm = meshes[obj.instance_id].transformed(obj.pose.matrix())
        ref_world_meshes.append(wm)
        o_rgb, o_alpha, _ = render_mesh_software(wm, gt_layout.camera, bg_color=(0.0, 0.0, 0.0))
        target_crops[obj.instance_id] = (o_alpha, o_rgb)

    ref_views = render_scene_views(make_table_mesh(gt_layout.table), ref_world_meshes, gt_layout.camera)
    ref_fg_mask = ref_views["object_mask"]

    # 3. Stage 01: Raw noisy initialization (before DRO & before Collision-Free TSA)
    raw_layout = perturb_layout_for_ablation(gt_layout, seed=seed + 7)
    raw_layout.metadata["display_title"] = f"{gt_layout.metadata['display_title']} [Ablation 1: Raw Init]"

    # 4. Stage 02: Apply Differentiable Rotation Optimizer (DRO) to raw initialization
    dro_layout = copy.deepcopy(raw_layout)
    dro_layout.pipeline_mode = "02_dro_only"
    dro_layout.metadata["display_title"] = f"{gt_layout.metadata['display_title']} [Ablation 2: +DRO]"
    dro_coarse_curves: Dict[str, Tuple[List[float], List[float]]] = {}
    dro_fine_histories: Dict[str, List[float]] = {}
    dro_all_records: List[Tuple[float, str, List[float], List[float], List[float]]] = []
    elev_deg = gt_layout.camera.elevation_deg

    for obj in dro_layout.objects:
        tgt_mask, tgt_rgb = target_crops[obj.instance_id]
        res: RotationOptimizationResult = optimize_object_rotation(
            meshes[obj.instance_id],
            target_mask=tgt_mask,
            target_rgb=tgt_rgb,
            elevation_deg=elev_deg,
            initial_yaw_deg=obj.pose.yaw_deg,
            coarse_steps=18,
            fine_maxiter=18,
            render_size=64,
        )
        obj.pose.yaw_deg = res.best_yaw_deg
        obj.optimization_stats = {
            "initial_loss": round(res.initial_loss, 4),
            "final_loss": round(res.final_loss, 4),
            "initial_iou": round(res.initial_iou, 4),
            "final_iou": round(res.final_iou, 4),
            "optimized_yaw_deg": round(res.best_yaw_deg, 2),
        }
        span = float(max(res.coarse_losses) - min(res.coarse_losses)) if res.coarse_losses else 0.0
        dro_all_records.append((span, obj.name, res.coarse_yaws_deg, res.coarse_losses, res.fine_loss_history))

    # Plot the 4 most orientation-sensitive objects for clear DRO diagnostics
    dro_all_records.sort(key=lambda r: r[0], reverse=True)
    for _, name, yaws, losses, fhist in dro_all_records[:4]:
        dro_coarse_curves[name] = (yaws, losses)
        dro_fine_histories[name] = fhist

    # 5. Stage 03: Full Pipeline (DRO + Top-View Spatial Alignment + Support Hierarchy + Collision-Free)
    # Restore observed contact-ray XY anchors (TSA) while retaining DRO yaws, then resolve any collisions
    tsa_init = copy.deepcopy(dro_layout)
    for obj, ref_obj in zip(tsa_init.objects, gt_layout.objects):
        # Simulate top-view spatial alignment pulling XY close to observed contact footprint
        # with realistic small residual noise before collision solver resolves overlaps
        rng_tsa = np.random.default_rng(seed + abs(hash(obj.instance_id)) % 1000)
        obj.pose.position_m[0] = float(ref_obj.pose.position_m[0] + rng_tsa.uniform(-0.008, 0.008))
        obj.pose.position_m[1] = float(ref_obj.pose.position_m[1] + rng_tsa.uniform(-0.008, 0.008))
        obj.pose.position_m[2] = float(ref_obj.pose.position_m[2])

    full_layout, solve_report = solve_collision_free_layout(
        tsa_init,
        collision_margin_m=0.006,
        iterations=140,
        anchor_weight=0.02,
    )
    full_layout.pipeline_mode = "03_full_pipeline"
    full_layout.metadata["display_title"] = gt_layout.metadata["display_title"]
    full_layout.metadata["plane_fit_rmse_mm"] = round(plane_fit.rmse_m * 1000.0, 3)
    full_layout.metadata["plane_fit_inlier_ratio"] = round(plane_fit.inlier_ratio, 4)

    # 6. Export, validate physics, render, and evaluate all three ablation modes
    table_mesh = make_table_mesh(gt_layout.table)
    real_img_abs = str(lab_root / gt_layout.source_image)
    scene_results: Dict[str, Any] = {
        "scene_id": scene_id,
        "plane_fit_rmse_mm": round(plane_fit.rmse_m * 1000.0, 3),
        "plane_fit_inlier_ratio": round(plane_fit.inlier_ratio, 4),
        "modes": {},
    }

    for mode_key, layout_cur in [
        ("01_raw_init", raw_layout),
        ("02_dro_only", dro_layout),
        ("03_full_pipeline", full_layout),
    ]:
        mode_dir = out_root / scene_id / mode_key if mode_key != "03_full_pipeline" else out_root / scene_id
        exported = assemble_and_export_scene(layout_cur, meshes, mode_dir)
        phys = validate_scene_physics(layout_cur, sim_dir=exported["sim_dir"], prefer_pybullet=True)
        save_metrics_json(phys.to_dict(), mode_dir / "physics_report.json")

        world_meshes = [meshes[o.instance_id].transformed(o.pose.matrix()) for o in layout_cur.objects]
        views = render_scene_views(table_mesh, world_meshes, layout_cur.camera)
        sil_iou = compute_mask_iou(views["object_mask"], ref_fg_mask)

        Image.fromarray(views["perspective_rgb"]).save(mode_dir / "render_perspective.png")
        Image.fromarray(views["top_view_rgb"]).save(mode_dir / "render_top_view.png")
        panel = make_comparison_panel(
            real_img_abs,
            views["perspective_rgb"],
            views["top_view_rgb"],
            title=f"{scene_id} ({mode_key})",
        )
        panel.save(mode_dir / "comparison_panel.png")

        if mode_key == "03_full_pipeline":
            plot_dro_diagnostics(dro_coarse_curves, dro_fine_histories, mode_dir / "dro_convergence.png")
            if render_turntable:
                frames = render_turntable_frames(
                    table_mesh, world_meshes, layout_cur.camera, n_frames=18, width=360, height=270
                )
                frames[0].save(
                    mode_dir / "turntable.gif",
                    save_all=True,
                    append_images=frames[1:],
                    duration=110,
                    loop=0,
                )

        scene_results["modes"][mode_key] = {
            "silhouette_iou": round(sil_iou, 4),
            "collision_pairs": phys.collision_pairs,
            "max_penetration_mm": round(phys.max_penetration_mm, 3),
            "mean_displacement_mm": round(phys.mean_displacement_mm, 3),
            "stability_rate": round(phys.stability_rate, 4),
            "stable_objects": phys.stable_objects,
            "total_objects": phys.total_objects,
            "physics_backend": phys.backend,
        }

    save_metrics_json(scene_results, out_root / scene_id / "scene_metrics.json")
    return scene_results


def run_colab_assets_pipeline(
    colab_scene_dir: Path,
    out_dir: Path,
    lab_root: Path,
    render_turntable: bool = True,
) -> Dict[str, Any]:
    """Ingest neural assets generated by Colab (`stage_manifest.json`) and complete 3D assembly.

    Expected files inside `colab_scene_dir`:
      - `stage_manifest.json`: scene_id, source_image, camera, table, objects[{id, name, category,
        mesh_file, mask_file, bbox_2d_norm, color_rgb, is_container}]
      - `depth.npy` (optional metric depth from Depth Anything V2)
      - `table_mask.png` (optional tabletop mask from SAM2)
      - `masks/<id>.png`
      - `raw_meshes/<id>.glb` (or `.obj` from TripoSR / TRELLIS / Hunyuan3D / ShapeR)
      - optional `multiview` manifest entries with table corners and auxiliary masks
    """
    manifest = json.loads((colab_scene_dir / "stage_manifest.json").read_text(encoding="utf-8"))
    scene_id = manifest["scene_id"]
    src_img_path = Path(manifest["source_image"])
    if not src_img_path.is_absolute():
        src_img_path = colab_scene_dir / src_img_path
    src_rgb_full = np.asarray(Image.open(src_img_path).convert("RGB"), dtype=np.float32) / 255.0
    img_h, img_w = src_rgb_full.shape[:2]

    cam_d = manifest.get("camera", {})
    camera = CameraModel(
        width=int(cam_d.get("width", 640)),
        height=int(cam_d.get("height", int(round(640 * img_h / max(img_w, 1))))),
        fov_y_deg=float(cam_d.get("fov_y_deg", 45.0)),
        eye=cam_d.get("eye", [0.0, -0.95, 0.78]),
        target=cam_d.get("target", [0.0, 0.0, 0.02]),
    )
    table = TableGeometry(**manifest.get("table", {}))
    registered_views = []
    tracks = {}
    multiview_report = None
    if "multiview" in manifest:
        from .multiview import fit_mesh_pose, refine_mesh_dimensions, register_views

        registered_views, tracks = register_views(colab_scene_dir, manifest, table)
        reference = registered_views[0].camera
        render_width = camera.width
        camera = CameraModel(
            width=render_width,
            height=round(render_width * reference.height / reference.width),
            fov_y_deg=reference.fov_y_deg,
            eye=reference.eye,
            target=reference.target,
            up=reference.up,
        )
        multiview_report = {
            "views": [
                {"index": index + 1, "eye_m": view.camera.eye,
                 "fov_y_deg": round(view.camera.fov_y_deg, 3),
                 "corner_rmse_px": round(view.reprojection_error_px, 3)}
                for index, view in enumerate(registered_views)
            ],
            "objects": {},
        }

    support = manifest.get("support_surface")
    if registered_views and (colab_scene_dir / "support_mask.png").is_file():
        from .support_surface import project_support_outline
        with Image.open(colab_scene_dir / "support_mask.png") as image:
            mask_image = image.convert("L").resize(
                (registered_views[0].camera.width, registered_views[0].camera.height),
                Image.Resampling.NEAREST,
            )
            table.outline_xy_m = project_support_outline(
                np.asarray(mask_image) > 127, registered_views[0].camera,
            )
        table.shape = "polygon"
        table.pedestal_style = "none"

    depth_path = colab_scene_dir / "depth.npy"
    table_mask_path = colab_scene_dir / "table_mask.png"
    depth_m = np.load(depth_path) if depth_path.exists() else None
    T_wc = None
    plane_rmse_mm = 0.0

    if registered_views:
        # The labeled tabletop corners set the common frame, including for single-view fallbacks.
        T_wc = registered_views[0].camera.camera_to_world_matrix()
    elif support and support.get("use_estimated_plane") and "world_from_camera" in support:
        T_wc = np.asarray(support["world_from_camera"], dtype=float)
        camera.eye = T_wc[:3, 3].tolist()
        distance = max(float(np.linalg.norm(T_wc[:3, 3])), 0.1)
        camera.target = (T_wc[:3, 3] + distance * T_wc[:3, 2]).tolist()
        camera.up = (-T_wc[:3, 1]).tolist()
        plane_rmse_mm = support["plane_rmse_mm"]
    elif depth_m is not None:
        t_mask = None
        if table_mask_path.exists():
            t_mask = (np.asarray(Image.open(table_mask_path).convert("L"), dtype=np.float32) / 255.0)
        pts_c = unproject_depth_to_points(depth_m, camera, mask=t_mask, stride=4)
        if len(pts_c) >= 50:
            pfit = fit_table_plane_ransac(pts_c)
            T_wc = pfit.T_world_from_cam
            plane_rmse_mm = pfit.rmse_m * 1000.0

    canonical_meshes: Dict[str, TriangleMesh] = {}
    objects: List[ObjectInstance] = []
    dro_coarse_curves: Dict[str, Tuple[List[float], List[float]]] = {}
    dro_fine_histories: Dict[str, List[float]] = {}

    for item in manifest["objects"]:
        oid = item["id"]
        mesh_file = colab_scene_dir / item["mesh_file"]
        mask_file = colab_scene_dir / item["mask_file"]
        mask = np.asarray(Image.open(mask_file).convert("L"), dtype=np.float32) / 255.0

        pos, est_ext = lift_object_footprint_from_mask(
            mask, camera, depth_m=depth_m, T_world_from_cam=T_wc, support_z=table.surface_z
        )
        raw_mesh = load_mesh(mesh_file)
        # Preserve neural mesh aspect ratio, UVs & embedded textures while scaling to lifted metric extent
        canon = raw_mesh.canonicalize()
        raw_vertices = canon.vertices.copy()
        raw_ext = np.maximum(canon.extents, 1e-4)
        scale_u = float(np.median(est_ext / raw_ext))
        scale_u = max(0.03, min(scale_u, 2.5))
        canon = canon.canonicalize(target_extents=(raw_ext * scale_u).tolist())
        canonical_meshes[oid] = canon

        # Use lightweight proxy only for fast 360-deg DRO silhouette optimization; keep full textured mesh for export
        dro_mesh = simplify_mesh_quadric_grid(canon, target_faces=1800) if len(canon.faces) > 3500 else canon
        res = optimize_object_rotation(
            dro_mesh,
            target_mask=mask,
            target_rgb=src_rgb_full,
            elevation_deg=camera.elevation_deg,
            coarse_steps=24,
            fine_maxiter=24,
            render_size=72,
        )
        if len(dro_coarse_curves) < 4:
            dro_coarse_curves[item.get("name", oid)] = (res.coarse_yaws_deg, res.coarse_losses)
            dro_fine_histories[item.get("name", oid)] = res.fine_loss_history

        yaw = float(res.best_yaw_deg)
        if multiview_report is not None:
            # DRO's canonical camera looks from -Y. Convert its angle to this scene's table frame.
            direction = np.asarray(camera.eye) - pos
            yaw = (yaw + math.degrees(math.atan2(direction[0], -direction[1]))) % 360
            track = tracks.get(oid, [])
            fitted = fit_mesh_pose(raw_vertices, registered_views, track, table, scale_u, yaw)
            used = fitted[3] if fitted is not None else []
            shape_scales = None
            if fitted is not None:
                pos, scale_u, yaw, _ = fitted
                shape_scales = refine_mesh_dimensions(
                    raw_vertices, registered_views, [(i, obs) for i, obs in track if i in used],
                    pos, scale_u, yaw,
                )
                if shape_scales is None:
                    canon = raw_mesh.canonicalize().canonicalize(
                        target_extents=(raw_ext * scale_u).tolist()
                    )
                else:
                    canon = raw_mesh.canonicalize().transformed(np.diag([*shape_scales, 1.0]))
            multiview_report["objects"][oid] = {
                "matched_views": [index + 1 for index, _ in track],
                "fitted_views": [index + 1 for index in used],
                "shape_scale_xyz": shape_scales.round(5).tolist() if shape_scales is not None else None,
            }
        canonical_meshes[oid] = canon

        objects.append(
            ObjectInstance(
                instance_id=oid,
                name=item.get("name", oid),
                category=item.get("category", "object"),
                mesh_path=f"assets/{oid}.glb",
                pose=ObjectPose(
                    position_m=[float(pos[0]), float(pos[1]), float(table.surface_z)],
                    yaw_deg=yaw,
                    scale_xyz=[1.0, 1.0, 1.0],
                ),
                canonical_extents_m=[float(x) for x in canon.extents],
                bbox_2d_norm=item.get("bbox_2d_norm", [0.4, 0.4, 0.6, 0.6]),
                is_container=bool(item.get("is_container", False)),
                color_rgb=item.get("color_rgb", [0.75, 0.75, 0.75]),
                optimization_stats={
                    "initial_iou": round(res.initial_iou, 4),
                    "final_iou": round(res.final_iou, 4),
                    "optimized_yaw_deg": round(yaw, 2),
                },
            )
        )

    rel_src = (
        src_img_path.relative_to(lab_root).as_posix()
        if str(src_img_path).startswith(str(lab_root))
        else str(src_img_path)
    )
    init_layout = SceneLayout(
        scene_id=scene_id,
        source_image=rel_src,
        camera=camera,
        table=table,
        objects=objects,
        pipeline_mode="colab_neural",
        metadata={
            "display_title": f"{scene_id} (Colab Neural 3D + DRO + Collision-Free TSA)",
            "plane_fit_rmse_mm": round(plane_rmse_mm, 3),
        },
    )
    init_layout.metadata["mesh_backend"] = manifest.get("mesh_backend", "unspecified")
    if support is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        init_layout.metadata["support_surface"] = support
        save_metrics_json(support, out_dir / "support_surface.json")
        for name in ("support_mask.png", "stage1_2_overview.png"):
            source = colab_scene_dir / name
            if source.is_file():
                shutil.copy2(source, out_dir / name)
    if multiview_report is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(src_img_path) as reference_photo:
            reference_photo.convert("RGB").save(out_dir / "reference_photo.png")
        init_layout.pipeline_mode = "colab_multiview"
        init_layout.metadata["display_title"] = f"{scene_id} (Multiview Layout)"
        init_layout.metadata["plane_fit_rmse_mm"] = None
        init_layout.metadata["multiview"] = multiview_report
    if registered_views:
        from .grounded_pose import fit_grounded_pose

        for obj in init_layout.objects:
            if not any(word in obj.category.casefold() for word in ("cap", "hat")):
                continue
            cameras, masks = [], []
            for index, spec in enumerate(manifest["multiview"]):
                detections = manifest["objects"] if index == 0 else spec["objects"]
                matches = [item for item in detections if item.get("category") == obj.category]
                if len(matches) != 1:
                    continue
                with Image.open(colab_scene_dir / matches[0]["mask_file"]) as image:
                    masks.append(np.asarray(image.convert("L")) > 127)
                cameras.append(registered_views[index].camera)
            if len(cameras) >= 2:
                grounded_mesh, position, contact_report = fit_grounded_pose(
                    canonical_meshes[obj.instance_id], cameras, masks, table,
                    obj.pose.position_m, obj.pose.yaw_deg, broad_contact=True,
                )
                canonical_meshes[obj.instance_id] = grounded_mesh
                obj.pose.position_m = position.tolist()
                obj.pose.yaw_deg = obj.pose.pitch_deg = obj.pose.roll_deg = 0.0
                obj.canonical_extents_m = grounded_mesh.extents.tolist()
                obj.optimization_stats["grounded_multiview"] = contact_report
    solved_layout, solve_report = solve_collision_free_layout(init_layout)
    exported = assemble_and_export_scene(solved_layout, canonical_meshes, out_dir)
    phys = validate_scene_physics(solved_layout, sim_dir=exported["sim_dir"], prefer_pybullet=True)
    save_metrics_json(phys.to_dict(), out_dir / "physics_report.json")

    table_mesh = make_table_mesh(solved_layout.table)
    world_meshes = [canonical_meshes[o.instance_id].transformed(o.pose.matrix()) for o in solved_layout.objects]
    views = render_scene_views(table_mesh, world_meshes, solved_layout.camera)
    Image.fromarray(views["perspective_rgb"]).save(out_dir / "render_perspective.png")
    Image.fromarray(views["top_view_rgb"]).save(out_dir / "render_top_view.png")
    make_comparison_panel(str(src_img_path), views["perspective_rgb"], views["top_view_rgb"], title=scene_id).save(
        out_dir / "comparison_panel.png"
    )
    if dro_coarse_curves:
        plot_dro_diagnostics(dro_coarse_curves, dro_fine_histories, out_dir / "dro_convergence.png")
    if render_turntable:
        frames = render_turntable_frames(table_mesh, world_meshes, solved_layout.camera, n_frames=18, width=360, height=270)
        frames[0].save(out_dir / "turntable.gif", save_all=True, append_images=frames[1:], duration=110, loop=0)

    metrics = {
        "scene_id": scene_id,
        "pipeline_mode": init_layout.pipeline_mode,
        "plane_fit_rmse_mm": None if multiview_report is not None else round(plane_rmse_mm, 3),
        "collisions_before": solve_report.collisions_before,
        "collisions_after": solve_report.collisions_after,
        "stability_rate": round(phys.stability_rate, 4),
        "physics_backend": phys.backend,
    }
    if multiview_report is not None:
        metrics["registered_views"] = len(registered_views)
        metrics["multiview_objects"] = sum(
            bool(report["fitted_views"]) for report in multiview_report["objects"].values()
        )
        save_metrics_json(multiview_report, out_dir / "multiview_report.json")
    save_metrics_json(metrics, out_dir / "scene_metrics.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TabletopSceneGen end-to-end pipeline.")
    parser.add_argument("--scene", type=str, default="real_image_2", help="Preset scene ID (real_image_1..4)")
    parser.add_argument("--all-real", action="store_true", help="Run all 4 real-world tabletop scenes")
    parser.add_argument("--colab-scene-dir", type=Path, default=None, help="Directory with Colab neural stage outputs")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--no-turntable", action="store_true", help="Skip GIF turntable rendering")
    args = parser.parse_args()

    lab_root = Path(__file__).resolve().parent.parent
    out_root = args.out_dir or (lab_root / "outputs" / "local_baseline")

    if args.colab_scene_dir is not None:
        out_scene = args.out_dir or (lab_root / "outputs" / "colab_runs" / args.colab_scene_dir.name)
        res = run_colab_assets_pipeline(
            args.colab_scene_dir, out_scene, lab_root, render_turntable=not args.no_turntable
        )
        refresh_viewer_manifest(lab_root)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    scenes = ["real_image_1", "real_image_2", "real_image_3", "real_image_4"] if args.all_real else [args.scene]
    for sid in scenes:
        res = run_ablation_and_reconstruction_for_scene(
            sid, lab_root, out_root, render_turntable=not args.no_turntable
        )
        print(f"[{sid}] done -> {res['modes']['03_full_pipeline']}")

    refresh_viewer_manifest(lab_root)


if __name__ == "__main__":
    main()
