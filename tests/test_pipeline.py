"""Unit and integration tests for TabletopSceneGen."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

LAB_ROOT = Path(__file__).resolve().parent.parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from src.depth_and_plane import (
    fit_table_plane_ransac,
    synthesize_table_plane_depth,
    unproject_depth_to_points,
)
from src.evaluation import compute_chamfer_and_fscore, compute_mask_iou
from src.layout_solver import audit_scene_collisions, solve_collision_free_layout
from src.mesh_io import (
    PBRMaterial,
    TriangleMesh,
    build_parametric_asset,
    load_glb,
    load_obj,
    make_beveled_box,
    make_box,
    make_lint_roller_mesh,
    make_table_mesh,
    merge_meshes,
    remove_floating_debris,
    rotate_mesh_z,
    save_glb,
    save_obj,
    save_scene_glb,
    translate_mesh,
)
from src.pbr_materials import enhance_object_pbr
from src.physics_sim import validate_physics_analytical
from src.renderer import render_mesh_software, render_scene_pbr
from src.rotation_optimizer import optimize_object_rotation
from src.scene_assembler import assemble_and_export_scene
from src.scene_schema import CameraModel, ObjectInstance, ObjectPose, SceneLayout, TableGeometry


class TestTabletopPipeline(unittest.TestCase):
    def test_glb_and_obj_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            box = make_box((0.2, 0.1, 0.08), color=(0.2, 0.6, 0.9), name="test_box").canonicalize()
            glb_path = tdir / "box.glb"
            obj_path = tdir / "box.obj"
            save_glb(box, glb_path)
            save_obj(box, obj_path)

            loaded_glb = load_glb(glb_path)
            loaded_obj = load_obj(obj_path)
            self.assertEqual(len(loaded_glb.faces), len(box.faces))
            self.assertEqual(len(loaded_obj.faces), len(box.faces))
            np.testing.assert_allclose(loaded_glb.extents, box.extents, atol=1e-4)
            np.testing.assert_allclose(loaded_obj.extents, box.extents, atol=1e-4)

            # Multi-node GLB export
            multi_glb = tdir / "multi.glb"
            save_scene_glb([("obj_a", box), ("obj_b", box)], multi_glb)
            loaded_multi = load_glb(multi_glb)
            self.assertEqual(len(loaded_multi.faces), 2 * len(box.faces))

    def test_ransac_table_plane_recovery(self) -> None:
        cam = CameraModel(width=320, height=240, fov_y_deg=45.0, eye=[0.0, -1.0, 0.8], target=[0.0, 0.0, 0.0])
        depth = synthesize_table_plane_depth(cam, plane_z=0.0, noise_std_m=0.002, seed=7)
        pts = unproject_depth_to_points(depth, cam, stride=4)
        res = fit_table_plane_ransac(pts, iterations=200, threshold_m=0.012, seed=7)

        self.assertGreater(res.inlier_ratio, 0.95)
        self.assertLess(res.rmse_m, 0.005)
        # Transformed inliers should lie flush at z = 0
        R, t = res.T_world_from_cam[:3, :3], res.T_world_from_cam[:3, 3]
        pts_w = pts @ R.T + t[None, :]
        self.assertLess(float(np.std(pts_w[:, 2])), 0.005)

    def test_dro_recovers_asymmetric_yaw(self) -> None:
        mesh = make_lint_roller_mesh("roller").canonicalize()
        true_yaw = 42.0
        cam = CameraModel(width=96, height=96, fov_y_deg=40.0, eye=[0.0, -0.45, 0.35], target=[0.0, 0.0, 0.03])
        gt_mesh = rotate_mesh_z(mesh, true_yaw)
        gt_rgb, gt_mask, _ = render_mesh_software(gt_mesh, cam, bg_color=(0.0, 0.0, 0.0))

        opt = optimize_object_rotation(
            mesh,
            target_mask=gt_mask,
            target_rgb=gt_rgb,
            elevation_deg=cam.elevation_deg,
            initial_yaw_deg=145.0,
            coarse_steps=24,
            fine_maxiter=20,
            render_size=64,
        )
        self.assertLess(opt.final_loss, opt.initial_loss)
        self.assertGreater(opt.final_iou, 0.80)

    def test_collision_solver_and_support_hierarchy(self) -> None:
        table = TableGeometry(shape="round", width_m=0.70, depth_m=0.70, surface_z=0.0)
        cam = CameraModel()
        objs = [
            ObjectInstance(
                instance_id="plate", name="Plate", category="plate", mesh_path="assets/plate.glb",
                pose=ObjectPose(position_m=[-0.10, 0.05, 0.0], yaw_deg=0.0),
                canonical_extents_m=[0.24, 0.24, 0.03], is_container=True, interior_z_offset_m=0.012,
            ),
            ObjectInstance(
                instance_id="apple_a", name="Apple A", category="apple", mesh_path="assets/apple_a.glb",
                pose=ObjectPose(position_m=[-0.10, 0.06, 0.0], yaw_deg=0.0),
                canonical_extents_m=[0.08, 0.08, 0.075], support_parent="plate",
            ),
            ObjectInstance(
                instance_id="apple_b", name="Apple B", category="apple", mesh_path="assets/apple_b.glb",
                pose=ObjectPose(position_m=[-0.09, 0.06, 0.0], yaw_deg=0.0),  # deliberately colliding with apple_a
                canonical_extents_m=[0.08, 0.08, 0.075], support_parent="plate",
            ),
            ObjectInstance(
                instance_id="box_a", name="Box A", category="box", mesh_path="assets/box_a.glb",
                pose=ObjectPose(position_m=[0.12, 0.0, 0.015], yaw_deg=0.0),  # floating & colliding with box_b
                canonical_extents_m=[0.12, 0.12, 0.10],
            ),
            ObjectInstance(
                instance_id="box_b", name="Box B", category="box", mesh_path="assets/box_b.glb",
                pose=ObjectPose(position_m=[0.14, 0.01, 0.0], yaw_deg=0.0),
                canonical_extents_m=[0.12, 0.12, 0.10],
            ),
        ]
        layout = SceneLayout(scene_id="unit_test", source_image="", camera=cam, table=table, objects=objs)
        col_before, _ = audit_scene_collisions(layout.objects)
        self.assertGreaterEqual(col_before, 2)

        solved, report = solve_collision_free_layout(layout, collision_margin_m=0.006, iterations=80)
        self.assertEqual(report.collisions_after, 0)
        phys = validate_physics_analytical(solved)
        self.assertEqual(phys.collision_pairs, 0)
        self.assertAlmostEqual(phys.stability_rate, 1.0)

    def test_scene_assembly_urdf_mjcf_and_chamfer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "assembled"
            cam = CameraModel()
            table = TableGeometry()
            mesh_a = build_parametric_asset("mug", (0.08, 0.08, 0.11), (0.3, 0.5, 0.8), "mug_1")
            obj = ObjectInstance(
                instance_id="mug_1", name="Mug", category="mug", mesh_path="assets/mug_1.glb",
                pose=ObjectPose(position_m=[0.05, 0.05, 0.0], yaw_deg=25.0),
                canonical_extents_m=[0.08, 0.08, 0.11], color_rgb=[0.3, 0.5, 0.8],
            )
            layout = SceneLayout(scene_id="asm_test", source_image="", camera=cam, table=table, objects=[obj])
            paths = assemble_and_export_scene(layout, {"mug_1": mesh_a}, out_dir)

            self.assertTrue(paths["assembled_glb"].exists())
            self.assertTrue(paths["mjcf"].exists())
            # Verify URDF & MJCF are strictly valid XML
            ET.fromstring((paths["sim_dir"] / "table.urdf").read_text(encoding="utf-8"))
            ET.fromstring((paths["sim_dir"] / "mug_1.urdf").read_text(encoding="utf-8"))
            ET.fromstring(paths["mjcf"].read_text(encoding="utf-8"))

            # Chamfer self-distance should be tiny, F-score near 1.0
            cf = compute_chamfer_and_fscore(mesh_a, mesh_a, n_samples=500, threshold_m=0.015)
            self.assertLess(cf["chamfer_mm"], 6.0)
            self.assertGreater(cf["fscore"], 0.95)
            self.assertAlmostEqual(compute_mask_iou(np.ones((8, 8)), np.ones((8, 8))), 1.0)

    def test_colab_notebooks_are_valid_json(self) -> None:
        for nb_name in ("01_TabletopGen_OpenSource_Colab.ipynb", "02_ShapeR_MultiView_Colab.ipynb"):
            nb_path = LAB_ROOT / "colab" / nb_name
            self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 5)

    def test_multipart_pbr_glb_and_renderer(self) -> None:
        import struct

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            table = make_table_mesh(TableGeometry(shape="oval", width_m=0.92, depth_m=0.48, pedestal_style="shelf_oval"))
            self.assertGreaterEqual(len(table.iter_primitives()), 4)

            jug_raw = build_parametric_asset("water_bottle", (0.14, 0.14, 0.22), (0.25, 0.22, 0.20), "02_dark_water_bottle")
            jug_pbr, mat_desc = enhance_object_pbr(jug_raw, "02_dark_water_bottle", "Smoked jug", "water bottle", "real_image_4")
            self.assertIn("Glass", mat_desc)
            self.assertGreaterEqual(len(jug_pbr.iter_primitives()), 2)

            out_glb = tdir / "pbr_scene.glb"
            save_scene_glb([("table", table), ("02_dark_water_bottle", jug_pbr)], out_glb)
            raw = out_glb.read_bytes()
            jlen, _ = struct.unpack_from("<II", raw, 12)
            gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
            self.assertGreaterEqual(len(gltf["materials"]), 3)
            self.assertGreaterEqual(len(gltf.get("textures", [])), 1)
            self.assertIn("KHR_materials_transmission", gltf.get("extensionsUsed", []))
            self.assertIn("KHR_materials_clearcoat", gltf.get("extensionsUsed", []))

            cam = CameraModel(width=160, height=120, fov_y_deg=45.0, eye=[0.0, -0.9, 0.7], target=[0.0, 0.0, 0.05])
            rgb, alpha, _ = render_scene_pbr(table, [jug_pbr], cam, ssaa=1)
            self.assertEqual(rgb.shape, (120, 160, 3))
            self.assertGreater(float(alpha.mean()), 0.15)

    def test_neural_uv_glb_roundtrip_and_hybrid_pbr(self) -> None:
        """Verify embedded Hunyuan3D-2 Paint textures survive load_glb, debris cleanup & hybrid PBR."""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Construct a UV-seam-split mesh (make_beveled_box has 6 separate UV faces meeting at seams!)
            fan_mesh = make_beveled_box((0.21, 0.032, 0.026), bevel=0.003, subdiv=2, name="07_wooden_folding_fan")
            n_main_faces = len(fan_mesh.faces)
            # Synthetic 64x64 neural albedo texture with recognizable pattern
            tex = np.zeros((64, 64, 3), dtype=np.uint8)
            tex[:, :, 0] = 128
            tex[:, :, 1] = 74
            tex[:, :, 2] = 44
            tex[16:48, 16:48, :] = [210, 165, 95]
            fan_mesh.material = PBRMaterial(
                name="HunyuanPaintDemo",
                base_color_factor=(1.0, 1.0, 1.0, 1.0),
                metallic_factor=0.0,
                roughness_factor=0.5,
                use_vertex_colors=False,
                base_color_texture=tex,
            )

            # Attach a tiny spatially detached floating speck far away; welded debris filter must remove ONLY the speck
            speck = translate_mesh(make_box((0.004, 0.004, 0.004)), 0.35, 0.0, 0.25)
            speck.uvs = np.zeros((len(speck.vertices), 2), dtype=np.float32)
            with_speck = merge_meshes([fan_mesh, speck], name="fan_with_speck")
            with_speck.material = fan_mesh.material.copy()
            cleaned = remove_floating_debris(with_speck, min_ratio=0.05)
            self.assertEqual(len(cleaned.faces), n_main_faces)
            self.assertIsNotNone(cleaned.uvs)
            self.assertIsNotNone(cleaned.material)
            self.assertIsNotNone(cleaned.material.base_color_texture)

            # Roundtrip through GLB -> load_glb() must decode embedded PNG texture & UVs intact
            glb_path = tdir / "painted_fan.glb"
            save_glb(cleaned, glb_path)
            reloaded = load_glb(glb_path)
            self.assertIsNotNone(reloaded.uvs)
            self.assertIsNotNone(reloaded.material)
            self.assertIsNotNone(reloaded.material.base_color_texture)
            self.assertEqual(reloaded.material.base_color_texture.shape, (64, 64, 3))
            self.assertEqual(int(reloaded.material.base_color_texture[32, 32, 0]), 210)

            # Hybrid PBR enhancement keeps neural UV texture & overlays physical response
            enh_fan, desc_fan = enhance_object_pbr(
                reloaded, "07_wooden_folding_fan", "Wooden Folding Fan", "wooden folding fan", "real_image_3"
            )
            self.assertIn("Hunyuan3D Paint", desc_fan)
            self.assertIsNotNone(enh_fan.material)
            self.assertIsNotNone(enh_fan.material.base_color_texture)
            self.assertGreater(enh_fan.material.clearcoat_factor, 0.25)

            # Multi-part physical overlay on neural-textured water jug keeps neural texture + adds transmission
            enh_jug, desc_jug = enhance_object_pbr(
                reloaded, "02_dark_water_bottle", "Smoked Water Jug", "water bottle", "real_image_4"
            )
            self.assertIn("Transmission", desc_jug)
            prims = enh_jug.iter_primitives()
            self.assertGreaterEqual(len(prims), 2)
            self.assertTrue(any(p.material.transmission_factor > 0.5 for p in prims))
            self.assertTrue(all(p.material.base_color_texture is not None for p in prims))


if __name__ == "__main__":
    unittest.main(verbosity=2)
