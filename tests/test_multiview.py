"""Exercise camera registration, repeated-object association, and the actual scene export."""

import json
from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mesh_io import make_box, save_glb, load_glb, PBRMaterial
from src.multiview import (
    Observation,
    RegisteredView,
    fit_mesh_pose,
    refine_mesh_dimensions,
    register_camera,
    register_views,
)
from src.run_pipeline import run_colab_assets_pipeline
from src.scene_schema import CameraModel, TableGeometry, rotation_matrix_euler_xyz


class MultiviewTests(unittest.TestCase):
    def test_registration_and_scene_export(self):
        table = TableGeometry(shape="rect", width_m=1.20, depth_m=.72, pedestal_style="four_legs")
        world_corners = np.array([[-.60, -.36, 0], [.60, -.36, 0], [.60, .36, 0], [-.60, .36, 0]])
        mesh = make_box([.20, .13, .16]).canonicalize()
        mesh.uvs = np.zeros((len(mesh.vertices), 2), dtype=np.float32)
        mesh.material = PBRMaterial(base_color_texture=np.full((16, 16, 3), 128, dtype=np.uint8))
        cameras = [
            CameraModel(384, 288, 46, [0., -1.45, 1.01], [0., 0., .08]),
            CameraModel(384, 288, 46, [1.05, -.90, 1.03], [0., 0., .08]),
            CameraModel(384, 288, 46, [-.85, .95, 1.02], [0., 0., .08]),
        ]
        expected = {"left": ([-.32, -.04, 0.], 1.13, 23.), "right": ([.33, .08, 0.], .85, 75.)}
        vertices = {}
        for name, (pos, scale, angle) in expected.items():
            vertices[name] = mesh.vertices @ rotation_matrix_euler_xyz(0, 0, angle).T * scale + pos

        with TemporaryDirectory() as directory:
            stage = Path(directory) / "stage"
            stage.mkdir()
            save_glb(mesh, stage / "box.glb")
            views = []
            reference_objects = []
            for index, camera in enumerate(cameras):
                size = (camera.width, camera.height)
                photo = Image.new("RGB", size, "#d2d6d9")
                ordered = ["left", "right"] if index != 1 else ["right", "left"]
                if index == 2:
                    ordered.remove("right")
                objects = []
                for order, name in enumerate(ordered):
                    oid = name if index == 0 else f"view{index}_object{order}"
                    uv, _ = camera.project_points(vertices[name])
                    boundary = uv[ConvexHull(uv).vertices]
                    polygon = [tuple(pair) for pair in boundary]
                    mask = Image.new("L", size)
                    ImageDraw.Draw(mask).polygon(polygon, fill=255)
                    mask_name = f"{oid}.png"
                    mask.save(stage / mask_name)
                    ImageDraw.Draw(photo).polygon(polygon, fill="#3c81ab")
                    objects.append({"id": oid, "name": "Blue box", "category": "blue box",
                                    "mask_file": mask_name, "mesh_file": "box.glb"})
                image = f"photo_{index}.png"
                photo.save(stage / image)
                corners = (camera.project_points(world_corners)[0] / size).tolist()
                restored, error = register_camera(corners, *size, camera.fov_y_deg, table)
                np.testing.assert_allclose(restored.eye, camera.eye, atol=1e-6)
                self.assertLess(error, 1e-5)
                inferred, inferred_error = register_camera(corners, *size, None, table)
                self.assertAlmostEqual(inferred.fov_y_deg, camera.fov_y_deg, delta=.01)
                self.assertLess(inferred_error, .01)
                views.append({"image": image, "table_corners": corners, "fov_y_deg": camera.fov_y_deg,
                              "objects": objects})
                if index == 0:
                    reference_objects = objects

            manifest = {"scene_id": "synthetic_desk", "source_image": views[0]["image"],
                        "camera": {"width": 384, "height": 288}, "table": asdict(table),
                        "objects": reference_objects, "multiview": views}
            registered, tracks = register_views(stage, manifest, table)
            self.assertEqual([i for i, _ in tracks["left"]], [0, 1, 2])
            self.assertEqual([i for i, _ in tracks["right"]], [0, 1])
            for name, (pos, expected_scale, angle) in expected.items():
                fitted_pos, scale, yaw, used = fit_mesh_pose(mesh.vertices, registered, tracks[name], table, .8, 0.)
                np.testing.assert_allclose(fitted_pos, pos, atol=.035)
                self.assertAlmostEqual(scale, expected_scale, delta=.17)
                self.assertLess(abs((yaw - angle + 90) % 180 - 90), 18)
                self.assertEqual(len(used), len(tracks[name]))

            (stage / "stage_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            out = Path(directory) / "output"
            metrics = run_colab_assets_pipeline(stage, out, Path(directory), render_turntable=False)
            self.assertEqual(metrics["registered_views"], 3)
            self.assertEqual(metrics["multiview_objects"], 2)
            self.assertEqual(metrics["pipeline_mode"], "colab_multiview")
            self.assertTrue((out / "scene_assembled.glb").is_file())
            self.assertTrue((out / "reference_photo.png").is_file())
            self.assertTrue((out / "simulation" / "scene_mujoco.xml").is_file())
            layout = json.loads((out / "scene_layout.json").read_text(encoding="utf-8"))
            for obj in layout["objects"]:
                np.testing.assert_allclose(obj["pose"]["position_m"], expected[obj["instance_id"]][0], atol=.035)
            painted = load_glb(out / "assets" / "left.glb")
            self.assertIsNotNone(painted.material.base_color_texture)
            self.assertIsNotNone(painted.uvs)
            report = json.loads((out / "multiview_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["objects"]["left"]["fitted_views"], [1, 2, 3])
            self.assertEqual(report["objects"]["right"]["fitted_views"], [1, 2])

    def test_refine_dimensions_from_whole_table_views(self):
        mesh = make_box([.34, .24, .27]).canonicalize()
        position = np.array([.10, .04, 0.])
        yaw = 15.
        expected = np.array([1.1, .54, .96])
        rotation = rotation_matrix_euler_xyz(0, 0, yaw)
        world = (mesh.vertices * expected) @ rotation.T + position
        views, track = [], []
        for index, eye in enumerate(([0., -1.4, .9], [1.25, -.36, .82], [-1.15, .45, 1.0])):
            camera = CameraModel(640, 480, 45., eye, [0., 0., .1])
            pixels, _ = camera.project_points(world)
            bounds = np.r_[pixels.min(axis=0), pixels.max(axis=0)]
            observation = Observation("monitor", bounds, position)
            views.append(RegisteredView(camera, {"monitor": observation}, 0.))
            track.append((index, observation))
        refined = refine_mesh_dimensions(mesh.vertices, views, track, position, 1., yaw)
        self.assertIsNotNone(refined)
        self.assertLess(abs(refined[1] - expected[1]), .08)
        self.assertLess(np.linalg.norm(refined - expected), .12)
        self.assertIsNone(refine_mesh_dimensions(mesh.vertices, views, track[:2], position, 1., yaw))
        repeated = [views[0]] * 3
        self.assertIsNone(refine_mesh_dimensions(mesh.vertices, repeated, track, position, 1., yaw))
        identity = (mesh.vertices @ rotation.T) + position
        accurate_track = []
        for i, view in enumerate(views):
            uv, _ = view.camera.project_points(identity)
            accurate_track.append((i, Observation("monitor", np.r_[uv.min(axis=0), uv.max(axis=0)], position)))
        self.assertIsNone(refine_mesh_dimensions(mesh.vertices, views, accurate_track, position, 1., yaw))

    def test_invalid_corners_and_single_observation(self):
        table = TableGeometry(shape="rect")
        with self.assertRaisesRegex(ValueError, "convex"):
            register_camera([[.2, .2], [.8, .8], [.2, .8], [.8, .2]], 640, 480, 45, table)
        self.assertIsNone(fit_mesh_pose(np.zeros((2, 3)), [], [], table, 1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
