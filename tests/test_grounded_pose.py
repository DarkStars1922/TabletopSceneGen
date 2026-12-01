"""Regression coverage for a model that rests on one edge instead of its full base."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.grounded_pose import fit_grounded_pose
from src.mesh_io import make_box
from src.scene_schema import CameraModel, TableGeometry, rotation_matrix_euler_xyz


class GroundedPoseTests(unittest.TestCase):
    def test_tilt_is_constrained_by_multiple_views_and_contact(self):
        mesh = make_box([.16, .12, .05]).canonicalize()
        table = TableGeometry(shape="rect", width_m=.5, depth_m=.4)
        cameras = [
            CameraModel(320, 240, 45., [0., -.6, .4], [0., 0., .02]),
            CameraModel(320, 240, 45., [.5, .1, .3], [0., 0., .02]),
            CameraModel(320, 240, 45., [-.4, .25, .4], [0., 0., .02]),
        ]
        masks = []
        for camera in cameras:
            pixels, _ = camera.project_points(mesh.vertices)
            mask = np.zeros((camera.height, camera.width), np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(pixels).astype(np.int32)), 1)
            masks.append(mask)
        bad = mesh.copy()
        bad.vertices = bad.vertices @ rotation_matrix_euler_xyz(30, 0, 0).T
        bad = bad.canonicalize()
        fitted, position, report = fit_grounded_pose(
            bad, cameras, masks, table, [0., 0., 0.], 0., broad_contact=True,
        )
        self.assertGreater(np.mean(report["after"]["iou_per_view"]),
                           np.mean(report["before"]["iou_per_view"]) + .10)
        self.assertGreater(min(report["after"]["contact_extent_fraction_xy"]), .38)
        self.assertAlmostEqual(fitted.vertices[:, 2].min() + position[2], table.surface_z, places=6)
        self.assertEqual(len(fitted.vertices), len(bad.vertices))
        self.assertEqual(report["views_used"], 3)


if __name__ == "__main__":
    unittest.main()

