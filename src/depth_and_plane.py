"""Depth backprojection, RANSAC tabletop plane estimation, and 3D footprint lifting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .scene_schema import CameraModel


@dataclass
class PlaneFitResult:
    """Estimated tabletop plane in camera coordinates: n^T p + d = 0."""

    normal: np.ndarray  # (3,) unit normal pointing upward / toward camera
    offset_d: float
    centroid: np.ndarray  # (3,) centroid of inliers in camera space
    inlier_ratio: float
    rmse_m: float
    T_world_from_cam: np.ndarray  # (4, 4) maps cam coords -> Z-up table coords (z=0 on table)


def unproject_depth_to_points(
    depth_m: np.ndarray,
    camera: CameraModel,
    mask: Optional[np.ndarray] = None,
    stride: int = 2,
) -> np.ndarray:
    """Backproject a (H, W) metric depth map to (N, 3) 3D points in camera coordinates."""
    H, W = depth_m.shape
    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    grid_x, grid_y = np.meshgrid(xs, ys)
    z = depth_m[grid_y, grid_x].astype(np.float64)

    valid = np.isfinite(z) & (z > 0.05) & (z < 20.0)
    if mask is not None:
        valid &= mask[grid_y, grid_x] > 0.5

    u = grid_x[valid].astype(np.float64)
    v = grid_y[valid].astype(np.float64)
    zv = z[valid]

    # Scale intrinsics if depth resolution differs from camera resolution
    sx = W / max(camera.width, 1)
    sy = H / max(camera.height, 1)
    fx = camera.fx * sx
    fy = camera.fy * sy
    cx = camera.cx * sx
    cy = camera.cy * sy

    x = (u - cx) * zv / fx
    y = (v - cy) * zv / fy
    return np.stack([x, y, zv], axis=-1)


def fit_table_plane_ransac(
    points_cam: np.ndarray,
    iterations: int = 400,
    threshold_m: float = 0.015,
    seed: int = 42,
) -> PlaneFitResult:
    """Fit dominant planar surface via RANSAC + SVD least-squares refinement.

    Builds an orthonormal canonical tabletop coordinate frame where:
    - origin is the tabletop inlier centroid,
    - +Z is the tabletop upward normal (facing camera),
    - +X is aligned with the camera right direction projected onto the table plane,
    - +Y = Z x X points into the tabletop (away from camera).
    """
    pts = np.asarray(points_cam, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("Need at least 3 3D points to fit a tabletop plane.")

    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    best_inliers = np.zeros(n_pts, dtype=bool)
    best_count = -1

    for _ in range(iterations):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = np.linalg.norm(normal)
        if norm_len < 1e-8:
            continue
        normal /= norm_len
        d = -float(np.dot(normal, p0))
        dist = np.abs(pts @ normal + d)
        inliers = dist < threshold_m
        cnt = int(np.sum(inliers))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    inlier_pts = pts[best_inliers] if best_count >= 3 else pts
    centroid = inlier_pts.mean(axis=0)
    centered = inlier_pts - centroid[None, :]
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    normal /= np.linalg.norm(normal) + 1e-12

    # Ensure normal faces the camera origin (0, 0, 0) in camera space
    if np.dot(normal, -centroid) < 0.0:
        normal = -normal

    offset_d = -float(np.dot(normal, centroid))
    residuals = np.abs(inlier_pts @ normal + offset_d)
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    inlier_ratio = float(len(inlier_pts)) / float(n_pts)

    # Construct canonical tabletop frame (Z-up, table surface at z = 0)
    z_axis = normal
    cam_right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = cam_right - np.dot(cam_right, z_axis) * z_axis
    if np.linalg.norm(x_axis) < 1e-6:
        cam_alt = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_axis = cam_alt - np.dot(cam_alt, z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis) + 1e-12

    R_wc = np.stack([x_axis, y_axis, z_axis], axis=0)
    t_wc = -R_wc @ centroid
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = R_wc
    T_wc[:3, 3] = t_wc

    return PlaneFitResult(
        normal=normal,
        offset_d=offset_d,
        centroid=centroid,
        inlier_ratio=inlier_ratio,
        rmse_m=rmse,
        T_world_from_cam=T_wc,
    )


def synthesize_table_plane_depth(
    camera: CameraModel,
    plane_z: float = 0.0,
    noise_std_m: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Compute exact perspective depth of the horizontal tabletop plane z = plane_z."""
    H, W = camera.height, camera.width
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    R_cw, _ = camera.look_at_extrinsics()
    R_wc = R_cw.T
    eye = np.asarray(camera.eye, dtype=np.float64)

    dx_c = (xs - camera.cx) / camera.fx
    dy_c = (ys - camera.cy) / camera.fy
    dz_c = np.ones_like(dx_c)

    # World Z component of unnormalized camera ray d_w = R_wc @ [dx_c, dy_c, 1]
    dir_z_w = R_wc[2, 0] * dx_c + R_wc[2, 1] * dy_c + R_wc[2, 2] * dz_c
    # Since camera +Z depth z_c satisfies p_w = eye + z_c * d_w, z_c = (plane_z - eye_z) / dir_z_w
    valid = dir_z_w < -1e-5
    depth = np.full((H, W), np.nan, dtype=np.float32)
    depth[valid] = ((plane_z - eye[2]) / dir_z_w[valid]).astype(np.float32)

    if noise_std_m > 0.0:
        rng = np.random.default_rng(seed)
        depth[valid] += rng.normal(0.0, noise_std_m, size=int(valid.sum())).astype(np.float32)
    return depth


def lift_object_footprint_from_mask(
    mask: np.ndarray,
    camera: CameraModel,
    depth_m: Optional[np.ndarray] = None,
    T_world_from_cam: Optional[np.ndarray] = None,
    support_z: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate initial 3D base position (x, y, z) and metric (dx, dy, dz) from a 2D mask.

    When metric depth and tabletop transform are provided (e.g. from Depth Anything V2 on Colab),
    lifts mask pixels directly into 3D tabletop space; otherwise backprojects bottom-contact pixel
    and bounding-box rays onto the horizontal support plane z = support_z.
    """
    H, W = mask.shape
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return np.array([0.0, 0.0, support_z]), np.array([0.1, 0.1, 0.1])

    if depth_m is not None and T_world_from_cam is not None:
        pts_c = unproject_depth_to_points(depth_m, camera, mask=mask, stride=2)
        if len(pts_c) >= 12:
            R = T_world_from_cam[:3, :3]
            t = T_world_from_cam[:3, 3]
            pts_w = pts_c @ R.T + t[None, :]
            # Robust percentiles reject mask-edge depth bleed onto background
            lo = np.percentile(pts_w, 8, axis=0)
            hi = np.percentile(pts_w, 92, axis=0)
            cx = float(0.5 * (lo[0] + hi[0]))
            cy = float(0.5 * (lo[1] + hi[1]))
            ext = np.maximum(hi - lo, np.array([0.03, 0.03, 0.02]))
            return np.array([cx, cy, support_z], dtype=np.float64), ext

    # Fallback projective contact lifting onto plane z = support_z
    scale_u = camera.width / max(W, 1)
    scale_v = camera.height / max(H, 1)
    u_min, u_max = float(xs.min()) * scale_u, float(xs.max()) * scale_u
    v_min, v_max = float(ys.min()) * scale_v, float(ys.max()) * scale_v
    u_mid = 0.5 * (u_min + u_max)
    # Bottom-contact point sits around the 90th percentile of v (lower image edge)
    v_contact = float(np.percentile(ys, 90)) * scale_v

    p_contact = camera.ray_intersect_z_plane(u_mid, v_contact, plane_z=support_z)
    p_left = camera.ray_intersect_z_plane(u_min, v_contact, plane_z=support_z)
    p_right = camera.ray_intersect_z_plane(u_max, v_contact, plane_z=support_z)
    if p_contact is None:
        return np.array([0.0, 0.0, support_z]), np.array([0.1, 0.1, 0.1])

    width_m = float(np.linalg.norm(p_right - p_left)) if (p_left is not None and p_right is not None) else 0.10
    width_m = max(0.035, min(width_m, 0.65))
    # Estimate height from vertical pixel span & distance to camera
    dist = float(np.linalg.norm(p_contact - np.asarray(camera.eye, dtype=np.float64)))
    elev = math.radians(max(12.0, min(75.0, abs(camera.elevation_deg))))
    height_px = max(8.0, v_max - v_min)
    height_m = (height_px * dist / camera.fy) / max(math.cos(elev), 0.35)
    height_m = max(0.02, min(height_m * 0.72, 0.55))

    return (
        np.array([p_contact[0], p_contact[1], support_z], dtype=np.float64),
        np.array([width_m, width_m * 0.85, height_m], dtype=np.float64),
    )
