"""Estimate the visible support region and its footprint from a segmented image."""

from __future__ import annotations

import cv2
import numpy as np

from .depth_and_plane import fit_table_plane_ransac, unproject_depth_to_points
from .scene_schema import CameraModel


def support_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    return contour if len(contour) >= 5 and cv2.contourArea(contour) >= 0.004 * mask.size else None


def choose_support(candidates, object_masks, image_shape):
    """Favor a surface underneath several objects over a mask of an object on it."""
    if not candidates:
        return np.zeros(image_shape, dtype=bool), None
    if not object_masks:
        return candidates[0]

    foreground = np.logical_or.reduce(object_masks)

    def score(candidate):
        mask, _ = candidate
        contour = support_contour(mask)
        hull = cv2.convexHull(contour)
        footprint = np.zeros(image_shape, dtype=np.uint8)
        cv2.fillConvexPoly(footprint, hull, 1)
        foot_area = int(footprint.sum())
        underlying = sum(
            min(1.0, np.count_nonzero(footprint & obj) / max(1, obj.sum()) / 0.55)
            for obj in object_masks
        )
        overlap = sum(np.count_nonzero(mask & obj) / max(1, obj.sum()) for obj in object_masks)
        exposed = np.count_nonzero(mask & ~foreground) / max(1, foot_area)
        return underlying + 1.3 * exposed - 0.6 * overlap

    return max(candidates, key=score)


def _fit_footprint(points: np.ndarray) -> tuple[str, float]:
    points = points.reshape(-1, 1, 2).astype(np.float32)
    hull = cv2.convexHull(points)
    area = cv2.contourArea(hull)
    if area <= 0 or len(hull) < 5:
        return ("rect" if len(hull) == 4 and area > 0 else "unknown"), 1.0
    perimeter = cv2.arcLength(hull, True)
    polygon = cv2.approxPolyDP(hull, 0.022 * perimeter, True)
    if len(polygon) == 4 and cv2.contourArea(polygon) / area >= 0.90:
        return "rect", 1.0

    (_, _), (width, height), _ = cv2.fitEllipse(hull)
    ratio = min(width, height) / max(width, height, 1e-6)
    ellipse_area = np.pi * width * height / 4
    if 0.78 <= area / max(ellipse_area, 1e-6) <= 1.17:
        return "rounded", ratio
    return "unknown", ratio


def describe_support(
    mask: np.ndarray, depth: np.ndarray, camera: CameraModel, object_mask: np.ndarray
) -> tuple[dict, np.ndarray]:
    """Describe the image footprint and use depth to estimate its position and dimensions."""
    contour = support_contour(mask)
    if contour is None:
        return {"shape": "unknown", "reason": "no_support_region"}, np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    x, y, width, height = cv2.boundingRect(contour)
    moments = cv2.moments(contour)
    center = [moments["m10"] / moments["m00"] / w, moments["m01"] / moments["m00"] / h]
    shape, _ = _fit_footprint(contour[:, 0])
    border = x <= 2 or y <= 2 or x + width >= w - 2 or y + height >= h - 2
    result = {
        "shape": shape if not border else "unknown",
        "bbox_2d_norm": [x / w, y / h, (x + width) / w, (y + height) / h],
        "center_2d_norm": center,
        "touches_image_border": border,
    }

    visible = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(visible, [contour], -1, 1, thickness=cv2.FILLED)
    visible = cv2.erode(visible, np.ones((7, 7), np.uint8)).astype(bool) & ~object_mask
    points = unproject_depth_to_points(depth, camera, mask=visible, stride=8)
    if len(points) < 50:
        return result, visible
    plane = fit_table_plane_ransac(points)
    result["plane_inlier_ratio"] = round(plane.inlier_ratio, 3)
    if plane.inlier_ratio < 0.40:
        return result, visible

    u, v = contour[:, 0].T
    rays = np.column_stack(((u - camera.cx) / camera.fx, (v - camera.cy) / camera.fy, np.ones(len(u))))
    denom = rays @ plane.normal
    if np.any(np.abs(denom) < 1e-5):
        return result, visible
    distances = -plane.offset_d / denom
    if np.min(distances) <= 0:
        return result, visible
    transform = plane.T_world_from_cam
    flat = ((rays * distances[:, None]) @ transform[:3, :3].T + transform[:3, 3])[:, :2]
    lower, upper = flat.min(axis=0), flat.max(axis=0)
    bounds = upper - lower
    if not (np.all(bounds >= 0.08) and np.all(bounds <= 4)):
        return result, visible
    if not border:
        flat_shape, ratio = _fit_footprint(flat)
        if flat_shape == "rounded":
            result["shape"] = "round" if ratio >= .86 else "oval"
        elif flat_shape == "rect":
            result["shape"] = "rect"
        result["size_m_estimate"] = bounds.round(4).tolist()
    result["plane_rmse_mm"] = round(plane.rmse_m * 1000, 2)
    # Center the generated tabletop on the visible footprint rather than the unoccluded depth samples.
    center_surface = np.r_[(lower + upper) / 2, 0.]
    center_camera = (center_surface - transform[:3, 3]) @ transform[:3, :3]
    transform = transform.copy()
    transform[:3, 3] -= center_surface
    result["center_camera_m_estimate"] = center_camera.round(4).tolist()
    if not border:
        result["world_from_camera"] = transform.tolist()
    return result, visible



def project_support_outline(mask: np.ndarray, camera: CameraModel) -> list[list[float]]:
    """Lift a visible convex support boundary onto the reviewed metric plane."""
    contour = support_contour(mask)
    if contour is None:
        raise ValueError("No usable support contour was detected.")
    hull = cv2.convexHull(contour)
    simplified = cv2.approxPolyDP(hull, .003 * cv2.arcLength(hull, True), True)
    positions = [
        camera.ray_intersect_z_plane(float(u), float(v)) for u, v in simplified[:, 0]
    ]
    if any(position is None for position in positions):
        raise ValueError("The support boundary extends beyond the calibrated plane.")
    return np.asarray(positions)[:, :2].round(6).tolist()
