"""Register views of a rectangular tabletop and fit shared object poses to their silhouettes."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment, least_squares
from scipy.spatial.distance import cdist

from .scene_schema import CameraModel, TableGeometry


@dataclass
class Observation:
    category: str
    bounds: np.ndarray
    contact: np.ndarray


@dataclass
class RegisteredView:
    camera: CameraModel
    observations: dict[str, Observation]
    reprojection_error_px: float


def _table_corners(table: TableGeometry) -> np.ndarray:
    x, y = table.width_m / 2, table.depth_m / 2
    return np.array([[-x, -y, table.surface_z], [x, -y, table.surface_z],
                     [x, y, table.surface_z], [-x, y, table.surface_z]], dtype=float)


def register_camera(
    corners: list[list[float]], width: int, height: int, fov_y_deg: float | None, table: TableGeometry
) -> tuple[CameraModel, float]:
    """Solve the camera pose from four normalized image points at labeled physical table corners."""
    import cv2

    dimensions = np.array([table.width_m, table.depth_m])
    if table.shape != "rect" or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError("Multiview registration requires a rectangular tabletop with positive width and depth.")
    if fov_y_deg is not None and not 10 < fov_y_deg < 130:
        raise ValueError("fov_y_deg must be between 10 and 130 degrees.")
    image_corners = np.array(corners, dtype=float)
    if (image_corners.shape != (4, 2) or not np.isfinite(image_corners).all()
            or np.any((image_corners < 0) | (image_corners > 1))):
        raise ValueError("Provide four tabletop corners as normalized [x, y] coordinates within the photo.")
    image_corners *= [width, height]
    contour = image_corners.astype(np.float32)
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour) < width * height * 0.005:
        raise ValueError("The four tabletop corners must form a visible, convex quadrilateral in physical order.")

    world_corners = _table_corners(table)
    return register_support_camera(corners, _table_corners(table)[:, :2], width, height, fov_y_deg, table.surface_z)


def register_support_camera(points, positions_m, width, height, fov_y_deg, surface_z=0.0, *, point_ids=None):
    """Fit a camera from reviewed corresponding image and metric support-plane points."""
    import cv2

    image_points = np.asarray(points, dtype=float)
    xy = np.asarray(positions_m, dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 4 or image_points.shape != xy.shape
            or not np.isfinite(xy).all() or not np.isfinite(image_points).all()
            or np.any((image_points < 0) | (image_points > 1))):
        raise ValueError("Provide at least four matching image points and measured XY positions.")
    if fov_y_deg is not None and not 10 < fov_y_deg < 130:
        raise ValueError("fov_y_deg must be between 10 and 130 degrees.")
    image_points = image_points * [width, height]
    for coords, min_area in ((image_points, width * height * 0.002), (xy, 0.0001)):
        hull = cv2.convexHull(coords.astype(np.float32))
        if len(np.unique(coords, axis=0)) != len(coords) or cv2.contourArea(hull) < min_area:
            raise ValueError("Use distinct points spread across the support surface.")
    world_points = np.column_stack((xy, np.full(len(xy), surface_z)))
    if fov_y_deg is None:
        # A rectangle's homography columns describe orthogonal axes with the same metric scale.
        centered = (image_points - [width / 2, height / 2]) / height
        homography = cv2.findHomography(world_points[:, :2], centered)[0]
        if homography is None:
            raise ValueError("The selected points do not define a stable plane.")
        a, b = homography[:, :2].T
        constant = np.array([a[:2] @ b[:2], a[:2] @ a[:2] - b[:2] @ b[:2]])
        coefficient = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
        norm = float(coefficient @ coefficient)
        # Nearly front-on images may lack enough perspective to infer the focal length.
        fov_y_deg = 45.0
        if norm > 1e-6:
            focal_squared = float(-(coefficient @ constant) / norm)
            if focal_squared > 0:
                inferred = math.degrees(2 * math.atan(0.5 / math.sqrt(focal_squared)))
                if 20 <= inferred <= 95:
                    fov_y_deg = inferred
    camera = CameraModel(width=width, height=height, fov_y_deg=fov_y_deg)
    _, rotations, translations, _ = cv2.solvePnPGeneric(
        world_points, image_points, camera.intrinsics, None, flags=cv2.SOLVEPNP_IPPE
    )
    candidates = []
    for rotation_vector, translation in zip(rotations, translations):
        rotation_vector, translation = cv2.solvePnPRefineLM(
            world_points, image_points, camera.intrinsics, None, rotation_vector, translation
        )
        rotation = cv2.Rodrigues(rotation_vector)[0]
        eye = -rotation.T @ translation.ravel()
        forward = rotation[2]
        table_center = np.array([0., 0., surface_z])
        distance = max(.1, float((table_center - eye) @ forward))
        candidate = CameraModel(width, height, fov_y_deg, eye.tolist(),
                                (eye + forward * distance).tolist(), (-rotation[1]).tolist())
        projected, depth = candidate.project_points(world_points)
        if eye[2] > surface_z and np.all(depth > 0):
            offsets = np.linalg.norm(projected - image_points, axis=1)
            error = float(np.sqrt(np.mean(offsets ** 2)))
            candidates.append((candidate, error, offsets))
    if not candidates:
        raise ValueError("Camera could not be placed above the table. Check corner ordering and camera field of view.")
    camera, error, offsets = min(candidates, key=lambda candidate: candidate[1])
    limit = 0.015 * math.hypot(width, height)
    if error > limit:
        ids = point_ids if point_ids is not None else range(1, len(offsets) + 1)
        worst = sorted(zip(ids, offsets), key=lambda pair: -pair[1])[:3]
        details = ", ".join(f"#{number} ({offset:.1f} px)" for number, offset in worst)
        raise ValueError(
            f"Point reprojection error is too large ({error:.1f} px, limit {limit:.1f} px). "
            f"Largest offsets: {details}. Check point correspondence, measured X/Y and camera field of view."
        )
    return camera, error


def register_view_camera(spec, width, height, table):
    if "support_points" in spec:
        return register_support_camera(spec["support_points"], spec["positions_m"], width, height,
                                       spec.get("fov_y_deg"), table.surface_z)
    return register_camera(spec["table_corners"], width, height, spec.get("fov_y_deg"), table)


def _read_observations(
    stage_dir: Path, objects: list[dict], camera: CameraModel, surface_z: float
) -> dict[str, Observation]:
    observations = {}
    for item in objects:
        with Image.open(stage_dir / item["mask_file"]) as image:
            mask = np.asarray(image.convert("L"))
        if mask.shape != (camera.height, camera.width):
            raise ValueError(f"Mask and photo dimensions differ for {item['mask_file']}.")
        ys, xs = np.where(mask > 127)
        if len(xs) < 25:
            continue
        x0, x1 = np.percentile(xs, [1, 99])
        y0, y1 = np.percentile(ys, [1, 99])
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        lower = ys >= np.percentile(ys, 92)
        contact = camera.ray_intersect_z_plane(float(np.median(xs[lower])), float(np.median(ys[lower])), surface_z)
        if contact is not None:
            category = " ".join((item.get("category") or item.get("name", "")).casefold().split())
            observations[item["id"]] = Observation(category, np.array([x0, y0, x1, y1]), contact)
    return observations


def register_views(
    stage_dir: Path, manifest: dict, table: TableGeometry
) -> tuple[list[RegisteredView], dict[str, list[tuple[int, Observation]]]]:
    """Register views in the same metric frame and associate detections one-to-one."""
    specs = manifest["multiview"]
    if len(specs) < 2:
        raise ValueError("Provide at least two photos of the same tabletop.")
    views = []
    for index, spec in enumerate(specs):
        with Image.open(stage_dir / (manifest["source_image"] if index == 0 else spec["image"])) as image:
            width, height = image.size
        try:
            camera, error = register_view_camera(spec, width, height, table)
        except ValueError as exc:
            raise ValueError(f"View {index + 1}: {exc}") from exc
        detections = manifest["objects"] if index == 0 else spec["objects"]
        observations = _read_observations(stage_dir, detections, camera, table.surface_z)
        views.append(RegisteredView(camera, observations, error))

    reference = views[0].observations
    tracks = {oid: [(0, obs)] for oid, obs in reference.items()}
    gate = 0.23 * math.hypot(table.width_m, table.depth_m)
    for index, view in enumerate(views[1:], start=1):
        # A nearly identical viewpoint adds little information about depth or orientation.
        baseline = np.linalg.norm(np.asarray(view.camera.eye) - views[0].camera.eye)
        if baseline < 0.05 * max(table.width_m, table.depth_m):
            continue
        for category in sorted({obs.category for obs in reference.values()}):
            anchors = [oid for oid, obs in reference.items() if obs.category == category]
            detections = [obs for obs in view.observations.values() if obs.category == category]
            if not detections:
                continue
            costs = cdist([reference[oid].contact[:2] for oid in anchors], [obs.contact[:2] for obs in detections])
            # Dummy assignments allow a missing or distant detection without stealing a valid match.
            rows, cols = linear_sum_assignment(np.column_stack((costs, np.full((len(anchors), len(anchors)), gate))))
            for row, col in zip(rows, cols):
                if col >= len(detections) or costs[row, col] >= gate:
                    continue
                distance = costs[row, col]
                if (np.any(np.delete(costs[row], col) < distance + 0.12 * gate)
                        or np.any(np.delete(costs[:, col], row) < distance + 0.12 * gate)):
                    continue
                tracks[anchors[row]].append((index, detections[col]))
    return views, tracks


def _projection_errors(world_vertices, cameras, extrinsics, observations):
    errors = []
    for camera, (rotation, translation), obs in zip(cameras, extrinsics, observations):
        xyz = world_vertices @ rotation.T + translation
        uv = xyz[:, :2] / np.maximum(xyz[:, 2:], 0.01)
        pixels = uv * [camera.fx, camera.fy] + [camera.cx, camera.cy]
        bounds = np.r_[pixels.min(axis=0), pixels.max(axis=0)]
        diagonal = np.linalg.norm(obs.bounds[2:] - obs.bounds[:2])
        errors.extend((bounds - obs.bounds) / diagonal)
    return np.array(errors)


def fit_mesh_pose(
    vertices: np.ndarray,
    views: list[RegisteredView],
    track: list[tuple[int, Observation]],
    table: TableGeometry,
    initial_scale: float,
    initial_yaw_deg: float,
) -> tuple[np.ndarray, float, float, list[int]] | None:
    """Fit a rigid mesh's yaw, uniform scale and tabletop position to per-view mask bounds."""
    if len(track) < 2:
        return None
    observations = [obs for _, obs in track]
    cameras = [views[index].camera for index, _ in track]
    extrinsics = [camera.look_at_extrinsics() for camera in cameras]
    limits = np.array([table.width_m, table.depth_m]) / 2
    position = np.clip(np.median([obs.contact[:2] for obs in observations], axis=0), -limits, limits)
    minimum_scale = max(0.01, initial_scale * 0.25)
    maximum_scale = max(minimum_scale * 1.01, initial_scale * 4)
    lower = [-limits[0], -limits[1], np.log(minimum_scale), -np.inf]
    upper = [limits[0], limits[1], np.log(maximum_scale), np.inf]

    def residual(params):
        x, y, log_scale, yaw = params
        c, s = np.cos(yaw), np.sin(yaw)
        rotated = vertices @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        world = rotated * np.exp(log_scale) + [x, y, table.surface_z]
        return _projection_errors(world, cameras, extrinsics, observations)

    best = None
    for offset in (0, 90, 180, 270):
        initial = [*position, np.log(np.clip(initial_scale, minimum_scale, maximum_scale)),
                   np.deg2rad(initial_yaw_deg + offset)]
        fit = least_squares(residual, initial, bounds=(lower, upper), loss="soft_l1", f_scale=0.08,
                            max_nfev=65)
        if best is None or fit.cost < best.cost:
            best = fit
    per_view_error = np.sqrt(np.mean(best.fun.reshape(-1, 4) ** 2, axis=1))
    used = [index for (index, _), error in zip(track, per_view_error) if error <= 0.18]
    if used != [index for index, _ in track]:
        if 0 not in used:
            return None
        return fit_mesh_pose(vertices, views, [(i, obs) for i, obs in track if i in used],
                             table, initial_scale, initial_yaw_deg)
    x, y, log_scale, yaw = best.x
    return np.array([x, y, table.surface_z]), float(np.exp(log_scale)), float(np.rad2deg(yaw) % 360), used


def refine_mesh_dimensions(
    vertices: np.ndarray,
    views: list[RegisteredView],
    track: list[tuple[int, Observation]],
    position: np.ndarray,
    scale: float,
    yaw_deg: float,
) -> np.ndarray | None:
    """Refine local mesh dimensions from three complementary silhouettes at a fixed pose."""
    if len(track) < 3:
        return None
    cameras = [views[index].camera for index, _ in track]
    observations = [obs for _, obs in track]
    extrinsics = [camera.look_at_extrinsics() for camera in cameras]
    bearings = np.array([camera.eye[:2] for camera in cameras]) - position[:2]
    norms = np.linalg.norm(bearings, axis=1)
    if np.any(norms < 1e-4):
        return None
    spread = np.linalg.svd(bearings / norms[:, None], compute_uv=False)
    if spread[-1] < 0.27 * spread[0]:
        return None

    yaw = np.deg2rad(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    def reprojection(log_ratios):
        world = (vertices * (scale * np.exp(log_ratios))) @ rotation + position
        return _projection_errors(world, cameras, extrinsics, observations)

    def residual(log_ratios):
        # Favor the generated proportions unless multiple masks support deforming the mesh.
        return np.r_[reprojection(log_ratios), 0.05 * log_ratios]

    before = reprojection(np.zeros(3))
    fit = least_squares(residual, np.zeros(3), bounds=(np.log(0.50), np.log(2.0)),
                        loss="soft_l1", f_scale=0.06, max_nfev=45)
    after = reprojection(fit.x)
    before_by_view = np.sqrt(np.mean(before.reshape(-1, 4) ** 2, axis=1))
    after_by_view = np.sqrt(np.mean(after.reshape(-1, 4) ** 2, axis=1))
    if (np.linalg.norm(after) >= 0.90 * np.linalg.norm(before)
            or np.any(after_by_view > before_by_view + 0.025)
            or np.max(np.abs(fit.x)) < np.log(1.07)):
        return None
    return scale * np.exp(fit.x)
