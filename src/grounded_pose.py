"""Fit a resting object's tilt to multiple image masks and a measured support plane."""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from .scene_schema import rotation_matrix_euler_xyz


def contact_extent(vertices, tolerance_m=0.003):
    """Return the fraction of the XY footprint spanned by near-plane mesh vertices."""
    vertices = np.asarray(vertices)
    near = vertices[:, 2] <= vertices[:, 2].min() + tolerance_m
    span = np.maximum(np.ptp(vertices[:, :2], axis=0), 1e-6)
    contact = vertices[near, :2]
    fractions = np.ptp(contact, axis=0) / span
    return fractions, near


def fit_grounded_pose(mesh, cameras, masks, table, position, yaw_deg, broad_contact=False):
    """Optimize uniform scale, translation and all three angles using shared silhouettes.

    The fitted mesh is always translated vertically until its lowest point touches the plane.
    A broad-resting object additionally needs a distributed contact region.
    """
    import cv2

    if len(cameras) < 2 or len(cameras) != len(masks):
        raise ValueError("Grounded fitting requires at least two corresponding masks and cameras.")
    vertices = np.asarray(mesh.vertices, dtype=float)
    targets = []
    for camera, mask in zip(cameras, masks):
        factor = 192 / max(camera.width, camera.height)
        size = (round(camera.width * factor), round(camera.height * factor))
        target = cv2.resize(np.asarray(mask, dtype=np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        if not target.any():
            raise ValueError("A multi-view object mask is empty.")
        rotation, translation = camera.look_at_extrinsics()
        targets.append((camera, rotation, translation, target, factor))
    position = np.asarray(position, dtype=float)
    initial = np.array([*position[:2], 0., 0., 0., yaw_deg])
    span = max(table.width_m, table.depth_m)
    bounds = [(position[0] - span * .28, position[0] + span * .28),
              (position[1] - span * .28, position[1] + span * .28),
              (np.log(.65), np.log(1.5)), (-75., 75.), (-75., 75.),
              (yaw_deg - 180., yaw_deg + 180.)]
    outline = np.asarray(table.outline_xy_m, dtype=float) if table.outline_xy_m else np.array([
        [-table.width_m/2, -table.depth_m/2], [table.width_m/2, -table.depth_m/2],
        [table.width_m/2, table.depth_m/2], [-table.width_m/2, table.depth_m/2],
    ])
    support_hull = ConvexHull(outline)

    def transformed(params):
        x, y, log_scale, roll, pitch, yaw = params
        rotation = rotation_matrix_euler_xyz(roll, pitch, yaw)
        local = vertices @ rotation.T * np.exp(log_scale)
        local[:, 2] -= local[:, 2].min()
        world = local + [x, y, table.surface_z]
        return local, world

    def evaluate(params, details=False):
        local, world = transformed(params)
        ious = []
        for camera, rotation, translation, target, factor in targets:
            xyz = world @ rotation.T + translation
            if np.any(xyz[:, 2] <= .005):
                return (1e4, None) if details else 1e4
            pixels = (xyz[:, :2] / xyz[:, 2:] * [camera.fx, camera.fy]
                      + [camera.cx, camera.cy]) * factor
            hull = cv2.convexHull(np.rint(np.clip(pixels, -4096, 4096)).astype(np.int32))
            predicted = np.zeros(target.shape, np.uint8)
            cv2.fillConvexPoly(predicted, hull, 1)
            union = np.count_nonzero(predicted | target)
            ious.append(np.count_nonzero(predicted & target) / max(1, union))
        fractions, near = contact_extent(local)
        outside = world[near, :2] @ support_hull.equations[:, :2].T + support_hull.equations[:, 2]
        boundary_loss = max(0., float(outside.max())) / max(span, 1e-4)
        contact_loss = float(np.square(np.maximum(0, .40 - fractions)).sum()) if broad_contact else 0.
        score = 1 - float(np.mean(ious)) + 2.0 * contact_loss + 5 * boundary_loss
        if details:
            return score, {
                "iou_per_view": [round(float(iou), 4) for iou in ious],
                "contact_extent_fraction_xy": fractions.round(4).tolist(),
                "min_height_above_support_mm": round(float((world[:, 2].min()-table.surface_z)*1000), 5),
                "support_boundary_violation_mm": round(max(0., float(outside.max()))*1000, 3),
            }
        return score

    before_score, before = evaluate(initial, True)
    candidates = []
    for roll in (-60., -30., 0., 30., 60.):
        for pitch in (-60., -30., 0., 30., 60.):
            for yaw_offset in (-90., 0., 90.):
                params = initial.copy()
                params[3:] = [roll, pitch, yaw_deg + yaw_offset]
                candidates.append((evaluate(params), params))
    candidates.sort(key=lambda item: item[0])
    best = (before_score, initial)
    for _, candidate in candidates[:3]:
        result = minimize(evaluate, candidate, method="Powell", bounds=bounds,
                          options={"maxiter": 20, "maxfev": 850, "xtol": .002, "ftol": .0005})
        if result.fun < best[0]:
            best = (float(result.fun), result.x)
    local, _ = transformed(best[1])
    _, after = evaluate(best[1], True)
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix_euler_xyz(*best[1][3:]) * np.exp(best[1][2])
    tilted = mesh.transformed(transform)
    lo, hi = tilted.bounds
    offset = np.array([(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]])
    translation = np.eye(4)
    translation[:3, 3] = -offset
    tilted = tilted.transformed(translation)
    new_position = np.array([best[1][0]+offset[0], best[1][1]+offset[1], table.surface_z])
    report = {
        "before": before, "after": after,
        "rotation_deg": best[1][3:].round(4).tolist(),
        "uniform_scale": round(float(np.exp(best[1][2])), 5),
        "objective_before": round(before_score, 5), "objective_after": round(best[0], 5),
        "views_used": len(cameras), "broad_contact_required": broad_contact,
        "geometry_changed": False,
    }
    return tilted, new_position, report

