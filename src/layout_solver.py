"""Top-View Spatial Alignment (TSA), support-hierarchy detection, and collision-free layout solver."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .scene_schema import ObjectInstance, SceneLayout, TableGeometry


@dataclass
class LayoutSolveReport:
    """Diagnostics produced by the collision-free top-view layout solver."""

    collisions_before: int
    collisions_after: int
    max_penetration_before_m: float
    max_penetration_after_m: float
    mean_displacement_m: float
    support_assignments: Dict[str, str] = field(default_factory=dict)
    penetration_history_m: List[float] = field(default_factory=list)


def _rotated_xy_half_extents(obj: ObjectInstance) -> Tuple[float, float]:
    """Axis-aligned half-extents (hx, hy) of an object's rotated footprint in XY."""
    ext = obj.world_extents_m()
    rad = math.radians(obj.pose.yaw_deg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    hx = 0.5 * (c * ext[0] + s * ext[1])
    hy = 0.5 * (s * ext[0] + c * ext[1])
    return float(hx), float(hy)


def _object_aabb_3d(obj: ObjectInstance) -> Tuple[np.ndarray, np.ndarray]:
    """Return (min_xyz, max_xyz) 3D AABB in world coordinates."""
    hx, hy = _rotated_xy_half_extents(obj)
    ext = obj.world_extents_m()
    px, py, pz = obj.pose.position_m
    lo = np.array([px - hx, py - hy, pz], dtype=np.float64)
    hi = np.array([px + hx, py + hy, pz + ext[2]], dtype=np.float64)
    return lo, hi


def _is_circular_category(category: str) -> bool:
    c = category.lower()
    return any(k in c for k in ("plate", "bowl", "apple", "persimmon", "pomegranate", "fruit", "mug", "cup", "bottle", "jug", "plant"))


def _obb_penetration_2d(
    pa: np.ndarray,
    ext_a: Tuple[float, float, float],
    yaw_a_deg: float,
    pb: np.ndarray,
    ext_b: Tuple[float, float, float],
    yaw_b_deg: float,
    margin_m: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Exact 2D Oriented Bounding Box Separating Axis Theorem (OBB SAT) penetration & MTV."""
    ra = math.radians(yaw_a_deg)
    rb = math.radians(yaw_b_deg)
    ca, sa = math.cos(ra), math.sin(ra)
    cb, sb = math.cos(rb), math.sin(rb)

    ua0 = np.array([ca, sa], dtype=np.float64)
    ua1 = np.array([-sa, ca], dtype=np.float64)
    ub0 = np.array([cb, sb], dtype=np.float64)
    ub1 = np.array([-sb, cb], dtype=np.float64)

    ha0, ha1 = 0.5 * float(ext_a[0]), 0.5 * float(ext_a[1])
    hb0, hb1 = 0.5 * float(ext_b[0]), 0.5 * float(ext_b[1])
    delta = pb - pa

    min_overlap = float("inf")
    best_axis = np.array([1.0, 0.0], dtype=np.float64)
    for ax in (ua0, ua1, ub0, ub1):
        proj_a = ha0 * abs(float(np.dot(ua0, ax))) + ha1 * abs(float(np.dot(ua1, ax)))
        proj_b = hb0 * abs(float(np.dot(ub0, ax))) + hb1 * abs(float(np.dot(ub1, ax)))
        center_dist = float(np.dot(delta, ax))
        overlap = (proj_a + proj_b + margin_m) - abs(center_dist)
        if overlap <= 0.0:
            return 0.0, np.zeros(2, dtype=np.float64)
        if overlap < min_overlap:
            min_overlap = overlap
            best_axis = ax if center_dist >= 0.0 else -ax

    return float(min_overlap), best_axis


def compute_pair_penetration(
    a: ObjectInstance,
    b: ObjectInstance,
    margin_m: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Compute horizontal penetration depth (>0 if colliding) and push vector from A to B.

    Uses circular footprints for round objects and exact 2D OBB SAT for oriented objects so
    slender diagonal items (folding fan, scissors, remote) never suffer AABB corner inflation.
    """
    if a.support_parent == b.instance_id or b.support_parent == a.instance_id:
        return 0.0, np.zeros(2, dtype=np.float64)

    lo_a, hi_a = _object_aabb_3d(a)
    lo_b, hi_b = _object_aabb_3d(b)
    # No 3D collision if vertically disjoint
    z_overlap = min(hi_a[2], hi_b[2]) - max(lo_a[2], lo_b[2])
    if z_overlap <= 0.002:
        return 0.0, np.zeros(2, dtype=np.float64)

    pa = np.asarray(a.pose.position_m[:2], dtype=np.float64)
    pb = np.asarray(b.pose.position_m[:2], dtype=np.float64)
    delta = pb - pa

    # Use circular footprint distance when both shapes are roughly circular (avoids corner inflation)
    if _is_circular_category(a.category) and _is_circular_category(b.category):
        ext_a = a.world_extents_m()
        ext_b = b.world_extents_m()
        ra = 0.25 * (ext_a[0] + ext_a[1])
        rb = 0.25 * (ext_b[0] + ext_b[1])
        dist = float(np.linalg.norm(delta))
        min_dist = ra + rb + margin_m
        pen = min_dist - dist
        if pen <= 0.0:
            return 0.0, np.zeros(2, dtype=np.float64)
        direction = delta / dist if dist > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        return float(pen), direction

    # Exact 2D OBB Separating Axis Theorem for oriented tabletop objects
    return _obb_penetration_2d(
        pa,
        a.world_extents_m(),
        a.pose.yaw_deg,
        pb,
        b.world_extents_m(),
        b.pose.yaw_deg,
        margin_m=margin_m,
    )


def audit_scene_collisions(
    objects: List[ObjectInstance], margin_m: float = 0.0
) -> Tuple[int, float]:
    """Return (number_of_colliding_pairs, max_penetration_depth_m)."""
    n = len(objects)
    count = 0
    max_pen = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            pen, _ = compute_pair_penetration(objects[i], objects[j], margin_m=margin_m)
            if pen > 1e-5:
                count += 1
                max_pen = max(max_pen, pen)
    return count, float(max_pen)


def _clamp_to_table(obj: ObjectInstance, table: TableGeometry, edge_margin: float = 0.006) -> None:
    """Keep object base contact footprint safely inside the tabletop boundary."""
    hx, hy = _rotated_xy_half_extents(obj)
    # Canopy/screen top extents may slightly overhang desk edges while base stays supported
    base_factor = 0.60 if any(k in obj.category.lower() for k in ("plant", "monitor", "screen", "scissors", "roller")) else 0.85
    bx, by = hx * base_factor, hy * base_factor
    px, py, pz = obj.pose.position_m

    if table.shape == "round":
        r_table = 0.5 * max(table.width_m, table.depth_m) - edge_margin
        r_obj = 0.5 * math.hypot(bx, by)
        r_max = max(0.05, r_table - r_obj)
        dist = math.hypot(px, py)
        if dist > r_max and dist > 1e-6:
            scale = r_max / dist
            px *= scale
            py *= scale
    else:
        max_x = max(0.05, 0.5 * table.width_m - bx - edge_margin)
        max_y = max(0.05, 0.5 * table.depth_m - by - edge_margin)
        px = float(np.clip(px, -max_x, max_x))
        py = float(np.clip(py, -max_y, max_y))
    obj.pose.position_m = [float(px), float(py), float(pz)]


def _clamp_child_inside_container(child: ObjectInstance, parent: ObjectInstance) -> None:
    """Constrain a contained object (e.g. fruit) inside its parent container (e.g. plate)."""
    p_ext = parent.world_extents_m()
    c_ext = child.world_extents_m()
    inner_r = 0.44 * min(p_ext[0], p_ext[1])
    child_r = 0.38 * max(c_ext[0], c_ext[1])
    max_r = max(0.01, inner_r - child_r)

    p_xy = np.asarray(parent.pose.position_m[:2], dtype=np.float64)
    c_xy = np.asarray(child.pose.position_m[:2], dtype=np.float64)
    d = c_xy - p_xy
    dist = float(np.linalg.norm(d))
    if dist > max_r and dist > 1e-6:
        c_xy = p_xy + d * (max_r / dist)
        child.pose.position_m[0] = float(c_xy[0])
        child.pose.position_m[1] = float(c_xy[1])


def detect_support_hierarchy(
    objects: List[ObjectInstance], table_surface_z: float = 0.0
) -> Dict[str, str]:
    """Assign each object either to 'table' or to a supporting container object.

    Preserves explicit container relationships if already tagged, and automatically detects
    smaller objects whose XY centers fall within a larger container's inner footprint.
    """
    obj_by_id = {o.instance_id: o for o in objects}
    containers = [o for o in objects if o.is_container]

    for obj in objects:
        if obj.support_parent != "table" and obj.support_parent in obj_by_id:
            parent = obj_by_id[obj.support_parent]
            obj.pose.position_m[2] = float(parent.pose.position_m[2] + parent.interior_z_offset_m)
            continue

        if obj.is_container:
            obj.support_parent = "table"
            obj.pose.position_m[2] = float(table_surface_z)
            continue

        assigned = "table"
        obj_ext = obj.world_extents_m()
        obj_area = obj_ext[0] * obj_ext[1]
        for cont in containers:
            if cont.instance_id == obj.instance_id:
                continue
            c_ext = cont.world_extents_m()
            if c_ext[0] * c_ext[1] < obj_area * 1.4:
                continue
            dist = math.hypot(
                obj.pose.position_m[0] - cont.pose.position_m[0],
                obj.pose.position_m[1] - cont.pose.position_m[1],
            )
            if dist <= 0.48 * min(c_ext[0], c_ext[1]):
                assigned = cont.instance_id
                break

        obj.support_parent = assigned
        if assigned == "table":
            obj.pose.position_m[2] = float(table_surface_z)
        else:
            parent = obj_by_id[assigned]
            obj.pose.position_m[2] = float(parent.pose.position_m[2] + parent.interior_z_offset_m)

    return {o.instance_id: o.support_parent for o in objects}


def solve_collision_free_layout(
    layout: SceneLayout,
    collision_margin_m: float = 0.006,
    iterations: int = 80,
    repulsion_step: float = 0.5,
    anchor_weight: float = 0.06,
    enforce_table_bounds: bool = True,
) -> Tuple[SceneLayout, LayoutSolveReport]:
    """Solve collision-free, physically grounded top-view spatial alignment.

    Combines:
    1. Support hierarchy assignment (grounding objects to table z=0 or container interior).
    2. Iterative projected repulsion for sibling objects with soft visual anchor regularization.
    3. Container-interior and tabletop-boundary constraints so no object overhangs or falls.
    """
    solved = copy.deepcopy(layout)
    objs = solved.objects
    obj_by_id = {o.instance_id: o for o in objs}

    support_map = detect_support_hierarchy(objs, table_surface_z=solved.table.surface_z)
    anchors = {o.instance_id: np.asarray(o.pose.position_m[:2], dtype=np.float64).copy() for o in objs}

    col_before, pen_before = audit_scene_collisions(objs, margin_m=0.0)
    pen_history: List[float] = [pen_before]

    for _ in range(iterations):
        disp = {o.instance_id: np.zeros(2, dtype=np.float64) for o in objs}
        any_collision = False

        # Pairwise collision repulsion (with gentle orthogonal stagger if pinned along one axis)
        n = len(objs)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = objs[i], objs[j]
                pen, direction = compute_pair_penetration(a, b, margin_m=collision_margin_m)
                if pen > 1e-5:
                    any_collision = True
                    # Only containers that actually support children resist moving
                    a_pinned = a.is_container and any(c.support_parent == a.instance_id for c in objs)
                    b_pinned = b.is_container and any(c.support_parent == b.instance_id for c in objs)
                    w_a = 0.20 if a_pinned else 1.0
                    w_b = 0.20 if b_pinned else 1.0
                    w_sum = w_a + w_b
                    # Slight orthogonal component helps tightly packed rows stagger out of deadlocks
                    ortho = np.array([-direction[1], direction[0]], dtype=np.float64) * (0.14 if (i + j) % 2 == 0 else -0.14)
                    push_dir = direction + ortho
                    push_dir /= np.linalg.norm(push_dir) + 1e-12
                    shift = repulsion_step * pen * push_dir
                    disp[a.instance_id] -= shift * (w_a / w_sum)
                    disp[b.instance_id] += shift * (w_b / w_sum)

        # Apply displacement + weak spring toward original back-projected image position
        for o in objs:
            cur = np.asarray(o.pose.position_m[:2], dtype=np.float64)
            step = disp[o.instance_id]
            if np.linalg.norm(step) < 1e-6:
                step = step + anchor_weight * (anchors[o.instance_id] - cur)
            nxt = cur + step
            o.pose.position_m[0] = float(nxt[0])
            o.pose.position_m[1] = float(nxt[1])

            if o.support_parent != "table" and o.support_parent in obj_by_id:
                parent = obj_by_id[o.support_parent]
                _clamp_child_inside_container(o, parent)
                o.pose.position_m[2] = float(parent.pose.position_m[2] + parent.interior_z_offset_m)
            else:
                if enforce_table_bounds:
                    _clamp_to_table(o, solved.table)
                o.pose.position_m[2] = float(solved.table.surface_z)

        _, cur_pen = audit_scene_collisions(objs, margin_m=0.0)
        pen_history.append(cur_pen)
        if not any_collision and cur_pen <= 1e-5:
            break

    col_after, pen_after = audit_scene_collisions(objs, margin_m=0.0)
    shifts = [
        float(np.linalg.norm(np.asarray(o.pose.position_m[:2]) - anchors[o.instance_id]))
        for o in objs
    ]
    mean_disp = float(np.mean(shifts)) if shifts else 0.0

    report = LayoutSolveReport(
        collisions_before=col_before,
        collisions_after=col_after,
        max_penetration_before_m=pen_before,
        max_penetration_after_m=pen_after,
        mean_displacement_m=mean_disp,
        support_assignments=support_map,
        penetration_history_m=pen_history,
    )
    return solved, report
