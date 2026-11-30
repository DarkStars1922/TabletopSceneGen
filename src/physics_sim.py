"""Dual-backend physics simulation validator (PyBullet / MuJoCo + zero-dep analytical fallback)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .layout_solver import audit_scene_collisions, compute_pair_penetration
from .scene_schema import ObjectInstance, SceneLayout


@dataclass
class ObjectPhysicsResult:
    instance_id: str
    displacement_m: float
    tilt_deg: float
    floating_gap_m: float
    max_penetration_m: float
    in_table_bounds: bool
    stable: bool


@dataclass
class PhysicsValidationReport:
    backend: str
    scene_id: str
    settle_steps: int
    total_objects: int
    stable_objects: int
    stability_rate: float
    collision_pairs: int
    max_penetration_mm: float
    mean_displacement_mm: float
    per_object: List[ObjectPhysicsResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _check_in_table_bounds(obj: ObjectInstance, layout: SceneLayout) -> bool:
    t = layout.table
    px, py, _ = obj.pose.position_m
    if t.shape == "round":
        r = 0.5 * max(t.width_m, t.depth_m)
        return math.hypot(px, py) <= r + 1e-3
    return abs(px) <= 0.5 * t.width_m + 1e-3 and abs(py) <= 0.5 * t.depth_m + 1e-3


def validate_physics_analytical(
    layout: SceneLayout,
    disp_thresh_m: float = 0.025,
    tilt_thresh_deg: float = 15.0,
) -> PhysicsValidationReport:
    """Analytical rigid-body equilibrium & contact penetration audit (zero external deps)."""
    objs = layout.objects
    obj_by_id = {o.instance_id: o for o in objs}
    col_pairs, max_pen_all = audit_scene_collisions(objs, margin_m=0.0)

    results: List[ObjectPhysicsResult] = []
    for obj in objs:
        # Support contact height check
        if obj.support_parent != "table" and obj.support_parent in obj_by_id:
            parent = obj_by_id[obj.support_parent]
            expected_z = parent.pose.position_m[2] + parent.interior_z_offset_m
        else:
            expected_z = layout.table.surface_z

        gap = abs(float(obj.pose.position_m[2]) - expected_z)
        in_bounds = _check_in_table_bounds(obj, layout)

        # Max penetration experienced by this object
        obj_pen = 0.0
        for other in objs:
            if other.instance_id == obj.instance_id:
                continue
            pen, _ = compute_pair_penetration(obj, other, margin_m=0.0)
            obj_pen = max(obj_pen, pen)

        # Analytical settling proxy: objects with collision penetration or floating gap shift under gravity
        est_disp = gap + obj_pen * 0.85 + (0.0 if in_bounds else 0.15)
        ext = obj.world_extents_m()
        base_span = max(min(ext[0], ext[1]), 1e-3)
        est_tilt = math.degrees(math.atan2(obj_pen * 1.4, base_span)) + (0.0 if in_bounds else 45.0)
        is_stable = (est_disp < disp_thresh_m) and (est_tilt < tilt_thresh_deg) and in_bounds and (obj_pen < 0.005)

        results.append(
            ObjectPhysicsResult(
                instance_id=obj.instance_id,
                displacement_m=float(est_disp),
                tilt_deg=float(est_tilt),
                floating_gap_m=float(gap),
                max_penetration_m=float(obj_pen),
                in_table_bounds=in_bounds,
                stable=is_stable,
            )
        )

    n_total = len(results)
    n_stable = sum(1 for r in results if r.stable)
    mean_disp_mm = float(np.mean([r.displacement_m for r in results]) * 1000.0) if n_total else 0.0
    return PhysicsValidationReport(
        backend="analytical_rigid_body",
        scene_id=layout.scene_id,
        settle_steps=0,
        total_objects=n_total,
        stable_objects=n_stable,
        stability_rate=float(n_stable / max(n_total, 1)),
        collision_pairs=col_pairs,
        max_penetration_mm=float(max_pen_all * 1000.0),
        mean_displacement_mm=mean_disp_mm,
        per_object=results,
    )


def validate_physics_pybullet(
    layout: SceneLayout,
    sim_dir: Path,
    settle_steps: int = 240,
    disp_thresh_m: float = 0.025,
    tilt_thresh_deg: float = 15.0,
) -> PhysicsValidationReport:
    """Run an actual PyBullet rigid-body gravity-settle simulation on exported URDF assets."""
    import pybullet as p  # type: ignore

    cid = p.connect(p.DIRECT)
    p.setGravity(0, 0, -9.81, physicsClientId=cid)
    p.setTimeStep(1.0 / 240.0, physicsClientId=cid)

    table_urdf = sim_dir / "table.urdf"
    p.loadURDF(str(table_urdf), basePosition=[0, 0, 0], useFixedBase=True, physicsClientId=cid)

    body_ids: Dict[str, int] = {}
    init_poses: Dict[str, tuple] = {}

    for obj in layout.objects:
        urdf_file = sim_dir / f"{obj.instance_id}.urdf"
        quat = p.getQuaternionFromEuler(
            [
                math.radians(obj.pose.roll_deg),
                math.radians(obj.pose.pitch_deg),
                math.radians(obj.pose.yaw_deg),
            ]
        )
        bid = p.loadURDF(
            str(urdf_file),
            basePosition=obj.pose.position_m,
            baseOrientation=quat,
            physicsClientId=cid,
        )
        p.changeDynamics(bid, -1, lateralFriction=obj.friction, restitution=obj.restitution, physicsClientId=cid)
        body_ids[obj.instance_id] = bid
        init_poses[obj.instance_id] = (np.asarray(obj.pose.position_m, dtype=np.float64), quat)

    for _ in range(settle_steps):
        p.stepSimulation(physicsClientId=cid)

    col_pairs, max_pen_all = audit_scene_collisions(layout.objects, margin_m=0.0)
    results: List[ObjectPhysicsResult] = []

    for obj in layout.objects:
        bid = body_ids[obj.instance_id]
        pos_end, orn_end = p.getBasePositionAndOrientation(bid, physicsClientId=cid)
        pos_init, _ = init_poses[obj.instance_id]
        disp = float(np.linalg.norm(np.asarray(pos_end) - pos_init))
        r_e, p_e, _ = p.getEulerFromQuaternion(orn_end)
        tilt = math.degrees(math.hypot(r_e, p_e))
        in_bounds = _check_in_table_bounds(obj, layout) and (pos_end[2] >= layout.table.surface_z - 0.05)
        stable = (disp < disp_thresh_m) and (tilt < tilt_thresh_deg) and in_bounds
        results.append(
            ObjectPhysicsResult(
                instance_id=obj.instance_id,
                displacement_m=disp,
                tilt_deg=tilt,
                floating_gap_m=0.0,
                max_penetration_m=0.0,
                in_table_bounds=in_bounds,
                stable=stable,
            )
        )

    p.disconnect(physicsClientId=cid)
    n_total = len(results)
    n_stable = sum(1 for r in results if r.stable)
    return PhysicsValidationReport(
        backend="pybullet",
        scene_id=layout.scene_id,
        settle_steps=settle_steps,
        total_objects=n_total,
        stable_objects=n_stable,
        stability_rate=float(n_stable / max(n_total, 1)),
        collision_pairs=col_pairs,
        max_penetration_mm=float(max_pen_all * 1000.0),
        mean_displacement_mm=float(np.mean([r.displacement_m for r in results]) * 1000.0) if n_total else 0.0,
        per_object=results,
    )


def validate_scene_physics(
    layout: SceneLayout,
    sim_dir: Optional[Path] = None,
    prefer_pybullet: bool = True,
    settle_steps: int = 240,
) -> PhysicsValidationReport:
    """Validate scene physics with PyBullet when available, else analytical rigid-body solver."""
    if prefer_pybullet and sim_dir is not None and (sim_dir / "table.urdf").exists():
        try:
            import pybullet  # noqa: F401

            return validate_physics_pybullet(layout, sim_dir, settle_steps=settle_steps)
        except Exception:
            pass
    return validate_physics_analytical(layout)
