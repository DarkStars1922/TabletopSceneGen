"""Strongly-typed scene schema for tabletop digital twin layouts."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def rotation_matrix_euler_xyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Return 3x3 rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    rx = math.radians(roll_deg)
    ry = math.radians(pitch_deg)
    rz = math.radians(yaw_deg)

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


@dataclass
class CameraModel:
    """Pinhole camera model in Z-up world coordinates."""

    width: int = 640
    height: int = 480
    fov_y_deg: float = 45.0
    eye: List[float] = field(default_factory=lambda: [0.0, -1.05, 0.85])
    target: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.04])
    up: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])

    @property
    def fy(self) -> float:
        return 0.5 * self.height / math.tan(math.radians(self.fov_y_deg) * 0.5)

    @property
    def fx(self) -> float:
        return self.fy

    @property
    def cx(self) -> float:
        return self.width * 0.5

    @property
    def cy(self) -> float:
        return self.height * 0.5

    @property
    def intrinsics(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def look_at_extrinsics(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (R_cw, t_cw) mapping world point p_w -> p_c = R_cw @ p_w + t_cw.

        Camera convention: +X right, +Y down, +Z forward (standard OpenCV pinhole).
        """
        eye = np.asarray(self.eye, dtype=np.float64)
        target = np.asarray(self.target, dtype=np.float64)
        up = np.asarray(self.up, dtype=np.float64)

        forward = target - eye
        forward /= np.linalg.norm(forward) + 1e-12

        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-8:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right /= np.linalg.norm(right)

        down = np.cross(forward, right)
        down /= np.linalg.norm(down) + 1e-12

        R_cw = np.stack([right, down, forward], axis=0)
        t_cw = -R_cw @ eye
        return R_cw, t_cw

    def camera_to_world_matrix(self) -> np.ndarray:
        R_cw, t_cw = self.look_at_extrinsics()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_cw.T
        T[:3, 3] = -R_cw.T @ t_cw
        return T

    def world_to_camera(self, pts_world: np.ndarray) -> np.ndarray:
        R_cw, t_cw = self.look_at_extrinsics()
        pts = np.asarray(pts_world, dtype=np.float64)
        return pts @ R_cw.T + t_cw[None, :]

    def project_points(self, pts_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project (N,3) world points -> (uv (N,2), depth_z (N,))."""
        pts_c = self.world_to_camera(pts_world)
        z = pts_c[:, 2]
        z_safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
        u = self.fx * (pts_c[:, 0] / z_safe) + self.cx
        v = self.fy * (pts_c[:, 1] / z_safe) + self.cy
        return np.stack([u, v], axis=-1), z

    def unproject_ray(self, u: float, v: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return (origin_world, unit_dir_world) for pixel (u, v)."""
        R_cw, _ = self.look_at_extrinsics()
        d_c = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        d_c /= np.linalg.norm(d_c) + 1e-12
        d_w = R_cw.T @ d_c
        return np.asarray(self.eye, dtype=np.float64), d_w

    def ray_intersect_z_plane(self, u: float, v: float, plane_z: float = 0.0) -> Optional[np.ndarray]:
        """Intersect camera ray at pixel (u, v) with horizontal plane z = plane_z."""
        origin, direction = self.unproject_ray(u, v)
        if abs(direction[2]) < 1e-6:
            return None
        t = (plane_z - origin[2]) / direction[2]
        if t <= 0.0:
            return None
        return origin + t * direction

    @property
    def elevation_deg(self) -> float:
        v = np.asarray(self.eye, dtype=np.float64) - np.asarray(self.target, dtype=np.float64)
        horiz = math.hypot(v[0], v[1])
        return math.degrees(math.atan2(v[2], max(horiz, 1e-6)))


@dataclass
class TableGeometry:
    """Parametric tabletop support surface geometry (top surface sits at z = surface_z)."""

    shape: str = "round"  # "round", "rect", "oval"
    width_m: float = 0.72
    depth_m: float = 0.72
    thickness_m: float = 0.028
    height_m: float = 0.72
    surface_z: float = 0.0
    pedestal_style: str = "single_post"  # "single_post", "four_legs", "shelf_oval"
    color_rgb: List[float] = field(default_factory=lambda: [0.92, 0.91, 0.89])
    leg_color_rgb: List[float] = field(default_factory=lambda: [0.68, 0.69, 0.71])
    outline_xy_m: List[List[float]] = field(default_factory=list)


@dataclass
class ObjectPose:
    """6DoF pose + 3D scale of a canonical object (bottom center at local origin, Z-up)."""

    position_m: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    scale_xyz: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])

    def matrix(self) -> np.ndarray:
        R = rotation_matrix_euler_xyz(self.roll_deg, self.pitch_deg, self.yaw_deg)
        S = np.diag(np.asarray(self.scale_xyz, dtype=np.float64))
        M = np.eye(4, dtype=np.float64)
        M[:3, :3] = R @ S
        M[:3, 3] = np.asarray(self.position_m, dtype=np.float64)
        return M


@dataclass
class ObjectInstance:
    """Single interactive tabletop object instance."""

    instance_id: str
    name: str
    category: str
    mesh_path: str
    pose: ObjectPose = field(default_factory=ObjectPose)
    canonical_extents_m: List[float] = field(default_factory=lambda: [0.1, 0.1, 0.1])
    bbox_2d_norm: List[float] = field(default_factory=lambda: [0.4, 0.4, 0.6, 0.6])
    support_parent: str = "table"
    is_container: bool = False
    interior_z_offset_m: float = 0.012
    color_rgb: List[float] = field(default_factory=lambda: [0.75, 0.75, 0.75])
    mass_kg: float = 0.25
    friction: float = 0.6
    restitution: float = 0.05
    optimization_stats: Dict[str, Any] = field(default_factory=dict)

    def world_extents_m(self) -> np.ndarray:
        return np.asarray(self.canonical_extents_m, dtype=np.float64) * np.asarray(
            self.pose.scale_xyz, dtype=np.float64
        )


@dataclass
class SceneLayout:
    """Complete interactive tabletop scene specification."""

    scene_id: str
    source_image: str
    camera: CameraModel
    table: TableGeometry
    objects: List[ObjectInstance] = field(default_factory=list)
    pipeline_mode: str = "full"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneLayout":
        camera = CameraModel(**data["camera"])
        table = TableGeometry(**data["table"])
        objects: List[ObjectInstance] = []
        for obj_d in data.get("objects", []):
            pose = ObjectPose(**obj_d["pose"])
            obj_copy = dict(obj_d)
            obj_copy["pose"] = pose
            objects.append(ObjectInstance(**obj_copy))
        return cls(
            scene_id=data["scene_id"],
            source_image=data["source_image"],
            camera=camera,
            table=table,
            objects=objects,
            pipeline_mode=data.get("pipeline_mode", "full"),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def load_json(cls, path: Path) -> "SceneLayout":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
