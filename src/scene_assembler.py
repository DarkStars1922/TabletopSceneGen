"""Scene assembler & multi-format digital-twin exporter (GLB 2.0, OBJ, URDF, MuJoCo MJCF)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .mesh_io import (
    TriangleMesh,
    make_table_mesh,
    save_glb,
    save_obj,
    save_scene_glb,
)
from .scene_schema import ObjectInstance, SceneLayout


def _euler_deg_to_quat_wxyz(roll_deg: float, pitch_deg: float, yaw_deg: float) -> Tuple[float, float, float, float]:
    """Convert XYZ Euler angles (degrees) to quaternion (w, x, y, z) for MuJoCo MJCF."""
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    y = math.radians(yaw_deg) * 0.5
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    w = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return (w, qx, qy, qz)


def _write_object_urdf(
    obj: ObjectInstance,
    mesh: TriangleMesh,
    obj_rel_mesh_path: str,
    urdf_path: Path,
    density_kg_m3: float = 650.0,
) -> None:
    """Export an individual manipulable rigid-body URDF file for PyBullet / SAPIEN / Isaac."""
    scaled = mesh.copy()
    sx, sy, sz = obj.pose.scale_xyz
    scaled.vertices = scaled.vertices * np.asarray([sx, sy, sz], dtype=np.float32)[None, :]
    mass, (ixx, iyy, izz) = scaled.estimate_mass_and_inertia(
        density_kg_m3=density_kg_m3, override_mass_kg=obj.mass_kg
    )
    center = scaled.center
    r, g, b = obj.color_rgb

    ext = scaled.extents
    urdf = f"""<?xml version="1.0"?>
<robot name="{obj.instance_id}">
  <link name="base_link">
    <inertial>
      <origin xyz="{center[0]:.5f} {center[1]:.5f} {center[2]:.5f}" rpy="0 0 0"/>
      <mass value="{mass:.4f}"/>
      <inertia ixx="{ixx:.6f}" ixy="0.0" ixz="0.0" iyy="{iyy:.6f}" iyz="0.0" izz="{izz:.6f}"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{obj_rel_mesh_path}" scale="{sx:.5f} {sy:.5f} {sz:.5f}"/>
      </geometry>
      <material name="{obj.instance_id}_mat">
        <color rgba="{r:.3f} {g:.3f} {b:.3f} 1.0"/>
      </material>
    </visual>
    <collision>
      <origin xyz="0 0 {float(ext[2]) * 0.5:.5f}" rpy="0 0 0"/>
      <geometry>
        <box size="{max(float(ext[0]) * 0.96, 0.01):.5f} {max(float(ext[1]) * 0.96, 0.01):.5f} {max(float(ext[2]) * 0.98, 0.01):.5f}"/>
      </geometry>
    </collision>
  </link>
</robot>
"""
    urdf_path.parent.mkdir(parents=True, exist_ok=True)
    urdf_path.write_text(urdf, encoding="utf-8")


def _write_table_urdf(layout: SceneLayout, table_mesh_rel: str, urdf_path: Path) -> None:
    t = layout.table
    r, g, b = t.color_rgb
    urdf = f"""<?xml version="1.0"?>
<robot name="tabletop_surface">
  <link name="table_link">
    <inertial>
      <origin xyz="0 0 {-t.thickness_m * 0.5:.4f}" rpy="0 0 0"/>
      <mass value="0.0"/>
      <inertia ixx="1.0" ixy="0" ixz="0" iyy="1.0" iyz="0" izz="1.0"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{table_mesh_rel}" scale="1 1 1"/>
      </geometry>
      <material name="table_mat">
        <color rgba="{r:.3f} {g:.3f} {b:.3f} 1.0"/>
      </material>
    </visual>
    <collision>
      <origin xyz="0 0 {t.surface_z - t.thickness_m * 0.5:.5f}" rpy="0 0 0"/>
      <geometry>
        {"<cylinder radius='" + f"{0.5 * max(t.width_m, t.depth_m):.4f}" + "' length='" + f"{t.thickness_m:.4f}" + "'/>" if t.shape == "round" else "<box size='" + f"{t.width_m:.4f} {t.depth_m:.4f} {t.thickness_m:.4f}" + "'/>"}
      </geometry>
    </collision>
  </link>
</robot>
"""
    if t.outline_xy_m:
        from xml.etree import ElementTree as ET
        tree = ET.fromstring(urdf)
        collision = tree.find("./link/collision")
        collision.find("origin").set("xyz", "0 0 0")
        geometry = collision.find("geometry")
        geometry.clear()
        ET.SubElement(geometry, "mesh", filename=table_mesh_rel, scale="1 1 1")
        urdf = ET.tostring(tree, encoding="unicode")
    urdf_path.parent.mkdir(parents=True, exist_ok=True)
    urdf_path.write_text(urdf, encoding="utf-8")


def _write_mujoco_mjcf(
    layout: SceneLayout,
    canonical_meshes: Dict[str, TriangleMesh],
    mjcf_path: Path,
) -> None:
    """Export a simulation-ready MuJoCo MJCF XML scene with free-joint rigid bodies."""
    t = layout.table
    tr, tg, tb = t.color_rgb
    asset_lines: List[str] = ['    <mesh name="table_mesh" file="../assets/table.obj"/>']
    body_lines: List[str] = []

    if t.outline_xy_m:
        table_geom = (
            '      <geom name="table_collider" type="mesh" mesh="table_mesh" '
            f'rgba="{tr:.3f} {tg:.3f} {tb:.3f} 1" friction="0.7 0.01 0.001"/>'
        )
    elif t.shape == "round":
        table_geom = (
            f'      <geom name="table_collider" type="cylinder" '
            f'pos="0 0 {t.surface_z - t.thickness_m * 0.5:.4f}" '
            f'size="{0.5 * max(t.width_m, t.depth_m):.4f} {t.thickness_m * 0.5:.4f}" '
            f'rgba="{tr:.3f} {tg:.3f} {tb:.3f} 1" friction="0.7 0.01 0.001"/>'
        )
    else:
        table_geom = (
            f'      <geom name="table_collider" type="box" '
            f'pos="0 0 {t.surface_z - t.thickness_m * 0.5:.4f}" '
            f'size="{t.width_m * 0.5:.4f} {t.depth_m * 0.5:.4f} {t.thickness_m * 0.5:.4f}" '
            f'rgba="{tr:.3f} {tg:.3f} {tb:.3f} 1" friction="0.7 0.01 0.001"/>'
        )

    for obj in layout.objects:
        mesh = canonical_meshes[obj.instance_id]
        sx, sy, sz = obj.pose.scale_xyz
        asset_lines.append(
            f'    <mesh name="{obj.instance_id}_mesh" file="../assets/{obj.instance_id}.obj" '
            f'scale="{sx:.5f} {sy:.5f} {sz:.5f}"/>'
        )
        px, py, pz = obj.pose.position_m
        qw, qx, qy, qz = _euler_deg_to_quat_wxyz(
            obj.pose.roll_deg, obj.pose.pitch_deg, obj.pose.yaw_deg
        )
        r, g, b = obj.color_rgb
        ext = obj.world_extents_m()
        mass, (ixx, iyy, izz) = mesh.estimate_mass_and_inertia(override_mass_kg=obj.mass_kg)
        body_lines.append(
            f"""    <body name="{obj.instance_id}" pos="{px:.5f} {py:.5f} {pz:.5f}" quat="{qw:.5f} {qx:.5f} {qy:.5f} {qz:.5f}">
      <freejoint name="{obj.instance_id}_free"/>
      <inertial pos="0 0 {ext[2] * 0.5:.5f}" mass="{mass:.4f}" diaginertia="{ixx:.6f} {iyy:.6f} {izz:.6f}"/>
      <geom name="{obj.instance_id}_visual" type="mesh" mesh="{obj.instance_id}_mesh" rgba="{r:.3f} {g:.3f} {b:.3f} 1" contype="0" conaffinity="0"/>
      <geom name="{obj.instance_id}_col" type="box" pos="0 0 {ext[2] * 0.5:.5f}" size="{ext[0] * 0.48:.5f} {ext[1] * 0.48:.5f} {ext[2] * 0.49:.5f}" rgba="{r:.3f} {g:.3f} {b:.3f} 0.0" friction="{obj.friction:.3f} 0.005 0.0005"/>
    </body>"""
        )

    mjcf = f"""<mujoco model="{layout.scene_id}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <asset>
{chr(10).join(asset_lines)}
  </asset>
  <worldbody>
    <light pos="0.6 -0.8 1.8" dir="-0.3 0.4 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" pos="0 0 {t.surface_z - t.height_m:.4f}" size="3 3 0.05" rgba="0.82 0.82 0.83 1"/>
    <body name="table" pos="0 0 0">
      <geom name="table_visual" type="mesh" mesh="table_mesh" rgba="{tr:.3f} {tg:.3f} {tb:.3f} 1" contype="0" conaffinity="0"/>
{table_geom}
    </body>
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>
"""
    mjcf_path.parent.mkdir(parents=True, exist_ok=True)
    mjcf_path.write_text(mjcf, encoding="utf-8")


def assemble_and_export_scene(
    layout: SceneLayout,
    canonical_meshes: Dict[str, TriangleMesh],
    out_dir: Path,
) -> Dict[str, Path]:
    """Assemble all object meshes into world coordinates and export all digital-twin artifacts.

    Outputs under `out_dir`:
      - `assets/table.obj`, `assets/table.glb`
      - `assets/<instance_id>.obj`, `assets/<instance_id>.glb`
      - `scene_assembled.glb` (multi-node interactive glTF 2.0)
      - `scene_layout.json`
      - `simulation/table.urdf`, `simulation/<instance_id>.urdf`
      - `simulation/scene_mujoco.xml`
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = out_dir / "assets"
    sim_dir = out_dir / "simulation"
    assets_dir.mkdir(parents=True, exist_ok=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    table_mesh = make_table_mesh(layout.table)
    save_obj(table_mesh, assets_dir / "table.obj")
    save_glb(table_mesh, assets_dir / "table.glb")
    _write_table_urdf(layout, "../assets/table.obj", sim_dir / "table.urdf")

    named_world_meshes: List[Tuple[str, TriangleMesh]] = [("table", table_mesh)]

    for obj in layout.objects:
        mesh = canonical_meshes[obj.instance_id]
        save_obj(mesh, assets_dir / f"{obj.instance_id}.obj")
        save_glb(mesh, assets_dir / f"{obj.instance_id}.glb")
        _write_object_urdf(obj, mesh, f"../assets/{obj.instance_id}.obj", sim_dir / f"{obj.instance_id}.urdf")

        world_mesh = mesh.transformed(obj.pose.matrix())
        world_mesh.name = obj.instance_id
        named_world_meshes.append((obj.instance_id, world_mesh))

    assembled_glb = out_dir / "scene_assembled.glb"
    save_scene_glb(named_world_meshes, assembled_glb, convert_zup_to_yup=True)

    mjcf_path = sim_dir / "scene_mujoco.xml"
    _write_mujoco_mjcf(layout, canonical_meshes, mjcf_path)

    layout_path = out_dir / "scene_layout.json"
    layout.save_json(layout_path)

    return {
        "assembled_glb": assembled_glb,
        "layout_json": layout_path,
        "mjcf": mjcf_path,
        "sim_dir": sim_dir,
        "assets_dir": assets_dir,
    }
