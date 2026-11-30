"""Pure-NumPy Z-buffered software renderer for matched-view comparison, DRO, and turntable videos.

Requires only NumPy and Pillow — works identically on Windows, Linux, and headless Colab
without OpenGL or Blender dependencies.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .mesh_io import TriangleMesh, merge_meshes
from .scene_schema import CameraModel


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def render_mesh_software(
    mesh: TriangleMesh,
    camera: CameraModel,
    bg_color: Tuple[float, float, float] = (0.93, 0.93, 0.94),
    light_dir: Tuple[float, float, float] = (0.45, -0.55, 0.82),
    ambient: float = 0.36,
    specular_strength: float = 0.18,
    shininess: float = 28.0,
    cast_table_shadow: bool = False,
    table_z: float = 0.0,
    shadow_meshes: Optional[Sequence[TriangleMesh]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize a TriangleMesh with Z-buffer and Blinn-Phong vertex-color shading.

    Returns:
        rgb: (H, W, 3) float32 in [0, 1]
        alpha: (H, W) float32 in {0, 1}
        depth: (H, W) float32 camera-space Z (inf on background)
    """
    H, W = int(camera.height), int(camera.width)
    rgb = np.empty((H, W, 3), dtype=np.float32)
    rgb[:, :, 0] = bg_color[0]
    rgb[:, :, 1] = bg_color[1]
    rgb[:, :, 2] = bg_color[2]
    alpha = np.zeros((H, W), dtype=np.float32)
    zbuf = np.full((H, W), np.inf, dtype=np.float32)

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return rgb, alpha, zbuf

    R_cw, t_cw = camera.look_at_extrinsics()
    verts_w = mesh.vertices.astype(np.float64)
    verts_c = verts_w @ R_cw.T + t_cw[None, :]
    z = verts_c[:, 2]

    # Pre-shade per vertex with two-light studio illumination (key + soft fill)
    normals_w = _normalize(mesh.normals.astype(np.float64))
    l1 = _normalize(np.asarray(light_dir, dtype=np.float64))
    l2 = _normalize(np.array([-0.6, 0.4, 0.65], dtype=np.float64))
    eye = np.asarray(camera.eye, dtype=np.float64)
    view_dir = _normalize(eye[None, :] - verts_w)

    # Double-sided diffuse for open thin surfaces like plates/tissues
    ndotl1 = np.abs(np.sum(normals_w * l1[None, :], axis=1))
    ndotl2 = np.maximum(0.0, np.sum(normals_w * l2[None, :], axis=1))
    hemi = 0.5 + 0.5 * normals_w[:, 2]

    half1 = _normalize(l1[None, :] + view_dir)
    spec = np.power(np.maximum(0.0, np.sum(normals_w * half1, axis=1)), shininess) * specular_strength

    illum = ambient * (0.72 + 0.28 * hemi) + 0.58 * ndotl1 + 0.16 * ndotl2
    vcols = np.clip(mesh.vertex_colors.astype(np.float64) * illum[:, None] + spec[:, None], 0.0, 1.0)

    # Project vertices to pixel coordinates
    z_safe = np.where(z > 1e-4, z, 1e-4)
    u = camera.fx * (verts_c[:, 0] / z_safe) + camera.cx
    v = camera.fy * (verts_c[:, 1] / z_safe) + camera.cy

    faces = mesh.faces
    z0, z1, z2 = z[faces[:, 0]], z[faces[:, 1]], z[faces[:, 2]]
    valid_tri = (z0 > 0.03) & (z1 > 0.03) & (z2 > 0.03)
    valid_indices = np.nonzero(valid_tri)[0]

    # Sort roughly front-to-back to minimize redundant pixel writes
    tri_depth = (z0[valid_indices] + z1[valid_indices] + z2[valid_indices]) / 3.0
    order = valid_indices[np.argsort(tri_depth)]

    x0_all, y0_all = u[faces[:, 0]], v[faces[:, 0]]
    x1_all, y1_all = u[faces[:, 1]], v[faces[:, 1]]
    x2_all, y2_all = u[faces[:, 2]], v[faces[:, 2]]

    for ti in order:
        x0, y0 = x0_all[ti], y0_all[ti]
        x1, y1 = x1_all[ti], y1_all[ti]
        x2, y2 = x2_all[ti], y2_all[ti]

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(W - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(H - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-6:
            continue
        inv_area = 1.0 / area

        px = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
        py = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5

        w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_area
        w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_area
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        f = faces[ti]
        inv_z = w0 / z[f[0]] + w1 / z[f[1]] + w2 / z[f[2]]
        z_interp = 1.0 / np.maximum(inv_z, 1e-8)
        z_sub = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        closer = inside & (z_interp < z_sub)
        if not np.any(closer):
            continue

        z_sub[closer] = z_interp[closer].astype(np.float32)
        a_sub = alpha[min_y : max_y + 1, min_x : max_x + 1]
        a_sub[closer] = 1.0

        c0, c1, c2 = vcols[f[0]], vcols[f[1]], vcols[f[2]]
        w0c = w0[closer][:, None]
        w1c = w1[closer][:, None]
        w2c = w2[closer][:, None]
        col = w0c * c0 + w1c * c1 + w2c * c2
        rgb_sub = rgb[min_y : max_y + 1, min_x : max_x + 1]
        rgb_sub[closer] = col.astype(np.float32)

    # Optional planar contact shadow projection onto tabletop plane z = table_z + eps
    if cast_table_shadow and shadow_meshes:
        shadow_mask = _render_planar_shadow_mask(
            shadow_meshes, camera, light_dir=l1, table_z=table_z
        )
        # Apply subtle grounded shadow where table surface is visible (no occluder above it)
        table_depth = _table_plane_depth_fast(camera, table_z + 0.002)
        on_table = (alpha > 0.5) & np.isfinite(table_depth) & (np.abs(zbuf - table_depth) < 0.025)
        shade = np.where(on_table & (shadow_mask > 0.1), 1.0 - 0.28 * shadow_mask, 1.0)
        rgb = np.clip(rgb * shade[:, :, None], 0.0, 1.0).astype(np.float32)

    return rgb, alpha, zbuf


def _table_plane_depth_fast(camera: CameraModel, plane_z: float) -> np.ndarray:
    H, W = camera.height, camera.width
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    R_cw, _ = camera.look_at_extrinsics()
    R_wc = R_cw.T
    eye = np.asarray(camera.eye, dtype=np.float64)
    dx_c = (xs - camera.cx) / camera.fx
    dy_c = (ys - camera.cy) / camera.fy
    dir_z = R_wc[2, 0] * dx_c + R_wc[2, 1] * dy_c + R_wc[2, 2]
    out = np.full((H, W), np.inf, dtype=np.float32)
    valid = dir_z < -1e-5
    out[valid] = ((plane_z - eye[2]) / dir_z[valid]).astype(np.float32)
    return out


def _render_planar_shadow_mask(
    meshes: Sequence[TriangleMesh],
    camera: CameraModel,
    light_dir: np.ndarray,
    table_z: float,
) -> np.ndarray:
    """Project object vertices along light_dir onto z = table_z and softly blur mask."""
    H, W = camera.height, camera.width
    shadow_parts: List[TriangleMesh] = []
    lz = max(float(light_dir[2]), 0.25)
    for m in meshes:
        if len(m.vertices) == 0:
            continue
        v = m.vertices.astype(np.float64).copy()
        dz = np.maximum(0.0, v[:, 2] - table_z)
        t = dz / lz
        v[:, 0] -= t * light_dir[0]
        v[:, 1] -= t * light_dir[1]
        v[:, 2] = table_z + 0.001
        shadow_parts.append(TriangleMesh(v.astype(np.float32), m.faces.copy()))
    if not shadow_parts:
        return np.zeros((H, W), dtype=np.float32)
    merged = merge_meshes(shadow_parts)
    _, s_alpha, _ = render_mesh_software(
        merged, camera, bg_color=(0.0, 0.0, 0.0), cast_table_shadow=False
    )
    # 3-pass box blur for soft contact shadow falloff
    sm = s_alpha.copy()
    for _ in range(3):
        sm = (
            sm
            + np.roll(sm, 1, axis=0)
            + np.roll(sm, -1, axis=0)
            + np.roll(sm, 1, axis=1)
            + np.roll(sm, -1, axis=1)
        ) / 5.0
    return sm.astype(np.float32)


def render_scene_views(
    table_mesh: TriangleMesh,
    object_meshes: Sequence[TriangleMesh],
    camera: CameraModel,
    table_z: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Render matched perspective view, top-down layout view, and object silhouette mask."""
    full_scene = merge_meshes([table_mesh] + list(object_meshes), name="scene_full")
    persp_rgb, _, _ = render_mesh_software(
        full_scene,
        camera,
        bg_color=(0.88, 0.89, 0.90),
        cast_table_shadow=True,
        table_z=table_z,
        shadow_meshes=object_meshes,
    )

    objs_only = merge_meshes(list(object_meshes), name="objects_only")
    _, obj_alpha, obj_depth = render_mesh_software(
        objs_only, camera, bg_color=(0.0, 0.0, 0.0), cast_table_shadow=False
    )

    # Top-down orthographic-like camera scaled dynamically to fit wide desks cleanly
    table_span = float(max(table_mesh.extents[0], table_mesh.extents[1], 0.65))
    top_eye_z = max(1.70, table_span * 2.15)
    top_cam = CameraModel(
        width=camera.height,
        height=camera.height,
        fov_y_deg=35.0,
        eye=[0.0, -0.02, top_eye_z],
        target=[0.0, 0.0, table_z],
        up=[0.0, 1.0, 0.0],
    )
    top_rgb, _, _ = render_mesh_software(
        full_scene,
        top_cam,
        bg_color=(0.94, 0.94, 0.95),
        cast_table_shadow=True,
        table_z=table_z,
        shadow_meshes=object_meshes,
    )
    return {
        "perspective_rgb": (np.clip(persp_rgb, 0.0, 1.0) * 255).astype(np.uint8),
        "top_view_rgb": (np.clip(top_rgb, 0.0, 1.0) * 255).astype(np.uint8),
        "object_mask": obj_alpha,
        "object_depth": obj_depth,
    }


def make_comparison_panel(
    real_image_path: str,
    rendered_rgb: np.ndarray,
    top_view_rgb: np.ndarray,
    title: str = "",
) -> Image.Image:
    """Create a publication-ready 3-column comparison strip: Real | 3D Output | Top-View Layout."""
    H, W = rendered_rgb.shape[:2]
    real_im = Image.open(real_image_path).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    out_im = Image.fromarray(rendered_rgb)
    top_im = Image.fromarray(top_view_rgb).resize((H, H), Image.Resampling.LANCZOS)

    header_h = 36
    pad = 12
    total_w = W * 2 + H + pad * 4
    total_h = H + header_h + pad * 2
    canvas = Image.new("RGB", (total_w, total_h), (248, 249, 251))
    canvas.paste(real_im, (pad, header_h + pad))
    canvas.paste(out_im, (W + pad * 2, header_h + pad))
    canvas.paste(top_im, (W * 2 + pad * 3, header_h + pad))

    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 8, 10), f"Real-World Input ({title})", fill=(30, 35, 45))
    draw.text((W + pad * 2 + 8, 10), "Reconstructed 3D Digital Twin", fill=(20, 85, 165))
    draw.text((W * 2 + pad * 3 + 8, 10), "Top-View Collision-Free Layout", fill=(25, 115, 70))
    return canvas


def render_turntable_frames(
    table_mesh: TriangleMesh,
    object_meshes: Sequence[TriangleMesh],
    base_camera: CameraModel,
    n_frames: int = 24,
    width: int = 400,
    height: int = 300,
    table_z: float = 0.0,
) -> List[Image.Image]:
    """Render 360-degree orbiting turntable animation frames."""
    full_scene = merge_meshes([table_mesh] + list(object_meshes), name="turntable_scene")
    target = np.asarray(base_camera.target, dtype=np.float64)
    eye0 = np.asarray(base_camera.eye, dtype=np.float64) - target
    radius = math.hypot(eye0[0], eye0[1])
    z_height = eye0[2]
    az0 = math.atan2(eye0[1], eye0[0])

    frames: List[Image.Image] = []
    for k in range(n_frames):
        az = az0 + 2.0 * math.pi * (k / n_frames)
        eye = [
            float(target[0] + radius * math.cos(az)),
            float(target[1] + radius * math.sin(az)),
            float(target[2] + z_height),
        ]
        cam = CameraModel(
            width=width,
            height=height,
            fov_y_deg=base_camera.fov_y_deg,
            eye=eye,
            target=list(target),
            up=[0.0, 0.0, 1.0],
        )
        rgb, _, _ = render_mesh_software(
            full_scene,
            cam,
            bg_color=(0.91, 0.92, 0.94),
            cast_table_shadow=True,
            table_z=table_z,
            shadow_meshes=object_meshes,
        )
        frames.append(Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)))
    return frames
