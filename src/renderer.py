"""Per-pixel Cook-Torrance GGX PBR software renderer + fast Gouraud rasterizer for DRO.

Provides:
- `render_mesh_software`: Fast pure-NumPy Z-buffered Gouraud renderer kept lightweight for
  DRO 360-degree silhouette optimization and unit tests.
- `render_scene_pbr`: Numba-accelerated per-pixel Physically Based Renderer supporting
  perspective-correct normal/UV interpolation, bilinear albedo & metallic-roughness texture
  sampling, GGX microfacet specular, Schlick Fresnel, procedural studio HDRI softbox IBL
  reflections, clearcoat glazing, smoked glass transmission compositing, soft contact AO
  shadows, grounded studio terrazzo floor, ACES filmic tone mapping, and SSAA antialiasing.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .mesh_io import PBRMaterial, TriangleMesh, merge_meshes, srgb_to_linear
from .scene_schema import CameraModel

try:
    from numba import njit as _numba_njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

    def _numba_njit(*args, **kwargs):
        def _wrap(fn):
            return fn

        return _wrap


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


# ---------------------------------------------------------------------------
# Fast legacy Gouraud renderer (used by DRO & unit tests)
# ---------------------------------------------------------------------------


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
    """Rasterize a TriangleMesh with Z-buffer and Blinn-Phong vertex-color shading."""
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

    normals_w = _normalize(mesh.normals.astype(np.float64))
    l1 = _normalize(np.asarray(light_dir, dtype=np.float64))
    l2 = _normalize(np.array([-0.6, 0.4, 0.65], dtype=np.float64))
    eye = np.asarray(camera.eye, dtype=np.float64)
    view_dir = _normalize(eye[None, :] - verts_w)

    ndotl1 = np.abs(np.sum(normals_w * l1[None, :], axis=1))
    ndotl2 = np.maximum(0.0, np.sum(normals_w * l2[None, :], axis=1))
    hemi = 0.5 + 0.5 * normals_w[:, 2]

    half1 = _normalize(l1[None, :] + view_dir)
    spec = np.power(np.maximum(0.0, np.sum(normals_w * half1, axis=1)), shininess) * specular_strength

    illum = ambient * (0.72 + 0.28 * hemi) + 0.58 * ndotl1 + 0.16 * ndotl2
    vcols = np.clip(mesh.vertex_colors.astype(np.float64) * illum[:, None] + spec[:, None], 0.0, 1.0)

    z_safe = np.where(z > 1e-4, z, 1e-4)
    u = camera.fx * (verts_c[:, 0] / z_safe) + camera.cx
    v = camera.fy * (verts_c[:, 1] / z_safe) + camera.cy

    faces = mesh.faces
    z0, z1, z2 = z[faces[:, 0]], z[faces[:, 1]], z[faces[:, 2]]
    valid_tri = (z0 > 0.03) & (z1 > 0.03) & (z2 > 0.03)
    valid_indices = np.nonzero(valid_tri)[0]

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

    if cast_table_shadow and shadow_meshes:
        shadow_mask = _render_planar_shadow_mask(shadow_meshes, camera, light_dir=l1, table_z=table_z)
        table_depth = _table_plane_depth_fast(camera, table_z + 0.002)
        on_table = (alpha > 0.5) & np.isfinite(table_depth) & (np.abs(zbuf - table_depth) < 0.025)
        shade = np.where(on_table & (shadow_mask > 0.1), 1.0 - 0.28 * shadow_mask, 1.0)
        rgb = np.clip(rgb * shade[:, :, None], 0.0, 1.0).astype(np.float32)

    return rgb, alpha, zbuf


# ---------------------------------------------------------------------------
# Numba-Accelerated Per-Pixel Cook-Torrance GGX PBR Studio Renderer
# ---------------------------------------------------------------------------


@_numba_njit(cache=True)
def _sample_studio_ibl(rx: float, ry: float, rz: float, rough: float) -> Tuple[float, float, float]:
    """Analytic procedural Studio HDRI environment with overhead & side softboxes (linear RGB)."""
    # Smooth vertical hemisphere gradient: neutral studio floor -> bright wall -> overhead skylight
    t_up = 0.5 * (rz + 1.0)
    if t_up < 0.0:
        t_up = 0.0
    elif t_up > 1.0:
        t_up = 1.0

    # High-contrast studio cyclorama radiance: dark lower reflections + crisp bright softboxes
    # (essential for metallic stainless steel & glossy ceramic reflections to look genuinely real!)
    r_base = 0.08 + 0.36 * t_up * t_up
    g_base = 0.085 + 0.37 * t_up * t_up
    b_base = 0.095 + 0.39 * t_up * t_up

    # Sharpness of softbox highlights decreases smoothly with roughness
    sharp = 2.0 + 46.0 * (1.0 - rough) * (1.0 - rough)

    # Softbox 1: Large bright overhead-front studio key panel
    d1 = rx * 0.28 + ry * (-0.42) + rz * 0.86
    if d1 > 0.0:
        s1 = math.pow(d1, sharp * 0.55) * (1.75 - 0.95 * rough)
        r_base += s1 * 1.02
        g_base += s1 * 0.99
        b_base += s1 * 0.95

    # Softbox 2: Crisp cool-white left studio window reflector
    d2 = rx * (-0.72) + ry * (-0.28) + rz * 0.63
    if d2 > 0.0:
        s2 = math.pow(d2, sharp * 0.75) * (1.25 - 0.60 * rough)
        r_base += s2 * 0.88
        g_base += s2 * 0.94
        b_base += s2 * 1.04

    # Softbox 3: Warm rim light strip behind-right
    d3 = rx * 0.66 + ry * 0.56 + rz * 0.50
    if d3 > 0.0:
        s3 = math.pow(d3, sharp * 0.90) * (1.05 - 0.50 * rough)
        r_base += s3 * 1.05
        g_base += s3 * 0.97
        b_base += s3 * 0.86

    # Bright studio ceiling strip for sharp metallic horizon sweeps
    if rz > 0.15:
        ring = math.exp(-((rz - 0.70) * (rz - 0.70)) / (0.03 + 0.16 * rough)) * (0.65 - 0.35 * rough)
        r_base += ring
        g_base += ring
        b_base += ring * 1.03

    return r_base, g_base, b_base


@_numba_njit(cache=True)
def _ggx_direct_light(
    nx: float,
    ny: float,
    nz: float,
    vx: float,
    vy: float,
    vz: float,
    lx: float,
    ly: float,
    lz: float,
    lr: float,
    lg: float,
    lb: float,
    ar: float,
    ag: float,
    ab: float,
    metallic: float,
    rough: float,
    clearcoat: float,
    cc_rough: float,
) -> Tuple[float, float, float]:
    """Cook-Torrance GGX direct illumination + dielectric clearcoat lobe (linear RGB)."""
    ndotl = nx * lx + ny * ly + nz * lz
    if ndotl <= 0.0:
        return 0.0, 0.0, 0.0
    ndotv = nx * vx + ny * vy + nz * vz
    if ndotv < 1e-4:
        ndotv = 1e-4

    hx = lx + vx
    hy = ly + vy
    hz = lz + vz
    hlen = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-12
    hx /= hlen
    hy /= hlen
    hz /= hlen

    ndoth = nx * hx + ny * hy + nz * hz
    if ndoth < 0.0:
        ndoth = 0.0
    vdoth = vx * hx + vy * hy + vz * hz
    if vdoth < 0.0:
        vdoth = 0.0

    # Base F0: 0.04 for dielectrics, albedo for metals
    f0r = 0.04 * (1.0 - metallic) + ar * metallic
    f0g = 0.04 * (1.0 - metallic) + ag * metallic
    f0b = 0.04 * (1.0 - metallic) + ab * metallic
    omv = 1.0 - vdoth
    f_pow = omv * omv * omv * omv * omv
    fr = f0r + (1.0 - f0r) * f_pow
    fg = f0g + (1.0 - f0g) * f_pow
    fb = f0b + (1.0 - f0b) * f_pow

    a = rough * rough
    if a < 0.004:
        a = 0.004
    a2 = a * a
    denom_d = ndoth * ndoth * (a2 - 1.0) + 1.0
    D = a2 / (math.pi * denom_d * denom_d + 1e-10)

    k = (rough + 1.0) * (rough + 1.0) * 0.125
    gv = ndotv / (ndotv * (1.0 - k) + k)
    gl = ndotl / (ndotl * (1.0 - k) + k)
    G = gv * gl

    spec_denom = 4.0 * ndotv * ndotl + 1e-6
    spec_fac = (D * G) / spec_denom

    kdr = (1.0 - fr) * (1.0 - metallic) / math.pi
    kdg = (1.0 - fg) * (1.0 - metallic) / math.pi
    kdb = (1.0 - fb) * (1.0 - metallic) / math.pi

    outr = (kdr * ar + fr * spec_fac) * lr * ndotl
    outg = (kdg * ag + fg * spec_fac) * lg * ndotl
    outb = (kdb * ab + fb * spec_fac) * lb * ndotl

    # Secondary dielectric clearcoat specular lobe (glazed ceramics, waxy fruit, varnish, glass)
    if clearcoat > 0.01:
        ca = cc_rough * cc_rough
        if ca < 0.003:
            ca = 0.003
        ca2 = ca * ca
        cd = ndoth * ndoth * (ca2 - 1.0) + 1.0
        D_cc = ca2 / (math.pi * cd * cd + 1e-10)
        F_cc = (0.04 + 0.96 * f_pow) * clearcoat
        cc_spec = (D_cc * G / spec_denom) * F_cc * ndotl
        outr += cc_spec * lr
        outg += cc_spec * lg
        outb += cc_spec * lb

    return outr, outg, outb


@_numba_njit(cache=True)
def _sample_tex_bilinear(tex: np.ndarray, u: float, v: float) -> Tuple[float, float, float]:
    """Bilinear wrap-mode RGB texture lookup returning float [0, 1]."""
    th = tex.shape[0]
    tw = tex.shape[1]
    uf = (u - math.floor(u)) * tw - 0.5
    vf = (v - math.floor(v)) * th - 0.5
    x0 = int(math.floor(uf))
    y0 = int(math.floor(vf))
    fx = uf - x0
    fy = vf - y0
    x0 = x0 % tw
    y0 = y0 % th
    x1 = (x0 + 1) % tw
    y1 = (y0 + 1) % th
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    inv255 = 1.0 / 255.0
    r = (w00 * tex[y0, x0, 0] + w10 * tex[y0, x1, 0] + w01 * tex[y1, x0, 0] + w11 * tex[y1, x1, 0]) * inv255
    g = (w00 * tex[y0, x0, 1] + w10 * tex[y0, x1, 1] + w01 * tex[y1, x0, 1] + w11 * tex[y1, x1, 1]) * inv255
    b = (w00 * tex[y0, x0, 2] + w10 * tex[y0, x1, 2] + w01 * tex[y1, x0, 2] + w11 * tex[y1, x1, 2]) * inv255
    return r, g, b


@_numba_njit(cache=True)
def _srgb_ch_to_lin(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return math.pow((c + 0.055) / 1.055, 2.4)


@_numba_njit(cache=True)
def _rasterize_pbr_primitive(
    rgb_lin: np.ndarray,
    alpha: np.ndarray,
    zbuf: np.ndarray,
    obj_id_buf: np.ndarray,
    verts_w: np.ndarray,
    norms_w: np.ndarray,
    vcols_lin: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    u_proj: np.ndarray,
    v_proj: np.ndarray,
    z_cam: np.ndarray,
    eye_x: float,
    eye_y: float,
    eye_z: float,
    bcf_r: float,
    bcf_g: float,
    bcf_b: float,
    metallic_fac: float,
    roughness_fac: float,
    clearcoat_fac: float,
    clearcoat_rough: float,
    transmission_fac: float,
    use_vc: bool,
    has_bc_tex: bool,
    bc_tex: np.ndarray,
    has_mr_tex: bool,
    mr_tex: np.ndarray,
    has_nm_tex: bool,
    nm_tex: np.ndarray,
    normal_scale: float,
    prim_obj_id: int,
    table_z: float,
) -> None:
    """Per-pixel perspective-correct Cook-Torrance GGX PBR triangle rasterizer."""
    H = rgb_lin.shape[0]
    W = rgb_lin.shape[1]

    # Studio 3-point directional lighting (calibrated for clean indoor tabletop photography)
    # Key light: upper front-right softbox
    l1x, l1y, l1z = 0.36, -0.46, 0.81
    l1n = math.sqrt(l1x * l1x + l1y * l1y + l1z * l1z)
    l1x /= l1n; l1y /= l1n; l1z /= l1n
    l1r, l1g, l1b = 2.05, 2.00, 1.92

    # Fill light: soft cool left window light
    l2x, l2y, l2z = -0.68, -0.32, 0.66
    l2n = math.sqrt(l2x * l2x + l2y * l2y + l2z * l2z)
    l2x /= l2n; l2y /= l2n; l2z /= l2n
    l2r, l2g, l2b = 0.68, 0.74, 0.84

    # Rim light: warm subtle back edge separation
    l3x, l3y, l3z = 0.45, 0.68, 0.58
    l3n = math.sqrt(l3x * l3x + l3y * l3y + l3z * l3z)
    l3x /= l3n; l3y /= l3n; l3z /= l3n
    l3r, l3g, l3b = 0.55, 0.52, 0.47

    n_faces = faces.shape[0]
    for fi in range(n_faces):
        i0 = faces[fi, 0]
        i1 = faces[fi, 1]
        i2 = faces[fi, 2]
        z0 = z_cam[i0]
        z1 = z_cam[i1]
        z2 = z_cam[i2]
        if z0 <= 0.03 or z1 <= 0.03 or z2 <= 0.03:
            continue

        x0 = u_proj[i0]; y0 = v_proj[i0]
        x1 = u_proj[i1]; y1 = v_proj[i1]
        x2 = u_proj[i2]; y2 = v_proj[i2]

        min_x = int(math.floor(min(x0, min(x1, x2))))
        max_x = int(math.ceil(max(x0, max(x1, x2))))
        min_y = int(math.floor(min(y0, min(y1, y2))))
        max_y = int(math.ceil(max(y0, max(y1, y2))))
        if min_x < 0: min_x = 0
        if min_y < 0: min_y = 0
        if max_x >= W: max_x = W - 1
        if max_y >= H: max_y = H - 1
        if min_x > max_x or min_y > max_y:
            continue

        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-6:
            continue
        inv_area = 1.0 / area
        iz0 = 1.0 / z0
        iz1 = 1.0 / z1
        iz2 = 1.0 / z2

        # Compute approximate tangent basis for normal map perturbation (when present)
        tx = 1.0; ty = 0.0; tz = 0.0
        bx = 0.0; by = 1.0; bz = 0.0
        if has_nm_tex:
            du1 = uvs[i1, 0] - uvs[i0, 0]
            dv1 = uvs[i1, 1] - uvs[i0, 1]
            du2 = uvs[i2, 0] - uvs[i0, 0]
            dv2 = uvs[i2, 1] - uvs[i0, 1]
            det_uv = du1 * dv2 - du2 * dv1
            if abs(det_uv) > 1e-7:
                f_uv = 1.0 / det_uv
                e1x = verts_w[i1, 0] - verts_w[i0, 0]
                e1y = verts_w[i1, 1] - verts_w[i0, 1]
                e1z = verts_w[i1, 2] - verts_w[i0, 2]
                e2x = verts_w[i2, 0] - verts_w[i0, 0]
                e2y = verts_w[i2, 1] - verts_w[i0, 1]
                e2z = verts_w[i2, 2] - verts_w[i0, 2]
                tx = f_uv * (dv2 * e1x - dv1 * e2x)
                ty = f_uv * (dv2 * e1y - dv1 * e2y)
                tz = f_uv * (dv2 * e1z - dv1 * e2z)
                tl = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-10
                tx /= tl; ty /= tl; tz /= tl
                bx = f_uv * (-du2 * e1x + du1 * e2x)
                by = f_uv * (-du2 * e1y + du1 * e2y)
                bz = f_uv * (-du2 * e1z + du1 * e2z)
                bl = math.sqrt(bx * bx + by * by + bz * bz) + 1e-10
                bx /= bl; by /= bl; bz /= bl

        for py in range(min_y, max_y + 1):
            yc = py + 0.5
            for px in range(min_x, max_x + 1):
                xc = px + 0.5
                w0 = ((x1 - xc) * (y2 - yc) - (x2 - xc) * (y1 - yc)) * inv_area
                w1 = ((x2 - xc) * (y0 - yc) - (x0 - xc) * (y2 - yc)) * inv_area
                w2 = 1.0 - w0 - w1
                if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                    continue

                inv_z = w0 * iz0 + w1 * iz1 + w2 * iz2
                if inv_z <= 1e-8:
                    continue
                z_pix = 1.0 / inv_z
                if z_pix >= zbuf[py, px]:
                    continue

                # Perspective-correct barycentric weights
                pw0 = (w0 * iz0) * z_pix
                pw1 = (w1 * iz1) * z_pix
                pw2 = 1.0 - pw0 - pw1

                wx = pw0 * verts_w[i0, 0] + pw1 * verts_w[i1, 0] + pw2 * verts_w[i2, 0]
                wy = pw0 * verts_w[i0, 1] + pw1 * verts_w[i1, 1] + pw2 * verts_w[i2, 1]
                wz = pw0 * verts_w[i0, 2] + pw1 * verts_w[i1, 2] + pw2 * verts_w[i2, 2]

                nx = pw0 * norms_w[i0, 0] + pw1 * norms_w[i1, 0] + pw2 * norms_w[i2, 0]
                ny = pw0 * norms_w[i0, 1] + pw1 * norms_w[i1, 1] + pw2 * norms_w[i2, 1]
                nz = pw0 * norms_w[i0, 2] + pw1 * norms_w[i1, 2] + pw2 * norms_w[i2, 2]
                nl = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
                nx /= nl; ny /= nl; nz /= nl

                vx = eye_x - wx
                vy = eye_y - wy
                vz = eye_z - wz
                vl = math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-12
                vx /= vl; vy /= vl; vz /= vl

                # Flip normal for double-sided back faces (plates, tissues, thin leaves)
                if nx * vx + ny * vy + nz * vz < 0.0:
                    nx = -nx; ny = -ny; nz = -nz

                tu = pw0 * uvs[i0, 0] + pw1 * uvs[i1, 0] + pw2 * uvs[i2, 0]
                tv = pw0 * uvs[i0, 1] + pw1 * uvs[i1, 1] + pw2 * uvs[i2, 1]

                # Tangent-space normal perturbation
                if has_nm_tex:
                    nr, ng, nb = _sample_tex_bilinear(nm_tex, tu, tv)
                    tnx = (2.0 * nr - 1.0) * normal_scale
                    tny = (2.0 * ng - 1.0) * normal_scale
                    tnz = 2.0 * nb - 1.0
                    # Gram-Schmidt orthogonalize T against N
                    tdotn = tx * nx + ty * ny + tz * nz
                    otx = tx - tdotn * nx
                    oty = ty - tdotn * ny
                    otz = tz - tdotn * nz
                    otl = math.sqrt(otx * otx + oty * oty + otz * otz)
                    if otl > 1e-5:
                        otx /= otl; oty /= otl; otz /= otl
                        obx = ny * otz - nz * oty
                        oby = nz * otx - nx * otz
                        obz = nx * oty - ny * otx
                        pnx = otx * tnx + obx * tny + nx * tnz
                        pny = oty * tnx + oby * tny + ny * tnz
                        pnz = otz * tnx + obz * tny + nz * tnz
                        pnl = math.sqrt(pnx * pnx + pny * pny + pnz * pnz) + 1e-12
                        nx = pnx / pnl; ny = pny / pnl; nz = pnz / pnl

                # Albedo (linear RGB)
                ar = bcf_r
                ag = bcf_g
                ab = bcf_b
                if use_vc:
                    ar *= pw0 * vcols_lin[i0, 0] + pw1 * vcols_lin[i1, 0] + pw2 * vcols_lin[i2, 0]
                    ag *= pw0 * vcols_lin[i0, 1] + pw1 * vcols_lin[i1, 1] + pw2 * vcols_lin[i2, 1]
                    ab *= pw0 * vcols_lin[i0, 2] + pw1 * vcols_lin[i1, 2] + pw2 * vcols_lin[i2, 2]
                if has_bc_tex:
                    tr, tg, tb = _sample_tex_bilinear(bc_tex, tu, tv)
                    ar *= _srgb_ch_to_lin(tr)
                    ag *= _srgb_ch_to_lin(tg)
                    ab *= _srgb_ch_to_lin(tb)

                # Metallic & Roughness
                rough = roughness_fac
                metal = metallic_fac
                if has_mr_tex:
                    _, mr_g, mr_b = _sample_tex_bilinear(mr_tex, tu, tv)
                    rough *= mr_g
                    metal *= mr_b
                if rough < 0.05: rough = 0.05
                elif rough > 0.98: rough = 0.98
                if metal < 0.0: metal = 0.0
                elif metal > 1.0: metal = 1.0

                # Direct 3-light Cook-Torrance GGX shading
                d1r, d1g, d1b = _ggx_direct_light(
                    nx, ny, nz, vx, vy, vz, l1x, l1y, l1z, l1r, l1g, l1b,
                    ar, ag, ab, metal, rough, clearcoat_fac, clearcoat_rough,
                )
                d2r, d2g, d2b = _ggx_direct_light(
                    nx, ny, nz, vx, vy, vz, l2x, l2y, l2z, l2r, l2g, l2b,
                    ar, ag, ab, metal, rough, clearcoat_fac, clearcoat_rough,
                )
                d3r, d3g, d3b = _ggx_direct_light(
                    nx, ny, nz, vx, vy, vz, l3x, l3y, l3z, l3r, l3g, l3b,
                    ar, ag, ab, metal, rough, clearcoat_fac, clearcoat_rough,
                )

                # Studio IBL (diffuse hemisphere + GGX specular reflection + clearcoat reflection)
                ndotv = nx * vx + ny * vy + nz * vz
                if ndotv < 0.0: ndotv = 0.0
                rx = 2.0 * ndotv * nx - vx
                ry = 2.0 * ndotv * ny - vy
                rz = 2.0 * ndotv * nz - vz

                # Diffuse irradiance from soft studio dome
                hemi = 0.5 + 0.5 * nz
                # Subtle contact AO near table surface z = table_z for tabletop objects
                ao = 1.0
                if prim_obj_id > 0:
                    dz_tbl = wz - table_z
                    if dz_tbl >= 0.0 and dz_tbl < 0.025:
                        ao = 0.72 + 0.28 * (dz_tbl / 0.025)
                    # Gentle upward bounce / crevice darkening
                    ao *= 0.80 + 0.20 * hemi

                irrad = (0.34 + 0.26 * hemi) * ao
                diff_ibl_r = ar * (1.0 - metal) * irrad
                diff_ibl_g = ag * (1.0 - metal) * irrad
                diff_ibl_b = ab * (1.0 - metal) * irrad

                env_r, env_g, env_b = _sample_studio_ibl(rx, ry, rz, rough)
                f0r = 0.04 * (1.0 - metal) + ar * metal
                f0g = 0.04 * (1.0 - metal) + ag * metal
                f0b = 0.04 * (1.0 - metal) + ab * metal
                omv = 1.0 - ndotv
                fres = omv * omv * omv * omv * omv
                # Roughness-attenuated Fresnel for IBL
                max_f = 1.0 - rough
                fr_ibl = f0r + (max(max_f, f0r) - f0r) * fres
                fg_ibl = f0g + (max(max_f, f0g) - f0g) * fres
                fb_ibl = f0b + (max(max_f, f0b) - f0b) * fres
                spec_ibl_w = (0.72 if metal > 0.5 else 0.52) * ao

                outr = d1r + d2r + d3r + diff_ibl_r + env_r * fr_ibl * spec_ibl_w
                outg = d1g + d2g + d3g + diff_ibl_g + env_g * fg_ibl * spec_ibl_w
                outb = d1b + d2b + d3b + diff_ibl_b + env_b * fb_ibl * spec_ibl_w

                if clearcoat_fac > 0.01:
                    cc_env_r, cc_env_g, cc_env_b = _sample_studio_ibl(rx, ry, rz, clearcoat_rough)
                    cc_f = (0.04 + 0.96 * fres) * clearcoat_fac * 0.65
                    outr += cc_env_r * cc_f
                    outg += cc_env_g * cc_f
                    outb += cc_env_b * cc_f

                if transmission_fac > 0.05:
                    # Smoked translucent glass/Tritan: Beer-Lambert tint over background + Fresnel reflection
                    bg_r = rgb_lin[py, px, 0]
                    bg_g = rgb_lin[py, px, 1]
                    bg_b = rgb_lin[py, px, 2]
                    # Grazing angle increases opacity & Fresnel reflection realistically
                    fres_glass = 0.06 + 0.82 * math.pow(1.0 - ndotv, 3.0)
                    trans = transmission_fac * (1.0 - fres_glass)
                    # Beer-Lambert smoked attenuation tinted by local albedo
                    tint_r = 0.25 + 0.75 * ar
                    tint_g = 0.25 + 0.75 * ag
                    tint_b = 0.25 + 0.75 * ab
                    # Specular highlight on glass surface
                    sp_r = d1r + d2r + d3r + env_r * (0.12 + 0.80 * fres_glass) * 0.75
                    sp_g = d1g + d2g + d3g + env_g * (0.12 + 0.80 * fres_glass) * 0.75
                    sp_b = d1b + d2b + d3b + env_b * (0.12 + 0.80 * fres_glass) * 0.75
                    rgb_lin[py, px, 0] = bg_r * tint_r * trans + ar * (1.0 - trans) * 0.55 + sp_r
                    rgb_lin[py, px, 1] = bg_g * tint_g * trans + ag * (1.0 - trans) * 0.55 + sp_g
                    rgb_lin[py, px, 2] = bg_b * tint_b * trans + ab * (1.0 - trans) * 0.55 + sp_b
                    zbuf[py, px] = z_pix
                    alpha[py, px] = 1.0
                    obj_id_buf[py, px] = prim_obj_id
                else:
                    rgb_lin[py, px, 0] = outr
                    rgb_lin[py, px, 1] = outg
                    rgb_lin[py, px, 2] = outb
                    zbuf[py, px] = z_pix
                    alpha[py, px] = 1.0
                    obj_id_buf[py, px] = prim_obj_id


def _render_studio_backdrop_lin(
    camera: CameraModel,
    floor_z: float = -0.72,
    top_view: bool = False,
) -> np.ndarray:
    """Render a clean bright gallery studio backdrop + subtle terrazzo floor in linear RGB."""
    H, W = int(camera.height), int(camera.width)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)

    if top_view:
        # Soft bright studio sweep for top-down layout check
        dy = (ys / max(H, 1) - 0.5) * 2.0
        dx = (xs / max(W, 1) - 0.5) * 2.0
        vig = np.clip(1.0 - 0.08 * (dx * dx + dy * dy), 0.86, 1.0)
        bg_srgb = np.stack([0.945 * vig, 0.948 * vig, 0.955 * vig], axis=-1)
        return srgb_to_linear(bg_srgb)

    # Soft studio cyclorama vertical wall gradient
    t_y = ys / max(H - 1, 1)
    wall = np.stack(
        [
            0.91 - 0.06 * t_y,
            0.92 - 0.055 * t_y,
            0.935 - 0.05 * t_y,
        ],
        axis=-1,
    )

    # Analytically intersect camera rays with floor plane z = floor_z
    R_cw, _ = camera.look_at_extrinsics()
    R_wc = R_cw.T
    eye = np.asarray(camera.eye, dtype=np.float64)
    dx_c = (xs.astype(np.float64) + 0.5 - camera.cx) / camera.fx
    dy_c = (ys.astype(np.float64) + 0.5 - camera.cy) / camera.fy
    dir_x = R_wc[0, 0] * dx_c + R_wc[0, 1] * dy_c + R_wc[0, 2]
    dir_y = R_wc[1, 0] * dx_c + R_wc[1, 1] * dy_c + R_wc[1, 2]
    dir_z = R_wc[2, 0] * dx_c + R_wc[2, 1] * dy_c + R_wc[2, 2]

    hit = dir_z < -1e-4
    if np.any(hit):
        t_ray = np.where(hit, (floor_z - eye[2]) / np.where(hit, dir_z, -1.0), 1e6)
        fx_w = eye[0] + t_ray * dir_x
        fy_w = eye[1] + t_ray * dir_y
        dist = np.hypot(fx_w, fy_w)
        # Subtle fine terrazzo tile + soft table floor shadow directly beneath table center
        tile_u = np.sin(fx_w * 52.0) * np.sin(fy_w * 52.0)
        speck = np.sin(fx_w * 190.0 + fy_w * 130.0) * np.cos(fx_w * 140.0 - fy_w * 210.0)
        floor_base = 0.855 + 0.008 * tile_u + 0.012 * speck
        # Soft ambient ground shadow under table footprint
        under_table = 1.0 - 0.16 * np.exp(-((dist / 0.52) ** 2))
        floor_col = np.stack(
            [
                floor_base * under_table * 1.00,
                floor_base * under_table * 0.995,
                floor_base * under_table * 0.985,
            ],
            axis=-1,
        )
        # Smooth studio cyclorama horizon blend beyond 2.4m
        blend = np.where(hit, np.exp(-np.maximum(dist - 1.1, 0.0) / 1.4), 0.0).astype(np.float32)
        wall = wall * (1.0 - blend[..., None]) + floor_col.astype(np.float32) * blend[..., None]

    return srgb_to_linear(np.clip(wall, 0.0, 1.0))


def _aces_filmic_tonemap_to_srgb(rgb_lin: np.ndarray, exposure: float = 1.02) -> np.ndarray:
    """ACES Filmic tone mapping + linear -> sRGB gamma encoding."""
    x = np.maximum(rgb_lin * exposure, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    srgb = np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * np.power(np.maximum(mapped, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def _table_plane_depth_fast(camera: CameraModel, plane_z: float) -> np.ndarray:
    H, W = camera.height, camera.width
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    R_cw, _ = camera.look_at_extrinsics()
    R_wc = R_cw.T
    eye = np.asarray(camera.eye, dtype=np.float64)
    dx_c = (xs + 0.5 - camera.cx) / camera.fx
    dy_c = (ys + 0.5 - camera.cy) / camera.fy
    dir_z = R_wc[2, 0] * dx_c + R_wc[2, 1] * dy_c + R_wc[2, 2]
    out = np.full((H, W), np.inf, dtype=np.float32)
    valid = dir_z < -1e-5
    out[valid] = ((plane_z - eye[2]) / dir_z[valid]).astype(np.float32)
    return out


@_numba_njit(cache=True)
def _rasterize_alpha_mask_numba(
    mask: np.ndarray,
    u_proj: np.ndarray,
    v_proj: np.ndarray,
    z_cam: np.ndarray,
    faces: np.ndarray,
) -> None:
    """Blazing-fast Numba binary silhouette rasterizer for soft shadows & contact AO."""
    H = mask.shape[0]
    W = mask.shape[1]
    for fi in range(faces.shape[0]):
        i0 = faces[fi, 0]
        i1 = faces[fi, 1]
        i2 = faces[fi, 2]
        if z_cam[i0] <= 0.03 or z_cam[i1] <= 0.03 or z_cam[i2] <= 0.03:
            continue
        x0 = u_proj[i0]; y0 = v_proj[i0]
        x1 = u_proj[i1]; y1 = v_proj[i1]
        x2 = u_proj[i2]; y2 = v_proj[i2]
        min_x = int(math.floor(min(x0, min(x1, x2))))
        max_x = int(math.ceil(max(x0, max(x1, x2))))
        min_y = int(math.floor(min(y0, min(y1, y2))))
        max_y = int(math.ceil(max(y0, max(y1, y2))))
        if min_x < 0: min_x = 0
        if min_y < 0: min_y = 0
        if max_x >= W: max_x = W - 1
        if max_y >= H: max_y = H - 1
        if min_x > max_x or min_y > max_y:
            continue
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-6:
            continue
        inv_area = 1.0 / area
        for py in range(min_y, max_y + 1):
            yc = py + 0.5
            for px in range(min_x, max_x + 1):
                xc = px + 0.5
                w0 = ((x1 - xc) * (y2 - yc) - (x2 - xc) * (y1 - yc)) * inv_area
                w1 = ((x2 - xc) * (y0 - yc) - (x0 - xc) * (y2 - yc)) * inv_area
                if w0 >= -1e-4 and w1 >= -1e-4 and (1.0 - w0 - w1) >= -1e-4:
                    mask[py, px] = 1.0


def _rasterize_silhouette_fast(mesh: TriangleMesh, camera: CameraModel) -> np.ndarray:
    H, W = int(camera.height), int(camera.width)
    mask = np.zeros((H, W), dtype=np.float32)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return mask
    R_cw, t_cw = camera.look_at_extrinsics()
    vc = mesh.vertices.astype(np.float64) @ R_cw.T + t_cw[None, :]
    zc = vc[:, 2].astype(np.float64)
    z_safe = np.where(zc > 1e-4, zc, 1e-4)
    u_p = (camera.fx * (vc[:, 0] / z_safe) + camera.cx).astype(np.float64)
    v_p = (camera.fy * (vc[:, 1] / z_safe) + camera.cy).astype(np.float64)
    _rasterize_alpha_mask_numba(mask, u_p, v_p, zc, mesh.faces.astype(np.int32))
    return mask


def _render_planar_shadow_mask(
    meshes: Sequence[TriangleMesh],
    camera: CameraModel,
    light_dir: np.ndarray,
    table_z: float,
    blur_radius: float = 4.0,
) -> np.ndarray:
    """Project object vertices along light_dir onto z = table_z with soft Gaussian penumbra."""
    H, W = camera.height, camera.width
    shadow_parts: List[TriangleMesh] = []
    lz = max(float(light_dir[2]), 0.25)
    for m in meshes:
        for prim in m.iter_primitives():
            if len(prim.vertices) == 0 or len(prim.faces) == 0:
                continue
            v = prim.vertices.astype(np.float64).copy()
            dz = np.maximum(0.0, v[:, 2] - table_z)
            t = dz / lz
            v[:, 0] -= t * light_dir[0]
            v[:, 1] -= t * light_dir[1]
            v[:, 2] = table_z + 0.001
            shadow_parts.append(TriangleMesh(v.astype(np.float32), prim.faces.copy()))
    if not shadow_parts:
        return np.zeros((H, W), dtype=np.float32)
    merged = merge_meshes(shadow_parts)
    s_alpha = _rasterize_silhouette_fast(merged, camera)
    im = Image.fromarray((np.clip(s_alpha, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    sm = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32) / 255.0
    return sm


def _render_contact_ao_mask(
    meshes: Sequence[TriangleMesh],
    camera: CameraModel,
    table_z: float,
    blur_radius: float = 2.2,
) -> np.ndarray:
    """Tight dark grounded contact-AO shadow directly beneath every object resting on tabletop."""
    H, W = camera.height, camera.width
    ao_parts: List[TriangleMesh] = []
    for m in meshes:
        for prim in m.iter_primitives():
            if len(prim.vertices) == 0 or len(prim.faces) == 0:
                continue
            v = prim.vertices.astype(np.float64).copy()
            z_cut = table_z + max(float(prim.extents[2]) * 0.40, 0.035)
            f = prim.faces
            fc_z = (v[f[:, 0], 2] + v[f[:, 1], 2] + v[f[:, 2], 2]) / 3.0
            sel = fc_z <= z_cut
            if not np.any(sel):
                sel = np.ones(len(f), dtype=np.bool_)
            v[:, 2] = table_z + 0.0008
            ao_parts.append(TriangleMesh(v.astype(np.float32), f[sel].copy()))
    if not ao_parts:
        return np.zeros((H, W), dtype=np.float32)
    merged = merge_meshes(ao_parts)
    a_mask = _rasterize_silhouette_fast(merged, camera)
    im = Image.fromarray((np.clip(a_mask, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32) / 255.0


def render_scene_pbr(
    table_mesh: TriangleMesh,
    object_meshes: Sequence[TriangleMesh],
    camera: CameraModel,
    table_z: float = 0.0,
    floor_z: float = -0.72,
    top_view: bool = False,
    ssaa: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a multi-material PBR tabletop scene with shadows, contact AO, IBL & ACES tone mapping."""
    ssaa = max(1, int(ssaa))
    if ssaa > 1:
        hi_cam = CameraModel(
            width=camera.width * ssaa,
            height=camera.height * ssaa,
            fov_y_deg=camera.fov_y_deg,
            eye=list(camera.eye),
            target=list(camera.target),
            up=list(camera.up),
        )
    else:
        hi_cam = camera

    H, W = int(hi_cam.height), int(hi_cam.width)
    rgb_lin = _render_studio_backdrop_lin(hi_cam, floor_z=floor_z, top_view=top_view)
    alpha = np.zeros((H, W), dtype=np.float32)
    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    obj_id_buf = np.zeros((H, W), dtype=np.int32)

    R_cw, t_cw = hi_cam.look_at_extrinsics()
    eye = np.asarray(hi_cam.eye, dtype=np.float64)
    dummy_tex = np.zeros((1, 1, 3), dtype=np.uint8)

    # Collect primitives: opaque first, transmissive/glass second
    opaque_queue: List[Tuple[int, TriangleMesh]] = []
    trans_queue: List[Tuple[int, TriangleMesh]] = []
    for prim in table_mesh.iter_primitives():
        opaque_queue.append((0, prim))
    for idx, om in enumerate(object_meshes, start=1):
        for prim in om.iter_primitives():
            mat = prim.material
            if mat is not None and mat.transmission_factor > 0.05:
                trans_queue.append((idx, prim))
            else:
                opaque_queue.append((idx, prim))

    def _draw_prim(obj_id: int, prim: TriangleMesh) -> None:
        if len(prim.vertices) == 0 or len(prim.faces) == 0:
            return
        vw = prim.vertices.astype(np.float64)
        vc = vw @ R_cw.T + t_cw[None, :]
        zc = vc[:, 2].astype(np.float64)
        z_safe = np.where(zc > 1e-4, zc, 1e-4)
        u_p = (hi_cam.fx * (vc[:, 0] / z_safe) + hi_cam.cx).astype(np.float64)
        v_p = (hi_cam.fy * (vc[:, 1] / z_safe) + hi_cam.cy).astype(np.float64)

        nw = _normalize(prim.normals.astype(np.float64))
        vcols_lin = srgb_to_linear(prim.vertex_colors).astype(np.float64)
        if prim.uvs is not None and len(prim.uvs) == len(prim.vertices):
            uvs = prim.uvs.astype(np.float64)
        else:
            uvs = np.zeros((len(prim.vertices), 2), dtype=np.float64)

        mat = prim.material if prim.material is not None else PBRMaterial()
        bcf_lin = srgb_to_linear(np.asarray(mat.base_color_factor[:3], dtype=np.float32))
        bc_tex = mat.base_color_texture if mat.base_color_texture is not None else dummy_tex
        mr_tex = mat.metallic_roughness_texture if mat.metallic_roughness_texture is not None else dummy_tex
        nm_tex = mat.normal_texture if mat.normal_texture is not None else dummy_tex

        _rasterize_pbr_primitive(
            rgb_lin,
            alpha,
            zbuf,
            obj_id_buf,
            vw,
            nw,
            vcols_lin,
            uvs,
            prim.faces.astype(np.int32),
            u_p,
            v_p,
            zc,
            float(eye[0]),
            float(eye[1]),
            float(eye[2]),
            float(bcf_lin[0]),
            float(bcf_lin[1]),
            float(bcf_lin[2]),
            float(mat.metallic_factor),
            float(mat.roughness_factor),
            float(mat.clearcoat_factor),
            float(mat.clearcoat_roughness),
            float(mat.transmission_factor),
            bool(mat.use_vertex_colors),
            mat.base_color_texture is not None,
            bc_tex,
            mat.metallic_roughness_texture is not None,
            mr_tex,
            mat.normal_texture is not None,
            nm_tex,
            float(mat.normal_scale),
            int(obj_id),
            float(table_z),
        )

    # 1) Render table first
    for oid, prim in opaque_queue:
        if oid == 0:
            _draw_prim(oid, prim)

    # 2) Apply soft studio directional shadow + tight grounded contact AO onto tabletop surface BEFORE objects!
    if object_meshes:
        l_dir = _normalize(np.array([0.36, -0.46, 0.81], dtype=np.float64))
        soft_sh = _render_planar_shadow_mask(object_meshes, hi_cam, light_dir=l_dir, table_z=table_z, blur_radius=5.0 * ssaa)
        contact_ao = _render_contact_ao_mask(object_meshes, hi_cam, table_z=table_z, blur_radius=2.2 * ssaa)
        table_depth = _table_plane_depth_fast(hi_cam, table_z)
        on_table = (obj_id_buf == 0) & (alpha > 0.5) & np.isfinite(table_depth) & (np.abs(zbuf - table_depth) < 0.025)
        shade = np.where(on_table, np.clip(1.0 - 0.36 * soft_sh - 0.42 * contact_ao, 0.30, 1.0), 1.0)
        rgb_lin *= shade[:, :, None].astype(np.float32)

    # 3) Render opaque tabletop objects
    for oid, prim in opaque_queue:
        if oid > 0:
            _draw_prim(oid, prim)

    # 4) Render transmissive / smoked glass objects LAST (so they refract/tint the shadowed tabletop & background behind them!)
    for oid, prim in trans_queue:
        _draw_prim(oid, prim)

    srgb = _aces_filmic_tonemap_to_srgb(rgb_lin, exposure=0.95)

    if ssaa > 1:
        im = Image.fromarray((srgb * 255.0).astype(np.uint8))
        im_ds = im.resize((camera.width, camera.height), Image.Resampling.LANCZOS)
        srgb = np.asarray(im_ds, dtype=np.float32) / 255.0
        alpha = alpha[::ssaa, ::ssaa]
        zbuf = zbuf[::ssaa, ::ssaa]

    return srgb, alpha, zbuf


def render_scene_views(
    table_mesh: TriangleMesh,
    object_meshes: Sequence[TriangleMesh],
    camera: CameraModel,
    table_z: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Render high-craft PBR perspective view, top-down layout view, and object silhouette mask."""
    floor_z = float(table_mesh.bounds[0][2]) if len(table_mesh.vertices) else -0.72

    # Render crisp higher-resolution PBR views (1.5x–2x cleaner than legacy 640px)
    scale_w = max(1, int(round(960 / max(camera.width, 1))))
    render_w = max(camera.width, 960)
    render_h = int(round(render_w * camera.height / max(camera.width, 1)))
    persp_cam = CameraModel(
        width=render_w,
        height=render_h,
        fov_y_deg=camera.fov_y_deg,
        eye=list(camera.eye),
        target=list(camera.target),
        up=list(camera.up),
    )
    persp_rgb, _, _ = render_scene_pbr(
        table_mesh,
        object_meshes,
        persp_cam,
        table_z=table_z,
        floor_z=floor_z,
        top_view=False,
        ssaa=2,
    )

    objs_only = merge_meshes(list(object_meshes), name="objects_only")
    obj_alpha = _rasterize_silhouette_fast(objs_only, camera)
    obj_depth = np.full((int(camera.height), int(camera.width)), np.inf, dtype=np.float32)

    table_span = float(max(table_mesh.extents[0], table_mesh.extents[1], 0.65))
    top_eye_z = max(1.70, table_span * 2.15)
    top_cam = CameraModel(
        width=render_h,
        height=render_h,
        fov_y_deg=35.0,
        eye=[0.0, -0.02, top_eye_z],
        target=[0.0, 0.0, table_z],
        up=[0.0, 1.0, 0.0],
    )
    top_rgb, _, _ = render_scene_pbr(
        table_mesh,
        object_meshes,
        top_cam,
        table_z=table_z,
        floor_z=floor_z,
        top_view=True,
        ssaa=2,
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
    """Create a publication-ready 3-column comparison strip: Real | 3D PBR Output | Top-View Layout."""
    H, W = rendered_rgb.shape[:2]
    real_im = Image.open(real_image_path).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    out_im = Image.fromarray(rendered_rgb)
    top_im = Image.fromarray(top_view_rgb).resize((H, H), Image.Resampling.LANCZOS)

    header_h = 40
    pad = 14
    total_w = W * 2 + H + pad * 4
    total_h = H + header_h + pad * 2
    canvas = Image.new("RGB", (total_w, total_h), (248, 249, 251))
    canvas.paste(real_im, (pad, header_h + pad))
    canvas.paste(out_im, (W + pad * 2, header_h + pad))
    canvas.paste(top_im, (W * 2 + pad * 3, header_h + pad))

    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 8, 12), f"Real-World Input ({title})", fill=(30, 35, 45))
    draw.text((W + pad * 2 + 8, 12), "Reconstructed 3D Digital Twin (Multi-Material PBR)", fill=(20, 85, 165))
    draw.text((W * 2 + pad * 3 + 8, 12), "Top-View Collision-Free Layout", fill=(25, 115, 70))
    return canvas


def render_turntable_frames(
    table_mesh: TriangleMesh,
    object_meshes: Sequence[TriangleMesh],
    base_camera: CameraModel,
    n_frames: int = 24,
    width: int = 480,
    height: int = 360,
    table_z: float = 0.0,
) -> List[Image.Image]:
    """Render 360-degree orbiting PBR turntable animation frames."""
    floor_z = float(table_mesh.bounds[0][2]) if len(table_mesh.vertices) else -0.72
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
        rgb, _, _ = render_scene_pbr(
            table_mesh,
            object_meshes,
            cam,
            table_z=table_z,
            floor_z=floor_z,
            top_view=False,
            ssaa=1,
        )
        frames.append(Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)))
    return frames
