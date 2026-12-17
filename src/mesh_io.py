"""Pure-Python 3D triangle mesh engine with standards-compliant OBJ and GLB 2.0 I/O.

Supports:
- Reading and writing binary glTF 2.0 (.glb) files with multi-node scene hierarchies
  (compatible with Three.js, Blender, Isaac Sim, MuJoCo, PyBullet, and trimesh).
- Reading and writing Wavefront OBJ meshes.
- Canonicalization (XY centered, bottom flush at z=0, Z-up).
- Exact signed-volume mass and diagonal inertia tensor estimation.
- Detailed multi-part procedural tabletop object meshes for standalone testing
  and fallback reconstruction prior to neural 3D mesh generation on Colab.
"""

from __future__ import annotations

import io
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

try:
    from numba import njit as _numba_njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

    def _numba_njit(*args: Any, **kwargs: Any):  # type: ignore
        def _wrap(fn):
            return fn

        return _wrap


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB -> linear RGB conversion."""
    c = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 linear RGB -> sRGB conversion."""
    c = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-8), 1.0 / 2.4) - 0.055).astype(np.float32)


@dataclass
class PBRMaterial:
    """Standards-compliant glTF 2.0 Metallic-Roughness + Physical PBR material."""

    name: str = "StandardPBR"
    # sRGB base color factor [0..1]; converted to linear on glTF export
    base_color_factor: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic_factor: float = 0.04
    roughness_factor: float = 0.50
    clearcoat_factor: float = 0.0
    clearcoat_roughness: float = 0.14
    transmission_factor: float = 0.0
    ior: float = 1.50
    thickness_factor: float = 0.0
    attenuation_color: Optional[Tuple[float, float, float]] = None  # sRGB
    attenuation_distance: float = 0.18
    sheen_color: Optional[Tuple[float, float, float]] = None  # sRGB
    sheen_roughness: float = 0.5
    emissive_factor: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    alpha_mode: str = "OPAQUE"  # "OPAQUE" or "BLEND"
    double_sided: bool = True
    use_vertex_colors: bool = True
    # Optional uint8 textures (H, W, 3) or (H, W, 4)
    base_color_texture: Optional[np.ndarray] = None
    # glTF metallicRoughnessTexture: G = roughness, B = metallic (R unused / optional AO)
    metallic_roughness_texture: Optional[np.ndarray] = None
    normal_texture: Optional[np.ndarray] = None
    normal_scale: float = 0.85

    def copy(self) -> "PBRMaterial":
        return PBRMaterial(
            name=self.name,
            base_color_factor=self.base_color_factor,
            metallic_factor=self.metallic_factor,
            roughness_factor=self.roughness_factor,
            clearcoat_factor=self.clearcoat_factor,
            clearcoat_roughness=self.clearcoat_roughness,
            transmission_factor=self.transmission_factor,
            ior=self.ior,
            thickness_factor=self.thickness_factor,
            attenuation_color=self.attenuation_color,
            attenuation_distance=self.attenuation_distance,
            sheen_color=self.sheen_color,
            sheen_roughness=self.sheen_roughness,
            emissive_factor=self.emissive_factor,
            alpha_mode=self.alpha_mode,
            double_sided=self.double_sided,
            use_vertex_colors=self.use_vertex_colors,
            base_color_texture=self.base_color_texture,
            metallic_roughness_texture=self.metallic_roughness_texture,
            normal_texture=self.normal_texture,
            normal_scale=self.normal_scale,
        )


@dataclass
class TriangleMesh:
    """In-memory indexed triangle mesh with normals, vertex colors, UVs, and PBR materials.

    Optionally holds `submeshes` for multi-material single-node glTF export (e.g. a mug,
    scissors, water jug, potted plant, or wooden table with distinct material parts).
    """

    vertices: np.ndarray  # (N, 3) float32
    faces: np.ndarray  # (M, 3) int32
    normals: Optional[np.ndarray] = None  # (N, 3) float32
    vertex_colors: Optional[np.ndarray] = None  # (N, 3) float32 in [0, 1] sRGB
    name: str = "mesh"
    uvs: Optional[np.ndarray] = None  # (N, 2) float32
    material: Optional[PBRMaterial] = None
    submeshes: Optional[List["TriangleMesh"]] = None

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float32)
        self.faces = np.asarray(self.faces, dtype=np.int32)
        if self.normals is None:
            self.normals = compute_vertex_normals(self.vertices, self.faces)
        else:
            self.normals = np.asarray(self.normals, dtype=np.float32)
        if self.vertex_colors is None:
            self.vertex_colors = np.full((len(self.vertices), 3), 0.78, dtype=np.float32)
        else:
            c = np.asarray(self.vertex_colors, dtype=np.float32)
            if c.ndim == 1 and c.shape[0] == 3:
                c = np.tile(c[None, :], (len(self.vertices), 1))
            self.vertex_colors = np.clip(c[:, :3], 0.0, 1.0)
        if self.uvs is not None:
            self.uvs = np.asarray(self.uvs, dtype=np.float32)

    def iter_primitives(self) -> List["TriangleMesh"]:
        """Return list of material-homogeneous sub-primitives for rendering and glTF export."""
        if self.submeshes:
            out: List[TriangleMesh] = []
            for sm in self.submeshes:
                out.extend(sm.iter_primitives())
            return out
        return [self]

    @property
    def bounds(self) -> np.ndarray:
        if len(self.vertices) == 0:
            if self.submeshes:
                bs = [sm.bounds for sm in self.submeshes if len(sm.vertices) > 0]
                if bs:
                    return np.stack([np.min([b[0] for b in bs], axis=0), np.max([b[1] for b in bs], axis=0)], axis=0)
            return np.zeros((2, 3), dtype=np.float64)
        return np.stack([self.vertices.min(axis=0), self.vertices.max(axis=0)], axis=0).astype(
            np.float64
        )

    @property
    def extents(self) -> np.ndarray:
        b = self.bounds
        return b[1] - b[0]

    @property
    def center(self) -> np.ndarray:
        b = self.bounds
        return 0.5 * (b[0] + b[1])

    def copy(self) -> "TriangleMesh":
        return TriangleMesh(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            normals=self.normals.copy() if self.normals is not None else None,
            vertex_colors=self.vertex_colors.copy() if self.vertex_colors is not None else None,
            name=self.name,
            uvs=self.uvs.copy() if self.uvs is not None else None,
            material=self.material.copy() if self.material is not None else None,
            submeshes=[sm.copy() for sm in self.submeshes] if self.submeshes else None,
        )

    def transformed(self, mat4: np.ndarray) -> "TriangleMesh":
        M = np.asarray(mat4, dtype=np.float64)
        R = M[:3, :3]
        t = M[:3, 3]
        verts = (self.vertices.astype(np.float64) @ R.T + t[None, :]).astype(np.float32) if len(self.vertices) else self.vertices.copy()
        faces = self.faces.copy()
        flip = np.linalg.det(R) < 0
        if flip and len(faces):
            faces = faces[:, [0, 2, 1]]
        # Transform explicit normals via inverse-transpose so hard/beveled normals survive
        norms = None
        if self.normals is not None and len(self.normals) == len(self.vertices) and len(self.vertices) > 0:
            try:
                R_inv_t = np.linalg.inv(R).T
                n = self.normals.astype(np.float64) @ R_inv_t.T
                if flip:
                    n = -n
                nlen = np.linalg.norm(n, axis=1, keepdims=True)
                norms = np.where(nlen > 1e-12, n / np.maximum(nlen, 1e-12), np.array([0.0, 0.0, 1.0])).astype(np.float32)
            except np.linalg.LinAlgError:
                norms = None
        new_subs = [sm.transformed(M) for sm in self.submeshes] if self.submeshes else None
        return TriangleMesh(
            vertices=verts,
            faces=faces,
            normals=norms,
            vertex_colors=self.vertex_colors.copy(),
            name=self.name,
            uvs=self.uvs.copy() if self.uvs is not None else None,
            material=self.material.copy() if self.material is not None else None,
            submeshes=new_subs,
        )

    def canonicalize(self, target_extents: Optional[Sequence[float]] = None) -> "TriangleMesh":
        """Center XY at origin and rest minimum Z flush on z=0 (preserving submeshes & UVs)."""
        b = self.bounds
        vmin, vmax = b[0], b[1]
        if len(self.vertices) == 0 and not self.submeshes:
            return self.copy()
        cx = 0.5 * (vmin[0] + vmax[0])
        cy = 0.5 * (vmin[1] + vmax[1])
        M = np.eye(4, dtype=np.float64)
        if target_extents is not None:
            ext = np.maximum(vmax - vmin, 1e-6)
            tgt = np.asarray(target_extents, dtype=np.float64)
            scale = tgt / ext
            M[0, 0], M[1, 1], M[2, 2] = scale[0], scale[1], scale[2]
            M[0, 3] = -cx * scale[0]
            M[1, 3] = -cy * scale[1]
            M[2, 3] = -vmin[2] * scale[2]
        else:
            M[0, 3] = -cx
            M[1, 3] = -cy
            M[2, 3] = -vmin[2]
        return self.transformed(M)

    def estimate_volume_m3(self) -> float:
        """Signed tetrahedral volume of a closed mesh (absolute value)."""
        if len(self.faces) == 0:
            return 0.0
        v0 = self.vertices[self.faces[:, 0]].astype(np.float64)
        v1 = self.vertices[self.faces[:, 1]].astype(np.float64)
        v2 = self.vertices[self.faces[:, 2]].astype(np.float64)
        signed = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
        vol = abs(float(np.sum(signed)))
        if vol < 1e-9:
            ext = self.extents
            vol = float(ext[0] * ext[1] * ext[2]) * 0.55
        return max(vol, 1e-7)

    def estimate_mass_and_inertia(
        self, density_kg_m3: float = 650.0, override_mass_kg: Optional[float] = None
    ) -> Tuple[float, Tuple[float, float, float]]:
        """Estimate mass (kg) and principal box-equivalent inertia (ixx, iyy, izz)."""
        vol = self.estimate_volume_m3()
        mass = float(override_mass_kg) if override_mass_kg is not None else max(0.03, vol * density_kg_m3)
        ext = np.maximum(self.extents, 0.01)
        ixx = mass * (ext[1] ** 2 + ext[2] ** 2) / 12.0
        iyy = mass * (ext[0] ** 2 + ext[2] ** 2) / 12.0
        izz = mass * (ext[0] ** 2 + ext[1] ** 2) / 12.0
        return float(mass), (max(ixx, 1e-6), max(iyy, 1e-6), max(izz, 1e-6))


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals."""
    n_verts = len(vertices)
    if n_verts == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if len(faces) == 0:
        out = np.zeros((n_verts, 3), dtype=np.float32)
        out[:, 2] = 1.0
        return out
    v = vertices.astype(np.float64)
    v0 = v[faces[:, 0]]
    v1 = v[faces[:, 1]]
    v2 = v[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros((n_verts, 3), dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(norms > 1e-12, vn / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))
    return vn.astype(np.float32)


def merge_meshes(meshes: Sequence[TriangleMesh], name: str = "merged") -> TriangleMesh:
    """Concatenate multiple TriangleMeshes into one flattened TriangleMesh."""
    flat: List[TriangleMesh] = []
    for m in meshes:
        flat.extend(m.iter_primitives())
    valid = [m for m in flat if len(m.vertices) > 0 and len(m.faces) > 0]
    if not valid:
        return TriangleMesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), name=name)
    verts_list, faces_list, cols_list, norms_list = [], [], [], []
    all_have_uv = all(m.uvs is not None and len(m.uvs) == len(m.vertices) for m in valid)
    uv_list = []
    offset = 0
    for m in valid:
        verts_list.append(m.vertices.astype(np.float32))
        faces_list.append(m.faces.astype(np.int32) + offset)
        cols_list.append(m.vertex_colors.astype(np.float32))
        norms_list.append(m.normals.astype(np.float32))
        if all_have_uv:
            uv_list.append(m.uvs.astype(np.float32))
        offset += len(m.vertices)
    return TriangleMesh(
        vertices=np.concatenate(verts_list, axis=0),
        faces=np.concatenate(faces_list, axis=0),
        normals=np.concatenate(norms_list, axis=0),
        vertex_colors=np.concatenate(cols_list, axis=0),
        uvs=np.concatenate(uv_list, axis=0) if all_have_uv else None,
        material=valid[0].material.copy() if len(valid) == 1 and valid[0].material is not None else None,
        name=name,
    )


def assemble_multipart_mesh(parts: Sequence[TriangleMesh], name: str = "multipart") -> TriangleMesh:
    """Combine multiple material-distinct parts into one multi-primitive TriangleMesh.

    The returned mesh exposes flattened `vertices`/`faces`/`vertex_colors` for bounds,
    inertia, OBJ export, and legacy renderers, while retaining `submeshes` for full
    multi-material PBR rendering and glTF 2.0 multi-primitive export.
    """
    valid: List[TriangleMesh] = []
    for p in parts:
        for prim in p.iter_primitives():
            if len(prim.vertices) > 0 and len(prim.faces) > 0:
                valid.append(prim.copy())
    if not valid:
        return TriangleMesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), name=name)
    if len(valid) == 1:
        out = valid[0]
        out.name = name
        return out
    merged = merge_meshes(valid, name=name)
    merged.submeshes = valid
    return merged


def remove_floating_debris(mesh: TriangleMesh, min_ratio: float = 0.04) -> TriangleMesh:
    """Remove small disconnected mesh fragments (< min_ratio of largest component's faces).

    Uses spatially welded vertex keys for connectivity so UV-seam duplicate vertices on
    textured meshes (e.g. xatlas / Hunyuan3D-2 Paint) never split a manifold surface into
    false islands, while preserving exact original vertex indices, normals, and UVs.
    """
    if mesh.submeshes:
        return mesh.copy()
    n_f = len(mesh.faces)
    n_v = len(mesh.vertices)
    if n_f < 20 or n_v == 0:
        return mesh.copy()

    # Weld co-located UV-seam vertices ONLY for topological connectivity
    verts = mesh.vertices.astype(np.float64)
    vmin = verts.min(axis=0)
    span = float(np.max(verts.max(axis=0) - vmin))
    eps = max(span * 1e-4, 1e-6)
    q = np.rint((verts - vmin[None, :]) / eps).astype(np.int64)
    q_contig = np.ascontiguousarray(q)
    q_view = q_contig.view(np.dtype((np.void, q_contig.dtype.itemsize * 3))).ravel()
    _, weld_ids = np.unique(q_view, return_inverse=True)
    n_w = int(weld_ids.max()) + 1

    # Build welded-vertex -> faces adjacency
    w_to_f: List[List[int]] = [[] for _ in range(n_w)]
    faces = mesh.faces
    w0 = weld_ids[faces[:, 0]]
    w1 = weld_ids[faces[:, 1]]
    w2 = weld_ids[faces[:, 2]]
    for fi in range(n_f):
        a, b, c = int(w0[fi]), int(w1[fi]), int(w2[fi])
        w_to_f[a].append(fi)
        if b != a:
            w_to_f[b].append(fi)
        if c != a and c != b:
            w_to_f[c].append(fi)

    visited = np.zeros(n_f, dtype=np.bool_)
    comps: List[List[int]] = []
    for start in range(n_f):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: List[int] = []
        while stack:
            fi = stack.pop()
            comp.append(fi)
            for wi in (int(w0[fi]), int(w1[fi]), int(w2[fi])):
                for nb in w_to_f[wi]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
        comps.append(comp)

    if len(comps) <= 1:
        return mesh.copy()

    max_sz = max(len(c) for c in comps)
    keep_f = np.zeros(n_f, dtype=np.bool_)
    for c in comps:
        if len(c) >= max(10, int(max_sz * min_ratio)):
            keep_f[c] = True
    if keep_f.all():
        return mesh.copy()
    return split_mesh_by_face_mask(mesh, keep_f)[0]


def split_mesh_by_face_mask(
    mesh: TriangleMesh, face_mask: np.ndarray
) -> Tuple[TriangleMesh, TriangleMesh]:
    """Split a TriangleMesh into (mask_true_mesh, mask_false_mesh) with compacted vertices."""
    mask = np.asarray(face_mask, dtype=np.bool_)

    def _subset(sel: np.ndarray, suffix: str) -> TriangleMesh:
        if not np.any(sel):
            return TriangleMesh(
                np.zeros((0, 3), np.float32),
                np.zeros((0, 3), np.int32),
                name=f"{mesh.name}_{suffix}",
            )
        sub_f = mesh.faces[sel]
        uniq_v, inv = np.unique(sub_f.reshape(-1), return_inverse=True)
        new_f = inv.reshape((-1, 3)).astype(np.int32)
        return TriangleMesh(
            vertices=mesh.vertices[uniq_v].copy(),
            faces=new_f,
            normals=mesh.normals[uniq_v].copy() if mesh.normals is not None else None,
            vertex_colors=mesh.vertex_colors[uniq_v].copy(),
            uvs=mesh.uvs[uniq_v].copy() if mesh.uvs is not None else None,
            material=mesh.material.copy() if mesh.material is not None else None,
            name=f"{mesh.name}_{suffix}",
        )

    return _subset(mask, "a"), _subset(~mask, "b")


@_numba_njit(cache=True)
def _quadric_cluster_core(
    verts: np.ndarray,
    faces: np.ndarray,
    vcols: np.ndarray,
    cell_ids: np.ndarray,
    n_cells: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate Garland-Heckbert plane quadrics per voxel cell and solve optimal positions."""
    A = np.zeros((n_cells, 3, 3), dtype=np.float64)
    b = np.zeros((n_cells, 3), dtype=np.float64)
    v_sum = np.zeros((n_cells, 3), dtype=np.float64)
    c_sum = np.zeros((n_cells, 3), dtype=np.float64)
    v_cnt = np.zeros(n_cells, dtype=np.int64)
    vmin = np.full((n_cells, 3), 1e30, dtype=np.float64)
    vmax = np.full((n_cells, 3), -1e30, dtype=np.float64)

    for vi in range(len(verts)):
        cid = cell_ids[vi]
        vx, vy, vz = verts[vi, 0], verts[vi, 1], verts[vi, 2]
        v_sum[cid, 0] += vx
        v_sum[cid, 1] += vy
        v_sum[cid, 2] += vz
        c_sum[cid, 0] += vcols[vi, 0]
        c_sum[cid, 1] += vcols[vi, 1]
        c_sum[cid, 2] += vcols[vi, 2]
        v_cnt[cid] += 1
        if vx < vmin[cid, 0]: vmin[cid, 0] = vx
        if vy < vmin[cid, 1]: vmin[cid, 1] = vy
        if vz < vmin[cid, 2]: vmin[cid, 2] = vz
        if vx > vmax[cid, 0]: vmax[cid, 0] = vx
        if vy > vmax[cid, 1]: vmax[cid, 1] = vy
        if vz > vmax[cid, 2]: vmax[cid, 2] = vz

    for fi in range(len(faces)):
        i0, i1, i2 = faces[fi, 0], faces[fi, 1], faces[fi, 2]
        c0, c1, c2 = cell_ids[i0], cell_ids[i1], cell_ids[i2]
        x0, y0, z0 = verts[i0, 0], verts[i0, 1], verts[i0, 2]
        e1x, e1y, e1z = verts[i1, 0] - x0, verts[i1, 1] - y0, verts[i1, 2] - z0
        e2x, e2y, e2z = verts[i2, 0] - x0, verts[i2, 1] - y0, verts[i2, 2] - z0
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        area2 = math.sqrt(nx * nx + ny * ny + nz * nz)
        if area2 < 1e-14:
            continue
        inv = 1.0 / area2
        nx *= inv
        ny *= inv
        nz *= inv
        d = -(nx * x0 + ny * y0 + nz * z0)
        w = area2  # Area-weighted plane quadric

        for k in range(3):
            cid = c0 if k == 0 else (c1 if k == 1 else c2)
            if (k == 1 and cid == c0) or (k == 2 and (cid == c0 or cid == c1)):
                continue
            A[cid, 0, 0] += w * nx * nx
            A[cid, 0, 1] += w * nx * ny
            A[cid, 0, 2] += w * nx * nz
            A[cid, 1, 1] += w * ny * ny
            A[cid, 1, 2] += w * ny * nz
            A[cid, 2, 2] += w * nz * nz
            b[cid, 0] += -w * d * nx
            b[cid, 1] += -w * d * ny
            b[cid, 2] += -w * d * nz

    new_v = np.zeros((n_cells, 3), dtype=np.float32)
    new_c = np.zeros((n_cells, 3), dtype=np.float32)
    for cid in range(n_cells):
        cnt = max(v_cnt[cid], 1)
        mx = v_sum[cid, 0] / cnt
        my = v_sum[cid, 1] / cnt
        mz = v_sum[cid, 2] / cnt
        new_c[cid, 0] = c_sum[cid, 0] / cnt
        new_c[cid, 1] = c_sum[cid, 1] / cnt
        new_c[cid, 2] = c_sum[cid, 2] / cnt

        # Symmetrize + Tikhonov regularization toward cell mean to guarantee stability
        tr = A[cid, 0, 0] + A[cid, 1, 1] + A[cid, 2, 2]
        reg = max(tr * 0.025, 1e-9)
        a00 = A[cid, 0, 0] + reg
        a01 = A[cid, 0, 1]
        a02 = A[cid, 0, 2]
        a11 = A[cid, 1, 1] + reg
        a12 = A[cid, 1, 2]
        a22 = A[cid, 2, 2] + reg
        r0 = b[cid, 0] + reg * mx
        r1 = b[cid, 1] + reg * my
        r2 = b[cid, 2] + reg * mz

        # 3x3 Cramer's rule
        det = (
            a00 * (a11 * a22 - a12 * a12)
            - a01 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * a12 - a11 * a02)
        )
        px, py, pz = mx, my, mz
        if abs(det) > 1e-18:
            invd = 1.0 / det
            cx = (
                r0 * (a11 * a22 - a12 * a12)
                - a01 * (r1 * a22 - a12 * r2)
                + a02 * (r1 * a12 - a11 * r2)
            ) * invd
            cy = (
                a00 * (r1 * a22 - a12 * r2)
                - r0 * (a01 * a22 - a12 * a02)
                + a02 * (a01 * r2 - r1 * a02)
            ) * invd
            cz = (
                a00 * (a11 * r2 - r1 * a12)
                - a01 * (a01 * r2 - r1 * a02)
                + r0 * (a01 * a12 - a11 * a02)
            ) * invd
            # Clamp inside slightly padded cell bounding box so vertices never shoot out
            pad_x = (vmax[cid, 0] - vmin[cid, 0]) * 0.35 + 1e-5
            pad_y = (vmax[cid, 1] - vmin[cid, 1]) * 0.35 + 1e-5
            pad_z = (vmax[cid, 2] - vmin[cid, 2]) * 0.35 + 1e-5
            if (
                vmin[cid, 0] - pad_x <= cx <= vmax[cid, 0] + pad_x
                and vmin[cid, 1] - pad_y <= cy <= vmax[cid, 1] + pad_y
                and vmin[cid, 2] - pad_z <= cz <= vmax[cid, 2] + pad_z
            ):
                px, py, pz = cx, cy, cz
        new_v[cid, 0] = px
        new_v[cid, 1] = py
        new_v[cid, 2] = pz

    # Filter out collapsed triangles
    out_f = np.empty((len(faces), 3), dtype=np.int32)
    nf = 0
    for fi in range(len(faces)):
        c0 = cell_ids[faces[fi, 0]]
        c1 = cell_ids[faces[fi, 1]]
        c2 = cell_ids[faces[fi, 2]]
        if c0 != c1 and c1 != c2 and c2 != c0:
            out_f[nf, 0] = c0
            out_f[nf, 1] = c1
            out_f[nf, 2] = c2
            nf += 1
    return new_v, out_f[:nf], new_c


def simplify_mesh_quadric_grid(mesh: TriangleMesh, target_faces: int = 12000) -> TriangleMesh:
    """Fast Garland-Heckbert quadric-optimal spatial clustering simplification.

    Simplifies ~500k-face Hunyuan3D-2 meshes down to clean 8k-16k face meshes while
    preserving crisp sculpted features (buttons, keys, seams, handles, rims).
    """
    if len(mesh.faces) <= int(target_faces * 1.12):
        return mesh.copy()

    verts = mesh.vertices.astype(np.float64)
    faces = mesh.faces.astype(np.int32)
    vcols = mesh.vertex_colors.astype(np.float64)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    ext = np.maximum(vmax - vmin, 1e-6)
    max_e = float(ext.max())

    # Estimate initial grid resolution from surface area ratio & refine with 2 binary steps
    best_v, best_f, best_c = None, None, None
    best_err = 1e18
    lo_res, hi_res = 24.0, 260.0
    # Quick heuristic starting guess
    area_proxy = float(np.sqrt(max(target_faces, 200) / 2.2))
    res = float(np.clip(area_proxy * 1.05, lo_res, hi_res))

    for _ in range(5):
        step = max_e / max(res, 8.0)
        ijk = np.floor((verts - vmin[None, :]) / step).astype(np.int64)
        # Hash 3D cell coords into dense 0..n_cells-1 ids
        keys = ijk[:, 0] + (ijk[:, 1] << 20) + (ijk[:, 2] << 40)
        _, cell_ids = np.unique(keys, return_inverse=True)
        n_cells = int(cell_ids.max()) + 1
        nv, nf, nc = _quadric_cluster_core(verts, faces, vcols, cell_ids.astype(np.int64), n_cells)
        err = abs(len(nf) - target_faces)
        if err < best_err and len(nf) > 0:
            best_err = err
            best_v, best_f, best_c = nv, nf, nc
        if len(nf) == 0:
            res *= 1.5
            continue
        ratio = math.sqrt(target_faces / max(len(nf), 1))
        if abs(ratio - 1.0) < 0.08:
            break
        res = float(np.clip(res * ratio, 16.0, 320.0))

    if best_v is None or best_f is None or len(best_f) == 0:
        return mesh.copy()
    # Deduplicate identical triangles (preserving winding)
    f_sorted = np.sort(best_f, axis=1)
    _, uniq_idx = np.unique(f_sorted, axis=0, return_index=True)
    best_f = best_f[np.sort(uniq_idx)]
    return TriangleMesh(
        vertices=best_v,
        faces=best_f,
        normals=None,
        vertex_colors=best_c,
        material=mesh.material.copy() if mesh.material is not None else None,
        name=mesh.name,
    )


def taubin_smooth(
    mesh: TriangleMesh, iterations: int = 3, lam: float = 0.32, mu: float = -0.34
) -> TriangleMesh:
    """Volume-preserving Taubin surface smoothing (removes marching-cubes staircasing)."""
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0 or iterations <= 0:
        return mesh.copy()
    v = mesh.vertices.astype(np.float64).copy()
    f = mesh.faces
    n = len(v)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    u = np.concatenate([edges[:, 0], edges[:, 1]])
    w = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(u, minlength=n).astype(np.float64)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)

    for _ in range(iterations):
        for factor in (lam, mu):
            nb_sum = np.zeros_like(v)
            np.add.at(nb_sum, u, v[w])
            lap = nb_sum * inv_deg[:, None] - v
            v = v + factor * lap

    out = mesh.copy()
    out.vertices = v.astype(np.float32)
    out.normals = compute_vertex_normals(out.vertices, out.faces)
    return out


def loop_subdivide_manifold(mesh: TriangleMesh, smooth_strength: float = 0.85) -> TriangleMesh:
    """1-step Loop subdivision on a clean manifold triangle mesh (4x faces, silky-smooth normals).

    Preserves exact manifold topology with zero inner/outer-wall fusion or normal flips,
    turning 3,000-face QEM meshes into crisp 12,000-face smooth studio-grade geometry.
    """
    v = mesh.vertices.astype(np.float64)
    f = mesh.faces.astype(np.int32)
    c = mesh.vertex_colors.astype(np.float64)
    n_v = len(v)
    n_f = len(f)
    if n_v == 0 or n_f == 0:
        return mesh.copy()

    # Collect all 3 half-edges per face along with opposite vertex index
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    all_edges = np.vstack([e01, e12, e20])  # (3*n_f, 2)
    opp_verts = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])

    # Map undirected edge (a, b) -> unique edge id
    edge_keys = all_edges[:, 0].astype(np.int64) * (n_v + 1) + all_edges[:, 1].astype(np.int64)
    uniq_keys, first_idx, inv_e = np.unique(edge_keys, return_index=True, return_inverse=True)
    n_e = len(uniq_keys)
    u_a = all_edges[first_idx, 0]
    u_b = all_edges[first_idx, 1]

    # Accumulate opposite vertices per undirected edge (interior edges have 2 opposites)
    opp_sum = np.zeros((n_e, 3), dtype=np.float64)
    opp_cnt = np.zeros(n_e, dtype=np.int32)
    np.add.at(opp_sum, inv_e, v[opp_verts])
    np.add.at(opp_cnt, inv_e, 1)

    # Odd (edge) vertices: Loop rule (3/8)*(va+vb) + (1/8)*(vc+vd) for interior edges
    mid = 0.5 * (v[u_a] + v[u_b])
    loop_odd = np.where(
        (opp_cnt == 2)[:, None],
        0.375 * (v[u_a] + v[u_b]) + 0.125 * opp_sum,
        mid,
    )
    odd_v = mid * (1.0 - smooth_strength) + loop_odd * smooth_strength
    odd_c = 0.5 * (c[u_a] + c[u_b])

    # Even (original) vertices: Warren's Loop rule using neighbor average
    nb_sum = np.zeros((n_v, 3), dtype=np.float64)
    nb_cnt = np.zeros(n_v, dtype=np.int32)
    np.add.at(nb_sum, u_a, v[u_b])
    np.add.at(nb_cnt, u_a, 1)
    np.add.at(nb_sum, u_b, v[u_a])
    np.add.at(nb_cnt, u_b, 1)

    k = np.maximum(nb_cnt, 1).astype(np.float64)
    beta = np.where(nb_cnt == 3, 3.0 / 16.0, 3.0 / (8.0 * k))
    # Do not shrink boundary vertices (edges with opp_cnt == 1)
    is_boundary = np.zeros(n_v, dtype=np.bool_)
    bnd_e = opp_cnt == 1
    is_boundary[u_a[bnd_e]] = True
    is_boundary[u_b[bnd_e]] = True
    loop_even = np.where(
        is_boundary[:, None],
        v,
        (1.0 - k[:, None] * beta[:, None]) * v + beta[:, None] * nb_sum,
    )
    even_v = v * (1.0 - smooth_strength * 0.75) + loop_even * (smooth_strength * 0.75)

    new_v = np.vstack([even_v, odd_v]).astype(np.float32)
    new_c = np.vstack([c, odd_c]).astype(np.float32)

    # Subdivide each triangle (i0, i1, i2) into 4 child triangles using edge midpoints (m01, m12, m20)
    m01 = inv_e[:n_f] + n_v
    m12 = inv_e[n_f : 2 * n_f] + n_v
    m20 = inv_e[2 * n_f :] + n_v
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    new_f = np.vstack(
        [
            np.stack([i0, m01, m20], axis=1),
            np.stack([m01, i1, m12], axis=1),
            np.stack([m20, m12, i2], axis=1),
            np.stack([m01, m12, m20], axis=1),
        ]
    ).astype(np.int32)

    new_uv = None
    if mesh.uvs is not None and len(mesh.uvs) == n_v:
        uv0 = mesh.uvs.astype(np.float32)
        odd_uv = 0.5 * (uv0[u_a] + uv0[u_b])
        new_uv = np.vstack([uv0, odd_uv]).astype(np.float32)

    return TriangleMesh(
        vertices=new_v,
        faces=new_f,
        normals=None,
        vertex_colors=new_c,
        uvs=new_uv,
        material=mesh.material.copy() if mesh.material is not None else None,
        name=mesh.name,
    )


def compute_box_uvs(vertices: np.ndarray, normals: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Tri-planar box-projected UV coordinates for any 3D mesh (meters -> UV)."""
    v = np.asarray(vertices, dtype=np.float32)
    n = np.abs(np.asarray(normals, dtype=np.float32))
    uv = np.empty((len(v), 2), dtype=np.float32)
    dom_z = (n[:, 2] >= n[:, 0]) & (n[:, 2] >= n[:, 1])
    dom_x = (~dom_z) & (n[:, 0] >= n[:, 1])
    dom_y = (~dom_z) & (~dom_x)
    uv[dom_z, 0] = v[dom_z, 0] * scale
    uv[dom_z, 1] = v[dom_z, 1] * scale
    uv[dom_x, 0] = v[dom_x, 1] * scale
    uv[dom_x, 1] = v[dom_x, 2] * scale
    uv[dom_y, 0] = v[dom_y, 0] * scale
    uv[dom_y, 1] = v[dom_y, 2] * scale
    return uv


def compute_cylindrical_uvs(vertices: np.ndarray, repeat_u: float = 1.0, repeat_v: float = 1.0) -> np.ndarray:
    """Cylindrical UV unwrap around Z axis normalized to [0, repeat]."""
    v = np.asarray(vertices, dtype=np.float32)
    if len(v) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    cx = 0.5 * (v[:, 0].min() + v[:, 0].max())
    cy = 0.5 * (v[:, 1].min() + v[:, 1].max())
    zmin, zmax = float(v[:, 2].min()), float(v[:, 2].max())
    ang = np.arctan2(v[:, 1] - cy, v[:, 0] - cx)  # [-pi, pi]
    u = ((ang / (2.0 * math.pi)) + 0.5) * repeat_u
    vv = ((v[:, 2] - zmin) / max(zmax - zmin, 1e-6)) * repeat_v
    return np.stack([u, vv], axis=-1).astype(np.float32)


def compute_spherical_uvs(vertices: np.ndarray) -> np.ndarray:
    """Spherical UV unwrap around mesh center."""
    v = np.asarray(vertices, dtype=np.float32)
    if len(v) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    c = 0.5 * (v.min(axis=0) + v.max(axis=0))
    d = v - c[None, :]
    r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    u = (np.arctan2(d[:, 1], d[:, 0]) / (2.0 * math.pi)) + 0.5
    vv = np.arccos(np.clip(d[:, 2] / r, -1.0, 1.0)) / math.pi
    return np.stack([u, vv], axis=-1).astype(np.float32)


def save_obj(mesh: TriangleMesh, path: Path) -> None:
    """Save mesh in Wavefront OBJ format (with vertex colors appended to v lines)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# TabletopSceneGen OBJ: {mesh.name}", f"o {mesh.name}"]
    for v, c in zip(mesh.vertices, mesh.vertex_colors):
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
    for n in mesh.normals:
        lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    for f in mesh.faces:
        i0, i1, i2 = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        lines.append(f"f {i0}//{i0} {i1}//{i1} {i2}//{i2}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_obj(path: Path) -> TriangleMesh:
    """Load Wavefront OBJ mesh (supports triangles and fan-triangulated polygons)."""
    verts: List[List[float]] = []
    colors: List[List[float]] = []
    faces: List[List[int]] = []
    has_color = False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(parts) >= 7:
                colors.append([float(parts[4]), float(parts[5]), float(parts[6])])
                has_color = True
            else:
                colors.append([0.78, 0.78, 0.78])
        elif parts[0] == "f" and len(parts) >= 4:
            idxs = []
            for tok in parts[1:]:
                vi = int(tok.split("/")[0])
                idxs.append(vi - 1 if vi > 0 else len(verts) + vi)
            for k in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[k], idxs[k + 1]])
    return TriangleMesh(
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        vertex_colors=np.asarray(colors, dtype=np.float32) if has_color else None,
        name=path.stem,
    )


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _zup_to_gltf_yup(arr: np.ndarray) -> np.ndarray:
    """Convert Z-up right-handed coords (x, y, z) -> glTF Y-up (x, z, -y)."""
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0]
    out[:, 1] = arr[:, 2]
    out[:, 2] = -arr[:, 1]
    return out


def _gltf_yup_to_zup(arr: np.ndarray) -> np.ndarray:
    """Convert glTF Y-up coords (x, y, z) -> Z-up (x, -z, y)."""
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0]
    out[:, 1] = -arr[:, 2]
    out[:, 2] = arr[:, 1]
    return out


def _encode_png_bytes(arr: np.ndarray) -> bytes:
    """Encode an HxWx3 or HxWx4 uint8 numpy array as compact PNG bytes."""
    a = np.asarray(arr, dtype=np.uint8)
    mode = "RGBA" if a.ndim == 3 and a.shape[2] == 4 else "RGB"
    buf = io.BytesIO()
    Image.fromarray(a, mode=mode).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def save_scene_glb(
    named_meshes: Sequence[Tuple[str, TriangleMesh]],
    path: Path,
    convert_zup_to_yup: bool = True,
) -> None:
    """Export one or more named meshes as a valid multi-node PBR binary glTF 2.0 (.glb).

    Supports:
    - Multi-primitive nodes (`mesh.submeshes`) with distinct PBR materials per part
    - Embedded PNG textures (`baseColorTexture`, `metallicRoughnessTexture`, `normalTexture`)
    - Standard Khronos extensions (`KHR_materials_clearcoat`, `KHR_materials_transmission`,
      `KHR_materials_ior`, `KHR_materials_volume`, `KHR_materials_sheen`)
    - Proper sRGB -> linear color conversion for `COLOR_0` and `baseColorFactor` per glTF 2.0 spec
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    bin_chunks: List[bytes] = []
    byte_offset = 0
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    gltf_meshes: List[Dict[str, Any]] = []
    gltf_nodes: List[Dict[str, Any]] = []
    gltf_materials: List[Dict[str, Any]] = []
    gltf_images: List[Dict[str, Any]] = []
    gltf_textures: List[Dict[str, Any]] = []
    extensions_used: List[str] = []

    tex_cache: Dict[int, int] = {}  # id(np_array) -> texture_idx
    mat_cache: Dict[Tuple[Any, ...], int] = {}

    def register_ext(ext_name: str) -> None:
        if ext_name not in extensions_used:
            extensions_used.append(ext_name)

    def append_buffer(raw: bytes, target: Optional[int] = None) -> int:
        nonlocal byte_offset
        padded = _pad4(raw, b"\x00")
        bv: Dict[str, Any] = {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        bin_chunks.append(padded)
        byte_offset += len(padded)
        return bv_idx

    def add_texture(tex_arr: Optional[np.ndarray], allow_jpeg: bool = False) -> Optional[int]:
        if tex_arr is None:
            return None
        key = (id(tex_arr), bool(allow_jpeg))
        if key in tex_cache:
            return tex_cache[key]
        use_jpg = (
            allow_jpeg
            and tex_arr.ndim == 3
            and tex_arr.shape[2] == 3
            and (tex_arr.shape[0] * tex_arr.shape[1] >= 256 * 256)
        )
        if use_jpg:
            buf = io.BytesIO()
            Image.fromarray(np.clip(tex_arr, 0, 255).astype(np.uint8), mode="RGB").save(
                buf, format="JPEG", quality=92, subsampling=0, optimize=True
            )
            img_bytes = buf.getvalue()
            mime = "image/jpeg"
        else:
            img_bytes = _encode_png_bytes(tex_arr)
            mime = "image/png"
        bv_img = append_buffer(img_bytes, target=None)
        img_idx = len(gltf_images)
        gltf_images.append({"bufferView": bv_img, "mimeType": mime})
        tex_idx = len(gltf_textures)
        gltf_textures.append({"sampler": 0, "source": img_idx})
        tex_cache[key] = tex_idx
        return tex_idx

    def add_material(mat: Optional[PBRMaterial]) -> int:
        if mat is None:
            mat = PBRMaterial(name="VertexColorPBR", metallic_factor=0.04, roughness_factor=0.52)
        bc_tex_idx = add_texture(mat.base_color_texture, allow_jpeg=True)
        mr_tex_idx = add_texture(mat.metallic_roughness_texture, allow_jpeg=False)
        nm_tex_idx = add_texture(mat.normal_texture, allow_jpeg=False)

        mat_key = (
            mat.name,
            mat.base_color_factor,
            round(mat.metallic_factor, 4),
            round(mat.roughness_factor, 4),
            round(mat.clearcoat_factor, 4),
            round(mat.clearcoat_roughness, 4),
            round(mat.transmission_factor, 4),
            round(mat.ior, 4),
            round(mat.thickness_factor, 4),
            mat.attenuation_color,
            round(mat.attenuation_distance, 4),
            mat.sheen_color,
            round(mat.sheen_roughness, 4),
            mat.emissive_factor,
            mat.alpha_mode,
            mat.double_sided,
            bc_tex_idx,
            mr_tex_idx,
            nm_tex_idx,
            round(mat.normal_scale, 4),
        )
        if mat_key in mat_cache:
            return mat_cache[mat_key]

        bcf_lin = srgb_to_linear(np.asarray(mat.base_color_factor[:3], dtype=np.float32)).tolist()
        pbr_dict: Dict[str, Any] = {
            "baseColorFactor": [
                round(float(bcf_lin[0]), 5),
                round(float(bcf_lin[1]), 5),
                round(float(bcf_lin[2]), 5),
                round(float(mat.base_color_factor[3]), 5),
            ],
            "metallicFactor": round(float(mat.metallic_factor), 4),
            "roughnessFactor": round(float(mat.roughness_factor), 4),
        }
        if bc_tex_idx is not None:
            pbr_dict["baseColorTexture"] = {"index": bc_tex_idx}
        if mr_tex_idx is not None:
            pbr_dict["metallicRoughnessTexture"] = {"index": mr_tex_idx}

        m_entry: Dict[str, Any] = {
            "name": mat.name,
            "pbrMetallicRoughness": pbr_dict,
            "doubleSided": bool(mat.double_sided),
        }
        if nm_tex_idx is not None:
            m_entry["normalTexture"] = {"index": nm_tex_idx, "scale": round(float(mat.normal_scale), 3)}
        if mat.alpha_mode != "OPAQUE":
            m_entry["alphaMode"] = mat.alpha_mode
        if any(v > 1e-4 for v in mat.emissive_factor):
            em_lin = srgb_to_linear(np.asarray(mat.emissive_factor, dtype=np.float32)).tolist()
            m_entry["emissiveFactor"] = [round(float(x), 5) for x in em_lin]

        mat_exts: Dict[str, Any] = {}
        if mat.clearcoat_factor > 1e-3:
            register_ext("KHR_materials_clearcoat")
            mat_exts["KHR_materials_clearcoat"] = {
                "clearcoatFactor": round(float(mat.clearcoat_factor), 4),
                "clearcoatRoughnessFactor": round(float(mat.clearcoat_roughness), 4),
            }
        if mat.transmission_factor > 1e-3:
            register_ext("KHR_materials_transmission")
            mat_exts["KHR_materials_transmission"] = {
                "transmissionFactor": round(float(mat.transmission_factor), 4),
            }
            register_ext("KHR_materials_ior")
            mat_exts["KHR_materials_ior"] = {"ior": round(float(mat.ior), 4)}
            if mat.thickness_factor > 1e-4:
                register_ext("KHR_materials_volume")
                vol_ext: Dict[str, Any] = {
                    "thicknessFactor": round(float(mat.thickness_factor), 4),
                    "attenuationDistance": round(float(mat.attenuation_distance), 4),
                }
                if mat.attenuation_color is not None:
                    ac_lin = srgb_to_linear(np.asarray(mat.attenuation_color, dtype=np.float32)).tolist()
                    vol_ext["attenuationColor"] = [round(float(x), 5) for x in ac_lin]
                mat_exts["KHR_materials_volume"] = vol_ext
        elif abs(mat.ior - 1.5) > 0.02:
            register_ext("KHR_materials_ior")
            mat_exts["KHR_materials_ior"] = {"ior": round(float(mat.ior), 4)}
        if mat.sheen_color is not None:
            register_ext("KHR_materials_sheen")
            sc_lin = srgb_to_linear(np.asarray(mat.sheen_color, dtype=np.float32)).tolist()
            mat_exts["KHR_materials_sheen"] = {
                "sheenColorFactor": [round(float(x), 5) for x in sc_lin],
                "sheenRoughnessFactor": round(float(mat.sheen_roughness), 4),
            }
        if mat_exts:
            m_entry["extensions"] = mat_exts

        mat_idx = len(gltf_materials)
        gltf_materials.append(m_entry)
        mat_cache[mat_key] = mat_idx
        return mat_idx

    for node_name, mesh in named_meshes:
        prims_out: List[Dict[str, Any]] = []
        for prim_mesh in mesh.iter_primitives():
            if len(prim_mesh.vertices) == 0 or len(prim_mesh.faces) == 0:
                continue
            verts = prim_mesh.vertices.astype(np.float32)
            norms = prim_mesh.normals.astype(np.float32)
            if convert_zup_to_yup:
                verts = _zup_to_gltf_yup(verts)
                norms = _zup_to_gltf_yup(norms)
            indices = prim_mesh.faces.astype(np.uint32).reshape(-1)
            mat_idx = add_material(prim_mesh.material)

            bv_pos = append_buffer(verts.tobytes(), target=34962)
            acc_pos = len(accessors)
            accessors.append(
                {
                    "bufferView": bv_pos,
                    "componentType": 5126,
                    "count": len(verts),
                    "type": "VEC3",
                    "min": [float(x) for x in verts.min(axis=0)],
                    "max": [float(x) for x in verts.max(axis=0)],
                }
            )

            bv_norm = append_buffer(norms.tobytes(), target=34962)
            acc_norm = len(accessors)
            accessors.append(
                {
                    "bufferView": bv_norm,
                    "componentType": 5126,
                    "count": len(norms),
                    "type": "VEC3",
                }
            )

            attrs: Dict[str, int] = {"POSITION": acc_pos, "NORMAL": acc_norm}

            use_vc = True if prim_mesh.material is None else bool(prim_mesh.material.use_vertex_colors)
            if use_vc:
                # Convert sRGB vertex colors -> linear RGB per glTF 2.0 specification
                cols_lin = srgb_to_linear(prim_mesh.vertex_colors)
                bv_col = append_buffer(cols_lin.tobytes(), target=34962)
                acc_col = len(accessors)
                accessors.append(
                    {
                        "bufferView": bv_col,
                        "componentType": 5126,
                        "count": len(cols_lin),
                        "type": "VEC3",
                    }
                )
                attrs["COLOR_0"] = acc_col

            if prim_mesh.uvs is not None and len(prim_mesh.uvs) == len(verts):
                uvs = np.asarray(prim_mesh.uvs, dtype=np.float32)
                bv_uv = append_buffer(uvs.tobytes(), target=34962)
                acc_uv = len(accessors)
                accessors.append(
                    {
                        "bufferView": bv_uv,
                        "componentType": 5126,
                        "count": len(uvs),
                        "type": "VEC2",
                    }
                )
                attrs["TEXCOORD_0"] = acc_uv

            bv_idx = append_buffer(indices.tobytes(), target=34963)
            acc_idx = len(accessors)
            accessors.append(
                {
                    "bufferView": bv_idx,
                    "componentType": 5125,
                    "count": len(indices),
                    "type": "SCALAR",
                    "min": [int(indices.min())],
                    "max": [int(indices.max())],
                }
            )

            prims_out.append(
                {
                    "attributes": attrs,
                    "indices": acc_idx,
                    "material": mat_idx,
                    "mode": 4,
                }
            )

        if not prims_out:
            continue
        mesh_idx = len(gltf_meshes)
        gltf_meshes.append({"name": node_name, "primitives": prims_out})
        gltf_nodes.append({"name": node_name, "mesh": mesh_idx})

    bin_body = b"".join(bin_chunks)
    gltf_json: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "TabletopSceneGen PBR Exporter 2.0"},
        "scene": 0,
        "scenes": [{"name": "TabletopScene", "nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_body)}],
    }
    if gltf_textures:
        gltf_json["samplers"] = [
            {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
        ]
        gltf_json["images"] = gltf_images
        gltf_json["textures"] = gltf_textures
    if extensions_used:
        gltf_json["extensionsUsed"] = extensions_used

    json_bytes = _pad4(json.dumps(gltf_json, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = _pad4(bin_body, b"\x00")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes
    path.write_bytes(header + json_chunk + bin_chunk)


def save_glb(mesh: TriangleMesh, path: Path, convert_zup_to_yup: bool = True) -> None:
    save_scene_glb([(mesh.name, mesh)], path, convert_zup_to_yup=convert_zup_to_yup)


def _accessor_to_numpy(gltf: Dict[str, Any], bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    type_dims = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dtype = np.dtype(comp_map[acc["componentType"]])
    dims = type_dims[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    elem_bytes = dtype.itemsize * dims

    if stride in (0, elem_bytes):
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * dims, offset=offset)
        arr = arr.reshape((count, dims)) if dims > 1 else arr.reshape((count,))
    else:
        rows = []
        for i in range(count):
            pos = offset + i * stride
            rows.append(np.frombuffer(bin_data, dtype=dtype, count=dims, offset=pos))
        arr = np.stack(rows, axis=0)
        if dims == 1:
            arr = arr.reshape((count,))
    return arr.copy()


def _node_local_matrix(node: Dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
    T = np.eye(4, dtype=np.float64)
    if "translation" in node:
        T[:3, 3] = node["translation"]
    R = np.eye(4, dtype=np.float64)
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        R[:3, :3] = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
    S = np.eye(4, dtype=np.float64)
    if "scale" in node:
        S[:3, :3] = np.diag(node["scale"])
    return T @ R @ S


def _decode_gltf_texture(gltf: Dict[str, Any], bin_data: bytes, tex_info: Optional[Dict[str, Any]], cache: Dict[int, Optional[np.ndarray]]) -> Optional[np.ndarray]:
    """Decode an embedded glTF 2.0 texture (bufferView or data URI) into an HxWx3 uint8 RGB array."""
    if not tex_info or "index" not in tex_info:
        return None
    tex_idx = int(tex_info["index"])
    if tex_idx in cache:
        return cache[tex_idx]
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    if tex_idx < 0 or tex_idx >= len(textures):
        cache[tex_idx] = None
        return None
    src_idx = textures[tex_idx].get("source")
    if src_idx is None or src_idx < 0 or src_idx >= len(images):
        cache[tex_idx] = None
        return None
    img_def = images[src_idx]
    img_bytes: Optional[bytes] = None
    if "bufferView" in img_def:
        bv = gltf["bufferViews"][int(img_def["bufferView"])]
        off = int(bv.get("byteOffset", 0))
        ln = int(bv["byteLength"])
        img_bytes = bin_data[off : off + ln]
    elif "uri" in img_def and str(img_def["uri"]).startswith("data:"):
        import base64

        uri = str(img_def["uri"])
        if "," in uri:
            img_bytes = base64.b64decode(uri.split(",", 1)[1])
    if not img_bytes:
        cache[tex_idx] = None
        return None
    try:
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        # Cap huge 4K textures at 1024px for crisp WebGL + compact GLB payload
        if max(im.size) > 1024:
            scale = 1024.0 / max(im.size)
            im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.uint8)
        cache[tex_idx] = arr
        return arr
    except Exception:
        cache[tex_idx] = None
        return None


def load_glb(path: Path, convert_yup_to_zup: bool = True) -> TriangleMesh:
    """Read a binary glTF 2.0 (.glb) file into a Z-up TriangleMesh preserving UVs & PBR textures."""
    raw = path.read_bytes()
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError(f"Unsupported GLB header in {path}")
    offset = 12
    gltf: Dict[str, Any] = {}
    bin_data = b""
    while offset < len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_data = chunk

    generator = str(gltf.get("asset", {}).get("generator", ""))
    colors_are_linear = "PBR Exporter 2.0" in generator
    tex_cache: Dict[int, Optional[np.ndarray]] = {}

    meshes_out: List[TriangleMesh] = []
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    root_nodes = scenes[gltf.get("scene", 0)]["nodes"] if scenes else list(range(len(nodes)))
    materials_def = gltf.get("materials", [])

    def visit(node_idx: int, parent_mat: np.ndarray) -> None:
        node = nodes[node_idx]
        cur_mat = parent_mat @ _node_local_matrix(node)
        if "mesh" in node:
            mdef = gltf["meshes"][node["mesh"]]
            for prim in mdef.get("primitives", []):
                attrs = prim.get("attributes", {})
                if "POSITION" not in attrs:
                    continue
                pos = _accessor_to_numpy(gltf, bin_data, attrs["POSITION"]).astype(np.float64)
                pos = (pos @ cur_mat[:3, :3].T + cur_mat[:3, 3][None, :]).astype(np.float32)
                if convert_yup_to_zup:
                    pos = _gltf_yup_to_zup(pos)
                if "indices" in prim:
                    idx = _accessor_to_numpy(gltf, bin_data, prim["indices"]).astype(np.int32)
                    faces = idx.reshape((-1, 3))
                else:
                    faces = np.arange(len(pos), dtype=np.int32).reshape((-1, 3))
                uvs = None
                if "TEXCOORD_0" in attrs:
                    uvs = _accessor_to_numpy(gltf, bin_data, attrs["TEXCOORD_0"]).astype(np.float32)

                mat_obj: Optional[PBRMaterial] = None
                mat_idx = prim.get("material", None)
                base_c = [0.78, 0.78, 0.78]
                if mat_idx is not None and 0 <= int(mat_idx) < len(materials_def):
                    md = materials_def[int(mat_idx)]
                    pbr = md.get("pbrMetallicRoughness", {})
                    bcf = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
                    bcf_srgb = linear_to_srgb(np.asarray(bcf[:3], np.float32)).tolist() if colors_are_linear else [float(x) for x in bcf[:3]]
                    bc_tex = _decode_gltf_texture(gltf, bin_data, pbr.get("baseColorTexture"), tex_cache)
                    mr_tex = _decode_gltf_texture(gltf, bin_data, pbr.get("metallicRoughnessTexture"), tex_cache)
                    nm_tex = _decode_gltf_texture(gltf, bin_data, md.get("normalTexture"), tex_cache)
                    exts = md.get("extensions", {})
                    cc = exts.get("KHR_materials_clearcoat", {})
                    tr = exts.get("KHR_materials_transmission", {})
                    ior_ext = exts.get("KHR_materials_ior", {})
                    vol_ext = exts.get("KHR_materials_volume", {})
                    if bc_tex is not None:
                        base_c = (bc_tex.astype(np.float32).mean(axis=(0, 1)) / 255.0).tolist()
                    else:
                        base_c = bcf_srgb
                    mat_obj = PBRMaterial(
                        name=str(md.get("name", f"Mat_{mat_idx}")),
                        base_color_factor=(float(bcf_srgb[0]), float(bcf_srgb[1]), float(bcf_srgb[2]), float(bcf[3]) if len(bcf) > 3 else 1.0),
                        metallic_factor=float(pbr.get("metallicFactor", 0.04)),
                        roughness_factor=float(pbr.get("roughnessFactor", 0.50)),
                        clearcoat_factor=float(cc.get("clearcoatFactor", 0.0)),
                        clearcoat_roughness=float(cc.get("clearcoatRoughnessFactor", 0.14)),
                        transmission_factor=float(tr.get("transmissionFactor", 0.0)),
                        ior=float(ior_ext.get("ior", 1.50)),
                        thickness_factor=float(vol_ext.get("thicknessFactor", 0.0)),
                        double_sided=bool(md.get("doubleSided", True)),
                        use_vertex_colors=("COLOR_0" in attrs) and (bc_tex is None),
                        base_color_texture=bc_tex,
                        metallic_roughness_texture=mr_tex,
                        normal_texture=nm_tex,
                        normal_scale=float(md.get("normalTexture", {}).get("scale", 0.85)) if nm_tex is not None else 0.85,
                    )

                if "COLOR_0" in attrs:
                    col = _accessor_to_numpy(gltf, bin_data, attrs["COLOR_0"]).astype(np.float32)
                    if col.max() > 1.5:
                        col = col / 255.0
                    col = col[:, :3]
                    if colors_are_linear:
                        col = linear_to_srgb(col)
                else:
                    col = np.tile(np.asarray(base_c, dtype=np.float32)[None, :], (len(pos), 1))

                meshes_out.append(
                    TriangleMesh(
                        pos,
                        faces,
                        vertex_colors=col,
                        uvs=uvs,
                        material=mat_obj,
                        name=node.get("name", path.stem),
                    )
                )
        for child in node.get("children", []):
            visit(child, cur_mat)

    for r in root_nodes:
        visit(r, np.eye(4, dtype=np.float64))

    if len(meshes_out) == 1:
        meshes_out[0].name = path.stem
        return meshes_out[0]
    has_rich_mats = any(m.material is not None and (m.material.base_color_texture is not None or m.material.transmission_factor > 0.05) for m in meshes_out)
    if has_rich_mats:
        return assemble_multipart_mesh(meshes_out, name=path.stem)
    return merge_meshes(meshes_out, name=path.stem)


def load_mesh(path: Path) -> TriangleMesh:
    ext = path.suffix.lower()
    if ext == ".glb":
        return load_glb(path)
    if ext == ".obj":
        return load_obj(path)
    raise ValueError(f"Unsupported mesh extension: {ext}")


# ---------------------------------------------------------------------------
# Procedural multi-part 3D tabletop asset generators (Z-up, canonical base z=0)
# ---------------------------------------------------------------------------


def make_box(
    size_xyz: Tuple[float, float, float],
    color: Tuple[float, float, float] = (0.8, 0.8, 0.8),
    name: str = "box",
) -> TriangleMesh:
    sx, sy, sz = [float(x) for x in size_xyz]
    hx, hy = sx * 0.5, sy * 0.5
    # 24 vertices for sharp face normals
    faces_spec = [
        # bottom (z=0)
        ([(-hx, -hy, 0), (-hx, hy, 0), (hx, hy, 0), (hx, -hy, 0)], (0, 0, -1)),
        # top (z=sz)
        ([(-hx, -hy, sz), (hx, -hy, sz), (hx, hy, sz), (-hx, hy, sz)], (0, 0, 1)),
        # front (-y)
        ([(-hx, -hy, 0), (hx, -hy, 0), (hx, -hy, sz), (-hx, -hy, sz)], (0, -1, 0)),
        # back (+y)
        ([(hx, hy, 0), (-hx, hy, 0), (-hx, hy, sz), (hx, hy, sz)], (0, 1, 0)),
        # left (-x)
        ([(-hx, hy, 0), (-hx, -hy, 0), (-hx, -hy, sz), (-hx, hy, sz)], (-1, 0, 0)),
        # right (+x)
        ([(hx, -hy, 0), (hx, hy, 0), (hx, hy, sz), (hx, -hy, sz)], (1, 0, 0)),
    ]
    verts, norms, faces = [], [], []
    for quad, n in faces_spec:
        base = len(verts)
        verts.extend(quad)
        norms.extend([n] * 4)
        faces.append([base, base + 1, base + 2])
        faces.append([base, base + 2, base + 3])
    cols = np.tile(np.asarray(color, dtype=np.float32)[None, :], (len(verts), 1))
    return TriangleMesh(
        np.asarray(verts, np.float32),
        np.asarray(faces, np.int32),
        normals=np.asarray(norms, np.float32),
        vertex_colors=cols,
        name=name,
    )


def make_cylinder(
    radius_bottom: float,
    radius_top: float,
    height: float,
    segments: int = 32,
    color: Tuple[float, float, float] = (0.8, 0.8, 0.8),
    name: str = "cylinder",
) -> TriangleMesh:
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    verts: List[List[float]] = []
    faces: List[List[int]] = []

    # Side ring bottom (0..seg-1) and top (seg..2*seg-1)
    for c, s in zip(ca, sa):
        verts.append([radius_bottom * c, radius_bottom * s, 0.0])
    for c, s in zip(ca, sa):
        verts.append([radius_top * c, radius_top * s, height])
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([i, j, segments + j])
        faces.append([i, segments + j, segments + i])

    # Caps
    b_center = len(verts)
    verts.append([0.0, 0.0, 0.0])
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([b_center, j, i])

    t_center = len(verts)
    verts.append([0.0, 0.0, height])
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([t_center, segments + i, segments + j])

    return TriangleMesh(
        np.asarray(verts, np.float32),
        np.asarray(faces, np.int32),
        vertex_colors=np.asarray(color, np.float32),
        name=name,
    )


def make_revolve_mesh(
    profile_rz: Sequence[Tuple[float, float]],
    segments: int = 36,
    color: Tuple[float, float, float] = (0.85, 0.65, 0.7),
    name: str = "revolve",
) -> TriangleMesh:
    """Create a surface of revolution around Z axis from (radius, z) profile points."""
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    rings = len(profile_rz)
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    for r, z in profile_rz:
        for c, s in zip(ca, sa):
            verts.append([r * c, r * s, z])
    for k in range(rings - 1):
        r0 = k * segments
        r1 = (k + 1) * segments
        for i in range(segments):
            j = (i + 1) % segments
            faces.append([r0 + i, r0 + j, r1 + j])
            faces.append([r0 + i, r1 + j, r1 + i])
    return TriangleMesh(
        np.asarray(verts, np.float32),
        np.asarray(faces, np.int32),
        vertex_colors=np.asarray(color, np.float32),
        name=name,
    ).canonicalize()


def make_sphere(
    rx: float,
    ry: float,
    rz: float,
    lat_segs: int = 16,
    lon_segs: int = 24,
    color: Tuple[float, float, float] = (0.8, 0.2, 0.2),
    name: str = "sphere",
) -> TriangleMesh:
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    for i in range(lat_segs + 1):
        phi = math.pi * i / lat_segs
        sp, cp = math.sin(phi), math.cos(phi)
        for j in range(lon_segs):
            theta = 2.0 * math.pi * j / lon_segs
            verts.append([rx * sp * math.cos(theta), ry * sp * math.sin(theta), rz * (1.0 - cp)])
    for i in range(lat_segs):
        for j in range(lon_segs):
            jn = (j + 1) % lon_segs
            a = i * lon_segs + j
            b = i * lon_segs + jn
            c = (i + 1) * lon_segs + jn
            d = (i + 1) * lon_segs + j
            if i > 0:
                faces.append([a, b, c])
            if i < lat_segs - 1:
                faces.append([a, c, d])
    return TriangleMesh(
        np.asarray(verts, np.float32),
        np.asarray(faces, np.int32),
        vertex_colors=np.asarray(color, np.float32),
        name=name,
    )


def translate_mesh(mesh: TriangleMesh, dx: float, dy: float, dz: float) -> TriangleMesh:
    M = np.eye(4, dtype=np.float64)
    M[:3, 3] = [dx, dy, dz]
    return mesh.transformed(M)


def rotate_mesh_z(mesh: TriangleMesh, deg: float) -> TriangleMesh:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    M = np.eye(4, dtype=np.float64)
    M[0, 0], M[0, 1] = c, -s
    M[1, 0], M[1, 1] = s, c
    return mesh.transformed(M)


def make_plate_mesh(
    radius: float = 0.115,
    height: float = 0.032,
    color: Tuple[float, float, float] = (0.91, 0.67, 0.70),
    name: str = "plate",
) -> TriangleMesh:
    profile = [
        (0.001, 0.0),
        (radius * 0.68, 0.0),
        (radius * 0.88, height * 0.35),
        (radius, height),
        (radius * 0.94, height),
        (radius * 0.80, height * 0.38),
        (radius * 0.64, height * 0.24),
        (0.001, height * 0.24),
    ]
    return make_revolve_mesh(profile, segments=40, color=color, name=name)


def make_mug_mesh(
    radius_bottom: float = 0.034,
    radius_top: float = 0.044,
    height: float = 0.115,
    color: Tuple[float, float, float] = (0.47, 0.54, 0.74),
    name: str = "mug",
) -> TriangleMesh:
    wall = 0.004
    profile = [
        (0.001, 0.0),
        (radius_bottom, 0.0),
        (radius_top, height),
        (radius_top - wall, height),
        (radius_bottom - wall, 0.01),
        (0.001, 0.01),
    ]
    body = make_revolve_mesh(profile, segments=32, color=color, name=f"{name}_body")
    # Handle made of curved segments on +X side
    handle_parts = []
    n_arc = 10
    for k in range(n_arc):
        t = -0.5 * math.pi + math.pi * (k / (n_arc - 1))
        hx = radius_top + 0.018 * math.cos(t)
        hz = height * 0.58 + 0.028 * math.sin(t)
        seg = make_sphere(0.006, 0.006, 0.006, 8, 10, color=color)
        handle_parts.append(translate_mesh(seg, hx, 0.0, hz - 0.006))
    return merge_meshes([body] + handle_parts, name=name).canonicalize()


def make_tissue_box_mesh(
    size_xyz: Tuple[float, float, float] = (0.145, 0.125, 0.115),
    box_color: Tuple[float, float, float] = (0.93, 0.93, 0.93),
    tissue_color: Tuple[float, float, float] = (0.98, 0.98, 0.98),
    name: str = "tissue_box",
) -> TriangleMesh:
    sx, sy, sz = size_xyz
    box = make_box((sx, sy, sz), color=box_color, name=f"{name}_body")
    slot = translate_mesh(
        make_box((sx * 0.12, sy * 0.52, 0.005), color=(0.35, 0.35, 0.35)),
        0.0,
        0.0,
        sz - 0.002,
    )
    # Sculpted curved tissue sheet emerging from the top slot
    t1 = translate_mesh(
        make_box((0.008, sy * 0.44, sz * 0.72), color=tissue_color),
        -0.008,
        0.0,
        sz - 0.005,
    )
    t2 = translate_mesh(
        rotate_mesh_z(make_box((0.010, sy * 0.38, sz * 0.56), color=(0.95, 0.96, 0.97)), 14.0),
        0.008,
        0.005,
        sz - 0.005,
    )
    return merge_meshes([box, slot, t1, t2], name=name).canonicalize()


def make_fruit_mesh(
    radius_xy: float = 0.042,
    height: float = 0.072,
    color: Tuple[float, float, float] = (0.78, 0.16, 0.12),
    stem_color: Tuple[float, float, float] = (0.28, 0.22, 0.12),
    with_calyx: bool = False,
    name: str = "fruit",
) -> TriangleMesh:
    body = make_sphere(radius_xy, radius_xy, height * 0.5, 16, 24, color=color)
    parts = [body]
    stem = translate_mesh(
        make_cylinder(0.003, 0.002, height * 0.24, segments=8, color=stem_color),
        0.0,
        0.0,
        height * 0.92,
    )
    parts.append(stem)
    if with_calyx:
        for deg in (0, 90, 180, 270):
            leaf = rotate_mesh_z(
                make_box((radius_xy * 0.7, radius_xy * 0.32, 0.006), color=(0.45, 0.34, 0.16)),
                deg + 20,
            )
            parts.append(translate_mesh(leaf, 0.0, 0.0, height * 0.93))
    return merge_meshes(parts, name=name).canonicalize()


def make_grapes_mesh(
    color: Tuple[float, float, float] = (0.34, 0.05, 0.09),
    name: str = "grapes",
) -> TriangleMesh:
    rng = np.random.default_rng(42)
    parts: List[TriangleMesh] = []
    # Tapered grape cluster lying horizontally along +X
    offsets = [
        (-0.045, 0.002, 0.012), (-0.030, -0.014, 0.011), (-0.030, 0.014, 0.011),
        (-0.025, 0.000, 0.025), (-0.012, -0.018, 0.011), (-0.010, 0.002, 0.012),
        (-0.010, 0.018, 0.011), (-0.005, -0.008, 0.026), (-0.003, 0.010, 0.025),
        (0.010, -0.016, 0.011), (0.012, 0.000, 0.013), (0.012, 0.015, 0.011),
        (0.016, 0.003, 0.024), (0.028, -0.011, 0.010), (0.030, 0.006, 0.010),
        (0.034, -0.002, 0.020), (0.046, -0.005, 0.009), (0.052, 0.004, 0.009),
        (0.062, 0.000, 0.009),
    ]
    for dx, dy, dz in offsets:
        r = float(0.0105 + rng.uniform(-0.0012, 0.0015))
        shade = float(rng.uniform(0.85, 1.15))
        c = tuple(min(1.0, ch * shade) for ch in color)
        b = make_sphere(r, r, r, 8, 12, color=c)
        parts.append(translate_mesh(b, dx, dy, dz - r))
    # Green grape leaf at the left end
    leaf = translate_mesh(
        rotate_mesh_z(make_box((0.036, 0.028, 0.005), color=(0.18, 0.38, 0.14)), -25.0),
        -0.062,
        -0.010,
        0.012,
    )
    parts.append(leaf)
    return merge_meshes(parts, name=name).canonicalize()


def make_monitor_mesh(
    width: float = 0.54,
    height: float = 0.41,
    name: str = "monitor",
) -> TriangleMesh:
    base = make_cylinder(0.10, 0.095, 0.014, 28, color=(0.14, 0.14, 0.15))
    neck = translate_mesh(make_box((0.038, 0.028, height * 0.36), color=(0.15, 0.15, 0.16)), 0.0, 0.015, 0.012)
    panel = translate_mesh(make_box((width, 0.028, height * 0.78), color=(0.08, 0.08, 0.09)), 0.0, 0.0, height * 0.22)
    return merge_meshes([base, neck, panel], name=name).canonicalize()


def make_potted_plant_mesh(
    pot_radius: float = 0.052,
    height: float = 0.18,
    name: str = "potted_plant",
) -> TriangleMesh:
    pot = make_cylinder(pot_radius * 0.78, pot_radius, height * 0.48, 24, color=(0.90, 0.89, 0.87))
    soil = translate_mesh(make_cylinder(pot_radius * 0.9, pot_radius * 0.9, 0.008, 20, color=(0.24, 0.18, 0.13)), 0, 0, height * 0.44)
    parts = [pot, soil]
    for k in range(10):
        ang = k * 36.0
        rad = math.radians(ang)
        r_off = pot_radius * (0.45 if k % 2 == 0 else 0.72)
        z_off = height * (0.50 + 0.03 * (k % 3))
        leaf = rotate_mesh_z(make_sphere(0.034, 0.020, 0.014, 8, 12, color=(0.11, 0.28, 0.13)), ang)
        parts.append(translate_mesh(leaf, r_off * math.cos(rad), r_off * math.sin(rad), z_off))
    return merge_meshes(parts, name=name).canonicalize()


def make_water_jug_mesh(
    radius: float = 0.068,
    height: float = 0.23,
    name: str = "water_jug",
) -> TriangleMesh:
    body = make_cylinder(radius * 0.94, radius, height * 0.76, 28, color=(0.22, 0.20, 0.19))
    shoulder = translate_mesh(make_cylinder(radius, radius * 0.55, height * 0.12, 24, color=(0.18, 0.17, 0.16)), 0, 0, height * 0.76)
    cap = translate_mesh(make_cylinder(radius * 0.55, radius * 0.52, height * 0.12, 20, color=(0.09, 0.09, 0.10)), 0, 0, height * 0.88)
    return merge_meshes([body, shoulder, cap], name=name).canonicalize()


def make_drawer_stack_mesh(
    size_xyz: Tuple[float, float, float] = (0.16, 0.18, 0.19),
    name: str = "drawer_stack",
) -> TriangleMesh:
    sx, sy, sz = size_xyz
    h1 = sz / 3.0
    d1 = make_box((sx, sy, h1 * 0.96), color=(0.76, 0.34, 0.20))
    d2 = translate_mesh(make_box((sx, sy, h1 * 0.96), color=(0.82, 0.42, 0.24)), 0, 0, h1)
    d3 = translate_mesh(make_box((sx, sy, h1 * 0.96), color=(0.91, 0.74, 0.45)), 0, 0, 2 * h1)
    handles = [
        translate_mesh(make_box((0.022, 0.012, 0.012), color=(0.85, 0.86, 0.88)), 0, -sy * 0.505, (i + 0.5) * h1)
        for i in range(3)
    ]
    return merge_meshes([d1, d2, d3] + handles, name=name).canonicalize()


def make_bananas_mesh(name: str = "bananas") -> TriangleMesh:
    parts = []
    for y_shift, yaw in [(-0.018, 8.0), (0.018, -6.0)]:
        seg_parts = []
        for k in range(7):
            t = (k / 6.0) - 0.5
            x = t * 0.17
            y = 0.026 * (1.0 - 4.0 * t * t)
            r = 0.017 * (1.0 - 0.55 * abs(t))
            s = make_sphere(r * 1.4, r, r, 8, 12, color=(0.91, 0.80, 0.17))
            seg_parts.append(translate_mesh(s, x, y, 0.0))
        b = rotate_mesh_z(merge_meshes(seg_parts), yaw)
        parts.append(translate_mesh(b, 0.0, y_shift, 0.0))
    return merge_meshes(parts, name=name).canonicalize()


def make_lint_roller_mesh(name: str = "lint_roller") -> TriangleMesh:
    roller = translate_mesh(
        make_box((0.065, 0.155, 0.055), color=(0.90, 0.89, 0.86)), -0.09, 0.0, 0.0
    )
    handle = translate_mesh(
        make_box((0.185, 0.032, 0.028), color=(0.91, 0.91, 0.90)), 0.03, 0.0, 0.012
    )
    return merge_meshes([roller, handle], name=name).canonicalize()


def make_massage_gun_mesh(name: str = "massage_gun") -> TriangleMesh:
    grip = make_box((0.048, 0.145, 0.048), color=(0.24, 0.25, 0.26))
    head = translate_mesh(make_box((0.115, 0.048, 0.048), color=(0.21, 0.22, 0.23)), 0.042, 0.035, 0.0)
    ball = translate_mesh(make_sphere(0.024, 0.024, 0.024, 10, 16, color=(0.15, 0.16, 0.17)), 0.105, 0.035, 0.0)
    return merge_meshes([grip, head, ball], name=name).canonicalize()


def make_beveled_box(
    size_xyz: Tuple[float, float, float],
    bevel: float = 0.0025,
    subdiv: int = 3,
    color: Tuple[float, float, float] = (0.8, 0.8, 0.8),
    name: str = "beveled_box",
) -> TriangleMesh:
    """Create a smooth-beveled box with rounded edges/corners that catch realistic specular highlights."""
    sx, sy, sz = [float(x) for x in size_xyz]
    b = min(float(bevel), min(sx, sy, sz) * 0.22)
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    ix, iy, iz = max(hx - b, 1e-5), max(hy - b, 1e-5), max(hz - b, 1e-5)

    # Subdivided unit cube projected onto rounded-box signed distance surface
    n = max(int(subdiv) * 2 + 2, 6)
    lin = np.linspace(-1.0, 1.0, n)
    # Concentrate sample density near edges/corners for crisp bevels
    t = np.sign(lin) * (1.0 - np.power(1.0 - np.abs(lin), 1.65))

    verts: List[np.ndarray] = []
    faces: List[List[int]] = []
    uvs: List[np.ndarray] = []

    def add_face(axis_u: np.ndarray, axis_v: np.ndarray, axis_n: np.ndarray) -> None:
        base = len(verts)
        for j in range(n):
            for i in range(n):
                p = axis_n + t[i] * axis_u + t[j] * axis_v
                # Map cube point p in [-1,1]^3 to rounded box with inner half-extents (ix, iy, iz) and corner radius b
                raw = np.array([p[0] * hx, p[1] * hy, p[2] * hz], dtype=np.float64)
                clamped = np.array(
                    [np.clip(raw[0], -ix, ix), np.clip(raw[1], -iy, iy), np.clip(raw[2], -iz, iz)],
                    dtype=np.float64,
                )
                delta = raw - clamped
                dlen = float(np.linalg.norm(delta))
                if dlen > 1e-9:
                    pos = clamped + (delta / dlen) * b
                else:
                    pos = raw
                pos[2] += hz  # Rest bottom at z = 0
                verts.append(pos)
                uvs.append(np.array([0.5 * (t[i] + 1.0), 0.5 * (t[j] + 1.0)], dtype=np.float32))
        for j in range(n - 1):
            for i in range(n - 1):
                a = base + j * n + i
                b_i = a + 1
                c = a + n + 1
                d = a + n
                faces.append([a, b_i, c])
                faces.append([a, c, d])

    # 6 outward-oriented faces
    add_face(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))   # +Z top
    add_face(np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, -1.0])) # -Z bottom
    add_face(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0]))  # -Y front
    add_face(np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))  # +Y back
    add_face(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))   # +X right
    add_face(np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])) # -X left

    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    return TriangleMesh(
        vertices=v_arr,
        faces=f_arr,
        vertex_colors=np.asarray(color, dtype=np.float32),
        uvs=uv_arr,
        name=name,
    )


def make_ridged_plate_mesh(
    radius: float = 0.116,
    height: float = 0.028,
    color: Tuple[float, float, float] = (0.94, 0.67, 0.69),
    segments: int = 72,
    name: str = "plate",
) -> TriangleMesh:
    """High-craft smooth porcelain/melamine shallow dish with rolled rim & subtle inner ridges."""
    r = float(radius)
    h = float(height)
    # Detailed radial cross-section profile (radius, z) from outer base -> rolled lip -> inner well
    profile: List[Tuple[float, float]] = [
        (0.0005, 0.0),
        (r * 0.62, 0.0),
        (r * 0.68, h * 0.02),
        (r * 0.78, h * 0.14),
        (r * 0.87, h * 0.36),
        (r * 0.94, h * 0.65),
        (r * 0.985, h * 0.88),
        (r * 1.000, h * 0.97),
        (r * 0.992, h * 1.00),
        (r * 0.968, h * 1.00),
        (r * 0.952, h * 0.94),
        (r * 0.915, h * 0.72),
        (r * 0.865, h * 0.50),
        (r * 0.815, h * 0.34),
        (r * 0.760, h * 0.23),
        # Subtle concentric decorative ridges inside the well (matching real_image_2 pink plate)
        (r * 0.710, h * 0.215),
        (r * 0.660, h * 0.190),
        (r * 0.580, h * 0.185),
        (r * 0.500, h * 0.178),
        (r * 0.380, h * 0.175),
        (r * 0.220, h * 0.173),
        (0.0005, h * 0.172),
    ]
    mesh = make_revolve_mesh(profile, segments=segments, color=color, name=name)
    # Planar top-down UVs centered on plate
    uv = np.stack(
        [0.5 + mesh.vertices[:, 0] / max(2.0 * r, 1e-4), 0.5 + mesh.vertices[:, 1] / max(2.0 * r, 1e-4)],
        axis=-1,
    ).astype(np.float32)
    mesh.uvs = uv
    return mesh


def make_support_outline_mesh(table_cfg: Any) -> TriangleMesh:
    """Extrude a convex observed footprint into a support slab in the shared world frame."""
    from scipy.spatial import ConvexHull

    ring = np.asarray(table_cfg.outline_xy_m, dtype=float)
    if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3 or not np.isfinite(ring).all():
        raise ValueError("The support footprint requires at least three finite XY points.")
    if table_cfg.thickness_m <= 0:
        raise ValueError("Support thickness must be positive.")
    ring = ring[ConvexHull(ring).vertices]
    count = len(ring)
    center = ring.mean(axis=0)
    z = float(table_cfg.surface_z)
    thickness = float(table_cfg.thickness_m)
    vertices = np.vstack((
        np.column_stack((ring, np.full(count, z))),
        np.column_stack((ring, np.full(count, z - thickness))),
        [*center, z], [*center, z - thickness],
    ))
    faces = []
    for i in range(count):
        j = (i + 1) % count
        faces.extend([[2 * count, i, j], [2 * count + 1, count + j, count + i],
                      [i, count + i, count + j], [i, count + j, j]])
    return TriangleMesh(vertices, np.array(faces), vertex_colors=np.array(table_cfg.color_rgb), name="table")


def make_table_mesh(table_cfg: Any, high_craft_pbr: bool = True) -> TriangleMesh:
    """Build high-craft PBR tabletop + edge banding + legs/pedestal with top flush at z = surface_z."""
    if getattr(table_cfg, "outline_xy_m", None):
        return make_support_outline_mesh(table_cfg)
    if high_craft_pbr:
        try:
            from .pbr_materials import build_pbr_table_mesh

            return build_pbr_table_mesh(table_cfg)
        except Exception:
            pass

    w = float(table_cfg.width_m)
    d = float(table_cfg.depth_m)
    t = float(table_cfg.thickness_m)
    h = float(table_cfg.height_m)
    z0 = float(table_cfg.surface_z)
    top_col = tuple(table_cfg.color_rgb)
    leg_col = tuple(table_cfg.leg_color_rgb)

    parts: List[TriangleMesh] = []
    if table_cfg.shape == "round":
        r = 0.5 * max(w, d)
        top = translate_mesh(make_cylinder(r, r, t, segments=56, color=top_col, name="table_top"), 0.0, 0.0, z0 - t)
        parts.append(top)
    elif table_cfg.shape == "oval":
        r = 0.5 * d
        half_straight = 0.5 * max(w - d, 0.0)
        n_arc = 24
        ring_xy: List[Tuple[float, float]] = []
        for k in range(n_arc):
            ang = -0.5 * math.pi + math.pi * k / (n_arc - 1)
            ring_xy.append((half_straight + r * math.cos(ang), r * math.sin(ang)))
        for k in range(n_arc):
            ang = 0.5 * math.pi + math.pi * k / (n_arc - 1)
            ring_xy.append((-half_straight + r * math.cos(ang), r * math.sin(ang)))
        n_ring = len(ring_xy)
        verts_o: List[List[float]] = []
        faces_o: List[List[int]] = []
        for x, y in ring_xy:
            verts_o.append([x, y, z0 - t])
        for x, y in ring_xy:
            verts_o.append([x, y, z0])
        for i in range(n_ring):
            j = (i + 1) % n_ring
            faces_o.append([i, j, n_ring + j])
            faces_o.append([i, n_ring + j, n_ring + i])
        bc = len(verts_o); verts_o.append([0.0, 0.0, z0 - t])
        tc = len(verts_o); verts_o.append([0.0, 0.0, z0])
        for i in range(n_ring):
            j = (i + 1) % n_ring
            faces_o.append([bc, j, i])
            faces_o.append([tc, n_ring + i, n_ring + j])
        parts.append(
            TriangleMesh(
                np.asarray(verts_o, np.float32),
                np.asarray(faces_o, np.int32),
                vertex_colors=np.asarray(top_col, np.float32),
                name="table_top_oval",
            )
        )
    else:
        top = translate_mesh(make_box((w, d, t), color=top_col, name="table_top"), 0.0, 0.0, z0 - t)
        parts.append(top)

    if table_cfg.pedestal_style == "single_post":
        post = translate_mesh(
            make_cylinder(0.032, 0.032, h - t, segments=24, color=leg_col), 0.0, 0.0, z0 - h
        )
        base = translate_mesh(
            make_cylinder(0.24, 0.22, 0.024, segments=40, color=leg_col), 0.0, 0.0, z0 - h
        )
        parts.extend([post, base])
    elif table_cfg.pedestal_style == "shelf_oval":
        leg_h = h - t
        for sx in (-1, 1):
            for sy in (-1, 1):
                lx = sx * (w * 0.36)
                ly = sy * (d * 0.32)
                parts.append(
                    translate_mesh(make_cylinder(0.018, 0.020, leg_h, 16, color=leg_col), lx, ly, z0 - h)
                )
        shelf = translate_mesh(
            make_box((w * 0.72, d * 0.65, 0.018), color=top_col), 0.0, 0.0, z0 - h * 0.45
        )
        parts.append(shelf)
    else:
        leg_h = h - t
        for sx in (-1, 1):
            for sy in (-1, 1):
                lx = sx * (w * 0.43)
                ly = sy * (d * 0.40)
                parts.append(
                    translate_mesh(make_box((0.04, 0.04, leg_h), color=leg_col), lx, ly, z0 - h)
                )

    return merge_meshes(parts, name="table")


def build_parametric_asset(
    category: str,
    extents_m: Tuple[float, float, float],
    color_rgb: Tuple[float, float, float],
    name: str,
) -> TriangleMesh:
    """Create a canonicalized procedural 3D asset for a semantic category."""
    cat = category.lower()
    ex, ey, ez = [float(v) for v in extents_m]
    if "plate" in cat or "bowl" in cat or "dish" in cat:
        m = make_plate_mesh(radius=0.5 * max(ex, ey), height=ez, color=color_rgb, name=name)
    elif "mug" in cat or "cup" in cat:
        m = make_mug_mesh(radius_bottom=0.38 * min(ex, ey), radius_top=0.48 * min(ex, ey), height=ez, color=color_rgb, name=name)
    elif "tissue_box" in cat or "tissue" in cat:
        m = make_tissue_box_mesh((ex, ey, ez * 0.72), box_color=color_rgb, name=name)
    elif "persimmon" in cat:
        m = make_fruit_mesh(0.5 * ex, ez, color=color_rgb, with_calyx=True, name=name)
    elif "apple" in cat or "pomegranate" in cat or "fruit" in cat or "orange" in cat:
        m = make_fruit_mesh(0.5 * ex, ez, color=color_rgb, with_calyx=False, name=name)
    elif "grape" in cat:
        m = make_grapes_mesh(color=color_rgb, name=name)
    elif "monitor" in cat or "screen" in cat:
        m = make_monitor_mesh(width=ex, height=ez, name=name)
    elif "plant" in cat:
        m = make_potted_plant_mesh(pot_radius=0.35 * min(ex, ey), height=ez, name=name)
    elif "bottle" in cat or "jug" in cat:
        m = make_water_jug_mesh(radius=0.5 * min(ex, ey), height=ez, name=name)
    elif "drawer" in cat:
        m = make_drawer_stack_mesh((ex, ey, ez), name=name)
    elif "banana" in cat:
        m = make_bananas_mesh(name=name)
    elif "roller" in cat:
        m = make_lint_roller_mesh(name=name)
    elif "massage" in cat:
        m = make_massage_gun_mesh(name=name)
    elif "cylinder" in cat or "can" in cat:
        m = make_cylinder(0.5 * ex, 0.5 * ex, ez, 28, color=color_rgb, name=name)
    else:
        m = make_box((ex, ey, ez), color=color_rgb, name=name)
    return m.canonicalize(target_extents=(ex, ey, ez))
