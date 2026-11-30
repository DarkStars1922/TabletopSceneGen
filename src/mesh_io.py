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

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TriangleMesh:
    """In-memory indexed triangle mesh with per-vertex normals and RGB colors."""

    vertices: np.ndarray  # (N, 3) float32
    faces: np.ndarray  # (M, 3) int32
    normals: Optional[np.ndarray] = None  # (N, 3) float32
    vertex_colors: Optional[np.ndarray] = None  # (N, 3) float32 in [0, 1]
    name: str = "mesh"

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

    @property
    def bounds(self) -> np.ndarray:
        if len(self.vertices) == 0:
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
        )

    def transformed(self, mat4: np.ndarray) -> "TriangleMesh":
        M = np.asarray(mat4, dtype=np.float64)
        R = M[:3, :3]
        t = M[:3, 3]
        verts = (self.vertices.astype(np.float64) @ R.T + t[None, :]).astype(np.float32)
        faces = self.faces.copy()
        if np.linalg.det(R) < 0:
            faces = faces[:, [0, 2, 1]]
        return TriangleMesh(
            vertices=verts,
            faces=faces,
            normals=None,
            vertex_colors=self.vertex_colors.copy(),
            name=self.name,
        )

    def canonicalize(self, target_extents: Optional[Sequence[float]] = None) -> "TriangleMesh":
        """Center XY at origin and rest minimum Z flush on z=0."""
        v = self.vertices.astype(np.float64).copy()
        if len(v) == 0:
            return self.copy()
        vmin = v.min(axis=0)
        vmax = v.max(axis=0)
        cx = 0.5 * (vmin[0] + vmax[0])
        cy = 0.5 * (vmin[1] + vmax[1])
        v[:, 0] -= cx
        v[:, 1] -= cy
        v[:, 2] -= vmin[2]

        if target_extents is not None:
            ext = np.maximum(vmax - vmin, 1e-6)
            tgt = np.asarray(target_extents, dtype=np.float64)
            scale = tgt / ext
            v *= scale[None, :]

        return TriangleMesh(
            vertices=v.astype(np.float32),
            faces=self.faces.copy(),
            normals=None,
            vertex_colors=self.vertex_colors.copy(),
            name=self.name,
        )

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
    """Concatenate multiple TriangleMeshes into one mesh."""
    valid = [m for m in meshes if len(m.vertices) > 0 and len(m.faces) > 0]
    if not valid:
        return TriangleMesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), name=name)
    verts_list, faces_list, cols_list = [], [], []
    offset = 0
    for m in valid:
        verts_list.append(m.vertices.astype(np.float32))
        faces_list.append(m.faces.astype(np.int32) + offset)
        cols_list.append(m.vertex_colors.astype(np.float32))
        offset += len(m.vertices)
    return TriangleMesh(
        vertices=np.concatenate(verts_list, axis=0),
        faces=np.concatenate(faces_list, axis=0),
        normals=None,
        vertex_colors=np.concatenate(cols_list, axis=0),
        name=name,
    )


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


def save_scene_glb(
    named_meshes: Sequence[Tuple[str, TriangleMesh]],
    path: Path,
    convert_zup_to_yup: bool = True,
) -> None:
    """Export one or more named meshes as a valid multi-node binary glTF 2.0 (.glb).

    Each tuple `(node_name, mesh)` becomes a separate named glTF node and mesh,
    preserving instance-level interactivity in Three.js, Blender, and simulators.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    bin_chunks: List[bytes] = []
    byte_offset = 0
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    gltf_meshes: List[Dict[str, Any]] = []
    gltf_nodes: List[Dict[str, Any]] = []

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

    for idx, (node_name, mesh) in enumerate(named_meshes):
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            continue
        verts = mesh.vertices.astype(np.float32)
        norms = mesh.normals.astype(np.float32)
        if convert_zup_to_yup:
            verts = _zup_to_gltf_yup(verts)
            norms = _zup_to_gltf_yup(norms)
        cols = np.clip(mesh.vertex_colors.astype(np.float32), 0.0, 1.0)
        indices = mesh.faces.astype(np.uint32).reshape(-1)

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

        bv_col = append_buffer(cols.tobytes(), target=34962)
        acc_col = len(accessors)
        accessors.append(
            {
                "bufferView": bv_col,
                "componentType": 5126,
                "count": len(cols),
                "type": "VEC3",
            }
        )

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

        mesh_idx = len(gltf_meshes)
        gltf_meshes.append(
            {
                "name": node_name,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": acc_pos,
                            "NORMAL": acc_norm,
                            "COLOR_0": acc_col,
                        },
                        "indices": acc_idx,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        )
        gltf_nodes.append({"name": node_name, "mesh": mesh_idx})

    bin_body = b"".join(bin_chunks)
    gltf_json = {
        "asset": {"version": "2.0", "generator": "TabletopSceneGen Pure-Python Exporter"},
        "scene": 0,
        "scenes": [{"name": "TabletopScene", "nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": [
            {
                "name": "VertexColorPBR",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.08,
                    "roughnessFactor": 0.58,
                },
                "doubleSided": True,
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_body)}],
    }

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


def load_glb(path: Path, convert_yup_to_zup: bool = True) -> TriangleMesh:
    """Read a binary glTF 2.0 (.glb) file into a unified Z-up TriangleMesh."""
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

    meshes_out: List[TriangleMesh] = []
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    root_nodes = scenes[gltf.get("scene", 0)]["nodes"] if scenes else list(range(len(nodes)))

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
                if "COLOR_0" in attrs:
                    col = _accessor_to_numpy(gltf, bin_data, attrs["COLOR_0"]).astype(np.float32)
                    if col.max() > 1.5:
                        col = col / 255.0
                    col = col[:, :3]
                else:
                    mat_idx = prim.get("material", None)
                    base_c = [0.76, 0.76, 0.76]
                    if mat_idx is not None and mat_idx < len(gltf.get("materials", [])):
                        pbr = gltf["materials"][mat_idx].get("pbrMetallicRoughness", {})
                        bcf = pbr.get("baseColorFactor", [0.76, 0.76, 0.76, 1.0])
                        base_c = bcf[:3]
                    col = np.tile(np.asarray(base_c, dtype=np.float32)[None, :], (len(pos), 1))
                meshes_out.append(TriangleMesh(pos, faces, vertex_colors=col, name=node.get("name", path.stem)))
        for child in node.get("children", []):
            visit(child, cur_mat)

    for r in root_nodes:
        visit(r, np.eye(4, dtype=np.float64))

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


def make_table_mesh(table_cfg: Any) -> TriangleMesh:
    """Build tabletop surface + legs/pedestal with top surface flush at z = surface_z."""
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
        # Seamless extruded stadium/capsule polygon (no coplanar z-fighting)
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
