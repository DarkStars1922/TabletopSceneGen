"""Convex rigid-body collision proxies for the browser gravity preview."""
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from .mesh_io import load_mesh, make_table_mesh
from .scene_schema import SceneLayout


def _collider(vertices):
    vertices = np.asarray(vertices, dtype=float)
    hull = ConvexHull(vertices)
    candidates = vertices[hull.vertices]
    if len(candidates) > 64:
        indices = [int(np.argmax(np.linalg.norm(candidates - candidates.mean(axis=0), axis=1)))]
        distance = np.linalg.norm(candidates - candidates[indices[0]], axis=1)
        for _ in range(63):
            index = int(np.argmax(distance))
            indices.append(index)
            distance = np.minimum(distance, np.linalg.norm(candidates - candidates[index], axis=1))
        candidates = candidates[indices]
    hull = ConvexHull(candidates)
    center = (candidates.min(axis=0) + candidates.max(axis=0)) / 2
    faces = hull.simplices.copy()
    for index, triangle in enumerate(faces):
        a, b, c = candidates[triangle]
        if np.dot(np.cross(b-a, c-a), hull.equations[index, :3]) < 0:
            faces[index] = triangle[::-1]
    return {
        "center": center.tolist(),
        "vertices": (candidates - center).tolist(),
        "faces": faces.tolist(),
    }


def build_gravity_payload(scene_dir: Path, layout_data: dict):
    layout = SceneLayout.from_dict(layout_data)
    def yup(vertices):
        return np.column_stack((vertices[:, 0], vertices[:, 2], -vertices[:, 1]))
    support = _collider(yup(make_table_mesh(layout.table).vertices))
    bodies = []
    for obj in layout.objects:
        path = scene_dir / obj.mesh_path
        mesh = load_mesh(path).transformed(obj.pose.matrix())
        bodies.append({
            "name": obj.instance_id, "mass": max(.01, float(obj.mass_kg)),
            "friction": float(obj.friction), "collider": _collider(yup(mesh.vertices)),
        })
    return {"support": support, "bodies": bodies}

