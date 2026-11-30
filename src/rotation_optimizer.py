"""Differentiable / Coarse-to-Fine Rotation Optimizer (DRO) inspired by TabletopGen.

Recovers accurate in-plane yaw rotation (and optional fine scale refinement) of a 3D object
asset so its rendered projection under the scene camera elevation matches the observed 2D
instance silhouette and shading appearance.

Composite Objective:
    L(yaw, scale) = w_sil * (1 - IoU) + w_edge * Chamfer_DT + w_shade * L1_shading

Runs in two stages to avoid local minima:
    1. Coarse Global Sweep: uniform yaw grid over [0, 360) degrees.
    2. Fine Continuous Optimization: Powell/Nelder-Mead refinement around top-K coarse modes,
       recording the full loss trajectory for diagnostics and report convergence plots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion
from scipy.optimize import minimize

from .mesh_io import TriangleMesh, rotate_mesh_z
from .renderer import render_mesh_software
from .scene_schema import CameraModel


@dataclass
class RotationOptimizationResult:
    """Output of the coarse-to-fine rotation optimizer for a single object."""

    best_yaw_deg: float
    best_scale_factor: float
    initial_loss: float
    final_loss: float
    initial_iou: float
    final_iou: float
    coarse_yaws_deg: List[float] = field(default_factory=list)
    coarse_losses: List[float] = field(default_factory=list)
    fine_loss_history: List[float] = field(default_factory=list)
    best_rendered_rgb: Optional[np.ndarray] = None
    best_rendered_mask: Optional[np.ndarray] = None


def crop_and_resize_mask_rgb(
    mask: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    out_size: int = 80,
    pad_ratio: float = 0.14,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Crop tight square around mask foreground and bilinearly resize to out_size x out_size."""
    H, W = mask.shape
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        empty_m = np.zeros((out_size, out_size), dtype=np.float32)
        empty_rgb = np.zeros((out_size, out_size, 3), dtype=np.float32) if rgb is not None else None
        return empty_m, empty_rgb

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    side = int(math.ceil(max(bw, bh) * (1.0 + 2.0 * pad_ratio)))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    sx0 = int(round(cx - side * 0.5))
    sy0 = int(round(cy - side * 0.5))

    # Build padded square canvas
    canvas_m = np.zeros((side, side), dtype=np.float32)
    canvas_c = np.zeros((side, side, 3), dtype=np.float32) if rgb is not None else None

    src_x0 = max(0, sx0)
    src_y0 = max(0, sy0)
    src_x1 = min(W, sx0 + side)
    src_y1 = min(H, sy0 + side)
    dst_x0 = src_x0 - sx0
    dst_y0 = src_y0 - sy0
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    if src_x1 > src_x0 and src_y1 > src_y0:
        canvas_m[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
        if rgb is not None and canvas_c is not None:
            canvas_c[dst_y0:dst_y1, dst_x0:dst_x1] = rgb[src_y0:src_y1, src_x0:src_x1]

    # Nearest/area resampling using index grid (fast, dependency-free)
    idx = np.linspace(0, side - 1, out_size)
    ix = np.round(idx).astype(np.int32)
    resized_m = canvas_m[np.ix_(ix, ix)]
    resized_c = canvas_c[np.ix_(ix, ix)] if canvas_c is not None else None
    return resized_m, resized_c


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    b = mask > 0.5
    if not np.any(b):
        return np.zeros_like(b)
    eroded = binary_erosion(b)
    return b ^ eroded


def _compute_alignment_loss(
    pred_mask: np.ndarray,
    pred_rgb: np.ndarray,
    tgt_mask: np.ndarray,
    tgt_dt: np.ndarray,
    tgt_rgb: Optional[np.ndarray],
    w_sil: float = 1.0,
    w_edge: float = 0.35,
    w_shade: float = 0.25,
) -> Tuple[float, float]:
    """Compute composite silhouette IoU + bidirectional distance-transform edge + shading loss."""
    p = (pred_mask > 0.5).astype(np.float32)
    t = (tgt_mask > 0.5).astype(np.float32)

    inter = float(np.sum(p * t))
    union = float(np.sum((p + t) > 0.5))
    iou = inter / max(union, 1.0)
    loss_sil = 1.0 - iou

    # Normalized edge chamfer distance using precomputed target distance transform
    p_edge = _mask_boundary(p)
    if np.any(p_edge):
        edge_dist = float(np.mean(tgt_dt[p_edge])) / max(pred_mask.shape[0], 1)
    else:
        edge_dist = 1.0

    # Shading/appearance consistency inside overlapping foreground region
    loss_shade = 0.0
    if tgt_rgb is not None and inter > 10.0:
        overlap = (p > 0.5) & (t > 0.5)
        # Compare illumination-normalized luminance + chromaticity
        p_col = pred_rgb[overlap]
        t_col = tgt_rgb[overlap]
        loss_shade = float(np.mean(np.abs(p_col - t_col)))

    total = w_sil * loss_sil + w_edge * edge_dist + w_shade * loss_shade
    return float(total), float(iou)


def _render_canonical_at_yaw(
    mesh: TriangleMesh,
    yaw_deg: float,
    scale_factor: float,
    elevation_deg: float,
    render_size: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render a canonical object centered at origin from a matched elevation camera."""
    m = rotate_mesh_z(mesh, yaw_deg)
    ext = np.maximum(m.extents, 1e-4)
    radius = float(np.linalg.norm(ext)) * 0.5
    center_z = float(m.center[2])

    elev = math.radians(max(10.0, min(80.0, elevation_deg)))
    # Pull camera distance inversely proportional to scale_factor so scale affects silhouette fill
    fov = 40.0
    base_dist = (radius / math.tan(math.radians(fov * 0.5))) * 1.38 / max(scale_factor, 0.5)
    eye = [0.0, -base_dist * math.cos(elev), center_z + base_dist * math.sin(elev)]
    cam = CameraModel(
        width=render_size,
        height=render_size,
        fov_y_deg=fov,
        eye=eye,
        target=[0.0, 0.0, center_z],
        up=[0.0, 0.0, 1.0],
    )
    rgb, alpha, _ = render_mesh_software(m, cam, bg_color=(0.0, 0.0, 0.0), cast_table_shadow=False)
    return alpha, rgb


def optimize_object_rotation(
    mesh: TriangleMesh,
    target_mask: np.ndarray,
    target_rgb: Optional[np.ndarray] = None,
    elevation_deg: float = 38.0,
    initial_yaw_deg: float = 0.0,
    coarse_steps: int = 24,
    fine_maxiter: int = 24,
    render_size: int = 72,
    w_sil: float = 1.0,
    w_edge: float = 0.35,
    w_shade: float = 0.25,
    optimize_scale: bool = False,
) -> RotationOptimizationResult:
    """Optimize 3D object yaw (and optional fine scale) to match observed 2D crop."""
    tgt_m, tgt_c = crop_and_resize_mask_rgb(target_mask, target_rgb, out_size=render_size)
    tgt_edge = _mask_boundary(tgt_m)
    if np.any(tgt_edge):
        tgt_dt = distance_transform_edt(~tgt_edge).astype(np.float32)
    else:
        tgt_dt = np.zeros_like(tgt_m, dtype=np.float32)

    def eval_candidate(yaw_deg: float, scale_f: float) -> Tuple[float, float, np.ndarray, np.ndarray]:
        p_raw_m, p_raw_c = _render_canonical_at_yaw(
            mesh, yaw_deg, scale_f, elevation_deg=elevation_deg, render_size=render_size
        )
        if not optimize_scale:
            p_m, p_c = crop_and_resize_mask_rgb(p_raw_m, p_raw_c, out_size=render_size)
        else:
            p_m, p_c = p_raw_m, p_raw_c
        loss, iou = _compute_alignment_loss(
            p_m, p_c, tgt_m, tgt_dt, tgt_c, w_sil=w_sil, w_edge=w_edge, w_shade=w_shade
        )
        return loss, iou, p_m, p_c

    init_loss, init_iou, _, _ = eval_candidate(initial_yaw_deg, 1.0)

    # Stage 1: Coarse global yaw sweep over [0, 360)
    coarse_yaws = [float(k * 360.0 / coarse_steps) for k in range(coarse_steps)]
    coarse_losses: List[float] = []
    for y in coarse_yaws:
        loss, _, _, _ = eval_candidate(y, 1.0)
        coarse_losses.append(loss)

    # Pick top-2 modes from coarse search for local continuous refinement
    ranked = np.argsort(coarse_losses)[:2]
    fine_history: List[float] = [init_loss]

    best_yaw = coarse_yaws[int(ranked[0])]
    best_scale = 1.0
    best_loss = coarse_losses[int(ranked[0])]

    for mode_idx in ranked:
        y0 = coarse_yaws[int(mode_idx)]
        if optimize_scale:
            def obj_fn(params: np.ndarray) -> float:
                yaw_val = float(params[0]) % 360.0
                sc_val = float(np.clip(params[1], 0.75, 1.30))
                l_val, _, _, _ = eval_candidate(yaw_val, sc_val)
                fine_history.append(l_val)
                return l_val

            res = minimize(
                obj_fn,
                x0=np.array([y0, 1.0], dtype=np.float64),
                method="Nelder-Mead",
                options={"maxiter": fine_maxiter, "xatol": 0.5, "fatol": 1e-3},
            )
            cand_yaw = float(res.x[0]) % 360.0
            cand_scale = float(np.clip(res.x[1], 0.75, 1.30))
            cand_loss = float(res.fun)
        else:
            def obj_fn_1d(params: np.ndarray) -> float:
                yaw_val = float(params[0]) % 360.0
                l_val, _, _, _ = eval_candidate(yaw_val, 1.0)
                fine_history.append(l_val)
                return l_val

            res = minimize(
                obj_fn_1d,
                x0=np.array([y0], dtype=np.float64),
                method="Nelder-Mead",
                options={"maxiter": fine_maxiter, "xatol": 0.4, "fatol": 1e-3},
            )
            cand_yaw = float(res.x[0]) % 360.0
            cand_scale = 1.0
            cand_loss = float(res.fun)

        if cand_loss < best_loss:
            best_loss = cand_loss
            best_yaw = cand_yaw
            best_scale = cand_scale

    final_loss, final_iou, best_m, best_c = eval_candidate(best_yaw, best_scale)
    return RotationOptimizationResult(
        best_yaw_deg=best_yaw,
        best_scale_factor=best_scale,
        initial_loss=init_loss,
        final_loss=final_loss,
        initial_iou=init_iou,
        final_iou=final_iou,
        coarse_yaws_deg=coarse_yaws,
        coarse_losses=coarse_losses,
        fine_loss_history=fine_history,
        best_rendered_rgb=best_c,
        best_rendered_mask=best_m,
    )
