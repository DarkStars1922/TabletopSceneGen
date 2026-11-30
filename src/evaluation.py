"""Quantitative evaluation metrics and publication-quality plotting for TabletopSceneGen."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .mesh_io import TriangleMesh


def sample_mesh_surface_points(
    mesh: TriangleMesh, n_samples: int = 2000, seed: int = 42
) -> np.ndarray:
    """Uniformly sample `n_samples` points on a triangle mesh surface weighted by face area."""
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    v = mesh.vertices.astype(np.float64)
    v0 = v[mesh.faces[:, 0]]
    v1 = v[mesh.faces[:, 1]]
    v2 = v[mesh.faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = float(np.sum(areas))
    probs = areas / total if total > 1e-12 else np.full(len(areas), 1.0 / len(areas))

    rng = np.random.default_rng(seed)
    face_idx = rng.choice(len(areas), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    return (
        w0[:, None] * v0[face_idx]
        + w1[:, None] * v1[face_idx]
        + w2[:, None] * v2[face_idx]
    )


def compute_chamfer_and_fscore(
    mesh_pred: TriangleMesh,
    mesh_gt: TriangleMesh,
    n_samples: int = 2000,
    threshold_m: float = 0.015,
) -> Dict[str, float]:
    """Compute bidirectional Chamfer Distance (L2 mm) and F-Score at `threshold_m`."""
    p_pred = sample_mesh_surface_points(mesh_pred, n_samples=n_samples, seed=1)
    p_gt = sample_mesh_surface_points(mesh_gt, n_samples=n_samples, seed=2)
    if len(p_pred) == 0 or len(p_gt) == 0:
        return {"chamfer_mm": float("inf"), "precision": 0.0, "recall": 0.0, "fscore": 0.0}

    tree_gt = cKDTree(p_gt)
    tree_pred = cKDTree(p_pred)

    d_p2g, _ = tree_gt.query(p_pred)
    d_g2p, _ = tree_pred.query(p_gt)

    chamfer_m = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p)))
    precision = float(np.mean(d_p2g < threshold_m))
    recall = float(np.mean(d_g2p < threshold_m))
    fscore = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 1e-8 else 0.0
    return {
        "chamfer_mm": chamfer_m * 1000.0,
        "precision": precision,
        "recall": recall,
        "fscore": fscore,
    }


def compute_mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = pred_mask > 0.5
    g = gt_mask > 0.5
    inter = float(np.sum(p & g))
    union = float(np.sum(p | g))
    return inter / max(union, 1.0)


def compute_depth_rmse(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    valid = np.isfinite(pred_depth) & np.isfinite(gt_depth) & (pred_depth > 0.0) & (gt_depth > 0.0)
    if valid_mask is not None:
        valid &= valid_mask > 0.5
    if not np.any(valid):
        return 0.0
    diff = pred_depth[valid] - gt_depth[valid]
    return float(np.sqrt(np.mean(diff ** 2)))


def plot_ablation_comparison(
    ablation_summary: Dict[str, Dict[str, float]],
    out_path: Path,
) -> None:
    """Save a 3-panel publication bar chart comparing Raw Init vs +DRO vs Full (+TSA+Collision)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = list(ablation_summary.keys())
    labels = [m.replace("_", "\n") for m in modes]
    ious = [ablation_summary[m].get("mean_silhouette_iou", 0.0) * 100.0 for m in modes]
    pens = [ablation_summary[m].get("mean_max_penetration_mm", 0.0) for m in modes]
    stabs = [ablation_summary[m].get("mean_stability_rate", 0.0) * 100.0 for m in modes]

    colors = ["#9AA5B1", "#4C8BF5", "#2E9E6B"][: len(modes)]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=160)

    axes[0].bar(labels, ious, color=colors, width=0.55)
    axes[0].set_title("Visual Silhouette Alignment (IoU % ↑)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(ious):
        axes[0].text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    axes[1].bar(labels, pens, color=colors, width=0.55)
    axes[1].set_title("Max Interpenetration Depth (mm ↓)")
    axes[1].set_ylim(0, max(max(pens) * 1.25, 5.0))
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(pens):
        axes[1].text(i, v + max(max(pens) * 0.03, 0.2), f"{v:.2f} mm", ha="center", fontsize=9, fontweight="bold")

    axes[2].bar(labels, stabs, color=colors, width=0.55)
    axes[2].set_title("Physical Stability Rate (% ↑)")
    axes[2].set_ylim(0, 108)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for i, v in enumerate(stabs):
        axes[2].text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("TabletopSceneGen Ablation Study across Real-World Scenes", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_dro_diagnostics(
    coarse_curves: Dict[str, Tuple[List[float], List[float]]],
    fine_histories: Dict[str, List[float]],
    out_path: Path,
) -> None:
    """Plot coarse 360-deg yaw landscape and fine optimization convergence trajectories."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=160)

    for name, (yaws, losses) in coarse_curves.items():
        ax1.plot(yaws, losses, marker="o", markersize=3.5, linewidth=1.6, label=name)
    ax1.set_title("Stage 1: Global Yaw Energy Landscape (0°–360°)")
    ax1.set_xlabel("Candidate Yaw Angle (deg)")
    ax1.set_ylabel("Composite Alignment Loss ↓")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    for name, hist in fine_histories.items():
        # Monotonic best-so-far envelope + raw trajectory
        best_so_far = np.minimum.accumulate(hist)
        ax2.plot(range(len(best_so_far)), best_so_far, linewidth=1.8, label=name)
    ax2.set_title("Stage 2: Continuous Rotation Refinement Convergence")
    ax2.set_xlabel("Evaluation Step")
    ax2.set_ylabel("Best-So-Far Loss ↓")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    fig.suptitle("Differentiable Rotation Optimizer (DRO) Convergence Diagnostics", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def save_metrics_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
