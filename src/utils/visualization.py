"""Trajectory and error visualisation utilities."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, List, Optional

from .trajectory import Trajectory


def plot_trajectory_2d(trajectories: Dict[str, Trajectory],
                        title: str = 'Estimated vs Ground Truth Trajectory',
                        path: str = None):
    """Top-down (XZ plane) trajectory plot comparing multiple trajectories."""
    fig, ax = plt.subplots(figsize=(9, 7))
    styles  = ['-', '--', '-.', ':']
    colors  = ['steelblue', 'tomato', 'seagreen', 'darkorange']

    for (label, traj), style, color in zip(trajectories.items(), styles, colors):
        pos = traj.positions()
        if len(pos) > 0:
            ax.plot(pos[:, 0], pos[:, 2], style, color=color,
                    linewidth=1.8, label=label)
            ax.plot(pos[0, 0], pos[0, 2], 'o', color=color, markersize=8)
            ax.plot(pos[-1, 0], pos[-1, 2], 's', color=color, markersize=8)

    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Z (m)', fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
        plt.close()
    return fig


def plot_trajectory_3d(trajectories: Dict[str, Trajectory],
                        title: str = '3D Trajectory',
                        path: str = None):
    """3D trajectory plot."""
    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111, projection='3d')
    styles = ['-', '--', '-.']
    colors = ['steelblue', 'tomato', 'seagreen']

    for (label, traj), style, color in zip(trajectories.items(), styles, colors):
        pos = traj.positions()
        if len(pos) > 0:
            ax.plot(pos[:,0], pos[:,1], pos[:,2], style, color=color,
                    linewidth=1.5, label=label)

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
        plt.close()
    return fig


def plot_ate_over_time(errors: np.ndarray, timestamps: np.ndarray = None,
                        title: str = 'ATE over Time',
                        path: str = None):
    """Per-frame ATE plot."""
    fig, ax = plt.subplots(figsize=(10, 4))
    x = timestamps if timestamps is not None else np.arange(len(errors))
    ax.plot(x, errors, color='steelblue', linewidth=1.0, alpha=0.8)
    ax.fill_between(x, 0, errors, alpha=0.2, color='steelblue')
    ax.axhline(errors.mean(), color='red', linestyle='--', linewidth=1.2,
               label=f'Mean: {errors.mean():.3f} m')
    ax.set_xlabel('Time (s)' if timestamps is not None else 'Frame')
    ax.set_ylabel('Position Error (m)')
    ax.set_title(title, fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
        plt.close()
    return fig


def plot_rpe_distribution(trans_errors: np.ndarray,
                           rot_errors: np.ndarray,
                           path: str = None):
    """Histogram of RPE translation and rotation errors."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.hist(trans_errors, bins=40, color='steelblue', alpha=0.8, edgecolor='none')
    ax1.axvline(trans_errors.mean(), color='red', linestyle='--', linewidth=1.5,
                label=f'Mean: {trans_errors.mean():.4f} m')
    ax1.set_xlabel('Translation Error (m/frame)'); ax1.set_ylabel('Count')
    ax1.set_title('RPE — Translation'); ax1.legend(fontsize=9)

    ax2.hist(rot_errors, bins=40, color='coral', alpha=0.8, edgecolor='none')
    ax2.axvline(rot_errors.mean(), color='navy', linestyle='--', linewidth=1.5,
                label=f'Mean: {rot_errors.mean():.3f}°')
    ax2.set_xlabel('Rotation Error (°/frame)'); ax2.set_ylabel('Count')
    ax2.set_title('RPE — Rotation'); ax2.legend(fontsize=9)

    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
        plt.close()
    return fig


def plot_drift_vs_noise(noise_levels: List[float],
                         ate_values:   List[float],
                         rpe_values:   List[float],
                         path: str = None):
    """ATE and RPE vs. feature noise level."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(noise_levels, ate_values, 'o-', color='steelblue',
             linewidth=2, markersize=6)
    ax1.set_xlabel('Feature Noise (px)'); ax1.set_ylabel('ATE RMSE (m)')
    ax1.set_title('ATE vs Feature Noise'); ax1.grid(True, alpha=0.3)
    ax1.fill_between(noise_levels, ate_values, alpha=0.15, color='steelblue')

    ax2.plot(noise_levels, rpe_values, 's-', color='coral',
             linewidth=2, markersize=6)
    ax2.set_xlabel('Feature Noise (px)'); ax2.set_ylabel('RPE Trans (m/fr)')
    ax2.set_title('RPE vs Feature Noise'); ax2.grid(True, alpha=0.3)
    ax2.fill_between(noise_levels, rpe_values, alpha=0.15, color='coral')

    plt.suptitle('Trajectory Accuracy vs. Correspondence Noise', fontsize=13)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
        plt.close()
    return fig


def plot_tracking_quality(vo_frames, path: str = None):
    """Plot number of inliers and inlier ratio per frame."""
    n_in   = [f.n_inliers    for f in vo_frames]
    ratios = [f.inlier_ratio for f in vo_frames]
    frames = list(range(len(vo_frames)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax1.plot(frames, n_in, color='steelblue', linewidth=1.0)
    ax1.fill_between(frames, 0, n_in, alpha=0.2, color='steelblue')
    ax1.set_ylabel('RANSAC Inliers')
    ax1.set_title('Feature Tracking Quality')
    ax1.grid(True, alpha=0.3)

    ax2.plot(frames, ratios, color='darkorange', linewidth=1.0)
    ax2.fill_between(frames, 0, ratios, alpha=0.2, color='darkorange')
    ax2.axhline(0.5, color='red', linestyle='--', linewidth=1.0, alpha=0.7)
    ax2.set_ylabel('Inlier Ratio')
    ax2.set_xlabel('Frame')
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150)
        plt.close()
    return fig
