"""
Benchmark VO accuracy vs. feature correspondence noise.

Generates a synthetic scene, adds Gaussian noise at multiple levels,
runs VO for each level, and plots ATE / RPE vs. noise.

Usage:
  python scripts/benchmark.py --frames 120 --out-dir results/benchmark
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.utils.synthetic import (
    generate_circular_trajectory,
    generate_scene_points,
    project_points_to_frame,
    render_synthetic_image,
)
from src.odometry.visual_odometry import VisualOdometry, VOConfig
from src.utils.trajectory import Trajectory
from src.utils.metrics import compute_ate, compute_rpe, drift_per_metre
from src.utils.visualization import plot_drift_vs_noise


def parse_args():
    p = argparse.ArgumentParser(description='VO accuracy vs. noise benchmark')
    p.add_argument('--frames',    type=int,   default=120)
    p.add_argument('--n-points',  type=int,   default=400)
    p.add_argument('--radius',    type=float, default=5.0)
    p.add_argument('--focal',     type=float, default=800.0)
    p.add_argument('--noise-min', type=float, default=0.0)
    p.add_argument('--noise-max', type=float, default=3.0)
    p.add_argument('--noise-steps', type=int, default=8)
    p.add_argument('--out-dir',   default='results/benchmark')
    p.add_argument('--seed',      type=int,   default=0)
    return p.parse_args()


def run_vo_on_synthetic(K, gt_poses, pts3d, noise_level, seed, W=640, H=480):
    """Run VO on synthetic rendered images and return estimated trajectory."""
    rng = np.random.default_rng(seed)
    cfg = VOConfig(feature_method='orb', tracking_mode='optical_flow', n_features=500)
    vo  = VisualOdometry(K, cfg)

    for T_cw in gt_poses:
        pts2d, _ = project_points_to_frame(K, T_cw, pts3d, W, H, noise=noise_level, rng=rng)
        if len(pts2d) < 10:
            continue
        img = render_synthetic_image(pts2d, W, H)
        vo.process(img, timestamp=None)

    return vo.trajectory


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    K, gt_poses = generate_circular_trajectory(
        n_frames=args.frames,
        radius=args.radius,
        focal=args.focal,
    )
    pts3d = generate_scene_points(n_points=args.n_points, seed=args.seed)

    noise_levels = np.linspace(args.noise_min, args.noise_max, args.noise_steps).tolist()
    gt_traj      = Trajectory.from_matrices(gt_poses)

    ate_vals, rpe_vals = [], []
    records = []

    print(f'Benchmarking {args.noise_steps} noise levels  '
          f'[{args.noise_min} → {args.noise_max} px]')

    for noise in noise_levels:
        t0  = time.time()
        est = run_vo_on_synthetic(K, gt_poses, pts3d, noise_level=noise, seed=args.seed)
        dt  = time.time() - t0

        if len(est) < 4:
            ate_vals.append(float('nan'))
            rpe_vals.append(float('nan'))
            print(f'  noise={noise:.2f}px  FAILED (too few frames)')
            continue

        est_traj = Trajectory.from_matrices(est)
        n        = min(len(est_traj), len(gt_traj))
        ate_res  = compute_ate(est_traj, gt_traj)
        rpe_res  = compute_rpe(est_traj, gt_traj)
        drift    = drift_per_metre(est_traj, gt_traj)

        ate_vals.append(ate_res.rmse)
        rpe_vals.append(rpe_res.trans_rmse)

        record = {
            'noise_px':       round(noise, 3),
            'n_frames':       n,
            'ate_rmse_m':     round(ate_res.rmse, 5),
            'rpe_trans_m':    round(rpe_res.trans_rmse, 5),
            'rpe_rot_deg':    round(rpe_res.rot_rmse_deg, 5),
            'drift_t_pct':    drift.get('drift_t_pct'),
            'elapsed_s':      round(dt, 3),
        }
        records.append(record)
        print(f'  noise={noise:.2f}px  '
              f'ATE={ate_res.rmse:.4f}m  '
              f'RPE={rpe_res.trans_rmse:.5f}m  '
              f'drift={drift.get("drift_t_pct"):.3f}%  '
              f'({dt:.1f}s)')

    # Save JSON
    out_json = os.path.join(args.out_dir, 'noise_benchmark.json')
    with open(out_json, 'w') as f:
        json.dump({'noise_levels': noise_levels, 'records': records}, f, indent=2)
    print(f'\nSaved benchmark results → {out_json}')

    # Save plot
    valid = [(n, a, r) for n, a, r in zip(noise_levels, ate_vals, rpe_vals)
             if not (np.isnan(a) or np.isnan(r))]
    if valid:
        ns, avs, rvs = zip(*valid)
        plot_path = os.path.join(args.out_dir, 'drift_vs_noise.png')
        plot_drift_vs_noise(list(ns), list(avs), list(rvs), path=plot_path)
        print(f'Saved noise plot → {plot_path}')


if __name__ == '__main__':
    main()
