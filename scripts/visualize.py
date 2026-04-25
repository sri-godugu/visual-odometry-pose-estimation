"""
Visualize trajectories and error plots.

Usage:
  python scripts/visualize.py \
      --est  results/traj_est.txt \
      --gt   data/ground_truth.txt \
      --out-dir results/plots
"""
from __future__ import annotations
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.utils.trajectory import Trajectory
from src.utils.metrics import compute_ate, compute_rpe
from src.utils.visualization import (
    plot_trajectory_2d,
    plot_trajectory_3d,
    plot_ate_over_time,
    plot_rpe_distribution,
)


def parse_args():
    p = argparse.ArgumentParser(description='Visualize VO trajectory and errors')
    p.add_argument('--est',     required=True, help='Estimated trajectory (TUM)')
    p.add_argument('--gt',      default=None,  help='Ground truth trajectory (TUM)')
    p.add_argument('--out-dir', default='results/plots')
    p.add_argument('--title',   default='Visual Odometry')
    p.add_argument('--no-3d',   action='store_true', help='Skip 3D trajectory plot')
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    est = Trajectory.load_tum(args.est)
    trajectories = {'Estimated': est}

    if args.gt:
        gt = Trajectory.load_tum(args.gt)
        trajectories['Ground Truth'] = gt
    else:
        gt = None

    # 2D top-down
    p2d = os.path.join(args.out_dir, 'trajectory_2d.png')
    plot_trajectory_2d(trajectories, title=f'{args.title} — Top-Down', path=p2d)
    print(f'Saved 2D trajectory → {p2d}')

    # 3D
    if not args.no_3d:
        p3d = os.path.join(args.out_dir, 'trajectory_3d.png')
        plot_trajectory_3d(trajectories, title=f'{args.title} — 3D', path=p3d)
        print(f'Saved 3D trajectory → {p3d}')

    # Error plots (only if GT provided)
    if gt is not None:
        ate_res = compute_ate(est, gt)
        p_ate = os.path.join(args.out_dir, 'ate_over_time.png')
        plot_ate_over_time(ate_res.errors, title=f'{args.title} — ATE', path=p_ate)
        print(f'Saved ATE plot → {p_ate}')

        rpe_res = compute_rpe(est, gt)
        p_rpe = os.path.join(args.out_dir, 'rpe_distribution.png')
        plot_rpe_distribution(rpe_res.trans_errors, rpe_res.rot_errors, path=p_rpe)
        print(f'Saved RPE distribution → {p_rpe}')

        print(f'\nATE RMSE : {ate_res.rmse:.4f} m')
        print(f'RPE trans: {rpe_res.trans_rmse:.4f} m/frame')
        print(f'RPE rot  : {rpe_res.rot_rmse_deg:.4f} °/frame')


if __name__ == '__main__':
    main()
