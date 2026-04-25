"""
Evaluate a saved trajectory against ground truth.

Usage:
  python scripts/evaluate.py \
      --est  results/traj_est.txt \
      --gt   data/ground_truth.txt \
      --format tum \
      --out  results/metrics.json
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.utils.trajectory import Trajectory
from src.utils.metrics import compute_ate, compute_rpe, drift_per_metre


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate VO trajectory against GT')
    p.add_argument('--est',    required=True, help='Estimated trajectory file')
    p.add_argument('--gt',     required=True, help='Ground truth trajectory file')
    p.add_argument('--format', default='tum', choices=['tum', 'kitti'],
                   help='Trajectory file format')
    p.add_argument('--delta',  type=int, default=1, help='RPE delta (frames)')
    p.add_argument('--no-scale', action='store_true',
                   help='Skip scale correction in Umeyama alignment')
    p.add_argument('--out',    default=None, help='Save metrics JSON to this path')
    return p.parse_args()


def load_traj(path, fmt) -> Trajectory:
    if fmt == 'tum':
        return Trajectory.load_tum(path)
    return Trajectory.load_kitti(path)


def main():
    args = parse_args()

    print(f'Loading estimated trajectory  : {args.est}')
    print(f'Loading ground truth          : {args.gt}')
    est = load_traj(args.est, args.format)
    gt  = load_traj(args.gt,  args.format)

    print(f'  estimated frames : {len(est)}')
    print(f'  ground truth     : {len(gt)}')

    with_scale = not args.no_scale
    ate_res = compute_ate(est, gt, with_scale=with_scale)
    rpe_res = compute_rpe(est, gt, delta=args.delta)
    drift   = drift_per_metre(est, gt)

    print('\n── ATE ─────────────────────────────────────────────────────────')
    print(ate_res)
    print('\n── RPE ─────────────────────────────────────────────────────────')
    print(rpe_res)
    print('\n── Drift per metre ─────────────────────────────────────────────')
    for k, v in drift.items():
        print(f'  {k:22s}: {v}')

    metrics = {
        'ate': {
            'rmse_m':   ate_res.rmse,
            'mean_m':   ate_res.mean,
            'median_m': ate_res.median,
            'std_m':    ate_res.std,
            'max_m':    ate_res.max,
        },
        'rpe': {
            'delta':          rpe_res.delta,
            'trans_rmse_m':   rpe_res.trans_rmse,
            'rot_rmse_deg':   rpe_res.rot_rmse_deg,
        },
        'drift': drift,
    }

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f'\nSaved metrics → {args.out}')

    return metrics


if __name__ == '__main__':
    main()
