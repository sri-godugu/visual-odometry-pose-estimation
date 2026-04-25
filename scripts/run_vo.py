"""
Run visual odometry on a sequence of images or a video file.

Usage:
  python scripts/run_vo.py --input data/sequences/seq01 --focal 718.856 --cx 607.1928 --cy 185.2157
  python scripts/run_vo.py --input data/video.mp4 --config configs/vo.yaml --save-traj results/traj_est.txt
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import glob
import json

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.odometry.visual_odometry import VisualOdometry, VOConfig
from src.utils.trajectory import Trajectory


def load_images_from_dir(path: str):
    exts = ('*.png', '*.jpg', '*.jpeg', '*.bmp')
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(path, ext)))
    files.sort()
    return files


def parse_args():
    p = argparse.ArgumentParser(description='Run feature-based Visual Odometry')
    p.add_argument('--input', required=True,
                   help='Directory of images or path to video file')
    p.add_argument('--config', default=None, help='Path to vo.yaml config')
    p.add_argument('--focal',  type=float, default=718.856)
    p.add_argument('--cx',     type=float, default=607.1928)
    p.add_argument('--cy',     type=float, default=185.2157)
    p.add_argument('--feature',  default='orb',
                   choices=['orb', 'sift', 'akaze'])
    p.add_argument('--tracking', default='optical_flow',
                   choices=['optical_flow', 'matching'])
    p.add_argument('--n-features', type=int, default=2000)
    p.add_argument('--save-traj',  default=None, help='Save TUM trajectory to this path')
    p.add_argument('--save-kitti', default=None, help='Save KITTI trajectory to this path')
    p.add_argument('--max-frames', type=int, default=None)
    p.add_argument('--show', action='store_true', help='Display live trajectory (requires display)')
    return p.parse_args()


def build_K(focal, cx, cy) -> np.ndarray:
    return np.array([[focal, 0, cx],
                     [0, focal, cy],
                     [0,     0,  1]], dtype=np.float64)


def main():
    args = parse_args()
    K = build_K(args.focal, args.cx, args.cy)

    cfg = VOConfig(
        feature_method=args.feature,
        tracking_mode=args.tracking,
        n_features=args.n_features,
    )

    vo = VisualOdometry(K, cfg)

    # --- load image source ---
    is_video = os.path.isfile(args.input) and args.input.lower().endswith(
        ('.mp4', '.avi', '.mov', '.mkv'))

    if is_video:
        cap   = cv2.VideoCapture(args.input)
        fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
        def frame_gen():
            idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                yield gray, idx / fps
                idx += 1
                if args.max_frames and idx >= args.max_frames:
                    break
            cap.release()
        source = frame_gen()
    else:
        files = load_images_from_dir(args.input)
        if not files:
            print(f'No images found in {args.input}')
            sys.exit(1)
        if args.max_frames:
            files = files[:args.max_frames]
        def frame_gen():
            for i, f in enumerate(files):
                img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    print(f'Warning: could not read {f}')
                    continue
                yield img, float(i)
        source = frame_gen()

    print(f'Running VO  [feature={args.feature}  tracking={args.tracking}]')
    t_start = time.time()
    vo_frames = []

    for img, ts in source:
        vof = vo.process(img, ts)
        vo_frames.append(vof)
        if vof.frame_id % 50 == 0:
            pos = vo.trajectory[-1][:3, 3] if vo.trajectory else np.zeros(3)
            print(f'  frame {vof.frame_id:5d}  '
                  f'inliers={vof.n_inliers:4d}  ratio={vof.inlier_ratio:.2f}  '
                  f'pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f})')

    elapsed = time.time() - t_start
    n = len(vo_frames)
    print(f'\nProcessed {n} frames in {elapsed:.1f}s  ({n/elapsed:.1f} fps)')

    # --- save trajectory ---
    traj = Trajectory.from_matrices(vo.trajectory)
    if args.save_traj:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_traj)), exist_ok=True)
        traj.save_tum(args.save_traj)
        print(f'Saved TUM trajectory → {args.save_traj}')
    if args.save_kitti:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_kitti)), exist_ok=True)
        traj.save_kitti(args.save_kitti)
        print(f'Saved KITTI trajectory → {args.save_kitti}')

    # --- summary stats ---
    mean_inliers = float(np.mean([f.n_inliers for f in vo_frames]))
    mean_ratio   = float(np.mean([f.inlier_ratio for f in vo_frames]))
    mean_ms      = float(np.mean([f.elapsed_ms  for f in vo_frames]))
    print(f'\nTracking summary:')
    print(f'  mean inliers   : {mean_inliers:.1f}')
    print(f'  mean ratio     : {mean_ratio:.3f}')
    print(f'  mean latency   : {mean_ms:.2f} ms/frame')
    print(f'  path length    : {traj.path_length():.3f} m')


if __name__ == '__main__':
    main()
