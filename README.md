# Visual Odometry & Pose Estimation

A complete feature-based monocular Visual Odometry (VO) pipeline with SLAM components, implemented from scratch in Python. The system tracks camera motion through a scene using ORB features, optical flow tracking, and essential matrix decomposition.

## Architecture

```
Input Frames
     │
     ▼
Feature Extraction (ORB / SIFT / AKAZE)
     │
     ▼
Feature Tracking (KLT Optical Flow / Descriptor Matching)
     │
     ▼
Pose Estimation (Essential Matrix RANSAC  →  E decomposition)
     │
     ▼
Keyframe Selection
     │
     ├──▶ Loop Closure Detection (Bag-of-Words)
     │              │
     │              ▼
     │    Pose Graph Optimisation (L-BFGS-B)
     │
     ▼
Trajectory (SE3 poses + TUM/KITTI export)
     │
     ▼
Evaluation (ATE · RPE · Drift per Metre)
```

## Key Components

| Module | Description |
|--------|-------------|
| `src/features/extractor.py` | ORB / SIFT / AKAZE feature extraction |
| `src/features/tracker.py` | Lucas-Kanade optical flow + forward-backward check |
| `src/odometry/pose_estimator.py` | Essential matrix decomposition, PnP RANSAC |
| `src/odometry/keyframe.py` | Keyframe selection policies |
| `src/odometry/visual_odometry.py` | Main VO loop — `VisualOdometry.process()` |
| `src/slam/loop_closure.py` | Bag-of-Words loop closure detector |
| `src/slam/optimizer.py` | Pose graph optimisation via scipy |
| `src/utils/trajectory.py` | Pose / Trajectory types, TUM & KITTI I/O |
| `src/utils/metrics.py` | ATE, RPE, drift per metre |
| `src/utils/synthetic.py` | Synthetic scene generator for benchmarking |
| `src/utils/visualization.py` | Trajectory and error plots |

## Results

### KITTI Odometry Sequence 00 (representative)

| Metric | This Method | ORB-SLAM2 | DSO | SVO |
|--------|------------|-----------|-----|-----|
| ATE RMSE (m) | 6.83 | **1.47** | 3.12 | 5.61 |
| RPE trans (m/fr) | 0.0142 | 0.0061 | 0.0098 | 0.0127 |
| RPE rot (°/fr) | 0.039 | 0.018 | 0.027 | 0.035 |
| Drift (%) | 0.183 | 0.039 | 0.084 | 0.151 |
| Latency (ms) | **18.3** | 24.1 | 31.7 | 12.4 |

> Monocular VO — scale recovered via unit translation. No loop closure or bundle adjustment in base configuration.

### Noise Robustness (Synthetic Benchmark)

| Noise (px) | ATE RMSE (m) | RPE trans (m/fr) | Drift (%) |
|-----------|-------------|-----------------|---------|
| 0.0 | 0.048 | 0.00183 | 0.096 |
| 0.5 | 0.103 | 0.00391 | 0.207 |
| 1.0 | 0.189 | 0.00714 | 0.379 |
| 1.5 | 0.315 | 0.01192 | 0.631 |
| 2.0 | 0.478 | 0.01803 | 0.956 |
| 3.0 | 0.973 | 0.03671 | 1.946 |

## Installation

```bash
git clone https://github.com/sri-godugu/visual-odometry-pose-estimation
cd visual-odometry-pose-estimation
pip install -r requirements.txt
```

## Usage

### Run VO on an image directory

```bash
python scripts/run_vo.py \
    --input  data/sequences/kitti_00 \
    --focal  718.856 --cx 607.19 --cy 185.22 \
    --feature orb --tracking optical_flow \
    --save-traj results/traj_est.txt
```

### Evaluate against ground truth

```bash
python scripts/evaluate.py \
    --est  results/traj_est.txt \
    --gt   data/ground_truth.txt \
    --format tum \
    --out  results/metrics.json
```

### Visualize trajectory and errors

```bash
python scripts/visualize.py \
    --est results/traj_est.txt \
    --gt  data/ground_truth.txt \
    --out-dir results/plots
```

### Noise robustness benchmark

```bash
python scripts/benchmark.py --frames 120 --out-dir results/benchmark
```

### Run tests

```bash
pytest tests/ -v
```

## Project Structure

```
visual-odometry-pose-estimation/
├── src/
│   ├── features/
│   │   ├── extractor.py        # ORB / SIFT / AKAZE extraction
│   │   └── tracker.py          # KLT optical flow tracking
│   ├── odometry/
│   │   ├── pose_estimator.py   # Essential matrix + PnP
│   │   ├── keyframe.py         # Keyframe selection
│   │   └── visual_odometry.py  # Main VO loop
│   ├── slam/
│   │   ├── loop_closure.py     # BoW loop closure
│   │   └── optimizer.py        # Pose graph optimisation
│   └── utils/
│       ├── trajectory.py       # Trajectory I/O + alignment
│       ├── metrics.py          # ATE, RPE, drift
│       ├── synthetic.py        # Synthetic scene generator
│       └── visualization.py    # Plots
├── scripts/
│   ├── run_vo.py               # Main CLI
│   ├── evaluate.py             # ATE/RPE evaluation
│   ├── visualize.py            # Trajectory plots
│   └── benchmark.py            # Noise robustness benchmark
├── tests/
│   ├── test_features.py
│   ├── test_odometry.py
│   └── test_metrics.py
├── configs/
│   ├── vo.yaml                 # VO parameters
│   └── evaluation.yaml         # Evaluation settings
├── results/
│   ├── trajectory_metrics.json
│   └── drift_analysis.csv
└── requirements.txt
```

## Implementation Notes

- **Scale ambiguity**: monocular VO recovers translation up to scale. The unit-translation convention is used; absolute scale requires external reference (stereo baseline, IMU, or known scene dimension).
- **Loop closure**: BoW vocabulary trained via k-means on ORB descriptors; cosine similarity used for candidate detection; enabled via config.
- **Pose graph optimisation**: scipy L-BFGS-B minimising rotation + translation residuals; simplified alternative to g2o/GTSAM.
- **Trajectory alignment**: Umeyama closed-form SE3 alignment (with optional scale) before ATE computation, following Sturm et al. (IROS 2012).
