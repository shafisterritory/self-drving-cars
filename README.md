# Self-Driving Cars — Coursework Portfolio

Selected implementations from the **Techniques for Self-Driving Cars** course
(University of Bonn). Each exercise targets a different layer of an autonomous
driving stack: LiDAR odometry, classic geometric + PID control in CARLA, and
model-predictive control with iterative LQR.

> **Author:** `al.shafi`

---

## Contents

| Exercise | Topic | Key files | Report |
|----------|-------|-----------|--------|
| ex01 | LiDAR odometry (KISS-ICP) | `ex01_lidar_odometry/` | `reports/ex01_odometry.pdf` |
| ex02 | PID + geometric lateral control | `ex02_geometric_control/` | `reports/ex02_pid_geometric_control.pdf` |
| ex03 | Model-predictive control (iLQR) | `ex03_mpc/` | `reports/ex03_mpc_control.pdf` |

---

## ex01 — LiDAR Odometry (KISS-ICP)

Register consecutive LiDAR scans of a moving vehicle to estimate its 6-DoF pose.
Based on the KISS-ICP ("keep it small and simple") pipeline.

Implemented in:

- **`voxel_grid.py`** — a hashed voxel grid backed by a dictionary of voxels for
  fast, memory-efficient nearest-neighbour lookup:
  - point insertion with a per-voxel point cap (`max_points`),
  - radius-based pruning of voxels outside a local window,
  - approximate nearest-neighbour search and full point-cloud extraction.

- **`kiss_icp.py`** — the registration pipeline:
  - `estimate_transform` — closed-form rigid alignment (Umeyama / SVD) with a
    reflection fix for proper rotations.
  - `get_correspondences` — nearest-neighbour matching with a max-distance
    threshold.
  - `double_downsampling` — two voxel grids: `P_merge` for the map and `P_star`
    for matching.
  - `KissICP.register_frame` — constant-velocity motion model, iterative ICP
    refinement, and local map update + pruning.

Evaluated on KITTI sequence 04.

---

## ex02 — PID + Geometric Lateral Control (CARLA)

Low-level control of a vehicle in the CARLA simulator. A decomposed controller
splits the problem into longitudinal and lateral parts.

Implemented in:

- **`pid.py`** — PID controllers for both axes:
  - longitudinal: velocity error → throttle/brake,
  - lateral: cross-track error → steering,
  - derivative term and an anti-windup integral via a bounded error buffer.

- **`purepursuit.py`** — pure-pursuit lateral controller with a speed-dependent
  lookahead distance and the classic `2 L sin(α) / L_d` steering law.

- **`stanley.py`** — Stanley lateral controller combining heading error with a
  speed-scaled cross-track error term (`atan2(k_cte · cte, v)`).

---

## ex03 — Model-Predictive Control (iLQR)

Receding-horizon MPC that solves a nonlinear optimal control problem at every
step via iterative LQR (iLQR, from the course `pyilqr` package).

Implemented in **`mpc.py`**:

- unicycle dynamics `[x, y, φ, v]` with controls `[dφ, dv]`,
- path tracking through a `PolylineTrackingCost` over the local trajectory plus
  a `SetpointTrackingCost` for the target velocity,
- warm-starting each solve with the previous optimal control sequence,
- conversion of the heading-rate command to a steering angle via the kinematic
  bicycle model, with steering-rate limiting for smooth actuation.

---

## Running

These are excerpts of the larger course repository and depend on its helper
packages. Full reproduction requires the original environment:

- Python ≥ 3.11 with `uv` (see course `README.md`),
- `sdc_course` (CARLA bridge, planners, utilities) and `pyilqr` (iLQR solver)
  workspace packages,
- a CARLA server for ex02/ex03, and the KITTI-04 scan data for ex01.

```bash
# ex01 — LiDAR odometry
python ex01_lidar_odometry/lidar_odometry.py <kitti04-directory>

# ex02/ex03 — control in CARLA
python ex02_geometric_control/main_control.py   # pid / pure-pursuit / stanley
python ex03_mpc/main_control.py                 # mpc (iLQR)
```

Controller behaviour is configured through each exercise's `params.yaml`.

---

## Reports

- `reports/ex01_odometry.pdf` — LiDAR odometry results and discussion.
- `reports/ex02_pid_geometric_control.pdf` — PID + geometric controller analysis.
- `reports/ex03_mpc_control.pdf` — MPC (iLQR) results and discussion.
