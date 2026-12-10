# ex01 — LiDAR Odometry (KISS-ICP)

Register consecutive LiDAR scans to estimate the vehicle's pose over time,
following the "keep it small and simple" ICP pipeline.

## Files

| File | What it implements |
|------|--------------------|
| `voxel_grid.py` | Hashed voxel grid (dict-backed) — insertion, per-voxel point cap, radius pruning, nearest-neighbour lookup. |
| `kiss_icp.py` | Registration pipeline — SVD/Umeyama rigid transform, correspondence search, double downsampling, ICP loop, map update. |
| `params.yaml` | Tuned ICP parameters. |

## Key techniques

- **Point-to-point ICP** with a closed-form Umeyama/SVD solution and reflection correction.
- **Double downsampling** — a fine voxel grid (`P_merge`) for the map and a coarser one (`P_star`) for matching.
- **Constant-velocity motion model** as the ICP initial guess.
- **Local map** maintained as a voxel grid, pruned by radius.

## Run

```bash
python lidar_odometry.py <kitti04-directory>
```

Requires the KITTI sequence 04 scan data and the course `pcd_utils` / `visualizer` / `kitti_reader` helpers.
