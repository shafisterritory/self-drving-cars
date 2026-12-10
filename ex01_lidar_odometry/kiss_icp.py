"""Basic implementation of KISS-ICP including voxel grid map representation and the double downsampling"""

import numpy as np
from voxel_grid import VoxelGrid
from pcd_utils import transform_point_cloud


def estimate_transform(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Given corresponding points P and Q, i.e., P[i, :] corresponds Q[i, :], this
    function returns a 4x4 transformation that aligns them, i.e., T @ P.T is close to Q."""

    assert P.shape[0] == Q.shape[0]
    T = np.eye(4)

    # 1) Center both point sets at their centroid.
    p_mean = P.mean(axis=0)
    q_mean = Q.mean(axis=0)
    Pc = P - p_mean
    Qc = Q - q_mean

    # 2) Cross-covariance matrix and its SVD.
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)

    # 3) Optimal rotation (Umeyama, without scaling): R = V @ U^T.
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        # Fix the reflection case so R is a proper rotation.
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T

    # 4) Translation: t = mean(Q) - R @ mean(P).
    t = q_mean - R @ p_mean

    T[:3, :3] = R
    T[:3, 3] = t
    return T


def get_correspondences(points: np.ndarray, local_map: VoxelGrid, max_distance: float) -> tuple[np.ndarray, np.ndarray]:
    """determine correspondences of a point cloud with the local map.
    returns a tuple (P, Q) of corresponding points, where P[i] corresponds to Q[i]."""

    P = []
    Q = []
    for point in points:
        neighbor = local_map.find_neighbor(point)
        if neighbor is None:
            continue
        # Only accept a match if it is close enough.
        if np.linalg.norm(neighbor - point[:3]) <= max_distance:
            P.append(point[:3])
            Q.append(neighbor)

    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.asarray(P), np.asarray(Q)


def double_downsampling(
    points: np.ndarray, first_voxel_size: float, second_voxel_size: float
) -> tuple[np.ndarray, np.ndarray]:
    """Given a point cloud generates a subsampled point cloud using a voxel grid and a further subsampled point cloud with a different voxel grid."""
    # Keep exactly one point per voxel -> use a grid with max_points = 1.
    grid_merge = VoxelGrid(first_voxel_size, 1)
    grid_merge.insert_points(points)
    P_merge = grid_merge.point_cloud()

    grid_star = VoxelGrid(second_voxel_size, 1)
    grid_star.insert_points(points)
    P_star = grid_star.point_cloud()

    return (P_merge, P_star)


class KissICP:
    def __init__(self, config: dict):
        self.max_icp_iterations = config["max_icp_iterations"]
        self.min_icp_change = config["min_icp_change"]
        self.voxel_size = config["voxel_size"]
        self.alpha = config["alpha"]
        self.beta = config["beta"]
        self.N_max = config["N_max"]
        self.map_radius = config["max_map_radius"]
        self.max_correspondance_distance = config["max_correspondence_distance"]

        self.last_increment = np.eye(4)  # last incremental pose from time t-1 to time t
        self.last_pose = np.eye(4)  # actual transformation in global coordinate frame at time t
        self.local_map = VoxelGrid(self.voxel_size, self.N_max)

    def register_frame(self, scan: np.ndarray):
        """register scan with local_map and integrate scan; returns the merged_scan"""
        # (1) Double downsampling: P_merge is added to the map, P_star is used for matching.
        P_merge, P_star = double_downsampling(
            scan[:, :3], self.voxel_size * self.alpha, self.voxel_size * self.beta
        )

        initial_guess = self.last_increment @ self.last_pose  # "constant velocity assumption."
        T_icp = np.eye(4)

        if not self.local_map.is_empty():
            # (2) ICP loop: repeatedly match keypoints to the map and refine the pose.
            for _ in range(self.max_icp_iterations):
                # Bring the keypoints into the world frame using the current estimate.
                current_guess = T_icp @ initial_guess
                P_world = transform_point_cloud(current_guess, P_star)

                P, Q = get_correspondences(P_world, self.local_map, self.max_correspondance_distance)
                if P.shape[0] < 3:
                    break

                dT = estimate_transform(P, Q)
                T_icp = dT @ T_icp

                # Stop once the incremental update is negligible.
                if np.linalg.norm(dT[:3, 3]) < self.min_icp_change:
                    break

        new_pose = T_icp @ initial_guess
        self.last_increment = new_pose @ np.linalg.inv(self.last_pose)
        self.last_pose = new_pose

        self.local_map.insert_points(transform_point_cloud(self.last_pose, P_merge))
        self.local_map.prune(self.last_pose[:3, 3], self.map_radius)

        return P_merge
