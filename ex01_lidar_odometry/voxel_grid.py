import numpy as np


""" Hashed voxel grid implementation that uses a dictionary of voxels
  for fast and memory-efficient representation of a voxel grid."""


def make_tuple(P: np.ndarray):
    """returns for a Nx1 or 1xN numpy array a tuple, i.e., (P[0], P[1], P[2])"""
    return tuple([int(value) for value in P.flatten()])


class VoxelGrid:
    def __init__(self, voxel_size: float, max_points: int):
        self.voxel_size = voxel_size
        self.max_points = max_points
        self._voxels = {}  # -> {(i,j,k): [p1, ...]}

    def is_empty(self):
        return len(self._voxels.keys()) == 0

    def insert_points(self, points: np.ndarray):
        """Insert given points into hashed voxel structure."""
        for point in points:
            # Voxel index = floor(coordinate / voxel_size) along each axis.
            index = make_tuple(np.floor(point[:3] / self.voxel_size))
            if index not in self._voxels:
                self._voxels[index] = []
            # Only keep up to max_points per voxel (drop the rest).
            if len(self._voxels[index]) < self.max_points:
                self._voxels[index].append(point[:3].copy())

    def prune(self, center: np.ndarray, radius: float):
        """Remove all voxels that are not inside a sphere centered at center with the given radius."""
        center = np.asarray(center[:3], dtype=np.float64)
        to_remove = []
        for index in self._voxels.keys():
            # A voxel with index (i,j,k) has its center at (index + 0.5) * voxel_size.
            voxel_center = (np.asarray(index, dtype=np.float64) + 0.5) * self.voxel_size
            if np.linalg.norm(voxel_center - center) > radius:
                to_remove.append(index)
        for index in to_remove:
            del self._voxels[index]

    def find_neighbor(self, point: np.ndarray) -> np.ndarray | None:
        """Search for approximate nearest neighbor in voxel grid.

        returns coordinates of closest point in a voxel or None if no voxel exists containing the query point."""
        index = make_tuple(np.floor(point[:3] / self.voxel_size))
        voxel_points = self._voxels.get(index)
        if voxel_points is None or len(voxel_points) == 0:
            return None

        voxel_points = np.asarray(voxel_points)
        distances = np.linalg.norm(voxel_points - point[:3], axis=1)
        return voxel_points[np.argmin(distances)]

    def point_cloud(self) -> np.ndarray:
        """get all points inside all voxels as numpy array of dimension Nx3"""
        all_points = []
        for voxel_points in self._voxels.values():
            all_points.extend(voxel_points)

        return np.array(all_points).reshape(-1, 3)
