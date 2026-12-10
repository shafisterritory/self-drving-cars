import math
import numpy as np
from sdc_course.utils.utility import *


class PurePursuitLateralController:
    """
    PurePursuitLateralController implements lateral control using the pure pursuit controller.
    :L: Length of the vehicle
    :min_lookahead: Minimum lookahead distance
    :K_pp: Tuning parameter
    """

    def __init__(self, vehicle, L, min_lookahead, K_pp):
        self._vehicle = vehicle
        self._L = L
        self._min_lookahead = min_lookahead
        self._k_pp = K_pp

    def run_step(self, waypoints):
        return self._pure_pursuit_control(waypoints, self._vehicle.get_transform())

    def _get_goal_waypoint_index(self, vehicle, waypoints, lookahead_dist):
        for i in range(len(waypoints)):
            dist = compute_distance_to_waypoint(vehicle, waypoints[i])
            if dist >= lookahead_dist:
                return max(0, i)
        return len(waypoints) - 1

    def _get_steering_direction(self, v1, v2):
        """
        Note that Carla uses a left hand coordinate system, this is why a positive
        cross product requires a negative steering direction.
        :param v1: vector between vehicle and waypoint
        :param v2: vector in direction of vehicle
        :return: steering direction
        """
        cross_prod = v1[0] * v2[1] - v1[1] * v2[0]
        if cross_prod >= 0:
            return -1
        return 1

    def _pure_pursuit_control(self, waypoints, vehicle_transform):
        """
        :param waypoint: list of waypoints
        :param vehicle_transform: current transform of the vehicle
        :return: steering control
        """
        steering = 0.0

        vehicle_loc = vehicle_transform.location
        vehicle_yaw = np.deg2rad(vehicle_transform.rotation.yaw)

        # Lookahead distance scales with the current speed (K_pp is a time constant).
        velocity_ms = get_velocity_ms(self._vehicle)
        lookahead_dist = max(self._k_pp * velocity_ms, self._min_lookahead)

        # Find the goal point on the path that lies ~lookahead_dist ahead of the car.
        goal_idx = self._get_goal_waypoint_index(self._vehicle, waypoints, lookahead_dist)
        goal = np.array(waypoints[goal_idx][:2])

        veh_pos = np.array([vehicle_loc.x, vehicle_loc.y])
        v_vec = goal - veh_pos  # vector from the vehicle to the goal point
        v_norm = np.linalg.norm(v_vec)
        if v_norm < 1e-6:
            return steering

        heading = np.array([np.cos(vehicle_yaw), np.sin(vehicle_yaw)])

        # sin(alpha), where alpha is the angle between the heading and the goal
        # direction. The 2D cross product gives the signed lateral component.
        sin_alpha = (heading[0] * v_vec[1] - heading[1] * v_vec[0]) / v_norm

        # Pure-pursuit steering law: delta = atan2(2 L sin(alpha), Ld).
        steering = np.arctan2(2.0 * self._L * sin_alpha, lookahead_dist)
        return steering
