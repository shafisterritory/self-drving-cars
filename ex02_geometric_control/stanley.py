import math
import numpy as np
from sdc_course.utils.utility import *


class StanleyLateralController:
    """
    StanleyLateralController implements lateral control using the stanley controller.
    """

    def __init__(self, vehicle, K_cte):
        self._vehicle = vehicle
        self._k_cte = K_cte

    def run_step(self, waypoints):
        return self._stanley_control(waypoints, self._vehicle.get_transform())

    def _get_heading_error(self, waypoints, ind_nearest, vehicle_yaw):
        waypoint_delta_x = waypoints[ind_nearest + 1][0] - waypoints[ind_nearest][0]
        waypoint_delta_y = waypoints[ind_nearest + 1][1] - waypoints[ind_nearest][1]
        waypoint_heading = np.arctan2(waypoint_delta_y, waypoint_delta_x)
        heading_error = ((waypoint_heading - vehicle_yaw) + np.pi) % (2 * np.pi) - np.pi
        return heading_error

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

    def _stanley_control(self, waypoints, vehicle_transform):
        """
        :param waypoint: list of waypoints
        :param vehicle_transform: current transform of the vehicle
        :return: steering control
        """
        steering = 0.0

        vehicle_loc = vehicle_transform.location
        vehicle_yaw = np.deg2rad(vehicle_transform.rotation.yaw)
        velocity_ms = get_velocity_ms(self._vehicle)

        # Nearest point on the path (the front axle is the reference for Stanley).
        _, ind_nearest = get_nearest_waypoint(self._vehicle, waypoints)
        ind_nearest = min(ind_nearest, len(waypoints) - 2)

        # Heading error: difference between the path heading and the vehicle heading.
        heading_error = self._get_heading_error(waypoints, ind_nearest, vehicle_yaw)

        # Cross-track error: signed perpendicular distance to the path segment.
        p0 = np.array(waypoints[ind_nearest][:2])
        p1 = np.array(waypoints[ind_nearest + 1][:2])
        seg = p1 - p0
        seg_norm = np.linalg.norm(seg)
        veh_pos = np.array([vehicle_loc.x, vehicle_loc.y])

        if seg_norm < 1e-6:
            cte = 0.0
        else:
            d = veh_pos - p0
            # Signed 2D cross product divided by the segment length gives the
            # perpendicular distance. The minus sign makes cte positive when the
            # vehicle is to the left of the path (so the term steers back right).
            cte = -(seg[0] * d[1] - seg[1] * d[0]) / seg_norm

        # Stanley control law: delta = heading_error + atan2(k_cte * cte, v).
        steering = heading_error + np.arctan2(self._k_cte * cte, velocity_ms)
        return steering
