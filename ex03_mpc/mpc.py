from typing import Union
import math
import numpy as np
import carla

from pyilqr.costs import CompositeCost, QuadraticCost
from pyilqr.example_costs import SetpointTrackingCost, PolylineTrackingCost, Polyline
from pyilqr.example_dynamics import UnicycleDynamics
from pyilqr.ocp import OptimalControlProblem
from pyilqr.ilqr import ILQRSolver
from pyilqr.strategies import AbstractStrategy, OpenLoopStrategy, FunctionStrategy

from sdc_course.utils.car import Car
from sdc_course.utils.utility import *
from sdc_course.control.controller import AbstractController


class ModelPredictiveController(AbstractController):
    """
    Receding horizon controller using an iterative LQR solver. At each iteration, the nonlinear optimal control problem is solved with local linear-quadratic approximations.
    """

    def __init__(self, vehicle: Car, params):
        """
        Constructor method.
        :param vehicle: actor to apply to local planner logic onto
        :param params: All the controller related parameters
        """
        super().__init__(vehicle, params)
        self.dynamics = UnicycleDynamics(self.dt)
        self.prediction_horizon = 20
        self._initial_strategy = None
        self.reset_initial_strategy(self._initial_strategy)
        self.Q = np.diag(params["control"]["mpc"]["Q"])
        self.R = np.diag(params["control"]["mpc"]["R"])

    def reset_initial_strategy(self, initial_strategy: Union[AbstractStrategy, None]):
        if initial_strategy is None:
            initial_strategy = FunctionStrategy(lambda x, t: np.zeros(self.dynamics.dims[1]))
        object.__setattr__(self, "_initial_strategy", initial_strategy)

    def compute_steering_and_acceleration(self, target_velocity_ms, waypoints):
        """
        Computes steering and acceleration
        :param target_velocity_ms: desired vehicle velocity in m/s
        :param waypoints: local trajectory waypoints
        :return: control command for the vehicle.
        """
        steering = 0.0
        acceleration = 0.0
        #######################################################################
        ################## TODO: IMPLEMENT MPC CONTROL HERE ###################
        #######################################################################
        # Current state of the vehicle in the unicycle model layout [px, py, phi, v].
        transform = self._vehicle.get_transform()
        velocity = self._vehicle.get_velocity()
        x0 = np.array(
            [
                transform.location.x,
                transform.location.y,
                np.deg2rad(transform.rotation.yaw),
                math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2),
            ]
        )

        # Reference trajectory as a polyline in the x-y plane.
        reference_points = np.array(waypoints)[:, :2]
        polyline = Polyline(reference_points)

        # Cost model:
        #   - track the reference path laterally (x-y position),
        #   - track the desired velocity (last state component).
        state_cost = CompositeCost(
            [
                PolylineTrackingCost(polyline, weight=self.Q[0, 0]),
                SetpointTrackingCost(
                    np.diag([0.0, 0.0, 0.0, self.Q[3, 3]]),
                    np.array([0.0, 0.0, 0.0, target_velocity_ms]),
                ),
            ]
        )
        input_cost = QuadraticCost(self.R, np.zeros(self.dynamics.dims[1]))

        # Optimal control problem and iLQR solver.
        ocp = OptimalControlProblem(
            self.dynamics, state_cost, input_cost, self.prediction_horizon
        )
        solver = ILQRSolver(ocp)

        # Solve and warm-start the next solve with the current solution.
        _, us, _ = solver.solve(x0, self._initial_strategy)
        self.reset_initial_strategy(OpenLoopStrategy(us))

        # First control input of the optimal trajectory: [dphi, dv].
        dphi = us[0, 0]
        acceleration = us[0, 1]

        # Map the heading rate dphi of the unicycle model back to a steering
        # angle using the kinematic bicycle relation dphi = v * tan(delta) / L.
        steering = math.atan(dphi * self.L / max(x0[3], 0.1))

        # Limit the steering rate so the car does not turn too aggressively.
        # The unicycle model reacts to a steering command instantly, whereas the
        # real vehicle has actuation dynamics; capping the change per step keeps
        # the commands smooth and avoids overshoot / oscillations.
        max_steering_delta = 0.1
        steering = np.clip(
            steering,
            self.past_steering - max_steering_delta,
            self.past_steering + max_steering_delta,
        )

        return steering, acceleration
