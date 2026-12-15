"""The official highway-env simulator with this project's traffic settings. Used for every final result."""

import numpy as np
from highway_env.envs.highway_env import HighwayEnvFast
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle

from safelane import config as C
from safelane import sim


class SafeLaneEnv(HighwayEnvFast):
    @classmethod
    def default_config(cls):
        cfg = super().default_config()
        cfg.update({
            "action": {"type": "DiscreteMetaAction", "target_speeds": C.TARGET_SPEEDS},
            "lanes_count": C.LANES, "vehicles_count": C.TRAFFIC, "duration": C.DURATION,
            "simulation_frequency": round(1 / C.DT), "density_range": C.DENSITY,
        })
        return cfg

    def _create_vehicles(self):
        """Like highway-env, but with a random density per episode and a wider range of traffic speeds."""
        rng = self.road.np_random
        density = rng.uniform(*self.config["density_range"])
        start = Vehicle.create_random(self.road, speed=25.0, spacing=self.config["ego_spacing"])
        agent = self.action_type.vehicle_class(self.road, start.position, start.heading, start.speed)
        self.controlled_vehicles = [agent]
        self.road.vehicles.append(agent)
        for k in range(self.config["vehicles_count"]):
            spacing = C.FIRST_GAP if k == 0 else 1 / density
            car = IDMVehicle.create_random(self.road, speed=rng.uniform(*C.TRAFFIC_SPEED), spacing=spacing)
            car.randomize_behavior()
            car.check_collisions = False
            self.road.vehicles.append(car)


def to_state(env: SafeLaneEnv) -> np.ndarray:
    """Read the official simulator into the array layout of `sim.py`."""
    s = np.zeros((len(env.road.vehicles), sim.COLUMNS))
    for row, v in zip(s, env.road.vehicles):
        row[:sim.TIMER] = (*v.position, v.heading, v.speed, v.target_speed, v.lane_index[2], v.target_lane_index[2])
        row[sim.TIMER], row[sim.DELTA] = getattr(v, "timer", 0.0), getattr(v, "DELTA", 4.0)
    return s
