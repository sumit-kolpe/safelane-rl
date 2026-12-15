"""Hand-built situations with a known right answer."""

import numpy as np
import pytest

from safelane import sim
from safelane.drivers import rule_based
from safelane.rewards import REWARDS, RISKY, SIGNALS, TOO_CLOSE, UNNEEDED, signals


def road(*cars):
    """Each car is (x, lane, speed). The first one is the agent."""
    s = np.zeros((len(cars), sim.COLUMNS))
    for row, (x, lane, speed) in zip(s, cars):
        row[[sim.X, sim.Y, sim.SPEED, sim.TARGET_SPEED]] = x, lane * 4.0, speed, speed
        row[[sim.LANE, sim.TARGET_LANE, sim.DELTA]] = lane, lane, 4.0
    return s


def change(s, lane):
    after = s.copy()
    after[0, sim.TARGET_LANE] = lane
    return signals(s, after, False)


def test_overtaking_a_slow_car_is_needed_and_safe():
    sig = change(road((100, 1, 25), (130, 1, 18), (400, 0, 20)), 0)
    assert not sig[UNNEEDED] and not sig[RISKY]


def test_changing_lane_on_an_empty_road_is_unneeded():
    assert change(road((100, 1, 25), (400, 1, 18)), 0)[UNNEEDED]


@pytest.mark.parametrize("other", [(108, 0, 25), (92, 0, 25), (75, 0, 35)])
def test_small_gap_or_fast_car_behind_is_risky(other):
    assert change(road((100, 1, 25), (130, 1, 18), other), 0)[RISKY]


def test_tailgating_is_flagged():
    s = road((100, 1, 25), (112, 1, 25))
    assert signals(s, s, False)[TOO_CLOSE]
    s = road((100, 1, 25), (160, 1, 25))
    assert not signals(s, s, False)[TOO_CLOSE]


def test_only_the_speed_reward_ignores_a_crash():
    sig = np.zeros((1, len(SIGNALS)))
    sig[0, 1] = 25
    crash = sig.copy()
    crash[0, 0] = 1
    lane = np.zeros(1)
    assert REWARDS["speed"](crash, lane) == REWARDS["speed"](sig, lane)
    for name in ("default", "safety"):
        assert REWARDS[name](crash, lane) < REWARDS[name](sig, lane)


def test_rule_based_driver_overtakes_and_brakes():
    assert rule_based(road((100, 1, 25), (130, 1, 18), (400, 0, 20), (112, 2, 18)), None) == sim.LEFT
    assert rule_based(road((100, 1, 25), (120, 1, 15), (105, 0, 15), (105, 2, 15)), None) == sim.SLOWER


def test_agent_sees_gaps_and_closing_speed():
    obs = np.zeros(sim.OBSERVATION)
    sim.observe(road((100, 0, 30), (155, 0, 15), (80, 1, 30)), obs)
    own, right = obs[4 + 10:4 + 15], obs[4 + 15:4 + 20]
    np.testing.assert_allclose(own, [1, 0.5, 1, 1, 0])
    np.testing.assert_allclose(right, [1, 1, 0, 0.15, 0])
    assert obs[4:14].sum() == 0         # there are no lanes to the left of lane 0
