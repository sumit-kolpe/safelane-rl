"""The compiled simulator must move every car exactly like highway-env."""

import numpy as np
import pytest

from safelane import config as C
from safelane import sim
from safelane.env import SafeLaneEnv, to_state


@pytest.mark.parametrize("seed", range(12))
def test_matches_highway_env_step_by_step(seed):
    env = SafeLaneEnv()
    env.reset(seed=seed)
    state = to_state(env)
    rng = np.random.default_rng(seed)
    for _ in range(C.DURATION):
        action = int(rng.choice(5, p=[0.15, 0.3, 0.15, 0.3, 0.1]))
        _, _, crashed, _, _ = env.step(action)
        assert sim.advance(state, action) == crashed
        if crashed:
            break
        official = to_state(env)
        np.testing.assert_allclose(state[:, :sim.TIMER], official[:, :sim.TIMER], atol=1e-6)
        np.testing.assert_allclose(state[1:, sim.TIMER], official[1:, sim.TIMER], atol=1e-6)
