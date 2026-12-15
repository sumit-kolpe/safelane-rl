"""Anything that can drive: trained agents and two hand-written comparisons."""

from pathlib import Path

import numpy as np

from safelane import sim
from safelane.rewards import gap_and_time, lane_is_risky

ROOT = Path(__file__).resolve().parents[1]


def keep_lane(state, obs):
    """Never changes anything."""
    return sim.IDLE


def rule_based(state, obs):
    """Overtake when blocked and the next lane is clearly better, otherwise keep a two-second gap."""
    lane = int(state[0, sim.TARGET_LANE])

    def room(k):
        front, _ = sim.neighbours(state, 0, k)
        return gap_and_time(state, 0, front) if front >= 0 else (np.inf, np.inf)

    gap, time = room(lane)
    if gap < 50 and lane == state[0, sim.LANE]:
        options = [(room(k)[0], k) for k in (lane - 1, lane + 1) if 0 <= k < sim.LANES and not lane_is_risky(state, k)]
        if options and max(options)[0] > gap + 15:
            return sim.LEFT if max(options)[1] < lane else sim.RIGHT
    headway = gap / max(state[0, sim.SPEED], 1.0)
    if headway < 1.2 or time < 4:
        return sim.SLOWER
    return sim.FASTER if headway > 2 else sim.IDLE


def load(name: str):
    """'rule_based', 'keep_lane' or the name of a saved agent such as 'safety_0'."""
    if name in ("rule_based", "keep_lane"):
        return {"rule_based": rule_based, "keep_lane": keep_lane}[name]
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    model = PPO.load(ROOT / "models" / name, device="cpu")
    return lambda state, obs: int(model.predict(obs.astype(np.float32), deterministic=True)[0])
