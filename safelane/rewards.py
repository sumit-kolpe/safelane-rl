"""What happened during one decision, and how each reward scores it.

Metrics and rewards read the same signals, but the metrics never depend on which reward was used.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from safelane import sim

CRASH, SPEED, LANE_CHANGE, UNNEEDED, RISKY, TOO_CLOSE, JERK, TRAFFIC = range(8)
SIGNALS = ["crash", "speed", "lane_change", "unneeded_change", "risky_change", "too_close", "jerk", "traffic_speed"]


@njit
def gap_and_time(s, i, j):
    """Bumper-to-bumper gap from car i to car j ahead, and seconds until they would meet."""
    gap = s[j, sim.X] - s[i, sim.X] - sim.LENGTH
    closing = s[i, sim.SPEED] - s[j, sim.SPEED]
    return gap, gap / closing if closing > 0 else np.inf


@njit
def lane_is_risky(s, lane):
    """Less than 5 m or 3 seconds to a car ahead or behind in the lane the agent wants to enter."""
    front, rear = sim.neighbours(s, 0, lane)
    for i, j in ((0, front), (rear, 0)):
        if i >= 0 and j >= 0:
            gap, time = gap_and_time(s, i, j)
            if gap < 5.0 or time < 3.0:
                return True
    return False


@njit
def signals(before, after, crashed):
    out = np.zeros(8)
    out[CRASH] = crashed
    out[SPEED] = after[0, sim.SPEED] * np.cos(after[0, sim.HEADING])
    if after[0, sim.TARGET_LANE] != before[0, sim.TARGET_LANE]:
        out[LANE_CHANGE] = 1.0
        front, _ = sim.neighbours(before, 0, int(before[0, sim.LANE]))
        # nobody within 50 m ahead, so there was nothing to overtake
        out[UNNEEDED] = front < 0 or gap_and_time(before, 0, front)[0] > 50.0
        out[RISKY] = lane_is_risky(before, int(after[0, sim.TARGET_LANE]))
    front, _ = sim.neighbours(after, 0, int(after[0, sim.LANE]))
    if front >= 0:
        gap, time = gap_and_time(after, 0, front)
        out[TOO_CLOSE] = gap < 0.7 * after[0, sim.SPEED] or time < 2.0
    out[JERK] = abs(after[0, sim.SPEED] - before[0, sim.SPEED]) / 5.0      # 1.0 is one full speed step
    out[TRAFFIC] = after[1:, sim.SPEED].mean()
    return out


@dataclass(frozen=True)
class DefaultReward:
    """highway-env's own default reward: go fast, prefer the right lane, do not crash. Scaled to [0, 1]."""

    def __call__(self, sig: np.ndarray, lane: np.ndarray) -> np.ndarray:
        fast = np.clip((sig[:, SPEED] - 20) / 10, 0, 1)
        return (0.4 * fast + 0.1 * lane / (sim.LANES - 1) - sig[:, CRASH] + 1) / 1.5


def progress(sig: np.ndarray) -> np.ndarray:
    """0 at 15 m/s, about the pace of a slow lane, and 1 at 30 m/s.

    With plain speed / 30, crawling behind traffic for 40 seconds already earned most of the points and
    agents stopped trying to overtake.
    """
    return (sig[:, SPEED] - 15) / 15


@dataclass(frozen=True)
class SpeedReward:
    """Forward progress only. A crash costs nothing beyond ending the episode."""

    def __call__(self, sig: np.ndarray, lane: np.ndarray) -> np.ndarray:
        return progress(sig)


@dataclass(frozen=True)
class SafetyReward:
    """Progress plus a price for each unsafe, pointless or uncomfortable action."""

    progress: float = 1.0
    crash: float = 20.0
    too_close: float = 0.5
    risky_change: float = 2.0
    unneeded_change: float = 0.3
    jerk: float = 0.1

    def __call__(self, sig: np.ndarray, lane: np.ndarray) -> np.ndarray:
        return (self.progress * progress(sig) - self.crash * sig[:, CRASH] - self.too_close * sig[:, TOO_CLOSE]
                - self.risky_change * sig[:, RISKY] - self.unneeded_change * sig[:, UNNEEDED] - self.jerk * sig[:, JERK])


REWARDS = {
    "speed": SpeedReward(),
    "default": DefaultReward(),
    "safety": SafetyReward(),
    # the safety reward with one part removed, to see what each part does
    "safety_no_spacing": SafetyReward(too_close=0),
    "safety_no_lane_rules": SafetyReward(risky_change=0, unneeded_change=0),
}

