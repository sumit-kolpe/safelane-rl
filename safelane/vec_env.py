"""Many compiled simulators side by side, in the form Stable-Baselines3 expects."""

import gymnasium as gym
import numpy as np
from numba import njit
from stable_baselines3.common.vec_env import VecEnv

from safelane import config as C
from safelane import sim
from safelane.rewards import CRASH, REWARDS, SIGNALS, signals


@njit
def step_all(states, actions, obs, sig):
    for k in range(len(states)):
        before = states[k].copy()
        crashed = sim.advance(states[k], actions[k])
        sig[k] = signals(before, states[k], crashed)
        sim.observe(states[k], obs[k])


class FastTraffic(VecEnv):
    def __init__(self, n: int, reward: str, seed: int):
        low = np.full(sim.OBSERVATION, -4.0, np.float32)
        super().__init__(n, gym.spaces.Box(low, -low), gym.spaces.Discrete(5))
        self.rng, self.reward = np.random.default_rng(seed), REWARDS[reward]
        self.states = np.stack([sim.new_episode(self.rng) for _ in range(n)])
        self.clock, self.total = np.zeros(n, int), np.zeros(n)
        self.sums, self.obs = np.zeros((n, len(SIGNALS))), np.zeros((n, sim.OBSERVATION))

    def reset(self):
        for k in range(self.num_envs):
            self._restart(k)
        return self.obs.astype(np.float32)

    def _restart(self, k):
        self.states[k] = sim.new_episode(self.rng)
        self.clock[k], self.total[k], self.sums[k] = 0, 0, 0
        sim.observe(self.states[k], self.obs[k])

    def step_async(self, actions):
        self.actions = np.asarray(actions, np.int64)

    def step_wait(self):
        sig = np.zeros_like(self.sums)
        step_all(self.states, self.actions, self.obs, sig)
        reward = self.reward(sig, self.states[:, 0, sim.LANE])
        self.clock += 1
        self.total += reward
        self.sums += sig
        crashed = sig[:, CRASH] > 0
        done = crashed | (self.clock >= C.DURATION)
        infos = [{} for _ in range(self.num_envs)]
        for k in np.flatnonzero(done):
            infos[k] = {"terminal_observation": self.obs[k].astype(np.float32), "TimeLimit.truncated": not crashed[k],
                        "episode": {"r": self.total[k], "l": int(self.clock[k]), "t": 0.0}, "signals": self.sums[k].copy()}
            self._restart(k)
        return self.obs.astype(np.float32), reward.astype(np.float32), done, infos

    # the rest of the interface is not needed for training
    def close(self): pass
    def get_attr(self, name, indices=None): return [getattr(self, name, None)] * self.num_envs
    def set_attr(self, name, value, indices=None): raise NotImplementedError
    def env_method(self, name, *args, indices=None, **kwargs): raise NotImplementedError
    def env_is_wrapped(self, wrapper_class, indices=None): return [False] * self.num_envs
