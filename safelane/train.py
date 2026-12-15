"""Train one PPO agent.   python -m safelane.train --reward safety --seed 0

TensorBoard logs go to runs/. Every reward uses the same traffic, network, settings and number of steps.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from safelane.rewards import REWARDS, SIGNALS
from safelane.vec_env import FastTraffic

ROOT = Path(__file__).resolve().parents[1]
STEPS, GAMMA = 3_000_000, 0.90


class LogSafety(BaseCallback):
    """Adds crash rate, speed and lane changes to TensorBoard."""

    def _on_step(self):
        for info in self.locals["infos"]:
            if "signals" in info:
                for name, total in zip(SIGNALS, info["signals"]):
                    self.logger.record_mean(f"driving/{name}", total / (info["episode"]["l"] if "speed" in name else 1))
        return True


def train(reward: str, seed: int, steps: int = STEPS, gamma: float = GAMMA) -> PPO:
    torch.set_num_threads(1)
    env = FastTraffic(64, reward, seed)
    model = PPO("MlpPolicy", env, learning_rate=3e-4, gamma=gamma, clip_range=0.2, n_steps=128, batch_size=256, n_epochs=10,
                ent_coef=0.01, policy_kwargs={"net_arch": [256, 256]}, seed=seed, device="cpu",
                tensorboard_log=str(ROOT / "runs"), verbose=0)
    return model.learn(steps, callback=LogSafety(), tb_log_name=f"{reward}_{seed}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reward", choices=REWARDS, default="safety")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--gamma", type=float, default=GAMMA)
    a = p.parse_args()
    model = train(a.reward, a.seed, a.steps, a.gamma)
    (ROOT / "models").mkdir(exist_ok=True)
    model.save(ROOT / "models" / f"{a.reward}_{a.seed}", exclude=["tensorboard_log"])
    print(f"{a.reward} seed {a.seed}: mean reward {np.mean([e['r'] for e in model.ep_info_buffer]):.1f}")


if __name__ == "__main__":
    main()
