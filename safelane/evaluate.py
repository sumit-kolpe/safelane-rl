"""Drive many unseen episodes and record what happened.

    python -m safelane.evaluate safety_0 --episodes 500            # official highway-env (slow, used for results)
    python -m safelane.evaluate safety_0 --fast --split validation # compiled simulator (used while tuning)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from safelane import config as C
from safelane import drivers, sim
from safelane.rewards import SIGNALS, signals

ROOT = Path(__file__).resolve().parents[1]


def run_official(driver, seed: int, density=None) -> np.ndarray:
    from safelane.env import SafeLaneEnv, to_state
    env = SafeLaneEnv({"density_range": (density, density)} if density else None)
    env.reset(seed=seed)
    total, state, obs = np.zeros(len(SIGNALS) + 1), to_state(env), np.zeros(sim.OBSERVATION)
    done = False
    while not done:
        sim.observe(state, obs)
        _, _, crashed, over, _ = env.step(driver(state, obs))
        after = to_state(env)
        total[:-1] += signals(state, after, crashed)
        total[-1] += 1
        state, done = after, crashed or over
    return total


def run_fast(driver, seed: int, density=None) -> np.ndarray:
    state, obs = sim.new_episode(np.random.default_rng(seed), density), np.zeros(sim.OBSERVATION)
    total = np.zeros(len(SIGNALS) + 1)
    for _ in range(C.DURATION):
        sim.observe(state, obs)
        before = state.copy()
        crashed = sim.advance(state, driver(before, obs))
        total[:-1] += signals(before, state, crashed)
        total[-1] += 1
        if crashed:
            break
    return total


def evaluate(name: str, episodes: int, first_seed: int, fast: bool = False, density=None) -> pd.DataFrame:
    driver, run = drivers.load(name), run_fast if fast else run_official
    rows = [run(driver, first_seed + k, density) for k in range(episodes)]
    d = pd.DataFrame(rows, columns=[*SIGNALS, "seconds"])
    d[["speed", "traffic_speed"]] = d[["speed", "traffic_speed"]].div(d.seconds, axis=0)
    d["success"] = ((d.crash == 0) & (d.speed >= d.traffic_speed)).astype(int)
    d.insert(0, "driver", name)
    d.insert(1, "seed", range(first_seed, first_seed + episodes))
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("drivers", nargs="+")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--save", action="store_true", help="write reports/episodes_<driver>.csv")
    a = p.parse_args()
    start = C.TEST_SEED if a.split == "test" else C.VALIDATION_SEED
    for name in a.drivers:
        d = evaluate(name, a.episodes, start, a.fast)
        if a.save:
            d.round(3).to_csv(ROOT / "reports" / f"episodes_{name}.csv", index=False)
        print(name, d.drop(columns=["driver", "seed"]).mean().round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main()
