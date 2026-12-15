"""Turn saved test episodes into results, and run the extra experiments on the compiled simulator.

    python -m safelane.analyze

Reads reports/episodes_*.csv (written by evaluate.py) and writes reports/results.json.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from safelane import config as C
from safelane import drivers, sim
from safelane.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["rule_based", "speed", "default", "safety"]
METRICS = ["success", "crash", "speed", "traffic_speed", "lane_change", "unneeded_change", "risky_change", "too_close", "jerk"]
SEEDS = range(3)


def group_interval(d: pd.DataFrame, metric: str, n_boot: int = 4000) -> list[float]:
    """95% interval that resamples traffic episodes. All agents of a group drive the same episodes."""
    table = d.pivot(index="seed", columns="driver", values=metric).mean(axis=1).to_numpy()
    idx = np.random.default_rng(0).integers(0, len(table), (n_boot, len(table)))
    return np.percentile(table[idx].mean(axis=1), [2.5, 97.5]).round(4).tolist()


def summarize(d: pd.DataFrame) -> dict:
    per_agent = d.groupby("driver")[METRICS].mean()
    return {"mean": per_agent.mean().round(4).to_dict(), "by_training_seed": per_agent.success.round(4).to_dict(),
            "crash_by_training_seed": per_agent.crash.round(4).to_dict(),
            "success_interval": group_interval(d, "success"), "crash_interval": group_interval(d, "crash")}


def difference(a: pd.DataFrame, b: pd.DataFrame, metric: str, n_boot: int = 4000) -> list[float]:
    """Mean of a minus b on the same traffic episodes, with a 95% interval."""
    x, y = (d.pivot(index="seed", columns="driver", values=metric).mean(axis=1) for d in (a, b))
    diff = (x - y).to_numpy()
    idx = np.random.default_rng(0).integers(0, len(diff), (n_boot, len(diff)))
    return [round(float(v), 4) for v in (diff.mean(), *np.percentile(diff[idx].mean(axis=1), [2.5, 97.5]))]


def crash_cause(name: str, episodes: int, first_seed: int) -> dict:
    """Replay crashes and sort them by what happened in the last 3 seconds."""
    driver, causes = drivers.load(name), Counter()
    obs = np.zeros(sim.OBSERVATION)
    for k in range(episodes):
        s, past = sim.new_episode(np.random.default_rng(first_seed + k)), []
        for _ in range(C.DURATION):
            sim.observe(s, obs)
            past = [*past[-2:], s.copy()]
            if sim.advance(s, driver(past[-1], obs)):
                hit = 1 + int(np.argmin(np.hypot(s[1:, sim.X] - s[0, sim.X], (s[1:, sim.Y] - s[0, sim.Y]) * 2.5)))
                targets = [p[0, sim.TARGET_LANE] for p in past] + [s[0, sim.TARGET_LANE]]
                other = [p[hit, sim.TARGET_LANE] for p in past] + [s[hit, sim.TARGET_LANE]]
                if len(set(targets)) > 1:
                    causes["agent was changing lane"] += 1
                elif len(set(other)) > 1:
                    causes["another car cut in"] += 1
                else:
                    causes["ran into the car ahead"] += 1
                break
    return dict(causes)


def main():
    read = lambda n: pd.read_csv(ROOT / "reports" / f"episodes_{n}.csv")  # noqa: E731
    data = {g: pd.concat([read(n) for n in ([g] if g == "rule_based" else [f"{g}_{s}" for s in SEEDS])]) for g in GROUPS}
    out = {"episodes_per_agent": len(data["rule_based"]), "official": {g: summarize(d) for g, d in data.items()}}
    out["safety_minus"] = {g: {m: difference(data["safety"], data[g], m) for m in ("success", "crash", "speed")}
                           for g in GROUPS if g != "safety"}

    print("compiled simulator: same agents, ablations, traffic density, crash causes")
    fast = {}
    for g in ["rule_based", *GROUPS[1:], "safety_no_spacing", "safety_no_lane_rules"]:
        names = [g] if g == "rule_based" else [f"{g}_{s}" for s in SEEDS]
        fast[g] = summarize(pd.concat([evaluate(n, 2000, C.TEST_SEED, fast=True) for n in names]))
    out["compiled"] = fast
    out["density"] = {g: {str(rho): {m: round(float(v), 4) for m, v in pd.concat(
        [evaluate(n, 1000, C.TEST_SEED, fast=True, density=rho) for n in names])[["success", "crash"]].mean().items()}
        for rho in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)}
        for g, names in {"rule_based": ["rule_based"], "safety": [f"safety_{s}" for s in SEEDS]}.items()}
    causes = Counter()
    for s in SEEDS:
        causes.update(crash_cause(f"safety_{s}", 3000, C.TEST_SEED))
    out["crash_causes"] = dict(causes)
    (ROOT / "reports" / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
