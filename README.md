# SafeLane

[![CI](https://github.com/sumit-kolpe/safelane-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/sumit-kolpe/safelane-rl/actions/workflows/ci.yml)

SafeLane trains reinforcement learning agents to drive on a busy four-lane highway, and asks how the reward changes the way they drive. The agents use PPO in the [highway-env](https://github.com/Farama-Foundation/HighwayEnv) simulator.

![A trained agent in traffic](reports/figures/replay.gif)

## Results

Each driver was tested on the same 500 unseen episodes in highway-env. An episode succeeds when the agent does not crash and is at least as fast as the traffic around it. PPO rows average three separately trained agents.

| Driver | Success | Crashes | Average speed |
|---|---:|---:|---:|
| Rule-based driver | 70% | 4.4% | 19.6 m/s |
| PPO, speed reward | 32% | 67.6% | 28.1 m/s |
| PPO, highway-env's default reward | 52% | 8.7% | 19.9 m/s |
| **PPO, safety reward** | **89%** | **4.0%** | **21.4 m/s** |

![Success and crash rate by driver](reports/figures/comparison.png)

- **The reward decides how it drives.** Rewarding speed alone gives an agent that crashes in two of three episodes. Adding a price for crashes, tailgating, risky lane changes and harsh braking brings that to 4%.
- **It beats hand-written rules on progress, not on safety.** Success is 18 points higher (95% interval 15 to 22). The crash rates of 4.0% and 4.4% are too close to call.
- **It holds up in heavy traffic.** At 2.5 times the default density it succeeds in 78% of episodes, against 39% for the rules. In light traffic the rules are just as good and crash less.

![Success by traffic density](reports/figures/density.png)

## What each part of the safety reward does

I removed one part at a time and trained three agents for each version. These rows use 2,000 episodes per agent in the compiled simulator.

| Safety reward | Success | Crashes | Tailgating (s per episode) | Risky lane changes per episode |
|---|---:|---:|---:|---:|
| Full | 91% | 3.3% | 1.7 | 0.3 |
| Without the spacing cost | 93% | 5.5% | 19.4 | 0.6 |
| Without the lane change costs | 92% | 5.7% | 3.1 | 1.9 |

Dropping either part raises the success score slightly and also raises crashes by more than half. The success score alone would have picked the less safe agent.

## Where it still fails

I replayed 305 crashes of the safety agents. In 87% the agent was changing lanes in the last 3 seconds. In the other 13% it ran into the car ahead. Lane changes are the thing to improve next, for example with a check that blocks a change into a small gap.

## What made training work

The first agents learned to crawl behind traffic, with 2% success. Three changes fixed that.

1. **A shorter planning horizon.** Lowering the discount from 0.99 to 0.90 took success from 4% to 55%.
2. **A driver's view.** The default input is a list of nearby cars. Replacing it with the gap and closing speed ahead and behind in each lane took success from 55% to 84%.
3. **More training.** Going from 1.2 to 3 million steps took it to about 91%.

These are single trials on validation episodes. [`reports/tuning.md`](reports/tuning.md) has the full log.

## A faster simulator

highway-env runs about 35 decisions per second with 30 cars, so one agent would need a day of training. `safelane/sim.py` does the same physics in compiled code, and an agent trains in about 10 minutes on one CPU core. A test drives both simulators side by side and checks that every car matches to within a millionth of a metre. The main results are measured in the original simulator.

## How it works

```mermaid
flowchart LR
    A[Compiled traffic<br/>64 in parallel] --> B[PPO agent]
    R[Reward] --> B
    B --> C[500 unseen episodes<br/>in highway-env]
    C --> D[Safety metrics]
    D --> E[Crash replay<br/>and causes]
```

| Path | Contents |
|---|---|
| `safelane/sim.py` | Compiled copy of the traffic physics and the agent's view |
| `safelane/env.py` | The same traffic in highway-env |
| `safelane/rewards.py` | Safety signals and every reward |
| `safelane/train.py` | PPO training with TensorBoard logs |
| `safelane/drivers.py` | Rule-based driver and saved agents |
| `safelane/evaluate.py` | Test episodes |
| `safelane/analyze.py` | Intervals, ablations, density test and crash causes |
| `models/` | All 15 trained agents |
| `reports/` | Per-episode results, tuning log and figures |

## Run it

Python 3.11 or newer.

```bash
git clone https://github.com/sumit-kolpe/safelane-rl.git
cd safelane-rl
pip install -r requirements.txt

pytest
python -m safelane.evaluate safety_0 rule_based --fast --episodes 500   # seconds
python -m safelane.evaluate safety_0 --episodes 500                     # highway-env, about 10 minutes
python -m safelane.train --reward safety --seed 0                       # about 10 minutes
tensorboard --logdir runs
```

## Limits

- This is a simulator with simple traffic. A 4% crash rate over 40 seconds is far from acceptable on a real road.
- The agent decides once per second and sees exact positions and speeds. Real sensors are noisy.
- Other drivers follow fixed rules and always react sensibly.
- Three training seeds per reward show some of the variation between runs, not all of it. The default reward ranged from 33% to 65%.
- The rule-based driver was written for this project. A better-tuned one could close part of the gap.

## Author

Sumit Kolpe, MS in Data Science and AI, University of Pennsylvania
