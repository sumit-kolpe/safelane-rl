# Tuning log

Every trial used validation seeds in the compiled simulator, 1,000 or 2,000 episodes each, and one training seed, so small differences are noise. Test seeds were not touched.

The rule-based driver scores 69% success and 5% crashes on the same validation episodes.

| Change | Steps | Success | Crashes |
|---|---:|---:|---:|
| Reward = speed / 30, discount 0.99, highway-env's default observation | 1.2M | 2% | 0.4% |
| Tighter observation ranges | 1.2M | 2% | 0.2% |
| Progress measured from 15 m/s | 1.2M | 4% | 0.6% |
| Discount 0.95 | 1.2M | 49% | 2.8% |
| Discount 0.90 | 1.2M | 55% | 4.3% |
| Discount 0.80 | 1.2M | 57% | 7.3% |
| Lane-by-lane view, discount 0.90 | 1.2M | 84% | 3.9% |
| Longer training | 3M | 92% | 6.4% |
| **Crash cost 20 and risky lane change cost 2 (final)** | 3M | 91% | 3.5% |

Two problems in the setup were fixed before these trials. Some episodes began 2 m behind another car, and the agent could not go slower than 15 m/s even when traffic did. No driver could avoid those crashes.
