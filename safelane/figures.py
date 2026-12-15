"""Charts and a replay clip for the README.   python -m safelane.figures"""

import json

import matplotlib.pyplot as plt
import numpy as np

from safelane import config as C
from safelane import drivers, sim
from safelane.analyze import ROOT

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, REST = "#191919", "#666666", "#e6e6e6", "#c9ced6"
NAMES = {"rule_based": "Rule-based driver", "speed": "PPO, speed reward", "default": "PPO, simulator's default reward",
         "safety": "PPO, safety reward"}
FIG = ROOT / "reports" / "figures"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14, "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight",
})


def plot_comparison(r):
    """Success and crash rate per driver. Small dots are separately trained agents."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, metric, seeds, title in [(axes[0], "success", "by_training_seed", "Successful episodes (%)"),
                                     (axes[1], "crash", "crash_by_training_seed", "Episodes with a crash (%)")]:
        for i, (g, name) in enumerate(NAMES.items()):
            d = r["official"][g]
            value = 100 * d["mean"][metric]
            ax.barh(i, value, height=0.6, color=BLUE if g == "safety" else REST)
            dots = [100 * v for v in d[seeds].values()]
            if len(dots) > 1:
                ax.scatter(dots, [i] * len(dots), s=14, color=INK, zorder=3)
            ax.text(max(value, *dots, 0) + 2, i, f"{value:.0f}", va="center")
        ax.set_yticks(range(len(NAMES)), NAMES.values())
        ax.set_xlim(0, 112)
        ax.set_title(title)
        ax.tick_params(length=0)
        ax.grid(axis="x", color=GRID)
    axes[0].invert_yaxis()
    return fig


def plot_density(r):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for g, color in [("safety", BLUE), ("rule_based", ORANGE)]:
        d = r["density"][g]
        x = [float(k) for k in d]
        ax.plot(x, [100 * v["success"] for v in d.values()], color=color, lw=2, marker="o", label=NAMES[g])
    ax.axvspan(*C.DENSITY, color=GRID, alpha=0.6, lw=0, label="Densities seen in training")
    ax.set_title("Success in lighter and heavier traffic than in training")
    ax.set_xlabel("Traffic density (1.0 is highway-env's default)")
    ax.set_ylabel("Successful episodes (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="lower left")
    return fig


def draw(ax, s, t, speed):
    ax.clear()
    x0 = s[0, sim.X]
    ax.set_xlim(x0 - 45, x0 + 105)
    ax.set_ylim(C.LANES * C.LANE_WIDTH - 2, -2)
    for k in range(C.LANES + 1):
        y = k * C.LANE_WIDTH - 2
        ax.axhline(y, color=MUTED, lw=1.2 if k in (0, C.LANES) else 0.8, ls="-" if k in (0, C.LANES) else (0, (8, 8)))
    for j in range(len(s)):
        if abs(s[j, sim.X] - x0) < 120:
            ax.add_patch(plt.Rectangle((s[j, sim.X] - 2.5, s[j, sim.Y] - 1), 5, 2, color=BLUE if j == 0 else "#9aa3ad"))
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_title(f"{t:2.0f} s    {speed:.0f} m/s", fontsize=10, fontweight="normal", pad=4)
    for side in ax.spines.values():
        side.set_visible(False)


def replay(name: str, path, seed: int):
    """Save one episode as a GIF."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    driver, s, obs = drivers.load(name), sim.new_episode(np.random.default_rng(seed), 1.6), np.zeros(sim.OBSERVATION)
    frames = [s.copy()]
    for _ in range(C.DURATION):
        sim.observe(s, obs)
        if sim.advance(s, driver(s.copy(), obs)):
            break
        frames.append(s.copy())
    smooth = []                                  # four drawn frames per decision
    for a, b in zip(frames, frames[1:]):
        smooth += [a + (b - a) * q for q in (0, 0.25, 0.5, 0.75)]
    fig, ax = plt.subplots(figsize=(8, 1.7))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.03, top=0.82)
    FuncAnimation(fig, lambda k: draw(ax, smooth[k], k / 4, smooth[k][0, sim.SPEED]), frames=len(smooth)).save(
        path, writer=PillowWriter(fps=12), dpi=80)
    plt.close(fig)


def best_agent(r) -> str:
    seeds = r["official"]["safety"]["by_training_seed"]
    return sorted(seeds, key=seeds.get)[len(seeds) // 2]      # the middle agent, not the luckiest one


def main():
    plt.switch_backend("Agg")
    FIG.mkdir(parents=True, exist_ok=True)
    r = json.loads((ROOT / "reports" / "results.json").read_text())
    for name, fig in {"comparison": plot_comparison(r), "density": plot_density(r)}.items():
        fig.savefig(FIG / f"{name}.png")
        plt.close(fig)
    replay(best_agent(r), FIG / "replay.gif", C.VALIDATION_SEED + 7)


if __name__ == "__main__":
    main()
