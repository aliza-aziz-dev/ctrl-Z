"""Purana stub banam naya system ka graph: python -m sim.plots
Numbers `python -m sim.benchmark 100` se (seeds 1-100, 3 agents)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = ("easy", "medium", "hard")
DATA = {   # title: (baseline, final)
    "Objects found (%)": ((98.8, 99.0, 94.7), (100.0, 100.0, 99.7)),
    "Steps (lower is better)": ((34, 50, 127), (23, 31, 72)),
    "Maps fully solved (%)": ((95.0, 95.0, 74.0), (100.0, 100.0, 98.0)),
}

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (title, (old, new)) in zip(axes, DATA.items()):
    for offset, values, name, color in ((-0.2, old, "starter baseline", "silver"),
                                        (0.2, new, "final", "tab:blue")):
        bars = ax.bar([i + offset for i in range(3)], values, 0.4, label=name, color=color)
        ax.bar_label(bars, fmt="%g", fontsize=8)
    ax.set_title(title)
    ax.set_xticks(range(3), LEVELS)
    ax.margins(y=0.15)
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig("docs/comparison.png", dpi=150)
