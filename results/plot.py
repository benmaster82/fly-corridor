"""The figure in the README, from the runs in this folder:  python results/plot.py     (needs pandas and matplotlib)"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FOCUS, PLAIN, NONE = "#C2410C", "#6B7280", "#222222"
ROWS = [("none", "planner alone"), ("flyvis", "connectome + looming circuit"), ("hrc", "classic detector + looming circuit"),
        ("change", "plain motion sensor"), ("flyvis-lc4", "connectome + circuit with LC4"),
        ("hrc-lc4", "classic detector + circuit with LC4"), ("flyvis-net", "connectome + trained readout"),
        ("hrc-net", "classic detector + trained readout")]


def mean_ci(values, n=20_000):
    """Mean and 95% bootstrap interval over corridors."""
    v = np.asarray(values, float)
    means = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(1)
    return v.mean(), *np.percentile(means, [2.5, 97.5])


def read(name):
    return pd.read_csv(HERE / name, keep_default_na=False, na_values={"latency": [""]})


plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11, "axes.titlelocation": "left",
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, (left, *right) = plt.subplots(1, 3, figsize=(8.8, 4.3), width_ratios=[1.75, 1, 1], layout="constrained")

runs = read("reflexes-all.csv").groupby(["reflex", "seed"]).collisions.mean().unstack(0)      # the two delays averaged
for y, (name, _) in zip(range(len(ROWS))[::-1], ROWS):
    mean, low, high = mean_ci(runs[name])
    trained = name.endswith("-net")
    colour = FOCUS if trained else NONE if name == "none" else PLAIN
    left.plot([low, high], [y, y], color=colour, lw=2.2 if trained else 1.4)
    left.plot(mean, y, "D" if trained else "s" if name == "none" else "o", color=colour, ms=7 if trained else 6)
left.set_yticks(range(len(ROWS))[::-1], [label for _, label in ROWS])
left.set(xlim=(0, 5), ylim=(-0.6, 7.6), xlabel="collisions per run", title="Simulated planner")
left.grid(axis="x", color="#E5E7EB", lw=0.7)
left.set_axisbelow(True)

for ax, file, planner, title in zip(right, ("d1-flyvis-net-10.csv", "lfm3-flyvis-net-10.csv"), ("d1", "chat"),
                                    ("d1-2B sees", "LFM3-1.7B plans")):
    real = read(file)
    pairs = real[real.latency == planner].pivot(index="seed", columns="reflex", values="collisions")[["", "flyvis-net"]]
    for i, pair in enumerate(pairs.to_numpy()):
        ax.plot([0, 1], pair + (i - 4.5) * 0.03, color="#9CA3AF", lw=1, marker="o", ms=3)      # shifted to tell them apart
    before, after = pairs.mean()
    ax.plot([0, 1], [before, after], color=FOCUS, lw=2.6, marker="D", ms=7)
    ax.text(-0.13, before, f"{before:.1f}", ha="right", va="center", color=FOCUS)
    ax.text(1.13, after, f"{after:.1f}", ha="left", va="center", color=FOCUS)
    gain = "{:.1f} [{:.1f}, {:.1f}]".format(*mean_ci(pairs["flyvis-net"] - pairs[""])).replace("-", "\u2212")
    ax.set_xticks([0, 1], ["alone", "with reflex"])
    ax.set_xlabel(f"difference\n{gain}", fontsize=10)
    ax.set(xlim=(-0.6, 1.6), ylim=(-0.4, 6.6), title=title)
right[0].set_ylabel("collisions per run")
fig.savefig(HERE.parent / "docs" / "results.png", dpi=200, bbox_inches="tight")
