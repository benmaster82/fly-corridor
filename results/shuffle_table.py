"""The wiring control in the README, from shuffle.csv:  python results/shuffle_table.py     (needs numpy)

The 95% intervals resample the 60 corridors and, where there are several, the trained versions too.
"""
import csv
from pathlib import Path

import numpy as np

runs = {}
with open(Path(__file__).with_name("shuffle.csv"), newline="") as f:
    for r in csv.DictReader(f):
        runs.setdefault(r["variant"], {}).setdefault(int(r["shuffle"]), np.zeros(60))[int(r["seed"])] += int(r["collisions"]) / 2
runs = {k: np.array([v[s] for s in sorted(v)]) for k, v in runs.items()}                # (versions, corridors)
rng, n = np.random.default_rng(0), 20_000
corridors = rng.integers(0, 60, (n, 60))


def draws(x):
    versions = rng.integers(0, len(x), (n, len(x)))
    return np.array([x[v].mean(0)[c].mean() for v, c in zip(versions, corridors)])


real = draws(runs["real"])
for name, x in runs.items():
    line = f"{name:6} {x.mean():.2f}   each version: {'  '.join(f'{m:.2f}' for m in x.mean(1))}"
    if name != "real":
        low, high = np.percentile(real - draws(x), [2.5, 97.5])
        line += f"   real - {name}: {runs['real'].mean() - x.mean():+.2f} [{low:+.2f}, {high:+.2f}]"
    print(line)
