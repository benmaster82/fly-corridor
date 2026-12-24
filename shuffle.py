"""Does the fly's wiring matter? The same trained readout behind FlyVis and behind shuffled copies of it.

    python shuffle.py VARIANT SHUFFLE OUT      VARIANT: real | pairs | all | light | hrc

  real    FlyVis as it is
  pairs   between every two cell types the same connections, with the same strengths, but to cells picked at random:
          who talks to which type is kept, who talks to which neighbour is lost
  all     every connection keeps its sender and its strength and goes to a random receiver; each cell keeps its
          number of inputs and of outputs
  hrc     the classic motion detector
  light   no network: contrast, brighter and darker, through four time filters

SHUFFLE is the seed of the wiring and of the training. Everything after that is the same for all: 160 corridors to train,
40 to stop, 20 for the threshold, and the 60 corridors of the README to test, with the scripted planner at 1 s and 2.5 s and
the map. Needs flyvis.npz, except for light and hrc; no PyTorch. The results are in results/shuffle.csv, and the scores of the
trained readouts in results/shuffle-readouts.csv.
"""
import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from corridor import reflex, train
from corridor.planner import Scripted
from corridor.run import run

HIDDEN, CAL, FALSE_COST = train.HIDDEN, range(10_000, 10_020), 0.1
WORKERS = int(os.environ.get("WORKERS", os.cpu_count()))
FRONT = {}


class Light:
    """Contrast at each ommatidium, ON and OFF, through four time filters: eight maps like T4/T5, without a network."""

    def __init__(self):
        self.mean, self.low = None, [0.0] * 4

    def step(self, light):
        log = np.log(light + 0.05)
        self.mean = log.copy() if self.mean is None else reflex.smooth(self.mean, log, 0.5)
        c = log - self.mean
        self.low = [reflex.smooth(s, c, tau) for s, tau in zip(self.low, (0.02, 0.05, 0.15, 0.4))]
        return np.concatenate([np.maximum(self.low, 0), np.maximum(-np.array(self.low), 0)])


def types(z):
    """Cells of one type follow each other in the file and share bias and time constant."""
    key = np.stack([z["bias"], z["gain"]], 1)
    return np.concatenate([[0], np.cumsum((np.diff(key, axis=0) != 0).any(1))])


def rewire(z, variant, seed):
    n, rng = len(z["bias"]), np.random.default_rng([seed, 77])
    row = np.repeat(np.arange(n), np.diff(z["indptr"]))              # receiver
    col, data = z["indices"], z["data"]                              # sender, strength
    if variant == "all":
        row = rng.permutation(row)
    elif variant == "pairs":
        kind = types(z)
        order = np.lexsort((rng.random(len(row)), kind[col], kind[row]))          # a random order within each pair of types
        plain = np.lexsort((np.arange(len(row)), kind[col], kind[row]))
        new = row.copy()
        new[plain] = row[order]
        row = new
    return sp.csr_matrix((data, (row, col)), shape=(n, n))


def front(variant, seed):
    if variant in ("light", "hrc"):
        return Light() if variant == "light" else reflex.HRC()
    net = reflex.FlyVis(reflex.MATRIX)
    if variant != "real":
        if (variant, seed) not in FRONT:
            with np.load(reflex.MATRIX) as z:
                FRONT[variant, seed] = rewire(dict(z), variant, seed).astype(np.float32)
            state, net.matrix = net.first.copy(), FRONT[variant, seed]                         # its own state at rest
            for _ in range(150):
                drive = net.matrix @ np.maximum(state, 0) + net.bias
                drive[net.lit] += 0.5
                state += net.gain * (drive - state)
            FRONT[variant, seed, "rest"] = state
        net.matrix, net.first = FRONT[variant, seed], FRONT[variant, seed, "rest"]
    return net


def record(job):
    variant, shuffle, seed = job
    rng = np.random.default_rng([seed, 2])
    r = train.Recorder(front(variant, shuffle))
    run(seed, r, -0.0109, Scripted(float(rng.uniform(0.3, 2.5))) if rng.random() < 0.75 else None)      # as in train.fly
    return np.array(r.rows), np.array(r.labels, np.float32)


def test(job):
    variant, shuffle, weights, limit, seed, latency = job
    r = reflex.Readout(front(variant, shuffle), None)
    r.w = weights
    out = run(seed, r, limit, None if latency is None else Scripted(latency), share=latency is not None)
    return {**{k: out[k] for k in ("seed", "collisions", "hit_thrown", "hit_hanging", "false_jumps")}, "latency": latency, "limit": limit}


def fit(runs, seed=0):
    """corridor/train.py in numpy: same network, losses, dropout, AdamW, batches and early stop."""
    rng, cut = np.random.default_rng(seed), len(runs) * 4 // 5
    (x, y), (vx, vy) = ([np.concatenate([r[k] for r in part]).astype(np.float32) for k in (0, 1)] for part in (runs[:cut], runs[cut:]))
    mean, std = x.mean(0), x.std(0, ddof=1) + 1e-6
    x -= mean; x /= std; vx = (vx - mean) / std
    n, sig = x.shape[1], lambda o: 1 / (1 + np.exp(-np.clip(o, -30, 30)))
    u = lambda size, fan: rng.uniform(-1, 1, size).astype(np.float32) / np.sqrt(fan)
    P = [u((n, HIDDEN), n), u(HIDDEN, n), u((HIDDEN, 2), HIDDEN), u(2, HIDDEN)]
    m, v, k, best = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P], 0, (np.inf, None, 0, 0)
    for _ in range(25):
        for b in np.array_split(rng.permutation(len(x)), -(-len(x) // 512)):
            xb, yb = x[b], y[b]
            h0 = xb @ P[0] + P[1]; mask = (h0 > 0) * (rng.random(h0.shape) > 0.3) / 0.7; h = h0 * mask; o = h @ P[2] + P[3]
            hit = yb[:, 0] > 0; g = np.zeros_like(o); g[:, 0] = (sig(o[:, 0]) - yb[:, 0]) / len(b)
            if hit.any(): g[hit, 1] = 0.3 * (sig(o[hit, 1]) - (yb[hit, 1] + 1) / 2) / hit.sum()
            back = (g @ P[2].T) * mask; k += 1
            for i, d in enumerate((xb.T @ back, back.sum(0), h.T @ g, g.sum(0))):
                m[i] = 0.9 * m[i] + 0.1 * d; v[i] = 0.999 * v[i] + 0.001 * d * d
                P[i] = (P[i] * (1 - 1e-3 * 0.1) - 1e-3 * (m[i] / (1 - 0.9 ** k)) / (np.sqrt(v[i] / (1 - 0.999 ** k)) + 1e-8)).astype(np.float32)
        o = np.maximum(vx @ P[0] + P[1], 0) @ P[2] + P[3]; hit = vy[:, 0] > 0
        bce = lambda a, t: float(np.mean(np.logaddexp(0, a) - a * t))
        loss = bce(o[:, 0], vy[:, 0]) + 0.3 * bce(o[hit, 1], (vy[hit, 1] + 1) / 2)
        if loss < best[0]:
            rank = o[:, 0].argsort().argsort() + 1.0
            best = (loss, [p.copy() for p in P], float((rank[hit].sum() - hit.sum() * (hit.sum() + 1) / 2) / (hit.sum() * (~hit).sum())),
                    float(((o[hit, 1] > 0) == (vy[hit, 1] > 0)).mean()))
    w = dict(zip(("a", "b", "c", "d"), best[1]), mean=mean, std=std)
    return w, {"loss": best[0], "auc": best[2], "side": best[3]}, np.maximum(vx @ w["a"] + w["b"], 0) @ w["c"][:, 0] + w["d"][0]


def main():
    variant, shuffle, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    tests, seeds = int(os.environ.get("TESTS", 60)), int(os.environ.get("SEEDS", 200))
    start = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(record, [(variant, shuffle, train.FIRST + s) for s in range(seeds)], chunksize=2))
        dead = float(np.mean([r[0].std(0) < 1e-6 for r in runs])); biggest = float(max(np.abs(r[0]).max() for r in runs))
        w, score, levels = fit(runs, shuffle)
        del runs
        grid = [float(q) for q in np.quantile(levels, np.linspace(0.7, 0.995, 12))]
        cal = list(pool.map(test, [(variant, shuffle, w, q, s, None) for q in grid for s in CAL][:: max(1, 200 // seeds)], chunksize=2))
        cost = [np.mean([r["collisions"] + FALSE_COST * r["false_jumps"] for r in cal if r["limit"] == q]) for q in grid]
        limit = grid[int(np.argmin(cost))]
        rows = list(pool.map(test, [(variant, shuffle, w, limit, s, d) for d in (1.0, 2.5) for s in range(tests)], chunksize=2))
    out.mkdir(parents=True, exist_ok=True)
    result = {"variant": variant, "shuffle": shuffle, **score, "limit": limit, "at_edge": limit in (grid[0], grid[-1]), "flat_inputs": dead, "largest_input": biggest,
              "seconds": round(time.time() - start), "rows": rows}
    (out / f"{variant}-{shuffle}.json").write_text(json.dumps(result))
    print({k: v for k, v in result.items() if k != "rows"}, "collisions", np.mean([r["collisions"] for r in rows]), flush=True)


if __name__ == "__main__":
    main()
