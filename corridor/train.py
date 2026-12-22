"""Train the readout of `hrc-net` and `flyvis-net`:  python -m corridor.train hrc [--seeds 200]     (needs PyTorch)

The motion front end is not trained: only the small network that reads its T4/T5 maps, on corridors kept for this,
flown with a planner of random delay and random jumps. The target at every step: will a ball hit within 0.7 s if the
drone holds its lane, and from which side.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .planner import Scripted
from .reflex import HERE, Chance, Readout, front_end
from .run import run

FIRST = 30_000                  # never used for thresholds or for results
WITHIN, HIDDEN = 0.7, 48


class Recorder(Readout):
    def __init__(self, front):
        super().__init__(front, None)
        self.chance, self.rows, self.labels = Chance(), [], []

    def step(self, light, world):
        x = self.features(light)
        due = [(t, b.x - world.x) for b in world.ahead() if (t := world.will_hit(b, WITHIN, margin=0.0)) is not None]
        if world.t > 0.6 and round(world.t / 0.02) % 2 == 0:
            self.rows.append(x.astype(np.float16))
            self.labels.append((1.0, np.sign(min(due)[1])) if due else (0.0, 0.0))
        return self.chance.step(light, world)


def fly(job):
    name, seed = job
    rng = np.random.default_rng([seed, 2])
    recorder = Recorder(front_end(name))
    run(seed, recorder, -0.0109, Scripted(float(rng.uniform(0.3, 2.5))) if rng.random() < 0.75 else None)
    return np.array(recorder.rows), np.array(recorder.labels, np.float32)


def main():
    ap = argparse.ArgumentParser(prog="python -m corridor.train")
    ap.add_argument("front", choices=["hrc", "flyvis"])
    ap.add_argument("--seeds", type=int, default=200)
    args = ap.parse_args()
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        runs = list(pool.map(fly, [(args.front, FIRST + s) for s in range(args.seeds)], chunksize=4))
    import torch
    torch.manual_seed(0)
    cut = args.seeds * 4 // 5                       # whole corridors are held out, not steps
    stack = lambda part: [torch.tensor(np.concatenate([r[k] for r in part]).astype(np.float32)) for k in (0, 1)]    # noqa: E731
    (x, y), (vx, vy) = stack(runs[:cut]), stack(runs[cut:])
    mean, std = x.mean(0), x.std(0) + 1e-6
    x, vx = (x - mean) / std, (vx - mean) / std
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(HIDDEN, 2))
    optimiser = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.1)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def loss(out, y):
        hit = y[:, 0] > 0
        return bce(out[:, 0], y[:, 0]) + 0.3 * bce(out[hit, 1], (y[hit, 1] + 1) / 2)

    best = (np.inf, None)
    for epoch in range(25):
        net.train()
        for batch in torch.randperm(len(x)).split(512):
            optimiser.zero_grad()
            loss(net(x[batch]), y[batch]).backward()
            optimiser.step()
        net.eval()
        with torch.no_grad():
            out = net(vx)
            value = float(loss(out, vy))
        if value < best[0]:
            best = (value, {k: v.clone() for k, v in net.state_dict().items()})
            hit = vy[:, 0] > 0
            ranks = out[:, 0].argsort().argsort().double() + 1
            auc = float((ranks[hit].sum() - hit.sum() * (hit.sum() + 1) / 2) / (hit.sum() * (~hit).sum()))
            print(f"epoch {epoch}: loss {value:.4f}, AUC {auc:.3f}, side {float(((out[hit, 1] > 0) == (vy[hit, 1] > 0)).float().mean()):.2f}")
    w = {k: v.numpy() for k, v in best[1].items()}
    out = HERE / f"{args.front}-net.npz"
    np.savez_compressed(out, mean=mean.numpy(), std=std.numpy(), a=w["0.weight"].T, b=w["0.bias"], c=w["3.weight"].T, d=w["3.bias"])
    print(f"{out}: {len(x)} steps from {cut} corridors, {float(y[:, 0].mean()):.1%} of them before an impact")


if __name__ == "__main__":
    main()
