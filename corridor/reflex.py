"""The fast level: from light on 721 ommatidia to "something is about to hit, over there".

A motion front end turns luminance into eight maps of motion, T4 (brightening edges) and T5 (darkening ones) in
four directions. LPLC2 and the Giant Fiber read those maps and are the same for every front end, so front ends
can be compared:

  hrc      a Hassenstein-Reichardt correlator between neighbouring columns: a few lines of numpy;
  flyvis   FlyVis, the connectome-constrained network, from facet's flyvis.npz.

Three do without LPLC2: `change`, a plain motion sensor; `chance`, which jumps at random; and `oracle`, which
reads the simulator's truth and shows how well any reflex could do with this body.

LPLC2 after Klapoetke et al., Nature 2017, as built in facet's fly.py (MIT License).
"""
import sys
from pathlib import Path

import numpy as np

from .eye import N, UV, XY
from .world import DT

HRC_PREFERRED = np.array([0.0, 180.0, 90.0, 270.0] * 2)      # right, left, up, down; T4 then T5
TAU_GF = 0.020


def smooth(state, value, tau):
    return state + (value - state) * min(DT / tau, 1.0)


class LPLC2:
    """37 looming cells: each arm sums motion away from the cell's centre minus motion towards it; the cell is
    the geometric mean of its four arms. The Giant Fiber sums the cells through a 20 ms membrane."""

    def __init__(self, preferred, weight, radius=30.0, stride=3):
        distance = np.hypot(*(XY[:, None] - XY[None]).transpose(2, 0, 1))
        count = (distance <= radius).sum(1)
        self.cells = np.flatnonzero((UV % stride == 0).all(1) & (count >= count.max()))
        angle = np.radians(preferred)
        self.arms = np.zeros((8, len(self.cells), N), np.float32)
        for k, c in enumerate(self.cells):
            offset, d = XY - XY[c], distance[c]
            inside = (d > 0) & (d <= radius)
            for s in range(8):
                cos = (offset[inside] @ [np.cos(angle[s]), np.sin(angle[s])]) / d[inside]
                self.arms[s, k, inside] = weight[s] * cos / inside.sum()
        self.gf = 0.0

    def step(self, motion):
        """Motion maps (8, 721) in, (Giant Fiber, responses of the cells) out."""
        drive = np.einsum("skn,sn->sk", self.arms, motion)
        arms = np.maximum(drive[:4] + drive[4:], 0)
        cells = np.exp(np.log(arms + 1e-9).mean(0))
        self.gf = smooth(self.gf, float(cells.sum()), TAU_GF)
        return self.gf, cells

    def azimuth(self, cells):
        return float(cells @ XY[self.cells, 0] / max(cells.sum(), 1e-12))


class HRC:
    preferred, weight = HRC_PREFERRED, np.ones(8)

    def __init__(self, adapt=0.5, high=0.15, low=0.05):
        index = {tuple(c): i for i, c in enumerate(UV)}
        look = lambda du, dv: np.array([index.get((u + du, v + dv), -1) for u, v in UV])     # noqa: E731
        self.right, self.left = (look(0, 1), look(-1, 1)), (look(0, -1), look(1, -1))
        self.up, self.down = (look(-1, 0),) * 2, (look(1, 0),) * 2
        self.adapt, self.high, self.low = adapt, high, low
        self.mean = None

    def step(self, light):
        log = np.log(light + 0.05)
        if self.mean is None:
            self.mean, self.slow = log.copy(), np.zeros(N)
            self.delayed = np.zeros((2, N))
        self.mean = smooth(self.mean, log, self.adapt)
        contrast = log - self.mean
        self.slow = smooth(self.slow, contrast, self.high)
        change = contrast - self.slow
        change = change - np.median(change)             # a change of light reaches every column alike
        now = np.stack([np.maximum(change, 0), np.maximum(-change, 0)])                      # ON, OFF
        old = self.delayed
        out = np.zeros((8, N))
        for d, (behind, front) in enumerate([(self.left, self.right), (self.right, self.left),
                                             (self.down, self.up), (self.up, self.down)]):
            edge = (np.stack(behind + front) < 0).any(0)
            for p in range(2):
                b_now, b_old = (sum(a[p][i] for i in behind) / 2 for a in (now, old))
                f_now, f_old = (sum(a[p][i] for i in front) / 2 for a in (now, old))
                m = (b_old - f_old) * now[p] - (b_now - f_now) * old[p]
                m[edge] = 0
                out[4 * p + d] = np.sqrt(np.maximum(m, 0))      # back to units of contrast
        self.delayed = smooth(self.delayed, now, self.low)
        return out


def picture(light):
    """The light as facet gives it to FlyVis: brought to a mean of 0.5."""
    return np.clip(light * 0.5 / max(float(light.mean()), 0.02), 0, 1).astype(np.float32)


class FlyVis:
    """FlyVis model 0 from facet's flyvis.npz: one sparse product a step, on the CPU. The eye's 721 values go straight
    to the network, in place of facet's camera picture.

    FlyVis's neurons follow  v += dt / max(tau, dt) * (-v + bias + W relu(v) + light),  so once it is trained the
    weights, the biases and the time constants are all it takes."""

    def __init__(self, path):
        import scipy.sparse as sp
        with np.load(path) as z:
            n = len(z["bias"])
            self.matrix = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(n, n))
            self.bias, self.gain, self.first = z["bias"], z["gain"], z["state"]
            self.lit = np.flatnonzero(z["column"])
            self.column = z["column"][self.lit] - 1
            self.grid, self.preferred, self.weight = z["grid"], z["preferred"], z["weight"]
        self.state = self.rest = None

    def _start(self):
        self.state = self.first.copy()

    def _run(self, light):
        drive = self.matrix @ np.maximum(self.state, 0)
        drive += self.bias
        drive[self.lit] += picture(light)[self.column]
        self.state += self.gain * (drive - self.state)
        return self.state[self.grid]

    def step(self, light):
        if self.state is None:
            self._start()
            for _ in range(25):                         # half a second to get used to the first picture
                self.rest = self._run(light)
        activity = self._run(light)
        motion = np.maximum(activity - self.rest, 0)
        self.rest = smooth(self.rest, activity, 2.0)
        return motion


def discs(radius, reach):
    """Small receptive fields, every third column within `reach` degrees: (cells, 721) weights and their centres."""
    centre = np.flatnonzero((UV % 3 == 0).all(1) & (np.hypot(*XY.T) <= reach))
    inside = (np.hypot(*(XY[centre][:, None] - XY[None]).transpose(2, 0, 1)) <= radius).astype(np.float32)
    return inside / inside.sum(1, keepdims=True), XY[centre]


class LC4:
    """Looming speed, the Giant Fiber's other input (von Reyn et al. 2017, Ache et al. 2019): small cells that
    add up motion in any direction, each above its own average of the last second. The size of the fields, the
    adaptation and the gain are choices of this project, not measurements."""

    def __init__(self):
        self.fields, self.centres = discs(12.0, 50.0)
        self.usual, self.level = None, 0.0

    def step(self, motion):
        cells = self.fields @ motion.sum(0)
        self.usual = cells if self.usual is None else smooth(self.usual, cells, 1.0)
        above = np.maximum(cells - self.usual, 0)
        self.level = smooth(self.level, float(above.sum()), TAU_GF)
        return self.level, above


class Looming:
    """A motion front end with LPLC2 and the Giant Fiber behind it; with `lc4`, (gain, unit of LPLC2, unit of
    LC4), the Giant Fiber sums both inputs, each in units of its own spread over the calibration corridors."""
    sees = True

    def __init__(self, front, lc4=None):
        self.front, self.lplc2 = front, LPLC2(front.preferred, front.weight)
        self.lc4, self.units = (LC4(), lc4) if lc4 else (None, None)

    def step(self, light, world):
        motion = self.front.step(light)
        level, cells = self.lplc2.step(motion)
        azimuth = self.lplc2.azimuth(cells)
        if self.lc4:
            speed, above = self.lc4.step(motion)
            gain, size_unit, speed_unit = self.units
            level = level / size_unit + gain * speed / speed_unit
            azimuth = float(above @ self.lc4.centres[:, 0] / max(above.sum(), 1e-12))
        return level, azimuth


class Readout:
    """A small trained network in place of LPLC2 and the Giant Fiber, on the same T4/T5 maps (see train.py). It
    answers with the log-odds that a ball will hit within 0.7 s, and on which side it is."""
    sees = True

    def __init__(self, front, path):
        self.front, self.fast, self.slow = front, None, None
        self.fields, _ = discs(12.0, 80.0)
        self.w = dict(np.load(path)) if path else None

    def features(self, light):
        now = (self.front.step(light) @ self.fields.T).ravel()          # 8 directions x cells
        self.fast = now if self.fast is None else smooth(self.fast, now, 0.04)
        self.slow = now if self.slow is None else smooth(self.slow, now, 0.25)
        return np.concatenate([self.fast, self.slow]).astype(np.float32)

    def step(self, light, world):
        w = self.w
        hidden = np.maximum((self.features(light) - w["mean"]) / w["std"] @ w["a"] + w["b"], 0)
        hit, side = hidden @ w["c"] + w["d"]
        return float(hit), float(side)


class Change:
    """A plain motion sensor: how much the picture changed since the last frame."""
    sees = True

    def __init__(self):
        self.last = None

    def step(self, light, world):
        log = np.log(light + 0.05)
        change = np.zeros(N) if self.last is None else np.abs(log - self.last - np.median(log - self.last))
        self.last = log
        return float(change.mean()), float(change @ XY[:, 0] / max(change.sum(), 1e-12))


class Oracle:
    """The simulator's truth: a ball will hit within 0.6 s."""
    sees = False

    def step(self, light, world):
        due = [(t, b) for b in world.ahead() if (t := world.will_hit(b, 0.6, margin=0.0)) is not None]
        if not due:
            return 0.0, 0.0
        ball = min(due, key=lambda d: d[0])[1]
        return 1.0, float(np.degrees(np.arctan2(ball.x - world.x, max(ball.z - world.z, 0.1))))


class Chance:
    """A control that sees nothing and jumps at random moments, to random sides: a moving target is hit less
    often, so a reflex only counts if it does better than this."""
    sees = False

    def __init__(self):
        self.rng = None

    def step(self, light, world):
        if self.rng is None:
            self.rng = np.random.default_rng([world.seed, 1])
        return -float(self.rng.random()), float(self.rng.choice([-1, 1]))


MATRIX = Path("flyvis.npz")
HERE = Path(__file__).resolve().parent
LC4_UNITS = {"hrc": (2.0, 0.0601, 1.725), "flyvis": (2.0, 0.0282, 7.076)}
NAMES = ("hrc", "flyvis", "hrc-lc4", "flyvis-lc4", "hrc-net", "flyvis-net", "change", "chance", "oracle")


def front_end(name):
    if name == "hrc":
        return HRC()
    if not MATRIX.exists():
        sys.exit("the flyvis reflexes need flyvis.npz in this folder: see the README, \"With FlyVis\"")
    return FlyVis(MATRIX)


def make(name):
    if name in ("change", "chance", "oracle"):
        return {"change": Change, "chance": Chance, "oracle": Oracle}[name]()
    front, _, kind = name.partition("-")
    if kind == "net":
        return Readout(front_end(front), HERE / f"{front}-net.npz")
    return Looming(front_end(front), LC4_UNITS[front] if kind else None)
