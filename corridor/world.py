"""The corridor. The agent moves ahead at constant speed and can only shift sideways. Three things happen:

  hanging balls   still, a few metres apart, visible from far away: a planner has time for these;
  thrown balls    fast, some aimed at where the agent is heading, some meant to miss;
  light changes   the whole corridor gets brighter or darker: nothing to avoid.

Everything is drawn from the seed before the run starts, so every agent meets the same events.
"""
from dataclasses import dataclass

import numpy as np

DT = 0.02
HALF_WIDTH = 2.0
SPEED = 1.2                  # m/s ahead
AGENT_R, BALL_R = 0.15, 0.35
HIT = AGENT_R + BALL_R
V_MAX, ACCEL = 3.0, 12.0     # sideways, m/s and m/s^2
LIMIT = HALF_WIDTH - AGENT_R - 0.05
SPAWN = 10.0                 # how far ahead a ball is thrown


@dataclass
class Ball:
    x: float
    z: float
    vx: float = 0.0
    vz: float = 0.0
    shade: float = 0.08
    thrown: bool = False


class World:
    def __init__(self, seed, seconds=30.0):
        rng = np.random.default_rng(seed)
        self.seed, self.seconds, self.t = seed, seconds, 0.0
        self.x, self.vx, self.z = 0.0, 0.0, 0.0
        shade = lambda: float(rng.choice([0.08, 0.08, 0.08, 1.0]))          # noqa: E731
        self.balls, z = [], 6.0
        while z < seconds * SPEED + SPAWN:
            self.balls.append(Ball(rng.uniform(-1.3, 1.3), z, shade=shade()))
            z += rng.uniform(4.5, 7.5)
        self.throws, t = [], rng.uniform(1.5, 3.0)
        while t < seconds - 3:
            miss = 0.0 if rng.random() < 0.6 else rng.choice([-1, 1]) * rng.uniform(0.9, 1.6)
            self.throws.append((t, rng.uniform(-1.5, 1.5), rng.uniform(3, 6), miss, shade()))
            t += rng.uniform(2.5, 4.5)
        self.lights, t, level = [(0.0, 1.0)], rng.uniform(2, 5), 1.0
        while t < seconds:
            level = 1.0 if level != 1.0 else float(rng.choice([0.6, 0.75, 1.3]))
            self.lights.append((t, level))
            t += rng.uniform(2, 5)
        self.thrown, self.threats = 0, 0
        self.collisions = {"thrown": 0, "hanging": 0}

    @property
    def light(self):
        return [level for t, level in self.lights if t <= self.t][-1]

    def ahead(self):
        return [b for b in self.balls if b.z > self.z - 0.5 and b.z < self.z + SPAWN + 1]

    def will_hit(self, ball, within=1.5, margin=0.1):
        """Whether `ball` comes within reach if the agent holds its lane, and when (seconds), else None."""
        rel = np.array([ball.x - self.x, ball.z - self.z])
        vel = np.array([ball.vx, ball.vz - SPEED])
        t = float(np.clip(-(rel @ vel) / (vel @ vel), 0, within))
        return t if np.hypot(*(rel + vel * t)) < HIT + margin else None

    def step(self, accel):
        """One 20 ms step with this sideways acceleration."""
        self.t += DT
        while self.throws and self.throws[0][0] <= self.t:
            _, x0, speed, miss, shade = self.throws.pop(0)
            flight = SPAWN / (speed + SPEED)
            self.balls.append(Ball(x0, self.z + SPAWN, (self.x + miss - x0) / flight, -speed, shade, True))
            self.thrown += 1
            self.threats += miss == 0.0
        self.vx = float(np.clip(self.vx + np.clip(accel, -ACCEL, ACCEL) * DT, -V_MAX, V_MAX))
        self.x += self.vx * DT
        if abs(self.x) > LIMIT:
            self.x, self.vx = float(np.sign(self.x) * LIMIT), 0.0
        self.z += SPEED * DT
        kept = []
        for b in self.balls:
            b.x += b.vx * DT
            b.z += b.vz * DT
            if np.hypot(b.x - self.x, b.z - self.z) < HIT:
                self.collisions["thrown" if b.thrown else "hanging"] += 1
            elif b.z > self.z - 1.0:
                kept.append(b)
        self.balls = kept
