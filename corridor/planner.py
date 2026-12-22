"""The slow level: looks at the scene, thinks for a while, picks a lane. The world does not wait for it.

`Scripted` stands in for a language model: it never misreads the scene, and its thinking time is a parameter.
`Chat` asks a real one through any OpenAI-compatible server; its thinking time is the time it really took.
Both are told the scene as a camera would give it: where each ball is, not how fast it moves. The language model
gets it as five lanes, free or with a ball so far ahead: given coordinates, LFM3-1.7B mixed up its numbers.
`D1Eyes` takes that knowledge away: d1, Liquid AI's decision model, looks at the camera's picture and finds the
balls, and the planner behind it knows only what d1 saw.
"""
import base64
import io
import json
import re
import time
import urllib.request

import numpy as np
from PIL import Image

from .world import BALL_R, HIT, LIMIT, SPEED

LANES = np.linspace(-LIMIT, LIMIT, 15)
CHAT_LANES = np.linspace(-1.6, 1.6, 5)
PROMPT = """You steer a small drone flying ahead along a corridor with five lanes, from 1 (far left) to 5 (far right).
You are in lane {now}. By the time you answer you will be {gone:.1f} m further ahead.

{lanes}

Choose the lane to fly in. A free lane is best; if none is free, take the one whose ball is farthest. Among equally
good lanes take the one closest to lane {now}. Set "calm" to true only if there is a ball less than 3 m ahead in
another lane and none in yours: it makes your collision reflex less jumpy.
Reply with one line of JSON and nothing else, no explanation, like {{"lane": 2, "calm": false}}"""


def scene(world):
    return {"x": world.x, "balls": [(round(b.x, 2), round(b.z - world.z, 2)) for b in world.ahead() if b.z > world.z]}


class Scripted:
    def __init__(self, latency=1.0):
        self.latency, self.lane = latency, 0.0

    def decide(self, seen):
        """(lane, calm, seconds it took); `map` keeps the balls it knew of, (x, metres ahead)"""
        self.map = seen["balls"]
        # Where the balls will be when this answer arrives, as far as one picture tells: the drone moves on.
        near = [(x, ahead - SPEED * self.latency) for x, ahead in seen["balls"]]
        near = [(x, ahead) for x, ahead in near if -HIT < ahead < 8]
        cost = 0.15 * np.abs(LANES - self.lane) + 0.05 * np.abs(LANES)
        for x, ahead in near:
            cost = cost + np.maximum(HIT + 0.35 - np.abs(LANES - x), 0) * 10 / (1 + max(ahead, 0))
        lane = self.lane = float(LANES[cost.argmin()])
        calm = any(ahead < 3 and abs(lane - x) > HIT + 0.1 for x, ahead in near)
        return lane, calm, self.latency


class Chat:
    def __init__(self, url, model, key=None, timeout=60):
        self.url, self.model, self.key, self.timeout = url.rstrip("/") + "/chat/completions", model, key, timeout
        self.failures, self.lane, self.late = 0, 0.0, 1.0

    def decide(self, seen):
        self.map = seen["balls"]
        lanes = []
        for k, lane in enumerate(CHAT_LANES, 1):
            inside = [ahead for x, ahead in seen["balls"] if abs(x - lane) < HIT + 0.1]
            lanes.append(f"Lane {k}: " + (f"ball {min(inside):.1f} m ahead" if inside else "free"))
        prompt = PROMPT.format(now=1 + int(np.abs(CHAT_LANES - self.lane).argmin()), gone=self.late * SPEED,
                               lanes="\n".join(lanes))
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
        start = time.perf_counter()
        try:
            request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
            text = json.loads(urllib.request.urlopen(request, timeout=self.timeout).read())["choices"][0]["message"]["content"]
            answer = json.loads(re.findall(r"\{[^{}]*\}", text)[-1])
            number = int(answer["lane"])
            if not 1 <= number <= len(CHAT_LANES):
                raise ValueError(f"lane {number}")
            lane, calm = float(CHAT_LANES[number - 1]), answer.get("calm") is True
        except (OSError, KeyError, IndexError, TypeError, ValueError):
            self.failures += 1
            lane, calm = self.lane, False               # no usable answer: keep the lane
        self.lane, self.late = lane, time.perf_counter() - start
        return lane, calm, self.late


class D1Eyes:
    """d1 finds the balls in the picture; `planner` picks the lane from them. d1 answers with boxes, not text:
    a box's centre gives a ball's direction and its size, the balls being all alike, how far it is."""
    needs_photo = True
    QUESTION = {"balls": {"type": "boxes", "instructions": "Every circle in the picture, black or white, large or small.", "max": 8}}

    def __init__(self, url, planner, timeout=60):
        self.url, self.planner, self.timeout = url.rstrip("/") + "/v1/systemone", planner, timeout
        self.failures, self.missed, self.invented, self.seen, self.asked = 0, 0, 0, 0, 0

    @staticmethod
    def place(box, x):
        """Where a ball is, (x, metres ahead), from its box in a 90 degree picture taken at `x`."""
        left, right, top, bottom = (2 * box[k] - 1 for k in ("left", "right", "top", "bottom"))
        half = max(bottom - top, 0.02) / 2                 # the height: the width is cut at the picture's edge
        ahead = BALL_R * float(np.sqrt(1 + 1 / half ** 2))
        return round(x + ahead * (left + right) / 2, 2), round(ahead, 2)

    def decide(self, seen):
        out = io.BytesIO()
        Image.fromarray(seen["photo"]).convert("RGB").save(out, "PNG")
        picture = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
        request = urllib.request.Request(self.url, json.dumps({"images": [picture], "questions": self.QUESTION}).encode(),
                                         {"Content-Type": "application/json"})
        start = time.perf_counter()
        balls, self.asked = [], self.asked + 1
        try:
            answer = json.loads(urllib.request.urlopen(request, timeout=self.timeout).read())["answers"]["balls"]
            balls = [self.place(b["box"], seen["x"]) for b in answer["boxes"] if b["box"] and b.get("found", 1) >= 0.5]
            self._score(balls, seen)
        except (OSError, KeyError, TypeError, ValueError):
            self.failures += 1
        took = time.perf_counter() - start
        self.map = balls
        self.planner.latency = took                     # it allows for the delay it sees
        lane, calm, _ = self.planner.decide({"x": seen["x"], "balls": balls})
        return lane, calm, took

    def _score(self, found, seen):
        """How d1's balls compare with the real ones in view, up to 6 m; never told to the planner."""
        real = [(x, z) for x, z in seen["balls"] if 0.5 < z < 6 and abs(x - seen["x"]) < z]
        near = lambda a, b: abs(a[0] - b[0]) < 0.5 and abs(a[1] - b[1]) < 0.35 * b[1] + 0.3      # noqa: E731
        hits = sum(any(near(f, r) for f in found) for r in real)
        self.seen, self.missed = self.seen + hits, self.missed + len(real) - hits
        self.invented += sum(not any(near(f, r) for r in seen["balls"]) for f in found)
