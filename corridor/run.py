"""One run: the agent, its two levels and what gets counted.

The planner sets the lane. When the reflex crosses its threshold it takes over the body for 0.3 s and jumps
aside, stays there for half a second while the ball goes by, and gives the lane back. With `modulate`, a planner that says "calm" raises the reflex's
threshold: this is how the slow level tunes the fast one. With `share`, the reflex also gets the planner's last map
of the balls, and jumps to the other side if the one it wants is taken: it knows when, the planner knows where.
"""
import time

import numpy as np

from .eye import Camera, Eye
from .planner import scene
from .world import ACCEL, BALL_R, DT, HALF_WIDTH, HIT, LIMIT, World

JUMP_S, REST_S, WARM_S = 0.30, 0.50, 0.6
CALM = 1.5
JUMP_M, AHEAD_M = 0.9, 1.6     # how far a jump carries, and how far ahead what it could land on may be


def towards(world, lane):
    return 25 * (lane - world.x) - 9 * world.vx


def view(world):
    """What there is to see from where the agent is, as Eye.look and Camera.photo take it."""
    balls = world.ahead()
    return (world.x, world.z, np.array([[b.x, 0, b.z] for b in balls], np.float32).reshape(-1, 3),
            np.full(len(balls), BALL_R, np.float32), np.array([b.shade for b in balls], np.float32), world.light)


def taken(world, side, known):
    """Whether a ball of the planner's map (x, z) is where a jump to `side` leads. The map is as old as the
    planner's answer: right for balls that hang, wrong for those that fly."""
    landing = world.x + side * JUMP_M
    return any(abs(x - landing) < HIT + 0.1 for x, z in known if -0.3 < z - world.z < AHEAD_M)


def run(seed, reflex=None, threshold=None, planner=None, modulate=False, share=False, seconds=30.0, record=None):
    world, eye = World(seed, seconds), Eye(HALF_WIDTH, texture_seed=seed)
    camera = Camera(HALF_WIDTH, texture_seed=seed) if getattr(planner, "needs_photo", False) else None
    lane, calm, known, waiting = 0.0, False, [], None   # waiting: (when the answer arrives, lane, calm, its map)
    jump_until, ready_at, side, refuge = -1.0, WARM_S, 0, 0.0
    jumps = false_jumps = 0
    cost, thinking = 0.0, []
    while world.t < seconds:
        if planner:
            if waiting and world.t >= waiting[0]:
                lane, calm, known, waiting = *waiting[1:], None
            if waiting is None:
                seen = scene(world)
                if camera:
                    seen["photo"] = camera.photo(*view(world))
                new_lane, new_calm, took = planner.decide(seen)
                thinking.append(took)
                waiting = (world.t + max(took, DT), new_lane, new_calm, [(x, world.z + ahead) for x, ahead in planner.map])
        level = azimuth = 0.0
        light = None
        if reflex:
            if reflex.sees or record is not None:
                light = eye.look(*view(world))
            start = time.perf_counter()
            level, azimuth = reflex.step(light, world)
            cost += time.perf_counter() - start
            limit = threshold + (CALM - 1) * abs(threshold) if modulate and calm else threshold
            if world.t >= ready_at and level >= limit:
                jumps += 1
                false_jumps += not any(world.will_hit(b) is not None for b in world.ahead())
                side = -1 if azimuth > 0 else 1
                room = {way: LIMIT - way * world.x >= 0.6 for way in (side, -side)}
                if not room[side] or share and taken(world, side, known) and room[-side] and not taken(world, -side, known):
                    side = -side
                jump_until, ready_at = world.t + JUMP_S, world.t + JUMP_S + REST_S
        jumping = world.t < jump_until
        if record is not None:
            record.append({"t": world.t, "x": world.x, "z": world.z, "light": light, "level": level, "jumping": jumping,
                           "lane": lane if planner else None, "hits": sum(world.collisions.values()),
                           "balls": [(b.x, b.z, b.shade, b.thrown) for b in world.ahead()]})
        if jumping:
            world.step(side * ACCEL)
            refuge = world.x
        else:                                           # after a jump, not straight back into the ball's way
            world.step(towards(world, refuge if world.t < ready_at and jumps else lane))
    return {"seed": seed, "collisions": sum(world.collisions.values()), **{f"hit_{k}": v for k, v in world.collisions.items()},
            "thrown": world.thrown, "aimed": world.threats, "jumps": jumps, "false_jumps": false_jumps,
            "reflex_ms": 1000 * cost / (seconds / DT),
            "decisions": len(thinking), "planner_s": float(np.mean(thinking)) if thinking else 0.0}
