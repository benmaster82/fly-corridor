"""The same run three times side by side, as a GIF: planner alone, reflex alone, both."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .eye import SPACING_DEG, XY
from .planner import Scripted
from .reflex import make
from .run import run
from .world import AGENT_R, BALL_R, HALF_WIDTH

W, H, SCALE, TOP = 236, 560, 48, 64
INK, DIM, BACK, WALL = (232, 232, 232), (140, 146, 158), (14, 16, 22), (30, 34, 44)
JUMP, HIT = (255, 196, 64), (240, 84, 84)


def panel(draw, left, title, records, k, fonts):
    big, small = fonts
    now = records[k]
    middle, floor = left + W // 2, TOP + 356
    draw.text((left + 12, 12), title, INK, big)
    draw.text((left + 12, 36), f"collisions {now['hits']}", HIT if now["hits"] else DIM, small)
    draw.rectangle([middle - HALF_WIDTH * SCALE, TOP, middle + HALF_WIDTH * SCALE, floor], WALL)
    spot = lambda x, z: (middle + x * SCALE, floor - 34 - (z - now["z"]) * SCALE)          # noqa: E731
    for x, z, shade, thrown in now["balls"]:
        px, py = spot(x, z)
        r = BALL_R * SCALE
        if TOP + r < py < floor - r:
            draw.ellipse([px - r, py - r, px + r, py + r], (int(60 + 180 * shade),) * 3,
                         outline=HIT if thrown else DIM, width=2)
    px, py = spot(now["x"], now["z"])
    r = AGENT_R * SCALE + 2
    struck = now["hits"] > records[max(k - 15, 0)]["hits"]
    draw.ellipse([px - r, py - r, px + r, py + r], HIT if struck else JUMP if now["jumping"] else (96, 200, 255))
    if now["light"] is not None:
        for (x, y), light in zip(XY, now["light"]):
            cx, cy = middle + x / SPACING_DEG * 3.9, floor + 72 - y / SPACING_DEG * 3.9
            draw.rectangle([cx - 1.6, cy - 1.6, cx + 1.6, cy + 1.6], (int(np.clip(light, 0, 1) * 235),) * 3)
        if now["jumping"]:
            draw.text((left + 12, floor + 6), "jump!", JUMP, small)
    else:
        draw.text((middle, floor + 72), "no eye", DIM, small, anchor="mm")


def replay(seed, name, threshold, latency, a, out, fps=12.5):
    takes = []
    for title, with_reflex, with_planner in ((f"planner, {latency:g} s", 0, 1), ("reflex", 1, 0), ("both", 1, 1)):
        record = []
        run(seed, make(name) if with_reflex else None, threshold,
            Scripted(latency) if with_planner else None, share=True, seconds=a["seconds"], record=record)
        takes.append((title, record))
    fonts = ImageFont.load_default(16), ImageFont.load_default(13)
    frames = []
    for k in range(0, len(takes[0][1]), round(50 / fps)):
        image = Image.new("RGB", (3 * W, H), BACK)
        draw = ImageDraw.Draw(image)
        for i, (title, record) in enumerate(takes):
            panel(draw, i * W, title, record, k, fonts)
        frames.append(image.quantize(48, dither=Image.Dither.NONE))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0)
    print(f"{out}: collisions " + ", ".join(f"{t} {r[-1]['hits']}" for t, r in takes))
