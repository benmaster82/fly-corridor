"""The compound eye: 721 ommatidia on a hexagonal lattice, looking at the corridor at their true angles.

Same lattice, order and spacing as facet and FlyVis (columns sorted by (u, v), about 4.8 degrees apart, 150
degrees across), so a motion detector can be exchanged for FlyVis without touching anything else. Nothing is
stretched: a column 30 degrees right of the axis looks 30 degrees to the right.
"""
import numpy as np

EXTENT = 15
SPACING_DEG = 13 * 150 / 403
UV = np.array([(u, v) for u in range(-EXTENT, EXTENT + 1)
               for v in range(max(-EXTENT, -EXTENT - u), min(EXTENT, EXTENT - u) + 1)])
XY = np.stack([UV[:, 1], -(UV[:, 0] + UV[:, 1] / 2)], axis=1) * SPACING_DEG      # degrees, x right, y up
N = len(UV)


def directions(samples=7):
    """Unit vectors (samples, 721, 3) with x right, y up, z ahead: each ommatidium averages a few rays."""
    ring = np.radians(np.arange(samples - 1) * 360 / (samples - 1))
    offsets = np.vstack([[0, 0], 0.33 * SPACING_DEG * np.stack([np.cos(ring), np.sin(ring)], 1)])
    out = []
    for offset in offsets:
        xy = XY + offset
        theta, phi = np.radians(np.hypot(*xy.T)), np.arctan2(xy[:, 1], xy[:, 0])
        out.append(np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], 1))
    return np.array(out, np.float32)


class Eye:
    HALF_HEIGHT = 1.5

    def __init__(self, half_width, texture_seed=0, samples=7, rays=None):
        self.half_width = half_width
        rays = directions(samples) if rays is None else rays            # (samples, pixels, 3)
        self.shape = rays.shape[:2]
        self.rays = rays.reshape(-1, 3)
        self.tiles = np.random.default_rng(texture_seed).uniform(0.45, 0.85, (4, 64, 16)).astype(np.float32)
        dx, dy = self.rays[:, 0], self.rays[:, 1]
        self.inv_x = np.where(dx > 0, 1, -1) / np.maximum(np.abs(dx), 1e-6)
        self.t_y = self.HALF_HEIGHT / np.maximum(np.abs(dy), 1e-6)
        self.wall_x, self.wall_y = (dx > 0).astype(int), 2 + (dy > 0)

    def look(self, x, z, centres, radii, shades, light=1.0):
        """Luminance of every column seen from (x, 0, z), looking ahead, with the given spheres."""
        rays = self.rays
        t_x = (np.where(rays[:, 0] > 0, self.half_width, -self.half_width) - x) * self.inv_x
        side = t_x < self.t_y
        t = np.where(side, t_x, self.t_y)
        across = np.where(side, t * rays[:, 1], x + t * rays[:, 0])
        wall = np.where(side, self.wall_x, self.wall_y)
        near = np.minimum(t, 200.0)
        tile = self.tiles[wall, np.floor((z + near * rays[:, 2]) * 2).astype(int) % 64,
                          np.floor(across * 2).astype(int) % 16]
        seen = 0.65 + (tile - 0.65) * np.exp(-near / 6)          # far tiles blur into the mean
        if len(centres):
            c = centres - np.array([x, 0, z], np.float32)
            along = c.astype(np.float32) @ rays.T                # (spheres, rays)
            gap = along ** 2 - ((c ** 2).sum(1) - radii ** 2)[:, None]
            hit = np.where((gap > 0) & (along > 0), along - np.sqrt(np.maximum(gap, 0)), np.inf)
            first = hit.argmin(0)
            distance = hit[first, np.arange(hit.shape[1])]
            seen = np.where(distance < t, shades[first], seen)
        return (seen.reshape(self.shape).mean(0) * light).astype(np.float32)


class Camera(Eye):
    """An ordinary camera looking ahead, 90 degrees wide: what d1 is shown."""
    PIXELS = 384

    def __init__(self, half_width, texture_seed=0):
        at = (np.arange(self.PIXELS) + 0.5) / self.PIXELS * 2 - 1
        x, y = np.meshgrid(at, -at)
        rays = np.stack([x, y, np.ones_like(x)], -1).reshape(1, -1, 3)
        super().__init__(half_width, texture_seed, rays=(rays / np.linalg.norm(rays, axis=-1, keepdims=True)).astype(np.float32))

    def photo(self, *scene):
        light = self.look(*scene).reshape(self.PIXELS, self.PIXELS)
        return np.rint(np.clip(light, 0, 1) * 255).astype(np.uint8)
