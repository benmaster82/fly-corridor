"""How long before an impact each reflex crosses its threshold, when nobody dodges: python timing.py

The table in README.md. It uses thresholds.json, and FlyVis only if flyvis.npz is there."""
import json

import numpy as np

from corridor import reflex
from corridor.run import run

STEP_MS = 20

if __name__ == "__main__":
    print(f"{'reflex':8} {'impacts':>8} {'>=300 ms':>9} {'100-300':>8} {'<100/after':>11} {'peak, ms after impact':>22}")
    for name, threshold in json.load(open("thresholds.json")).items():
        if name == "chance" or name.startswith("flyvis") and not reflex.MATRIX.exists():
            continue
        lead, peaks = [], []
        for seed in range(20_000, 20_012):
            record = []
            run(seed, reflex.make(name), float("inf"), record=record)
            level, hits = (np.array([r[k] for r in record]) for k in ("level", "hits"))
            for i in np.flatnonzero(np.diff(hits) > 0):
                now = record[i]
                ball = min(now["balls"], key=lambda b: np.hypot(b[0] - now["x"], b[1] - now["z"]))
                if not ball[3] or i < 80:                # thrown balls only
                    continue
                window = level[i - 60:i + 15]
                peaks.append((window.argmax() - 60) * STEP_MS)
                crossed = np.flatnonzero(window >= threshold)
                lead.append((60 - crossed[0]) * STEP_MS if len(crossed) else -np.inf)
        lead = np.array(lead)
        print(f"{name:8} {len(lead):8} {(lead >= 300).mean():9.0%} {((lead >= 100) & (lead < 300)).mean():8.0%} "
              f"{(lead < 100).mean():11.0%} {np.median(peaks):22.0f}")
