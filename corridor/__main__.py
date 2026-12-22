"""python -m corridor calibrate | bench | replay   (see README.md)"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import reflex as reflexes
from .planner import Chat, D1Eyes, Scripted
from .run import run

CALIBRATION, HELD_OUT = 10_000, 0          # first seeds of the two sets, never mixed
THRESHOLDS = Path("thresholds.json")
FALSE_COST = 0.1                           # a false jump counts as a tenth of a collision when calibrating


def one(job):
    seed, name, threshold, latency, mode, a = job
    planner = None
    if latency == "chat":
        planner = Chat(a["url"], a["llm"], os.environ.get("LLM_API_KEY"))
    elif latency == "d1":
        planner = D1Eyes(a["d1_url"], Scripted(1.0))
    elif latency is not None:
        planner = Scripted(latency)
    result = run(seed, reflexes.make(name) if name else None, threshold, planner, mode == "calm", mode == "map",
                 a["seconds"])
    result.update(reflex=name or "", latency="" if latency is None else latency, mode=mode, threshold=threshold)
    if latency == "chat":
        result["llm_failures"] = planner.failures
    if latency == "d1":
        result.update({f"d1_{k}": getattr(planner, k) for k in ("asked", "failures", "seen", "missed", "invented")})
    return result


def many(jobs, workers):
    if workers == 1:
        return [one(j) for j in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(one, jobs, chunksize=4))


def mean_ci(values, rng=np.random.default_rng(0)):
    """Mean and its 95% bootstrap interval over runs."""
    v = np.asarray(values, float)
    low, high = np.percentile(rng.choice(v, (4000, len(v))).mean(1), [2.5, 97.5])
    return v.mean(), low, high


def read_thresholds():
    return json.loads(THRESHOLDS.read_text()) if THRESHOLDS.exists() else {}


def calibrate(args, a):
    """The threshold with the lowest collisions + 0.1 x false jumps, reflex alone, on seeds kept for this."""
    seeds = range(CALIBRATION, CALIBRATION + args.seeds)
    for name in args.reflex:
        if name == "oracle":
            continue
        record = []
        run(CALIBRATION - 1, reflexes.make(name), float("inf"), seconds=a["seconds"], record=record)
        levels = [r["level"] for r in record if r["t"] > 1]
        if name == "chance":                    # minus the chance of a jump at each step
            grid = -np.geomspace(0.08, 0.001, 12)
        elif name.endswith("-net"):             # log-odds, below zero too
            grid = np.quantile(levels, np.linspace(0.7, 0.995, 12))
        else:
            grid = np.geomspace(np.percentile(levels, 40), np.percentile(levels, 99), 12)
        rows = many([(s, name, float(t), None, "plain", a) for t in grid for s in seeds], args.workers)
        print(f"\n{name}\n{'threshold':>10} {'collisions':>11} {'false jumps':>12}")
        costs = []
        for t in grid:
            mine = [r for r in rows if r["threshold"] == float(t)]
            hits, false = (np.mean([r[k] for r in mine]) for k in ("collisions", "false_jumps"))
            costs.append(hits + FALSE_COST * false)
            print(f"{t:10.4g} {hits:11.2f} {false:12.2f}")
        best = int(np.argmin(costs))
        if best in (0, len(grid) - 1) and name != "chance":
            print("the best threshold is at the end of the range: the true best may lie beyond it")
        found = read_thresholds()
        found[name] = float(grid[best])
        THRESHOLDS.write_text(json.dumps(found, indent=1) + "\n")
        print(f"chosen: {grid[best]:.4g}, saved in {THRESHOLDS}")


def threshold_of(name):
    if name == "oracle":
        return 0.5
    found = read_thresholds()
    if name not in found:
        sys.exit(f"no threshold for {name}: run  python -m corridor calibrate --reflex {name}")
    return found[name]


def bench(args, a):
    latencies = ["chat"] if args.llm else (["d1"] if args.d1 else []) + args.latency
    conditions = [(None, None, None, "plain")] + [(None, None, d, "plain") for d in latencies]
    for name in args.reflex:
        t = threshold_of(name)
        conditions += [(name, t, None, "plain")] + [(name, t, d, m) for m in args.modes for d in latencies]
    seeds = range(HELD_OUT, HELD_OUT + args.seeds)
    rows = many([(s, n, t, d, m, a) for n, t, d, m in conditions for s in seeds], args.workers)
    out = Path(args.out)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{args.seeds} runs of {a['seconds']:g} s each; mean per run [95% interval]\n")
    print(f"{'reflex':8} {'planner':>8} {'mode':>6}  {'collisions':>20} {'thrown':>7} {'hanging':>8} {'false jumps':>12} {'ms/step':>8}")
    for k, (n, _, d, m) in enumerate(conditions):
        mine = rows[k * args.seeds:(k + 1) * args.seeds]
        c, low, high = mean_ci([r["collisions"] for r in mine])
        g = lambda key: np.mean([r[key] for r in mine])        # noqa: E731
        late = "-" if d is None else "llm" if d == "chat" else "d1" if d == "d1" else f"{d:g} s"
        print(f"{n or '-':8} {late:>8} {m:>6}  {c:6.2f} [{low:5.2f}, {high:5.2f}] {g('hit_thrown'):7.2f} "
              f"{g('hit_hanging'):8.2f} {g('false_jumps'):12.2f} {g('reflex_ms'):8.2f}")
    d1 = [r for r in rows if "d1_asked" in r]
    if d1:
        asked, failed, seen, missed, invented = (sum(r[f"d1_{k}"] for r in d1)
                                                 for k in ("asked", "failures", "seen", "missed", "invented"))
        print(f"\nd1: {asked} pictures, {failed} without an answer; balls within 6 m: {seen} found, {missed} missed, "
              f"{invented} invented")
        if failed == asked:
            print("d1 never answered: is Pithos serving it at --d1-url?")
    llm = [r for r in rows if "llm_failures" in r]
    if llm:
        print(f"\n{a['llm']}: {sum(r['llm_failures'] for r in llm)} answers without a usable lane, in {len(llm)} runs")
    real = [r for r in rows if r["latency"] in ("d1", "chat")]
    if real:
        print(f"mean time to decide: {np.average([r['planner_s'] for r in real], weights=[r['decisions'] for r in real]):.2f} s")
    print(f"\nevery run: {out}")


def main():
    ap = argparse.ArgumentParser(prog="python -m corridor", description="Does a fly's reflex help a slow planner?")
    ap.add_argument("command", choices=["calibrate", "bench", "replay"])
    ap.add_argument("--reflex", nargs="+", choices=reflexes.NAMES, default=["hrc", "change", "chance", "oracle"])
    ap.add_argument("--seeds", type=int, default=20, help="runs per condition (replay: which seed)")
    ap.add_argument("--seconds", type=float, default=30.0, help="length of a run")
    ap.add_argument("--modes", nargs="+", choices=["plain", "calm", "map"], default=["plain", "calm", "map"],
                    help="what the planner gives the reflex: nothing, a higher threshold at times, its map of the balls")
    ap.add_argument("--latency", type=float, nargs="*", default=[0.1, 0.3, 0.6, 1.0, 2.0],
                    help="thinking times of the scripted planner, seconds")
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="processes (use 1 with a real model)")
    ap.add_argument("--llm", metavar="MODEL", help="a real language model as planner, instead of the scripted one")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1", help="its OpenAI-compatible server (key in LLM_API_KEY)")
    ap.add_argument("--d1", action="store_true", help="also a planner that sees through d1 (Pithos serving it)")
    ap.add_argument("--d1-url", default="http://127.0.0.1:8096", help="where Pithos serves d1 (facet's port by default)")
    ap.add_argument("--out", help="results.csv, or replay.gif")
    args = ap.parse_args()
    a = {"seconds": args.seconds, "url": args.url, "llm": args.llm, "d1_url": args.d1_url}
    if args.command == "replay":
        from .replay import replay
        name = args.reflex[0]
        replay(args.seeds, name, threshold_of(name), args.latency[-1], a, args.out or "replay.gif")
        return
    args.out = args.out or "results.csv"
    {"calibrate": calibrate, "bench": bench}[args.command](args, a)


if __name__ == "__main__":
    main()
