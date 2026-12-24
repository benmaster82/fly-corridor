<h1 align="center">fly-corridor</h1>

<p align="center"><b>Does a fly's reflex help a slow AI planner avoid collisions? A simulated benchmark.</b></p>

<p align="center">
<a href="https://github.com/benmaster82/fly-corridor/actions/workflows/tests.yml"><img src="https://github.com/benmaster82/fly-corridor/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
<img src="https://img.shields.io/badge/python-3.12-3776ab" alt="Python 3.12">
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f" alt="MIT License"></a>
<a href="https://doi.org/10.5281/zenodo.25595249"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25595249-1f6feb" alt="DOI 10.5281/zenodo.25595249"></a>
</p>

<p align="center"><a href="#findings">Findings</a> · <a href="#quick-start">Quick start</a> · <a href="#how-it-works">How it works</a> · <a href="#results">Results</a> · <a href="#limitations">Limitations</a> · <a href="#citations">Citations</a></p>

Language and vision models take a second or more to decide, and the world does not wait. fly-corridor puts a small
simulated drone in a corridor of hanging and flying balls, lets a slow planner steer it, and measures what a fast,
insect-inspired reflex adds. It is the experiment behind [facet](https://github.com/benmaster82/facet-fly), the live
webcam program.

<p align="center"><img src="docs/replay.gif" alt="The same corridor flown three times: planner alone, reflex alone, both" width="600"></p>
<p align="center"><sub>One corridor, flown three times: a scripted planner that takes 1 s (5 collisions), the <code>hrc-net</code> reflex alone (5), both together (1). Balls outlined in red are thrown at the drone. A single example, not the average.</sub></p>

The method, the results and what did not work are written up in a report:
[A fly-inspired reflex for a slow AI planner](https://doi.org/10.5281/zenodo.25595249) (Zenodo, 2026).

## Findings

<p align="center"><img src="docs/results.png" alt="Collisions per run: eight conditions with a simulated planner, and two real models without and with the reflex" width="820"></p>
<p align="center"><sub>Collisions per 30 s run. Left: 60 corridors, scripted planner at 1 s and 2.5 s (averaged), means with 95% bootstrap intervals. Right: ten corridors with real models, one thin line each, without and with the <code>flyvis-net</code> reflex; under each, the mean difference [95% interval].</sub></p>

- **A small trained network reading the motion signals cuts a slow planner's collisions by about 60%**, with a simulated
  planner and with two real models.
- **The hand-built looming circuit does not.** The motion signals already carried the warning; the circuit did not get it
  out in time.
- **The connectome gives no measurable advantage here** over a classic motion detector from the 1950s.
- **Its wiring still matters:** with the same connections sent to the wrong neighbours, the same trained readout has almost
  twice the collisions.
- **It is not shown that the planner adds much to such a reflex.** With the best connectome reflex, flying straight is
  almost as good.

## Quick start

It needs Python 3.12, NumPy, SciPy and Pillow; no GPU and no camera. It runs on Windows and Linux.

```
git clone https://github.com/benmaster82/fly-corridor.git
cd fly-corridor
pip install -r requirements.txt
python -m corridor bench --reflex hrc hrc-net --seeds 10
python -m corridor replay --reflex hrc-net --seeds 0 --latency 1
```

`bench` prints collisions per condition and writes every run to `results.csv`; `replay` draws the GIF above.

## How it works

```
             721 ommatidia ─► motion (T4/T5) ─► looming detector ─► jump aside       every 20 ms
corridor ─►                                            ▲
             picture or text ─► planner ─► lane, "calm", map of the balls            every 0.1–2.5 s
```

**The corridor.** A small drone flies ahead at 1.2 m/s and can only move sideways. Still balls hang in the way, others are
thrown at it (3–6 m/s), and the light changes.

**The planner** picks a lane, but its answer arrives late. It can be a script with a chosen delay, a language model or
d1-2B looking at pictures. It can also tune the reflex: `calm` raises its threshold by half; `map` gives it the balls
the planner knew of, so that it jumps to the free side.

**The reflex** sees only light, and takes over the body for 0.8 s when it fires.

| `--reflex` | |
|---|---|
| `hrc` | Hassenstein-Reichardt motion correlators, then LPLC2 and the Giant Fiber |
| `flyvis` | FlyVis's connectome network, then the same LPLC2 and Giant Fiber |
| `hrc-lc4`, `flyvis-lc4` | the same with LC4, looming speed, added to the Giant Fiber |
| `hrc-net`, `flyvis-net` | the same T4/T5 maps read by a small trained network: the best so far |
| `change` | a plain motion sensor |
| `chance` | jumps at random, blind: a moving target is hit less, so a reflex must beat this |
| `oracle` | reads the simulator's truth: the best a reflex could do with this body |

## Usage

```
python -m corridor calibrate                      # thresholds, on corridors kept for this only
python -m corridor bench --seeds 40               # hrc, change, chance and oracle, every planner and mode
python -m corridor replay --reflex hrc --seeds 3  # a GIF of corridor 3
python -m corridor.train hrc                      # train a readout again (needs PyTorch)
python timing.py                                  # how early each reflex reacts
python shuffle.py pairs 0 shuffle-results         # the wiring control, one version: 10 to 20 minutes on several cores
```

`thresholds.json` comes already calibrated for every reflex, and the trained readouts are in `corridor/`.
`python -m corridor bench --help` lists the other options.

### With FlyVis

The `flyvis` reflexes need `flyvis.npz`, FlyVis's trained network as one sparse matrix (45,669 neurons, 1.5 million
connections). [facet](https://github.com/benmaster82/facet-fly)'s `setup.ps1` makes it, or its README explains how by hand.
Copy it from facet's `models` folder to this one:

```
copy ..\facet\models\flyvis.npz .
```

A step takes 1 to 2 ms on one CPU core, LPLC2 included. Over 12 s of a run its voltages stayed within 0.000001 of FlyVis's
own. Do not publish the file: FlyVis states no license for its pretrained networks.

### With a language model

Any OpenAI-compatible server; its real thinking time becomes its delay. A key, if needed, goes in `LLM_API_KEY`.

```
python -m corridor bench --llm MODEL --url http://127.0.0.1:8080/v1 --reflex hrc-net --modes map --seeds 5 --workers 1
```

The model gets the scene as text, five lanes that are free or have a ball so many metres ahead, not a picture. A 30 s run
with a 1 s model is about 30 requests. Checked on ten scenes with LFM3-1.7B, Pithos and `--reasoning off`: ten usable
answers, each a best lane, though in five of them not the closest one. Given raw coordinates instead, it mixed up
distances and lanes; with its reasoning on, it had not answered after 50 s on a CPU.

### With d1 as the planner's eyes

The scripted planner is told where the balls are. With `--d1` it has to see them: d1-2B, Liquid AI's decision model,
gets a 90 degree picture of the corridor and boxes every ball, and the planner knows only those boxes. With
[Pithos](https://github.com/benmaster82/Pithos) serving d1:

```
pithos -m d1-2B-Q4_K_M.gguf --mmproj mmproj-d1-2B-F16.gguf --server --port 8096
python -m corridor bench --d1 --latency 1 --reflex hrc-net --modes map --seeds 5 --workers 1
```

d1's real answering time becomes the planner's delay. The bench also counts the balls d1 found, missed and invented. On
Windows, `run-models.ps1 -Models FOLDER` downloads Pithos and runs d1-2B and LFM3-1.7B one after the other, with the
models' `.gguf` files in `FOLDER`.

## Results

Every condition flies the same corridors, 30 s each. Intervals are 95% bootstrap intervals over corridors, and
differences are paired. The data are in [`results/`](results).

### A trained readout

`-net` keeps the T4/T5 maps and replaces LPLC2 and the Giant Fiber with a small network (48 hidden units) trained on 160
other corridors to tell whether a ball will hit within 0.7 s. `-lc4` keeps the hand-built circuit and adds the Giant
Fiber's other input, looming speed. 60 new corridors, scripted planner at 1 s and 2.5 s (averaged), with `map`; per run
(`reflexes-all.csv`):

| reflex | collisions | thrown | hanging | false jumps | against the planner alone |
|---|---:|---:|---:|---:|---:|
| none | 3.82 | 3.63 | 0.18 | 0 | |
| `flyvis` | 4.20 | 3.42 | 0.78 | 3.58 | +0.38 [+0.17, +0.59] |
| `hrc` | 3.81 | 3.05 | 0.76 | 2.62 | -0.01 [-0.26, +0.23] |
| `change` | 3.19 | 2.33 | 0.87 | 16.46 | -0.62 [-1.00, -0.24] |
| `flyvis-lc4` | 3.07 | 2.28 | 0.78 | 10.42 | -0.75 [-1.10, -0.40] |
| `hrc-lc4` | 2.81 | 2.16 | 0.65 | 6.23 | -1.01 [-1.37, -0.66] |
| **`flyvis-net`** | **1.53** | 0.97 | 0.57 | 1.48 | **-2.28 [-2.62, -1.94]** |
| **`hrc-net`** | **1.41** | 0.92 | 0.49 | 1.37 | **-2.41 [-2.73, -2.09]** |

- LC4 takes away about one collision a run, at the price of more false jumps.
- `flyvis-net` and `hrc-net` cannot be told apart (+0.12 [-0.06, +0.31]).

### With real models

10 corridors, d1-2B and LFM3-1.7B through Pithos 0.9.5 on a laptop (GTX 1650 Max-Q), `flyvis-net` with `map`
(`d1-flyvis-net-10.csv`, `lfm3-flyvis-net-10.csv`):

| planner | time to decide | alone | with the reflex | difference |
|---|---:|---:|---:|---:|
| none | | 7.1 | 2.4 | |
| d1 sees, a script plans | 2.1 s | 3.9 | 1.3 | -2.6 [-3.5, -1.7] |
| LFM3 plans, told the scene | 1.2 s | 4.3 | 1.8 | -2.5 [-3.2, -1.8] |

With either model the reflex helped in all ten corridors.

**Does the planner still add something to such a reflex?** Less clear. On the 60 simulated corridors the reflex alone,
flying straight, has 1.77 collisions with `flyvis-net` and 1.98 with `hrc-net` (`reflex-alone.csv`). The scripted planner
takes away 0.57 more with `hrc-net` [0.23, 0.92]; with `flyvis-net` 0.23, which may be nothing [-0.12, 0.60]. With the
real models, 0.85 fewer than the reflex alone, on ten corridors only [-0.25, 2.00].

### Outside the training conditions

Neither network was trained on these; 1 s planner, collisions per run on 40 corridors (`unfamiliar.csv`):

| | none | `hrc` | `change` | `hrc-lc4` | `hrc-net` | `flyvis-net` |
|---|---:|---:|---:|---:|---:|---:|
| drone at 2 m/s instead of 1.2 | 4.12 | 4.47 | 4.18 | 3.62 | 1.98 | 1.58 |
| balls of 0.25 m instead of 0.35 | 3.88 | 3.50 | 3.02 | 3.30 | 1.65 | 1.52 |

At 2 m/s `flyvis-net` does better than `hrc-net` by 0.40 [0.02, 0.78]: a hint, one comparison among several. The corridor,
its walls and its kinds of event are still the same: nothing here says how the networks do elsewhere.

### Does the fly's wiring matter?

The same readout, trained again from scratch behind FlyVis as it is and behind shuffled copies of it. 60 corridors,
scripted planner at 1 s and 2.5 s, collisions per run (`shuffle.csv`; `shuffle.py` runs it, `results/shuffle_table.py`
makes the table):

| in front of the readout | trained versions | collisions | intact FlyVis minus this |
|---|---:|---:|---:|
| FlyVis, intact | 3 | 1.66 | |
| `hrc`, the classic detector | 1 | 1.79 | -0.13 [-0.35, +0.08] |
| no network: light through time filters | 1 | 2.07 | -0.41 [-0.67, -0.14] |
| FlyVis, every connection to a random receiver | 3 | 2.38 | -0.72 [-1.27, -0.28] |
| FlyVis, right cell types, random neighbours | 5 | 3.03 | -1.37 [-1.68, -1.06] |

- The intact wiring beats both shuffles and the filtered light. It is still not shown to beat the classic detector.
- FlyVis was trained with its real wiring, and the shuffled copies were not trained again. So this shows that the trained
  network depends on who is connected to whom, not that a fly's wiring is better than another one trained as long.
- The readout is retrained here in NumPy: these numbers differ a little from `flyvis-net` and `hrc-net` above.

<details>
<summary><b>Earlier experiments: the hand-built circuit, and why it falls short</b></summary>

#### Every delay

40 corridors, scripted planner, collisions per run (`reflexes-classic.csv`, `reflexes-flyvis.csv`):

| | no planner | planner, 0.1 s | 0.3 s | 0.6 s | 1 s | 2 s | false jumps, no planner |
|---|---:|---:|---:|---:|---:|---:|---:|
| no reflex | 6.80 | 2.12 | 2.90 | 3.77 | 4.30 | 4.12 | 0 |
| `chance` | 5.80 | 2.73 | 3.15 | 3.77 | 3.85 | 4.08 | 7.15 |
| `hrc` | 4.15 | 2.45 | 2.90 | 3.30 | 3.98 | 4.10 | 1.45 |
| `flyvis` | 5.28 | 2.62 | 3.27 | 3.60 | 4.10 | 4.35 | 2.65 |
| `change` | 2.95 | 2.62 | 2.40 | 2.92 | 3.35 | 3.95 | 12.32 |
| `oracle` | 1.18 | 1.07 | 1.15 | 1.25 | 0.82 | 0.80 | 0 |

- Alone, `hrc` avoids 2.65 collisions a run compared with no reflex [2.00, 3.30], and beats `chance` by 1.65
  [0.92, 2.42].
- Added to the planner, `hrc` changes little: 0.10 fewer collisions averaged over the five delays (from 0.30 fewer to
  0.09 more). `change` does better, 0.40 fewer [0.13, 0.67], with about 16 false jumps a run.
- `flyvis` alone does 1.12 worse than `hrc` [0.68, 1.60] and cannot be told from `chance` (0.53 better, from 1.18 better
  to 0.15 worse). Added to the planner it changes nothing measurable.
- `oracle` with a 1 s planner: 3.48 fewer collisions [2.95, 3.98]. A better reflex has room to help.
- `calm` cuts `hrc`'s false jumps from about 2.5 to 1.0 a run, with no measurable change in collisions.

#### Too late for this body

First crossing of the calibrated threshold before 54 impacts of thrown balls, with nobody dodging (`timing.py`):

| | 300 ms or more | 100–300 ms | less than 100 ms, or after |
|---|---:|---:|---:|
| `hrc` | 19% | 48% | 33% |
| `flyvis` | 17% | 4% | 80% |
| `change` | 30% | 59% | 11% |

The Giant Fiber driven by FlyVis peaks 70 ms after the impact (median), and the drone needs about 0.3 s to get out of the
way. This says nothing against FlyVis as a model of the fly: a fly has another body, another scale and more circuits.

#### Real models with the hand-built circuit

20 corridors, plain `hrc` (`d1-20.csv`, `lfm3-20.csv`):

| planner | time to decide | alone | with the reflex | difference |
|---|---:|---:|---:|---:|
| none | | 6.65 | 4.35 | |
| d1 sees, a script plans | 2.5 s | 4.00 | 4.30 | +0.30 [-0.35, +0.95] |
| LFM3 plans, told the scene | 1.4 s | 4.00 | 3.60 | -0.40 [-1.05, +0.25] |

- Either planner helps: 2.65 fewer collisions a run than flying straight.
- Adding this reflex changes nothing measurable (average of the two: -0.05 [-0.55, +0.42]).
- Seen after the fact, it trades one kind for another: 0.57 fewer hits from thrown balls, 0.53 more on hanging ones. The
  jump saves the drone from one ball and drops it in front of another that the planner knew about.
- d1 found 564 of the 711 balls within 6 m (79%), with 126 boxes around nothing, in 738 pictures. LFM3 gave one unusable
  answer in 1,389.

#### Sharing the map

The trade held on 60 new corridors with the scripted planner (average of the two delays): the reflex avoids 0.73 thrown
balls a run and hits 0.57 more hanging ones. With `map` it jumps to the free side (`map.csv`):

| delay | planner alone | with the reflex | with the reflex and the map |
|---|---:|---:|---:|
| 1 s | 4.02 | 3.65 | 3.50 |
| 2.5 s | 3.93 | 3.98 | 3.73 |

The map takes away 0.20 collisions a run compared with the plain reflex [0.08, 0.33]; reflex and map together, 0.36
compared with the planner alone [0.08, 0.62]. **That second gain did not repeat** on the next 60 corridors (`hrc` in the
first table: -0.01).

</details>

## Limitations

- **The corridor was built for this question:** fast balls that a slow planner cannot see in time. It says nothing about
  how often that happens elsewhere, and it is a simulation.
- **The scripted planner never misreads the scene;** a real model will. It sees positions, not speeds.
- **The trained networks learned this corridor,** on other seeds. They have not been tried anywhere else.
- **One threshold per reflex,** chosen with the reflex alone by collisions + 0.1 × false jumps. Another price for false
  jumps gives another threshold. `hrc`'s time constants were not tuned.
- **Few corridors with real models:** ten with the best reflex, twenty with the plain one.
- **Speeds, sizes and the body** are a small drone's, not a fly's.

## Development

| Path | Contents |
|---|---|
| `corridor/world.py`, `run.py` | the corridor, and one run through it |
| `corridor/eye.py`, `reflex.py` | the 721 ommatidia, and the fast level |
| `corridor/planner.py` | the slow level: scripted, language model, d1 |
| `corridor/train.py`, `*-net.npz` | the trained readouts, and how they were made |
| `corridor/replay.py` | the GIF |
| `results/` | every run behind the tables; `plot.py` draws the figure |
| `run-models.ps1` | the runs with real models, on Windows |
| `timing.py` | how early each reflex reacts |
| `shuffle.py` | the control with shuffled wiring |

```
pip install pytest
python -m pytest tests
```

In the data, `reflex` is empty or `none` without a reflex; `calm` is called `modulate` in the older files.

## Citations

To cite fly-corridor, please use the report:

- Mallamaci, B. A fly-inspired reflex for a slow AI planner: a simulated benchmark, a wiring control, and what failed on a
  webcam. *Zenodo* (2026). https://doi.org/10.5281/zenodo.25595249

The work this is built on is in [`CITATIONS.bib`](CITATIONS.bib). Please cite first of all:

- Klapoetke, N. C. et al. Ultra-selective looming detection from radial motion opponency. *Nature* 551, 237–241 (2017).
  https://doi.org/10.1038/nature24626 (LPLC2)
- Lappalainen, J. K. et al. Connectome-constrained networks predict neural activity across the fly visual system.
  *Nature* 634, 1132–1140 (2024). https://doi.org/10.1038/s41586-024-07939-3 (FlyVis, with the `flyvis` reflexes)

## Author

Benito Mallamaci ([benmaster82](https://github.com/benmaster82)), Pandora Lab, independent researcher.

## License

The code is under the MIT License (`LICENSE`). LPLC2 and the Giant Fiber follow
facet's `fly.py`, also MIT. It includes no weights of FlyVis, d1-2B or LFM3: each keeps its own terms.
