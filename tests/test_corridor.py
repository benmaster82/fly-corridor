"""python -m pytest tests      (numpy, scipy and pillow; no model, no GPU)"""
import base64
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corridor import reflex  # noqa: E402
from corridor.eye import N, UV, XY, Camera, Eye  # noqa: E402
from corridor.planner import Chat, D1Eyes, Scripted  # noqa: E402
from corridor.run import run, taken  # noqa: E402
from corridor.world import DT, SPEED, Ball, World  # noqa: E402

NONE = np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)


def ball(x, z, r=0.35, shade=0.0):
    return np.array([[x, 0, z]], np.float32), np.array([r], np.float32), np.array([shade], np.float32)


# -- the eye
def test_lattice():
    assert N == 721 and np.array_equal(UV, UV[np.lexsort((UV[:, 1], UV[:, 0]))])
    assert np.abs(XY).max() < 76


def test_a_ball_appears_at_its_true_angle_and_size():
    eye = Eye(2.0)
    empty = eye.look(0, 0, *NONE)
    assert np.isfinite(empty).all() and 0.4 < empty.min() and empty.max() < 0.9
    dark = XY[eye.look(0, 0, *ball(1.0, 1.0, r=0.4)) < empty - 0.3]       # 45 degrees right
    assert dark[:, 0].mean() == pytest.approx(45, abs=4) and dark[:, 1].mean() == pytest.approx(0, abs=4)
    half = np.degrees(np.arcsin(0.4 / np.sqrt(2)))
    assert np.hypot(*(dark - dark.mean(0)).T).max() == pytest.approx(half, abs=6)


# -- the motion detectors
def grating(direction, steps=60):
    angle = np.radians(direction)
    along = XY @ [np.cos(angle), np.sin(angle)]
    return [0.5 + 0.3 * np.sin(np.radians(360 / 40 * (along - 60 * k * DT))) for k in range(steps)]


@pytest.mark.parametrize("channel, direction", list(enumerate([0, 180, 90, 270])))
def test_hrc_prefers_its_direction(channel, direction):
    front = reflex.HRC()
    total = sum(front.step(light) for light in grating(direction))
    for half in (total[:4], total[4:]):
        assert half.mean(1).argmax() == channel


def looming(light_of, steps=70):
    r = reflex.Looming(reflex.HRC())
    return max(r.step(light_of(k), None)[0] for k in range(steps))


def test_looming_beats_receding_and_light_changes():
    eye = Eye(2.0)
    path = [3.5 - 3.5 * 0.9 * k / 69 for k in range(70)]
    towards = looming(lambda k: eye.look(0, 0, *ball(0, path[k])))
    away = looming(lambda k: eye.look(0, 0, *ball(0, path[69 - k])))
    flash = looming(lambda k: eye.look(0, 0, *NONE, light=1.0 if k < 35 else 0.6))
    assert towards > 3 * away and towards > 3 * flash


# -- the world
def test_same_seed_same_run():
    assert {k: v for k, v in run(3, seconds=8).items() if k != "reflex_ms"} == \
           {k: v for k, v in run(3, seconds=8).items() if k != "reflex_ms"}


def test_will_hit():
    w = World(0)
    assert w.will_hit(Ball(0, 3, 0, -4)) == pytest.approx(3 / (4 + SPEED), abs=0.01)
    assert w.will_hit(Ball(1.5, 3, 0, -4)) is None and w.will_hit(Ball(0, -1, 0, -4)) is None


def test_an_aimed_ball_hits_an_agent_that_stays():
    w = World(0)
    w.balls, w.throws, w.lights = [], [(0.1, 1.0, 4.0, 0.0, 0.08)], [(0, 1.0)]
    for _ in range(200):
        w.step(0)
    assert w.collisions == {"thrown": 1, "hanging": 0}


# -- the agent
def test_a_perfect_reflex_helps():
    hits = lambda r: sum(run(s, r and reflex.make(r), 0.5)["collisions"] for s in range(6))     # noqa: E731
    assert hits("oracle") < hits(None) / 2


def test_planner_answers_late():
    record = []
    result = run(1, planner=Scripted(1.0), seconds=3, record=record)
    assert result["planner_s"] == 1.0 and result["decisions"] in (3, 4)
    assert all(r["lane"] == 0 for r in record if r["t"] < 1.0)


@pytest.fixture
def llm():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            server.prompt = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][0]["content"]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": server.reply}}]}).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_llm_planner(llm):
    chat = Chat(f"http://127.0.0.1:{llm.server_port}/v1", "m")
    seen = {"x": 0.2, "balls": [(0.1, 4.0)]}
    llm.reply = 'I go left. {"lane": 1, "calm": true}'
    assert chat.decide(seen)[:2] == (-1.6, True)
    assert "Lane 3: ball 4.0 m ahead" in llm.prompt and "Lane 2: free" in llm.prompt and "in lane 3" in llm.prompt
    for llm.reply in ('{"lane": 9}', "no idea"):
        assert chat.decide(seen)[:2] == (-1.6, False)        # no usable answer: keeps its lane
    assert chat.failures == 2


def test_flyvis_matrix_follows_the_equation(tmp_path):
    """One neuron a column, a second fed by it: v += gain * (-v + bias + W relu(v) + light)."""
    sp = pytest.importorskip("scipy.sparse")
    w = sp.csr_matrix(([2.0], ([721], [0])), shape=(5768, 5768), dtype=np.float32)
    column = np.zeros(5768, int)
    column[:721] = np.arange(1, 722)
    np.savez(tmp_path / "f.npz", data=w.data, indices=w.indices, indptr=w.indptr, bias=np.full(5768, 0.1, np.float32),
             gain=np.full(5768, 0.5, np.float32), state=np.zeros(5768, np.float32), column=column,
             grid=np.arange(5768).reshape(8, 721), preferred=reflex.HRC_PREFERRED, weight=np.ones(8))
    f = reflex.FlyVis(tmp_path / "f.npz")
    f._start()
    f._run(np.full(721, 0.5, np.float32))
    out = f._run(np.full(721, 0.5, np.float32))
    assert out[0, 0] == pytest.approx(0.45) and out[1, 0] == pytest.approx(0.05 / 2 + 0.05 + 0.5 * 2 * 0.3)


# -- d1 as the planner's eyes
def test_a_box_gives_back_the_ball():
    """Boxes measured on the camera's own picture place the ball where it is."""
    camera = Camera(2.0)
    for x, z in ((0.0, 3.0), (-1.0, 4.0), (0.8, 2.0)):
        photo = camera.photo(0.3, 0, *ball(x, z, r=0.35))
        rows, cols = np.nonzero(photo < 20)
        box = {"top": rows.min() / 384, "bottom": (rows.max() + 1) / 384, "left": cols.min() / 384, "right": (cols.max() + 1) / 384}
        assert D1Eyes.place(box, 0.3) == (pytest.approx(x, abs=0.15), pytest.approx(z, rel=0.12))


def test_a_run_through_d1(llm):
    """A stand-in for Pithos that boxes the darkest and brightest shapes in the picture."""
    class See(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/systemone" and body["questions"]["balls"]["type"] == "boxes" and len(body["images"]) == 1
            photo = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["images"][0].split(",")[1]))).convert("L"))
            shapes = ndimage.find_objects(ndimage.label((photo < 40) | (photo > 235))[0])
            boxes = [{"box": {"top": r.start / 384, "bottom": r.stop / 384, "left": c.start / 384, "right": c.stop / 384},
                      "found": 0.9} for r, c in shapes if r.stop - r.start > 5]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"answers": {"balls": {"type": "boxes", "boxes": boxes, "count": len(boxes)}}}).encode())

        log_message = lambda *a: None       # noqa: E731

    llm.RequestHandlerClass = See
    eyes = D1Eyes(f"http://127.0.0.1:{llm.server_port}", Scripted(1.0))
    run(1, planner=eyes, seconds=5)
    assert eyes.asked > 20 and eyes.failures == 0
    assert eyes.seen > 5 * eyes.missed           # the stand-in loses a white ball when the light dims


def test_d1_not_answering_is_counted():
    eyes = D1Eyes("http://127.0.0.1:9", Scripted(1.0), timeout=1)
    lane, _, _ = eyes.decide({"x": 0.0, "balls": [], "photo": np.zeros((384, 384), np.uint8)})
    assert eyes.failures == 1 and abs(lane) < 0.2


def test_the_map_turns_a_jump_away_from_a_ball():
    w = World(0)
    assert taken(w, 1, [(0.9, 1.0)]) and not taken(w, -1, [(0.9, 1.0)])
    assert not taken(w, 1, [(0.9, 4.0)]) and not taken(w, 1, [(0.9, -1.0)])       # far ahead, or already behind


def test_the_trained_readout_helps():
    limit = json.loads((Path(__file__).resolve().parents[1] / "thresholds.json").read_text())["hrc-net"]
    hits = lambda net: sum(run(s, net and reflex.make("hrc-net"), limit, Scripted(1.0), share=True)["collisions"]      # noqa: E731
                           for s in range(200, 205))
    assert hits(True) < hits(False)
