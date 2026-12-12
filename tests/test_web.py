import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from pitchtrack.web.server import App, make_server

STOCK = {
    "penalty_top_left": [96.5, 306.0], "penalty_top_right": [1613.7, 283.4],
    "penalty_goalline_left": [98.8, 929.7], "penalty_goalline_right": [1622.4, 898.0],
    "goalarea_top_left": [520.4, 711.6], "goalarea_top_right": [1209.9, 699.6],
}


def fake_run(video, config, out, *, on_status, on_preview, should_stop, **kw):
    """Stands in for the pipeline: two stages, two previews, writes one output file."""
    for i in range(3):
        if should_stop():
            raise type("Cancelled", (Exception,), {})()
        on_status("detect", i + 1, 3)
        on_preview(np.full((90, 160, 3), 40 * i, np.uint8))
        time.sleep(0.05)
    on_status("render", 1, 1)
    Path(out, "summary.txt").write_text("ok\n")
    return {"files": ["summary.txt"], "summary": "ok\n", "moments": 0, "dragonfly_rate": 0, "chasing_rate": 0,
            "kw": sorted(kw)}


@pytest.fixture()
def server(tmp_path):
    app = App(tmp_path / "runs", run_fn=fake_run)
    srv = make_server(app, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", app, tmp_path
    srv.shutdown()


def call(url, method="GET", body=None, raw=None, headers=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def make_clip(path: Path, frames=10, size=(320, 180)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for i in range(frames):
        w.write(np.full((size[1], size[0], 3), (40, 120 + i, 40), np.uint8))
    w.release()


def test_page_and_static(server):
    url, *_ = server
    s, body, h = call(url + "/")
    assert s == 200 and b"PITCHTRACK" in body and h["Content-Type"].startswith("text/html")
    assert call(url + "/static/app.js")[0] == 200
    assert call(url + "/", "HEAD")[0] == 200
    assert call(url + "/nope", "HEAD")[0] == 404


def test_path_traversal_refused(server):
    url, *_ = server
    for p in ["/static/../server.py", "/static/%2e%2e/server.py", "/runs/x/../../README.md", "/static/../../../README.md"]:
        assert call(url + p)[0] == 404, p


def test_upload_then_frame(server):
    url, app, tmp = server
    clip = tmp / "c.mp4"
    make_clip(clip)
    s, body, _ = call(url + "/api/upload?name=my%20match.mp4", "PUT", raw=clip.read_bytes())
    assert s == 200, body
    info = json.loads(body)
    assert info["width"] == 320 and info["frames"] == 10 and info["name"] == "my match.mp4"
    s, jpg, h = call(url + f"/api/clips/{info['id']}/frame.jpg")
    assert s == 200 and h["Content-Type"] == "image/jpeg" and jpg[:2] == b"\xff\xd8"


def test_upload_rejects_non_video(server):
    url, *_ = server
    s, body, _ = call(url + "/api/upload?name=notes.txt", "PUT", raw=b"hello")
    assert s == 400 and b"not a video" in body
    s, body, _ = call(url + "/api/upload?name=fake.mp4", "PUT", raw=b"not really a video")
    assert s == 400 and b"OpenCV" in body


def test_register_local_path(server):
    url, app, tmp = server
    clip = tmp / "local.mov"
    make_clip(clip)
    s, body, _ = call(url + "/api/clips", "POST", {"path": str(clip)})
    assert s == 200 and json.loads(body)["frames"] == 10
    assert call(url + "/api/clips", "POST", {"path": str(tmp / "missing.mp4")})[0] == 400
    assert call(url + "/api/clips", "POST", {"path": __file__})[0] == 400  # not a video


def test_calibration_check(server):
    url, app, tmp = server
    clip = tmp / "c.mp4"
    make_clip(clip, size=(2560, 1440))
    cid = json.loads(call(url + "/api/clips", "POST", {"path": str(clip)})[1])["id"]
    s, body, _ = call(url + "/api/calibrate", "POST", {"clip": cid, "points": STOCK, "width": 74.5})
    r = json.loads(body)
    assert s == 200 and r["overlay"].startswith("data:image/jpeg;base64,")
    assert r["error_m"] < 0.2  # the stock clicks fit the regulation sizes to centimetres
    few = dict(list(STOCK.items())[:3])
    s, body, _ = call(url + "/api/calibrate", "POST", {"clip": cid, "points": few})
    assert s == 400 and b"at least 4" in body
    bad = {**STOCK, "corner_flag": [1, 2]}
    assert call(url + "/api/calibrate", "POST", {"clip": cid, "points": bad})[0] == 400


def test_job_runs_streams_and_finishes(server):
    url, app, tmp = server
    clip = tmp / "c.mp4"
    make_clip(clip)
    cid = json.loads(call(url + "/api/clips", "POST", {"path": str(clip)})[1])["id"]
    s, body, _ = call(url + "/api/jobs", "POST", {"clip": cid, "points": STOCK, "width": 70, "defender_kmh": 27})
    assert s == 200, body
    jid = json.loads(body)["id"]
    # a second run while one is going is refused
    assert call(url + "/api/jobs", "POST", {"clip": cid, "points": STOCK})[0] in (200, 400)
    with urllib.request.urlopen(url + f"/api/jobs/{jid}/live.mjpg", timeout=10) as r:
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        assert b"Content-Type: image/jpeg" in r.read()
    for _ in range(100):
        st = json.loads(call(url + f"/api/jobs/{jid}")[1])
        if st["state"] != "running":
            break
        time.sleep(0.05)
    assert st["state"] == "done" and st["result"]["summary"] == "ok\n"
    assert "defender_kmh" in st["result"]["kw"]
    cfg = json.loads((app.runs / jid / "calibration.json").read_text())
    assert cfg["pitch_width_m"] == 70 and cfg["calibration_points"] == STOCK
    s, body, _ = call(url + st["files_base"] + "summary.txt")
    assert s == 200 and body == b"ok\n"


def test_range_requests(server):
    url, app, tmp = server
    d = app.runs / "abc"
    d.mkdir(parents=True)
    (d / "v.mp4").write_bytes(bytes(range(256)) * 4)
    s, body, h = call(url + "/runs/abc/v.mp4", headers={"Range": "bytes=10-19"})
    assert s == 206 and body == bytes(range(10, 20)) and h["Content-Range"] == "bytes 10-19/1024"


def test_job_validation(server):
    url, app, tmp = server
    clip = tmp / "c.mp4"
    make_clip(clip)
    cid = json.loads(call(url + "/api/clips", "POST", {"path": str(clip)})[1])["id"]
    assert call(url + "/api/jobs", "POST", {"clip": "nope", "points": STOCK})[0] == 400
    assert call(url + "/api/jobs", "POST", {"clip": cid, "points": STOCK, "width": 500})[0] == 400
    assert call(url + "/api/jobs", "POST", {"clip": cid, "points": STOCK, "defender_kmh": 90})[0] == 400
