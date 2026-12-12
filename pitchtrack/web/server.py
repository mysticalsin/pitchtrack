"""PitchTrack Studio: a local web page to run PitchTrack on your own clip and watch it work.

Standard library only. Binds to 127.0.0.1. See DESIGN.md.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from ..pitch import LANDMARKS_M, Pitch

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
MAX_UPLOAD = 8 * 1024 ** 3
SAMPLE_VIDEO = ROOT / "data" / "drone_match.mp4"
SAMPLE_CONFIG = ROOT / "configs" / "drone_match.json"
SAMPLE_CACHE = ROOT / "outputs" / "perception.pkl"
SAMPLE_CREDIT = "Footage: Vitaliy Haiduk via Pexels (Pexels License)"


class BadRequest(Exception):
    pass


def probe(path: Path) -> dict:
    """Open a clip with OpenCV; size, fps, frames, duration, or BadRequest in plain words."""
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not ok:
        raise BadRequest("OpenCV could not read a frame from this file. Try an H.264 .mp4.")
    h, w = frame.shape[:2]
    return {"width": w, "height": h, "fps": round(fps, 3), "frames": n, "seconds": round(n / fps, 1)}


def first_frame(path: Path) -> np.ndarray:
    ok, frame = cv2.VideoCapture(str(path)).read()
    if not ok:
        raise BadRequest("could not read the first frame")
    return frame


def write_config(path: Path, points: dict, width: float, depth: float = 40.0) -> None:
    path.write_text(json.dumps({"calibration_points": points, "pitch_width_m": width,
                                "radar_depth_m": depth}, indent=2))


def check_points(points: dict) -> dict:
    if not isinstance(points, dict):
        raise BadRequest("points must be an object of landmark name -> [x, y]")
    clean = {}
    for name, xy in points.items():
        if name not in LANDMARKS_M:
            raise BadRequest(f"unknown landmark {name!r}")
        if not (isinstance(xy, (list, tuple)) and len(xy) == 2 and all(isinstance(v, (int, float)) for v in xy)):
            raise BadRequest(f"{name}: expected [x, y] in pixels")
        clean[name] = [float(xy[0]), float(xy[1])]
    if len(clean) < 4:
        raise BadRequest("click at least 4 landmarks (6 or more is better)")
    return clean


def calibration_check(frame: np.ndarray, points: dict, width: float, tmp: Path) -> tuple[np.ndarray, float | None]:
    """Fit the homography, draw the regulation markings back onto the frame. Returns the overlay
    and the mean landmark error in metres (None with exactly 4 points: an exact fit, no check)."""
    write_config(tmp, points, width)
    pitch = Pitch.from_config(tmp)
    img = frame.copy()
    for m in pitch.marking_polylines():
        px = pitch.project(np.eye(3), m)
        px = px[np.all(np.isfinite(px), axis=1) & (np.abs(px) < 1e5).all(axis=1)]
        if len(px) > 1:
            cv2.polylines(img, [px.astype(np.int32)], False, (255, 210, 0), 4, cv2.LINE_AA)
    names = list(points)
    img_pts = np.array([points[n] for n in names], np.float64).reshape(-1, 1, 2)
    world = cv2.perspectiveTransform(img_pts, pitch.H_ref_to_pitch).reshape(-1, 2)
    err = float(np.mean(np.hypot(*(world - np.array([LANDMARKS_M[n] for n in names])).T)))
    for x, y in img_pts.reshape(-1, 2).astype(int):
        cv2.circle(img, (int(x), int(y)), 12, (60, 230, 255), 4, cv2.LINE_AA)
    return img, (err if len(names) > 4 else None)


@dataclass
class Clip:
    id: str
    path: Path
    name: str
    info: dict
    sample: bool = False

    def public(self) -> dict:
        return {"id": self.id, "name": self.name, "sample": self.sample, **self.info}


@dataclass
class Job:
    id: str
    clip: Clip
    out: Path
    state: str = "queued"  # queued, running, done, error, cancelled
    stage: str = ""
    done: int = 0
    total: int = 0
    started: float = field(default_factory=time.time)
    stage_started: float = field(default_factory=time.time)
    message: str = ""
    result: dict | None = None
    preview: bytes | None = None
    preview_seq: int = 0
    stop: bool = False
    cached: bool = False
    cond: threading.Condition = field(default_factory=threading.Condition)

    def status(self) -> dict:
        el = time.time() - self.stage_started
        rate = self.done / el if el > 0 and self.done else 0.0
        eta = (self.total - self.done) / rate if rate and self.total else None
        return {"id": self.id, "clip": self.clip.public(), "state": self.state, "stage": self.stage,
                "done": self.done, "total": self.total, "fps": round(rate, 2),
                "eta_s": None if eta is None else round(eta), "elapsed_s": round(time.time() - self.started),
                "message": self.message, "cached": self.cached, "result": self.result,
                "files_base": f"/runs/{self.id}/"}


class App:
    """Clips, jobs and the one worker. `run_fn` is the pipeline (injected so tests can fake it)."""

    def __init__(self, runs: Path, run_fn=None, weights: str | None = None):
        if run_fn is None:
            from ..pipeline import run as run_fn
        self.run_fn = run_fn
        self.runs = runs
        (runs / "uploads").mkdir(parents=True, exist_ok=True)
        self.weights = weights or str(ROOT / "weights" / "yolo11m.pt")
        self.clips: dict[str, Clip] = {}
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        if SAMPLE_VIDEO.exists():
            try:
                self.clips["sample"] = Clip("sample", SAMPLE_VIDEO, "Sample: drone match (Pexels)",
                                            probe(SAMPLE_VIDEO), sample=True)
            except BadRequest:
                pass

    # ---- clips -----------------------------------------------------------
    def add_clip(self, path: Path, name: str) -> Clip:
        clip = Clip(uuid.uuid4().hex[:10], path, name, probe(path))
        self.clips[clip.id] = clip
        return clip

    def clip(self, cid: str) -> Clip:
        if cid not in self.clips:
            raise BadRequest("unknown clip")
        return self.clips[cid]

    def sample_config(self) -> dict:
        if not SAMPLE_CONFIG.exists():
            return {"calibration_points": {}, "pitch_width_m": 68.0}
        return json.loads(SAMPLE_CONFIG.read_text())

    # ---- jobs ------------------------------------------------------------
    def start(self, body: dict) -> Job:
        clip = self.clip(str(body.get("clip", "")))
        points = check_points(body.get("points"))
        width = float(body.get("width") or 68.0)
        if not 40 <= width <= 100:
            raise BadRequest("pitch width should be between 40 and 100 m")
        kmh = float(body.get("defender_kmh") or 25.2)
        if not 10 <= kmh <= 40:
            raise BadRequest("defender speed should be between 10 and 40 km/h")
        max_s = body.get("max_seconds")
        max_frames = int(float(max_s) * clip.info["fps"]) if max_s else None
        if max_frames is not None and max_frames < 30:
            raise BadRequest("process at least 1 second")
        with self.lock:
            if any(j.state in ("queued", "running") for j in self.jobs.values()):
                raise BadRequest("a run is already going: wait for it or cancel it")
            jid = uuid.uuid4().hex[:10]
            job = Job(jid, clip, self.runs / jid)
            job.out.mkdir(parents=True)
            self.jobs[job.id] = job
        config = job.out / "calibration.json"
        stock = self.sample_config()
        cache = None
        # Cached detections are only valid for the sample clip with its stock calibration.
        if (clip.sample and body.get("use_cache", True) and SAMPLE_CACHE.exists()
                and points == stock["calibration_points"] and width == stock["pitch_width_m"]):
            cache = SAMPLE_CACHE
            job.cached = True
        write_config(config, points, width)
        credit = SAMPLE_CREDIT if clip.sample else ""
        threading.Thread(target=self._work, args=(job, config, max_frames, cache, kmh, credit), daemon=True).start()
        return job

    def _work(self, job: Job, config: Path, max_frames, cache, kmh, credit) -> None:
        job.state = "running"

        def on_status(stage, done, total):
            if stage != job.stage:
                job.stage, job.stage_started = stage, time.time()
            job.done, job.total = done, total

        def on_preview(img):
            w = img.shape[1]
            if w > 1280:
                img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / w)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with job.cond:
                    job.preview, job.preview_seq = buf.tobytes(), job.preview_seq + 1
                    job.cond.notify_all()

        try:
            job.result = self.run_fn(str(job.clip.path), str(config), job.out, weights=self.weights,
                                     max_frames=max_frames, cache=cache, credit=credit, defender_kmh=kmh,
                                     on_status=on_status, on_preview=on_preview, should_stop=lambda: job.stop)
            job.state = "done"
        except Exception as e:  # noqa: BLE001 - reported to the page
            if type(e).__name__ == "Cancelled":
                job.state, job.message = "cancelled", "stopped"
            else:
                job.state, job.message = "error", f"{type(e).__name__}: {e}"
                traceback.print_exc()
        finally:
            with job.cond:
                job.cond.notify_all()

    def job(self, jid: str) -> Job:
        if jid not in self.jobs:
            raise BadRequest("unknown job")
        return self.jobs[jid]


def safe_join(base: Path, rel: str) -> Path | None:
    """base/rel if it stays inside base, else None."""
    try:
        p = (base / rel).resolve()
    except (OSError, ValueError):
        return None
    return p if p.is_file() and base.resolve() in p.parents else None


class Handler(BaseHTTPRequestHandler):
    app: App
    server_version = "PitchTrackStudio/1.0"

    def log_message(self, fmt, *args):  # quieter: only errors
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    # ---- plumbing --------------------------------------------------------
    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, msg):
        self._json({"error": msg}, status)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            raise BadRequest("request too large")
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            raise BadRequest("expected JSON")

    def _jpeg(self, img, quality=88):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        data = buf.tobytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path):
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
        start, end = 0, size - 1
        if rng and (rng.group(1) or rng.group(2)):
            if rng.group(1):
                start = int(rng.group(1))
                end = int(rng.group(2)) if rng.group(2) else size - 1
            else:
                start = max(0, size - int(rng.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as fh:
            fh.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = fh.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _route(self, method):
        u = urlparse(self.path)
        parts = [p for p in u.path.split("/") if p]
        try:
            return self._dispatch(method, parts, parse_qs(u.query))
        except BadRequest as e:
            self._error(400, str(e))
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def do_PUT(self):
        self._route("PUT")

    def do_HEAD(self):
        path = urlparse(self.path).path
        ok = path == "/" or (path.startswith("/static/") and safe_join(STATIC, path[len("/static/"):]))
        self.send_response(200 if ok else 404)
        self.send_header("Content-Type", "text/html" if path == "/" else "application/octet-stream")
        self.send_header("Content-Length", "0")
        self.end_headers()

    # ---- routes ----------------------------------------------------------
    def _dispatch(self, method, parts, q):
        app = self.app
        if method == "GET" and not parts:
            return self._file(STATIC / "index.html")
        if method == "GET" and parts[0] == "static" and len(parts) >= 2:
            p = safe_join(STATIC, "/".join(parts[1:]))
            return self._file(p) if p else self._error(404, "not found")
        if method == "GET" and parts[0] == "runs" and len(parts) >= 3:
            p = safe_join(app.runs, "/".join(parts[1:]))
            return self._file(p) if p else self._error(404, "not found")
        if parts[0] != "api":
            return self._error(404, "not found")
        r = parts[1:]

        if method == "GET" and r == ["landmarks"]:
            cfg = app.sample_config()
            return self._json({"landmarks": {k: list(v) for k, v in LANDMARKS_M.items()},
                               "sample_points": cfg["calibration_points"], "sample_width": cfg["pitch_width_m"]})
        if method == "GET" and r == ["clips"]:
            return self._json({"clips": [c.public() for c in app.clips.values()]})
        if method == "PUT" and r == ["upload"]:
            name = Path((q.get("name") or ["clip.mp4"])[0]).name
            ext = Path(name).suffix.lower()
            if ext not in VIDEO_EXT:
                raise BadRequest(f"not a video file ({', '.join(sorted(VIDEO_EXT))})")
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_UPLOAD:
                raise BadRequest("empty file, or larger than 8 GB")
            dest = app.runs / "uploads" / f"{uuid.uuid4().hex[:10]}{ext}"
            with dest.open("wb") as fh:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    fh.write(chunk)
                    left -= len(chunk)
            if left:
                dest.unlink(missing_ok=True)
                raise BadRequest("upload was cut off")
            try:
                clip = app.add_clip(dest, name)
            except BadRequest:
                dest.unlink(missing_ok=True)
                raise
            return self._json(clip.public())
        if method == "POST" and r == ["clips"]:
            raw = str(self._body().get("path", "")).strip().strip("'\"")
            p = Path(raw).expanduser()
            if not raw or not p.is_file():
                raise BadRequest("no file at that path")
            if p.suffix.lower() not in VIDEO_EXT:
                raise BadRequest(f"not a video file ({', '.join(sorted(VIDEO_EXT))})")
            return self._json(app.add_clip(p.resolve(), p.name).public())
        if method == "GET" and len(r) == 3 and r[0] == "clips" and r[2] == "frame.jpg":
            return self._jpeg(first_frame(app.clip(r[1]).path))
        if method == "POST" and r == ["calibrate"]:
            body = self._body()
            clip = app.clip(str(body.get("clip", "")))
            points = check_points(body.get("points"))
            width = float(body.get("width") or 68.0)
            tmp = app.runs / "uploads" / f"cal-{uuid.uuid4().hex[:8]}.json"
            try:
                img, err = calibration_check(first_frame(clip.path), points, width, tmp)
            finally:
                tmp.unlink(missing_ok=True)
            img = cv2.resize(img, (1280, int(img.shape[0] * 1280 / img.shape[1])), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return self._json({"error_m": err, "points": len(points),
                               "overlay": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()})
        if method == "POST" and r == ["jobs"]:
            return self._json(app.start(self._body()).status())
        if method == "GET" and len(r) == 2 and r[0] == "jobs":
            return self._json(app.job(r[1]).status())
        if method == "POST" and len(r) == 3 and r[0] == "jobs" and r[2] == "cancel":
            job = app.job(r[1])
            job.stop = True
            return self._json(job.status())
        if method == "GET" and len(r) == 3 and r[0] == "jobs" and r[2] == "live.mjpg":
            return self._mjpeg(app.job(r[1]))
        return self._error(404, "not found")

    def _mjpeg(self, job: Job):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seen = -1
        while True:
            with job.cond:
                job.cond.wait_for(lambda: job.preview_seq != seen or job.state not in ("queued", "running"),
                                  timeout=15)
                data, seen = job.preview, job.preview_seq
                finished = job.state not in ("queued", "running")
            if data:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                self.wfile.flush()
            if finished:
                return


def make_server(app: App, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"app": app})
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    return srv
