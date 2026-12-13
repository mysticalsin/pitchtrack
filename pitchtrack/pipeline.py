"""The whole run as one function, shared by the command line and the web app.

    run(video, config, out, on_status=..., on_preview=...)

on_status(stage, done, total) reports progress; stages are "detect", "track", "intercept",
"render", "done". on_preview(image) receives BGR frames to show while it works: during
detection, the frame with the registered pitch lines and the detections plus a radar of
positions in metres; during rendering, the finished frames. should_stop() is checked every
frame; when it returns True the run stops with Cancelled.
"""

from __future__ import annotations

import csv
import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from .analyze import perceive, track_and_measure
from .detect import DetectorConfig, HybridDetector
from .intercept import analyse as intercepts, highlights, summarise
from .pitch import Pitch, Radar
from .render import Renderer

STAGES = ("detect", "track", "intercept", "render", "done")


class Cancelled(Exception):
    pass


def _noop(*_a, **_k):
    return None


def detection_preview(frame: np.ndarray, pitch: Pitch, radar: Radar, H: np.ndarray, xyxy: np.ndarray,
                      pos: np.ndarray, width: int = 1280) -> np.ndarray:
    """What pass 1 sees: the pitch lines where the camera registration puts them, every
    detection, and a radar of the detections in metres."""
    img = frame.copy()
    for m in pitch.marking_polylines():
        px = pitch.project(H, m)
        px = px[np.all(np.isfinite(px), axis=1)]
        if len(px) > 1:
            cv2.polylines(img, [px.astype(np.int32)], False, (255, 210, 0), 3, cv2.LINE_AA)
    for x1, y1, x2, y2 in xyxy.astype(int):
        cv2.rectangle(img, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (255, 255, 255), 3, cv2.LINE_AA)
    s = width / img.shape[1]
    img = cv2.resize(img, (width, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    rad = radar.base.copy()
    for u, v in radar.to_px(pos).astype(int) if len(pos) else []:
        cv2.circle(rad, (int(u), int(v)), 7, (255, 255, 255), -1, cv2.LINE_AA)
    rw = width // 4
    rad = cv2.resize(rad, (rw, int(rad.shape[0] * rw / rad.shape[1])), interpolation=cv2.INTER_AREA)
    h, w = rad.shape[:2]
    img[-h - 12:-12, -w - 12:-12] = rad
    return img


def run(video: str, config: str, out: str | Path, *, weights: str = "weights/yolo11m.pt",
        device: str | None = None, max_frames: int | None = None, cache: str | Path | None = None,
        credit: str = "", defender_kmh: float = 25.2, on_status=None, on_preview=None,
        should_stop=None) -> dict:
    """Detect (or load cached detections from `cache`), track, test interceptions, render.
    Returns the output paths and summary lines."""
    on_status, on_preview, should_stop = on_status or _noop, on_preview or _noop, should_stop or (lambda: False)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pitch = Pitch.from_config(config)

    if cache and Path(cache).exists():
        P = pickle.loads(Path(cache).read_bytes())
        if max_frames:
            P.H, P.boxes, P.conf = P.H[:max_frames], P.boxes[:max_frames], P.conf[:max_frames]
            P.pos, P.kit = P.pos[:max_frames], P.kit[:max_frames]
            P.ball = {f: b for f, b in P.ball.items() if f < max_frames}
            P.residuals = P.residuals[:max(0, max_frames - 1)]
    else:
        det = HybridDetector(DetectorConfig(weights=weights), device=device)
        radar = Radar(pitch, px_per_m=8)

        def on_frame(f, total, frame, H, xyxy, pos):
            if should_stop():
                raise Cancelled()
            on_status("detect", f + 1, total)
            on_preview(detection_preview(frame, pitch, radar, H, xyxy, pos))

        on_status("detect", 0, 0)
        P = perceive(video, pitch, det, max_frames=max_frames, on_frame=on_frame)
        (out / "perception.pkl").write_bytes(pickle.dumps(P))

    on_status("track", 0, 1)
    a = track_and_measure(P, pitch)
    on_status("intercept", 0, 1)
    chaser_ms = defender_kmh / 3.6
    pairs = intercepts(a, chaser_ms=chaser_ms)
    summary = summarise(pairs, chaser_ms=chaser_ms)
    _write_csv(a, out / "tracks.csv")
    _write_intercepts(a, pairs, out / "intercepts.csv")
    _write_summary(a, out / "summary.txt", summary)
    fly = np.mean([p.t_dragonfly is not None for p in pairs]) if pairs else 0
    chs = np.mean([p.t_pursuit is not None for p in pairs]) if pairs else 0
    clip_stat = f"{len(pairs):,} moments on this clip, caught in 3 s: dragonfly line {fly:.0%}, chasing {chs:.0%}"

    r = Renderer(a, pitch, credit=credit, intercepts=highlights(pairs), clip_stat=clip_stat,
                 defender_kmh=defender_kmh)
    r.trajectories_png(out / "trajectories.png")
    r.heatmap_png(out / "heatmaps.png")
    cap = cv2.VideoCapture(video)
    land = FFmpegWriter(out / "pitchtrack_16x9.mp4", (1920, 1080), a.fps)
    vert = FFmpegWriter(out / "pitchtrack_9x16.mp4", (1080, 1920), a.fps)
    try:
        for f in range(a.n_frames):
            if should_stop():
                raise Cancelled()
            ok, frame = cap.read()
            if not ok:
                break
            L, V = r.landscape(frame, f), r.vertical(frame, f)
            land.write(L)
            vert.write(V)
            on_status("render", f + 1, a.n_frames)
            if f % 3 == 0:
                on_preview(L)
            if f == a.n_frames // 2:
                cv2.imwrite(str(out / "still_16x9.jpg"), L, [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(str(out / "still_9x16.jpg"), V, [cv2.IMWRITE_JPEG_QUALITY, 92])
    finally:
        land.close()
        vert.close()
        cap.release()
    on_status("done", 1, 1)
    files = ["pitchtrack_16x9.mp4", "pitchtrack_9x16.mp4", "still_16x9.jpg", "still_9x16.jpg", "trajectories.png",
             "heatmaps.png", "summary.txt", "tracks.csv", "intercepts.csv"]
    return {"out": str(out), "files": [f for f in files if (out / f).exists()],
            "summary": (out / "summary.txt").read_text(), "tracks": len(np.unique(a.rows["track"])),
            "frames": a.n_frames, "fps": a.fps, "moments": len(pairs),
            "dragonfly_rate": float(fly), "chasing_rate": float(chs)}


class FFmpegWriter:
    """H.264 / yuv420p / faststart: plays everywhere, including the LinkedIn uploader."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float, crf: int = 18):
        w, h = size
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def write(self, img: np.ndarray) -> None:
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed")


def _write_csv(a, path: Path) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "track", "group", "x_m", "y_m", "speed_kmh", "x1", "y1", "x2", "y2"])
        for r in a.rows:
            f, t = int(r["frame"]), int(r["track"])
            v = a.speed_kmh.get((f, t))
            w.writerow([f, f"{f / a.fps:.3f}", t, a.names[a.groups.get(t, 0)], f"{r['px']:.2f}", f"{r['py']:.2f}",
                        "" if v is None else f"{v:.1f}", *(f"{r[k]:.0f}" for k in ("x1", "y1", "x2", "y2"))])


def _write_intercepts(a, pairs, path: Path) -> None:
    """Every runner/defender what-if, one row each: the data behind the summary percentages."""
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "runner", "runner_team", "defender", "start_m", "angle_deg",
                    "dragonfly_s", "chasing_s"])
        for p in pairs:
            w.writerow([p.frame, f"{p.frame / a.fps:.3f}", p.target, a.names[a.groups[p.target]], p.chaser,
                        f"{p.start_m:.1f}", f"{p.angle_deg:.0f}",
                        "" if p.t_dragonfly is None else f"{p.t_dragonfly:.2f}",
                        "" if p.t_pursuit is None else f"{p.t_pursuit:.2f}"])


def _write_summary(a, path: Path, extra: list[str] = ()) -> None:
    res = np.array(a.registration_residual_px, float)
    lines = [
        f"frames: {a.n_frames} @ {a.fps:.0f} fps, tracks kept: {len(np.unique(a.rows['track']))}",
        f"pitch registration residual (px): median {np.nanmedian(res):.2f}, p95 {np.nanpercentile(res, 95):.2f}",
        f"ball seen in {len(a.ball)} frames",
        "track  group    frames  distance_m  top_speed_kmh",
    ]
    for t in sorted(a.distance_m):
        n = int((a.rows["track"] == t).sum())
        lines.append(f"{t:5d}  {a.names[a.groups.get(t, 0)]:7s}  {n:6d}  {a.distance_m[t]:10.1f}  {a.top_speed_kmh[t]:13.1f}")
    lines += ["", *extra]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), file=sys.stderr)


