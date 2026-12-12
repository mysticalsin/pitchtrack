"""python -m pitchtrack.cli --video data/drone_match.mp4 --config configs/drone_match.json --out outputs"""

from __future__ import annotations

import argparse
import csv
import pickle
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .analyze import perceive, track_and_measure
from .detect import DetectorConfig, HybridDetector
from .intercept import analyse as intercepts, highlights, summarise
from .pitch import Pitch
from .render import Renderer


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


def main(argv=None):
    ap = argparse.ArgumentParser(description="Track football players in drone footage.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", required=True, help="pitch calibration JSON")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--weights", default="weights/yolo11m.pt")
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: auto)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--reuse", action="store_true",
                    help="reuse cached detections (outputs/perception.pkl): re-track and re-render only")
    ap.add_argument("--credit", default="Footage: Vitaliy Haiduk via Pexels (Pexels License)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pitch = Pitch.from_config(args.config)
    cache = out / "perception.pkl"

    if args.reuse and cache.exists():
        P = pickle.loads(cache.read_bytes())
    else:
        det = HybridDetector(DetectorConfig(weights=args.weights), device=args.device)
        t0 = time.time()

        def progress(f, total, n):
            if f % 25 == 0 or f == total - 1:
                el = time.time() - t0
                print(f"  frame {f + 1}/{total}  players {n:2d}  {el:5.0f}s elapsed", file=sys.stderr, flush=True)

        print("pass 1: register camera, detect players", file=sys.stderr)
        P = perceive(args.video, pitch, det, max_frames=args.max_frames, progress=progress)
        cache.write_bytes(pickle.dumps(P))
    print("pass 1b: track, assign teams, measure", file=sys.stderr)
    a = track_and_measure(P, pitch)
    print("pass 1c: dragonfly interception what-ifs", file=sys.stderr)
    pairs = intercepts(a)
    _write_csv(a, out / "tracks.csv")
    _write_intercepts(a, pairs, out / "intercepts.csv")
    _write_summary(a, out / "summary.txt", summarise(pairs))
    fly = np.mean([p.t_dragonfly is not None for p in pairs]) if pairs else 0
    chs = np.mean([p.t_pursuit is not None for p in pairs]) if pairs else 0
    clip_stat = f"{len(pairs):,} moments on this clip, caught in 3 s: dragonfly line {fly:.0%}, chasing {chs:.0%}"

    print("pass 2: render", file=sys.stderr)
    r = Renderer(a, pitch, credit=args.credit, intercepts=highlights(pairs), clip_stat=clip_stat)
    r.trajectories_png(out / "trajectories.png")
    r.heatmap_png(out / "heatmaps.png")
    cap = cv2.VideoCapture(args.video)
    land = FFmpegWriter(out / "pitchtrack_16x9.mp4", (1920, 1080), a.fps)
    vert = FFmpegWriter(out / "pitchtrack_9x16.mp4", (1080, 1920), a.fps)
    for f in range(a.n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        L, V = r.landscape(frame, f), r.vertical(frame, f)
        land.write(L)
        vert.write(V)
        if f == a.n_frames // 2:
            cv2.imwrite(str(out / "still_16x9.jpg"), L, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out / "still_9x16.jpg"), V, [cv2.IMWRITE_JPEG_QUALITY, 92])
    land.close()
    vert.close()
    print(f"done: {out}/pitchtrack_16x9.mp4, {out}/pitchtrack_9x16.mp4", file=sys.stderr)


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


if __name__ == "__main__":
    main()
