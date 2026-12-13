"""Pass 1: register the camera, detect, track, and measure every player in metres.

Split in two so the slow part runs once: `perceive` touches the pixels (camera
registration, detection, kit colour) and is cached; `track_and_measure` turns
those detections into tracks, teams, speeds and distances in a second or two.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import CameraMotionEstimator, transform_boxes, transform_points
from .detect import HybridDetector
from .pitch import Pitch
from .registration import LineRefiner
from .teams import assign_teams, hue_deg, kit_colour
from .track import StabilisedByteTrack


@dataclass
class Analysis:
    fps: float
    n_frames: int
    size: tuple[int, int]
    H: np.ndarray  # (n_frames, 3, 3) image -> frame-0 pixels
    rows: np.ndarray  # structured: frame, track, x1, y1, x2, y2, px, py (metres)
    ball: dict[int, np.ndarray] = field(default_factory=dict)  # frame -> (px, py) metres
    groups: dict[int, int] = field(default_factory=dict)
    colours: dict[int, tuple] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    speed_kmh: dict[tuple[int, int], float] = field(default_factory=dict)  # (frame, track) -> km/h
    distance_m: dict[int, float] = field(default_factory=dict)
    top_speed_kmh: dict[int, float] = field(default_factory=dict)
    registration_residual_px: list[float] = field(default_factory=list)


ROW = np.dtype([("frame", "i4"), ("track", "i4"), ("x1", "f4"), ("y1", "f4"), ("x2", "f4"), ("y2", "f4"),
                ("px", "f4"), ("py", "f4")])


@dataclass
class Perception:
    """Everything that needs the pixels (slow, cached): camera, detections, kit colours."""
    fps: float
    size: tuple[int, int]
    H: np.ndarray  # (n_frames, 3, 3) image -> frame-0 pixels
    boxes: list[np.ndarray]  # per frame (n, 4) image xyxy, on-pitch players only
    conf: list[np.ndarray]
    pos: list[np.ndarray]  # per frame (n, 2) metres
    kit: list[np.ndarray]  # per frame (n, 2) Lab a*b* (NaN if no kit pixels)
    ball: dict[int, np.ndarray]
    residuals: list[float]


def perceive(video: str, pitch: Pitch, detector: HybridDetector, max_frames: int | None = None,
             progress=None, on_frame=None) -> Perception:
    """on_frame(f, total, frame, H, boxes, positions_m), if given, is called after each frame."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total = min(total, max_frames)
    ok, frame = cap.read()
    h, w = frame.shape[:2]

    cmc = CameraMotionEstimator(frame, ground_polygon_fn=pitch.ground_polygon)
    refiner = LineRefiner(pitch)
    markings = pitch.marking_polylines()

    P = Perception(fps=fps, size=(w, h), H=None, boxes=[], conf=[], pos=[], kit=[], ball={}, residuals=[])
    Hs = []
    H, f, prev_boxes = np.eye(3), 0, np.zeros((0, 4))
    while ok and f < total:
        if f > 0:
            H = cmc.update(frame, prev_boxes)
            H = refiner.refine(frame, H, prev_boxes)
            P.residuals.append(getattr(refiner, "last_residual_px", np.nan))
        Hs.append(H)

        dets, ball_px = detector(frame, pitch.ground_polygon(H, margin=1.0),
                                 [pitch.project(H, m) for m in markings])
        xyxy, conf = dets.xyxy, dets.confidence
        G = pitch.H_ref_to_pitch @ H
        centres = np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2]
        pos = transform_points(G, centres)
        on = pitch.contains(pos, margin=1.0) if len(pos) else np.zeros(0, bool)
        xyxy, conf, pos = xyxy[on], conf[on], pos[on]
        P.boxes.append(xyxy)
        P.conf.append(conf)
        P.pos.append(pos)
        P.kit.append(np.array([kit_colour(frame, b) for b in xyxy]).reshape(-1, 2))
        if ball_px is not None:
            b = transform_points(G, ball_px[None])[0]
            if pitch.contains(b[None], margin=0.5)[0]:
                P.ball[f] = b

        if f == 0:
            cmc.set_first_boxes(xyxy)
        else:
            cmc.correct(H, xyxy)
        prev_boxes = xyxy
        if progress:
            progress(f, total, len(xyxy))
        if on_frame:
            on_frame(f, total, frame, H, xyxy, pos)
        f += 1
        ok, frame = cap.read()
    cap.release()
    P.H = np.array(Hs)
    return P


def track_and_measure(P: Perception, pitch: Pitch, min_track_frames: int = 20,
                      corner_radius_m: float = 1.2) -> Analysis:
    """Fast: tracking, team assignment and kinematics from cached perception."""
    tracker = StabilisedByteTrack(fps=P.fps)
    rows, colours = [], {}
    for f, (H, xyxy, conf, pos, kit) in enumerate(zip(P.H, P.boxes, P.conf, P.pos, P.kit)):
        for tid, i in tracker.update(transform_boxes(H, xyxy), conf):
            rows.append((f, tid, *xyxy[i], *pos[i]))
            colours.setdefault(tid, []).append(kit[i])
    ball, residuals, Hs, f = P.ball, P.residuals, P.H, len(P.H)
    fps, (w, h) = P.fps, P.size

    rows = np.array(rows, ROW)
    # Corner flags stand on the pitch model's corners and can be kit-coloured: drop them.
    W = pitch.width / 2
    near_corner = np.hypot(np.abs(rows["px"]) - W, rows["py"]) < corner_radius_m
    rows = rows[~near_corner]

    # Kit colour per track; a track that never shows kit colour is not a player (cone, debris).
    track_colour = {}
    for t in np.unique(rows["track"]):
        c = np.array(colours[t])
        c = c[np.all(np.isfinite(c), axis=1)]
        if len(c) >= max(3, 0.2 * len(colours[t])):
            track_colour[int(t)] = np.median(c, axis=0)
    # A track whose median position is off the field of play (behind the goal line, past a
    # touchline) is a substitute, coach or kit bag, not a player in the match.
    for t in list(track_colour):
        r = rows[rows["track"] == t]
        if abs(np.median(r["px"])) > W or np.median(r["py"]) < 0:
            del track_colour[t]
    rows = rows[np.isin(rows["track"], list(track_colour))]

    # Teams from long tracks (robust); short fragments join the group of the closest hue.
    length = {t: int((rows["track"] == t).sum()) for t in track_colour}
    long_ = {t: c for t, c in track_colour.items() if length[t] >= min_track_frames}
    groups, team_colours, names = assign_teams(long_)
    hue = {t: hue_deg(c)[0] for t, c in track_colour.items()}
    for t in track_colour:
        if t not in groups:
            nearest = min(long_, key=lambda u: abs((hue[t] - hue[u] + 180) % 360 - 180))
            groups[t] = groups[nearest]

    # Re-link fragments of the same player (players crowd together, e.g. a goal celebration).
    link = _stitch(rows, groups, hue, P.fps)
    rows["track"] = [link.get(int(t), int(t)) for t in rows["track"]]

    # Drop flickers, renumber 1..N in order of appearance.
    ids, counts = np.unique(rows["track"], return_counts=True)
    keep = ids[counts >= min_track_frames]
    rows = rows[np.isin(rows["track"], keep)]
    first = {int(t): rows["frame"][rows["track"] == t].min() for t in keep}
    renum = {t: i + 1 for i, t in enumerate(sorted(first, key=first.get))}
    rows["track"] = [renum[int(t)] for t in rows["track"]]

    a = Analysis(fps=fps, n_frames=f, size=(w, h), H=Hs, rows=rows, ball=ball,
                 registration_residual_px=residuals)
    a.groups = {renum[t]: groups[t] for t in renum}
    used = set(a.groups.values())
    a.colours = {g: c for g, c in team_colours.items() if g in used}
    a.names = {g: n for g, n in names.items() if g in used}
    _kinematics(a)
    return a


def _stitch(rows: np.ndarray, groups: dict, hue: dict, fps: float, max_gap_s: float = 1.5,
            keeper_gap_s: float = 5.0, max_speed: float = 9.0, min_radius: float = 1.5,
            keeper_hue_deg: float = 20.0) -> dict:
    """Greedy tracklet linking. A track that ends is continued by one that starts up to
    max_gap_s later, within reach at max_speed (m/s), of the same team (or a keeper of the
    same kit hue; a keeper's colour is unique, so a longer gap is safe). Closest pairs are
    linked first. Returns {track: root track}."""
    info = {}
    for t in np.unique(rows["track"]):
        r = rows[rows["track"] == t]
        r = r[np.argsort(r["frame"])]
        xy = np.c_[r["px"], r["py"]]
        info[int(t)] = (int(r["frame"][0]), int(r["frame"][-1]), np.median(xy[:5], 0), np.median(xy[-5:], 0))

    def compatible(a, b):
        ga, gb = groups[a], groups[b]
        if ga <= 1 or gb <= 1:
            return ga == gb
        return abs((hue[a] - hue[b] + 180) % 360 - 180) < keeper_hue_deg

    pairs = []
    for a, (_, ea, _, pa) in info.items():
        for b, (sb, _, pb, _) in info.items():
            gap = (sb - ea) / fps
            limit = keeper_gap_s if groups[a] > 1 else max_gap_s
            if a != b and 0 < gap <= limit and compatible(a, b):
                d = float(np.linalg.norm(pb - pa))
                if d <= max(min_radius, max_speed * gap):
                    pairs.append((d, a, b))
    nxt, has_prev = {}, set()
    for d, a, b in sorted(pairs):
        if a not in nxt and b not in has_prev:
            nxt[a] = b
            has_prev.add(b)
    root = {}
    for t in info:
        if t in has_prev:
            continue
        cur = t
        while cur in nxt:
            cur = nxt[cur]
            root[cur] = t
    return root


def _kinematics(a: Analysis, smooth: int = 9, half_window_s: float = 0.25, max_kmh: float = 40.0) -> None:
    """Smoothed positions -> speed (km/h) per frame, distance covered and top speed per track."""
    hw = max(1, int(round(half_window_s * a.fps)))
    kernel = np.ones(smooth) / smooth
    for t in np.unique(a.rows["track"]):
        r = a.rows[a.rows["track"] == t]
        fr = r["frame"]
        # interpolate over short gaps so smoothing and speed are on a regular grid
        grid = np.arange(fr.min(), fr.max() + 1)
        x = np.interp(grid, fr, r["px"])
        y = np.interp(grid, fr, r["py"])
        pad = smooth // 2
        xs = np.convolve(np.pad(x, pad, mode="edge"), kernel, mode="valid")
        ys = np.convolve(np.pad(y, pad, mode="edge"), kernel, mode="valid")
        # distance along the path sampled at 5 Hz: summing per-frame steps would add up
        # centimetre-level jitter 30 times a second
        sub = max(1, int(round(a.fps / 5)))
        a.distance_m[int(t)] = float(np.hypot(np.diff(xs[::sub]), np.diff(ys[::sub])).sum())
        speeds, seen = [], set(fr.tolist())
        for i, g in enumerate(grid):
            lo, hi = max(0, i - hw), min(len(grid) - 1, i + hw)
            if hi - lo < hw:
                continue
            v = np.hypot(xs[hi] - xs[lo], ys[hi] - ys[lo]) / ((hi - lo) / a.fps) * 3.6
            if v <= max_kmh and g in seen:
                a.speed_kmh[(int(g), int(t))] = float(v)
                speeds.append(v)
        a.top_speed_kmh[int(t)] = float(np.percentile(speeds, 98)) if speeds else 0.0
        # keep smoothed positions for drawing
        sm = dict(zip(grid.tolist(), zip(xs.tolist(), ys.tolist())))
        idx = np.flatnonzero(a.rows["track"] == t)
        a.rows["px"][idx] = [sm[g][0] for g in fr]
        a.rows["py"][idx] = [sm[g][1] for g in fr]
