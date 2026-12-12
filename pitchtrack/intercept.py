"""Dragonfly interception: could a defender have cut this runner off, and how much faster than chasing?

A dragonfly does not fly at where its prey is. It predicts where the prey is going, turns onto
that collision course, then keeps the prey at a fixed bearing: if the line of sight starts to
rotate, it turns by a multiple of that rotation (proportional navigation, the same law guided
missiles use). Constant bearing plus a shrinking range means a collision.

Here a virtual defender starts from a real defender's position and runs at a fixed speed against
the runner's *real* tracked path, with two strategies:

  pursuit    always run straight at where the runner is now (what people instinctively do)
  dragonfly  1. predict: head for the constant-velocity intercept point
             2. lock: hold the bearing to the runner constant
             3. correct: when the runner turns, turn by N times the line-of-sight rotation

Both strategies only see the runner's present position and velocity at each step, never the
future, so the comparison is fair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def intercept_point(p_target: np.ndarray, v_target: np.ndarray, p_chaser: np.ndarray, speed: float):
    """Earliest (t, point) where a chaser running straight at `speed` meets a target moving at
    constant velocity, or None if it never can. Solves |d + v t| = s t for the smallest t > 0."""
    d = np.asarray(p_target, float) - np.asarray(p_chaser, float)
    v = np.asarray(v_target, float)
    a = v @ v - speed ** 2
    b = 2 * (d @ v)
    c = d @ d
    if abs(a) < 1e-9:
        roots = [-c / b] if b < 0 else []
    else:
        disc = b * b - 4 * a * c
        if disc < 0:
            return None
        r = math.sqrt(disc)
        roots = [(-b - r) / (2 * a), (-b + r) / (2 * a)]
    roots = [t for t in roots if t > 0]
    if not roots:
        return None
    t = min(roots)
    return t, np.asarray(p_target, float) + v * t


def chase(p0: np.ndarray, speed: float, target: np.ndarray, dt: float, strategy: str,
          v_target: np.ndarray | None = None, gain: float = 4.0, capture_m: float = 1.0):
    """Simulate one chase against a target path (T, 2) sampled every dt seconds.

    Returns (capture time in s or None, chaser path (k, 2)). The chaser moves at constant speed;
    at each step it sees only where the target is at that moment."""
    x, y = float(p0[0]), float(p0[1])
    tx, ty = float(target[0][0]), float(target[0][1])
    los = math.atan2(ty - y, tx - x)
    heading = los
    if strategy == "dragonfly" and v_target is not None:
        hit = intercept_point(target[0], v_target, p0, speed)
        if hit is not None:  # 1. predict: start on the collision course
            heading = math.atan2(hit[1][1] - y, hit[1][0] - x)
    elif strategy not in ("dragonfly", "pursuit"):
        raise ValueError(strategy)

    path = [(x, y)]
    step = speed * dt
    for k in range(1, len(target)):
        tx, ty = float(target[k - 1][0]), float(target[k - 1][1])
        new_los = math.atan2(ty - y, tx - x)
        if strategy == "pursuit":
            heading = new_los
        else:  # 2. lock + 3. correct: turn by `gain` times the line-of-sight rotation
            heading += gain * (math.remainder(new_los - los, 2 * math.pi))
        los = new_los
        x += step * math.cos(heading)
        y += step * math.sin(heading)
        path.append((x, y))
        if math.hypot(float(target[k][0]) - x, float(target[k][1]) - y) <= capture_m:
            return k * dt, np.array(path)
    return None, np.array(path)


@dataclass
class Intercept:
    frame: int
    target: int
    chaser: int
    start_m: float  # distance between them at the start
    angle_deg: float  # 0 = runner coming straight at the defender, 90 = crossing, 180 = running away
    t_dragonfly: float | None
    t_pursuit: float | None
    dragonfly: np.ndarray  # chaser path (k, 2) metres
    pursuit: np.ndarray
    runner: np.ndarray  # the runner's real path over the same window
    dt: float = 1 / 30

    @property
    def saving_s(self) -> float:
        """How much sooner the dragonfly line catches; a miss counts as the end of the horizon."""
        end = len(self.runner) * self.dt
        return (self.t_pursuit or end) - (self.t_dragonfly or end)


def velocity(xy: np.ndarray, i: int, window: int, dt: float) -> np.ndarray:
    """Velocity at sample i from the last `window` samples only (backward difference): what an
    observer could know at that moment, nothing from later."""
    lo = max(0, i - window)
    if i == lo:
        return np.zeros(2)
    return (xy[i] - xy[lo]) / ((i - lo) * dt)


def track_paths(rows: np.ndarray) -> dict[int, tuple[int, np.ndarray]]:
    """Per track: (first frame, (n, 2) positions on every frame, short gaps interpolated)."""
    out = {}
    for t in np.unique(rows["track"]):
        r = rows[rows["track"] == t]
        r = r[np.argsort(r["frame"])]
        grid = np.arange(r["frame"][0], r["frame"][-1] + 1)
        out[int(t)] = (int(grid[0]), np.c_[np.interp(grid, r["frame"], r["px"]),
                                           np.interp(grid, r["frame"], r["py"])])
    return out


def analyse(a, chaser_ms: float = 7.0, horizon_s: float = 3.0, min_runner_kmh: float = 14.0,
            capture_m: float = 1.0, min_start_m: float = 3.0, max_start_m: float = 20.0,
            min_future_s: float = 1.0) -> list[Intercept]:
    """Every (runner, opponent) pair on every frame: a runner is a team player moving at
    min_runner_kmh or more; the opponent starts between min_start_m (closer is already marking,
    not intercepting) and max_start_m away. Keepers are left out: their team is not known."""
    dt = 1 / a.fps
    paths = track_paths(a.rows)
    window = max(1, int(round(0.5 * a.fps)))
    horizon = int(round(horizon_s * a.fps))
    on = {}
    for r in a.rows:
        on.setdefault(int(r["frame"]), set()).add(int(r["track"]))

    def state(t, f):
        f0, xy = paths[t]
        i = f - f0
        return xy[i], velocity(xy, i, window, dt), xy[i:i + horizon]

    out = []
    for f in range(a.n_frames):
        here = sorted(t for t in on.get(f, ()) if a.groups.get(t, 9) <= 1)
        for t in here:
            pt, vt, future = state(t, f)
            speed = float(np.hypot(*vt))
            if speed == 0 or speed * 3.6 < min_runner_kmh or len(future) < min_future_s * a.fps:
                continue
            for c in here:
                if a.groups[c] == a.groups[t]:
                    continue
                pc, _, _ = state(c, f)
                d = pt - pc
                r0 = float(np.hypot(*d))
                if not min_start_m <= r0 <= max_start_m:
                    continue
                angle = math.degrees(math.acos(float(np.clip(-(d @ vt) / (r0 * speed), -1, 1))))
                t_fly, fly = chase(pc, chaser_ms, future, dt, "dragonfly", v_target=vt, capture_m=capture_m)
                t_ch, ch = chase(pc, chaser_ms, future, dt, "pursuit", capture_m=capture_m)
                out.append(Intercept(f, t, c, r0, angle, t_fly, t_ch, fly, ch, future, dt))
    return out


def highlights(pairs: list[Intercept], min_saving_s: float = 0.2) -> dict[int, Intercept]:
    """One pair per frame for the overlay: the one where the two strategies differ most (the
    clearest picture of the idea), kept while it stays a clear case so the overlay does not
    flicker. This picks the illustration only; the statistics use every pair."""
    by_frame: dict[int, list[Intercept]] = {}
    for p in pairs:
        if p.t_dragonfly is not None:
            by_frame.setdefault(p.frame, []).append(p)
    out, prev, last = {}, None, None
    for f in sorted(by_frame):
        if last is None or f != last + 1:
            prev = None  # a gap: start afresh rather than resume an old pair
        last = f
        cands = by_frame[f]
        best = max(cands, key=lambda p: (p.saving_s, -p.t_dragonfly))
        if prev:
            same = [p for p in cands if (p.target, p.chaser) == prev]
            if same and same[0].saving_s >= min_saving_s:
                best = same[0]
        if best.saving_s >= min_saving_s:
            out[f] = best
            prev = (best.target, best.chaser)
        else:
            prev = None
    return out


def summarise(pairs: list[Intercept], chaser_ms: float = 7.0, horizon_s: float = 3.0) -> list[str]:
    if not pairs:
        return ["dragonfly intercept: no runner/defender pairs"]
    fly = np.array([np.nan if p.t_dragonfly is None else p.t_dragonfly for p in pairs])
    chs = np.array([np.nan if p.t_pursuit is None else p.t_pursuit for p in pairs])
    ang = np.array([p.angle_deg for p in pairs])
    pairings = {(p.target, p.chaser) for p in pairs}
    lines = [f"dragonfly intercept (what-if): {len(pairs)} moments (runner/defender pair x frame) from "
             f"{len(pairings)} runner/defender pairings, defender at {chaser_ms * 3.6:.0f} km/h, "
             f"caught = within 1 m inside {horizon_s:.0f} s",
             "  runs                    moments   dragonfly   chasing   only dragonfly"]
    for name, m in [("all", np.ones(len(pairs), bool)), ("towards the defender <45°", ang < 45),
                    ("crossing 45-135°", (ang >= 45) & (ang < 135)), ("away >135°", ang >= 135)]:
        if not m.any():
            lines.append(f"  {name:26s}    0")
            continue
        F, C = np.isfinite(fly[m]), np.isfinite(chs[m])
        lines.append(f"  {name:26s}{m.sum():5d}   {F.mean():9.0%}   {C.mean():7.0%}   {(F & ~C).mean():14.0%}")
    both = np.isfinite(fly) & np.isfinite(chs)
    if both.any():
        lines.append(f"  when both catch: dragonfly {np.median(chs[both] - fly[both]):.2f} s sooner (median), "
                     f"up to {np.max(chs[both] - fly[both]):.2f} s")
    lines.append(f"  caught by chasing but missed by the dragonfly line: "
                 f"{int((~np.isfinite(fly) & np.isfinite(chs)).sum())} moments")
    return lines
