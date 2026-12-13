"""Pass 2: draw the tracked scene, the radar, and compose the output videos."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analyze import Analysis
from .intercept import Intercept
from .pitch import Pitch, Radar

BG = (17, 15, 13)  # BGR, near-black
CARD = (34, 30, 27)
MUTED = (150, 150, 150)
WHITE = (245, 245, 245)
BALL = (60, 230, 255)
DRAGONFLY = (255, 210, 0)  # sky blue: the dragonfly line
CHASE = (205, 205, 205)  # light grey, dashed: chasing

_FONT_CANDIDATES = {
    "bold": ["/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf", "/System/Library/Fonts/SFNS.ttf",
             "DejaVuSans-Bold.ttf"],
    "regular": ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "DejaVuSans.ttf"],
}


def font(kind: str, size: int):
    for path in _FONT_CANDIDATES[kind]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def text(img: np.ndarray, items: list[tuple]) -> np.ndarray:
    """Draw [(xy, string, font, BGR colour, anchor), ...] with Pillow (anti-aliased, real fonts)."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for xy, s, f, c, anchor in items:
        d.text(xy, s, font=f, fill=(c[2], c[1], c[0]), anchor=anchor)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def dashed(img, pts: np.ndarray, colour, thickness: int, dash: float = 14.0) -> None:
    """Polyline drawn as dashes of `dash` pixels."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    for a in np.arange(0, s[-1], 2 * dash):
        b = min(a + dash, s[-1])
        u = np.c_[np.interp(np.linspace(a, b, 6), s, pts[:, 0]), np.interp(np.linspace(a, b, 6), s, pts[:, 1])]
        cv2.polylines(img, [u.astype(np.int32)], False, colour, thickness, cv2.LINE_AA)


def card(img, x1, y1, x2, y2, colour=CARD, r=14):
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), colour, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), colour, -1)
    for cx, cy in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
        cv2.circle(img, (cx, cy), r, colour, -1, cv2.LINE_AA)


class Renderer:
    def __init__(self, a: Analysis, pitch: Pitch, trail_s: float = 2.0, credit: str = "",
                 intercepts: dict[int, Intercept] | None = None, clip_stat: str = "",
                 defender_kmh: float = 25.2):
        self.a, self.p = a, pitch
        self.icpt = intercepts or {}
        self.clip_stat = clip_stat
        self.defender_kmh = defender_kmh
        self.trail = int(trail_s * a.fps)
        self.credit = credit
        self.radar = Radar(pitch, px_per_m=10)
        self.by_frame = defaultdict(list)
        self.pos = defaultdict(dict)  # track -> frame -> (x, y) metres
        for r in a.rows:
            self.by_frame[int(r["frame"])].append(r)
            self.pos[int(r["track"])][int(r["frame"])] = (float(r["px"]), float(r["py"]))
        self.follow = self._follow_cam()
        self.f_title = font("bold", 46)
        self.f_sub = font("regular", 22)
        self.f_h = font("bold", 24)
        self.f_row = font("regular", 22)
        self.f_small = font("regular", 17)

    # ---- helpers -------------------------------------------------------------
    def colour(self, track: int):
        return self.a.colours[self.a.groups.get(track, 0)]

    def _trail_m(self, track: int, f: int) -> np.ndarray:
        hist = self.pos[track]
        return np.array([hist[g] for g in range(f - self.trail, f + 1) if g in hist])

    def _follow_cam(self, alpha: float = 0.04) -> np.ndarray:
        """Smoothed centre of the players, per frame, in image pixels (for the vertical crop)."""
        out, c = [], None
        for f in range(self.a.n_frames):
            rows = self.by_frame.get(f, [])
            if rows:
                m = np.median([[(r["x1"] + r["x2"]) / 2, (r["y1"] + r["y2"]) / 2] for r in rows], axis=0)
                c = m if c is None else (1 - alpha) * c + alpha * m
            out.append(c if c is not None else np.array(self.a.size) / 2)
        return np.array(out)

    def name(self, t: int) -> str:
        return self.a.names[self.a.groups.get(t, 0)]

    @staticmethod
    def secs(t: float | None) -> str:
        return "misses" if t is None else f"{t:.1f} s"

    def draw_intercept(self, img: np.ndarray, f: int, to_px, scale: float = 1.0) -> None:
        """The what-if for this frame: runner's real path (dotted), chasing (dashed grey) and the
        dragonfly line (solid blue) from the same defender, X where the dragonfly line catches."""
        i = self.icpt.get(f)
        if i is None:
            return
        w = lambda k: max(1, int(round(k * scale)))
        raw = to_px
        to_px = lambda m: (lambda q: q[np.all(np.isfinite(q), axis=1)])(np.atleast_2d(raw(m)))
        if not len(to_px(i.dragonfly)):
            return
        dashed(img, to_px(i.runner), self.colour(i.target), w(2), dash=6 * scale)
        dashed(img, to_px(i.pursuit), (30, 30, 30), w(7), dash=12 * scale)
        dashed(img, to_px(i.pursuit), CHASE, w(4), dash=12 * scale)
        fly = to_px(i.dragonfly).astype(np.int32)
        cv2.polylines(img, [fly], False, (30, 30, 30), w(9), cv2.LINE_AA)
        cv2.polylines(img, [fly], False, DRAGONFLY, w(5), cv2.LINE_AA)
        x, y = fly[-1]
        k = w(10)
        for dx, dy in [(1, 1), (1, -1)]:
            cv2.line(img, (x - k * dx, y - k * dy), (x + k * dx, y + k * dy), (30, 30, 30), w(7), cv2.LINE_AA)
            cv2.line(img, (x - k * dx, y - k * dy), (x + k * dx, y + k * dy), DRAGONFLY, w(4), cv2.LINE_AA)
        u, v = to_px(i.dragonfly[:1]).astype(int)[0]
        cv2.circle(img, (u, v), w(16), DRAGONFLY, w(3), cv2.LINE_AA)

    # ---- the annotated camera view ------------------------------------------
    def scene(self, frame: np.ndarray, f: int) -> np.ndarray:
        img = frame.copy()
        H = self.a.H[f]
        overlay = img.copy()
        for r in self.by_frame.get(f, []):
            t = int(r["track"])
            pts_m = self._trail_m(t, f)
            if len(pts_m) > 1:
                px = self.p.project(H, pts_m).astype(np.int32)
                n = len(px)
                for i in range(1, n):  # thicker and brighter towards the present
                    th = 2 + int(6 * i / n)
                    cv2.line(overlay, tuple(px[i - 1]), tuple(px[i]), self.colour(t), th, cv2.LINE_AA)
        img = cv2.addWeighted(overlay, 0.75, img, 0.25, 0)
        self.draw_intercept(img, f, lambda m: self.p.project(H, m), scale=1.6)

        fastest = {t for _, t in self.leaders(f, 3)}  # speed labels only for these: no clutter
        for r in self.by_frame.get(f, []):
            t, c = int(r["track"]), self.colour(int(r["track"]))
            x1, y1, x2, y2 = (int(r["x1"]) - 6, int(r["y1"]) - 6, int(r["x2"]) + 6, int(r["y2"]) + 6)
            L = max(8, (x2 - x1) // 3)
            for (ax, ay), (dx, dy) in [((x1, y1), (1, 1)), ((x2, y1), (-1, 1)), ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))]:
                cv2.line(img, (ax, ay), (ax + dx * L, ay), c, 4, cv2.LINE_AA)
                cv2.line(img, (ax, ay), (ax, ay + dy * L), c, 4, cv2.LINE_AA)
            label = f"{t}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
            cx = (x1 + x2) // 2
            cv2.rectangle(img, (cx - tw // 2 - 8, y1 - th - 18), (cx + tw // 2 + 8, y1 - 6), c, -1)
            cv2.putText(img, label, (cx - tw // 2, y1 - 12), cv2.FONT_HERSHEY_DUPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
            v = self.a.speed_kmh.get((f, t))
            if t in fastest and v is not None and v >= 5:
                s = f"{v:.0f} km/h"
                (sw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)
                cv2.putText(img, s, (cx - sw // 2, y2 + 32), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 0), 6, cv2.LINE_AA)
                cv2.putText(img, s, (cx - sw // 2, y2 + 32), cv2.FONT_HERSHEY_DUPLEX, 0.9, WHITE, 2, cv2.LINE_AA)

        if f in self.a.ball:
            b = self.p.project(H, self.a.ball[f][None])[0].astype(int)
            cv2.circle(img, tuple(b), 22, BALL, 3, cv2.LINE_AA)
        return img

    # ---- the top-down view ---------------------------------------------------
    def radar_img(self, f: int) -> np.ndarray:
        R = self.radar
        img = R.base.copy()
        for r in self.by_frame.get(f, []):
            t = int(r["track"])
            pts = self._trail_m(t, f)
            if len(pts) > 1:
                cv2.polylines(img, [R.to_px(pts).astype(np.int32)], False, self.colour(t), 2, cv2.LINE_AA)
        self.draw_intercept(img, f, R.to_px, scale=0.6)
        for r in self.by_frame.get(f, []):
            t = int(r["track"])
            u, v = R.to_px(np.array([[r["px"], r["py"]]]))[0].astype(int)
            cv2.circle(img, (u, v), 9, self.colour(t), -1, cv2.LINE_AA)
            cv2.circle(img, (u, v), 9, (20, 20, 20), 2, cv2.LINE_AA)
            cv2.putText(img, str(t), (u + 11, v - 8), cv2.FONT_HERSHEY_DUPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        if f in self.a.ball:
            u, v = R.to_px(self.a.ball[f][None])[0].astype(int)
            cv2.circle(img, (u, v), 6, BALL, -1, cv2.LINE_AA)
        return img

    def leaders(self, f: int, n: int = 5):
        now = [(self.a.speed_kmh[(f, int(r["track"]))], int(r["track"])) for r in self.by_frame.get(f, [])
               if (f, int(r["track"])) in self.a.speed_kmh]
        return sorted(now, reverse=True)[:n]

    def legend_items(self) -> list[tuple[str, list]]:
        """[(name, [colours])]: several keeper clusters share one legend entry."""
        out: dict[str, list] = {}
        for g in sorted(set(self.a.groups.values())):
            out.setdefault(self.a.names[g], []).append(self.a.colours[g])
        return list(out.items())

    # ---- compositions --------------------------------------------------------
    def landscape(self, frame: np.ndarray, f: int) -> np.ndarray:
        W, Hh = 1920, 1080
        img = np.full((Hh, W, 3), BG, np.uint8)
        vid = cv2.resize(self.scene(frame, f), (1248, 702), interpolation=cv2.INTER_AREA)
        img[100:802, 32:1280] = vid

        card(img, 1304, 100, 1888, 470)
        rad = self.radar_img(f)
        rw = 556
        rh = int(rad.shape[0] * rw / rad.shape[1])
        img[150:150 + rh, 1318:1318 + rw] = cv2.resize(rad, (rw, rh), interpolation=cv2.INTER_AREA)

        card(img, 1304, 490, 1888, 802)
        card(img, 32, 826, 1888, 1050)
        items = [
            ((32, 28), "PITCHTRACK", self.f_title, WHITE, "la"),
            ((290, 34), "what if defenders hunted like dragonflies?   ·   every player tracked in metres from "
                        "drone video", self.f_sub, MUTED, "la"),
            ((1888, 40), f"t = {f / self.a.fps:4.1f} s", self.f_h, WHITE, "ra"),
            ((1322, 116), "LIVE RADAR", self.f_h, WHITE, "la"),
            ((1870, 120), "top-down, in metres", self.f_row, MUTED, "ra"),
            ((1322, 506), "FASTEST RIGHT NOW", self.f_h, WHITE, "la"),
        ]
        y = 546
        for v, t in self.leaders(f, 3):
            cv2.circle(img, (1334, y + 12), 9, self.colour(t), -1, cv2.LINE_AA)
            items += [((1354, y), f"#{t}", self.f_row, WHITE, "la"),
                      ((1420, y), self.name(t), self.f_row, MUTED, "la"),
                      ((1700, y), f"{v:4.1f} km/h", self.f_row, WHITE, "ra"),
                      ((1870, y), f"{self.a.distance_m.get(t, 0):3.0f} m run", self.f_row, MUTED, "ra")]
            y += 36
        cv2.line(img, (1322, 656), (1870, 656), (60, 56, 52), 1, cv2.LINE_AA)
        items += [((1322, 668), "DRAGONFLY INTERCEPT", self.f_h, WHITE, "la"),
                  ((1870, 672), f"what-if, defender at {self.defender_kmh:.0f} km/h", self.f_small, MUTED, "ra")]
        i = self.icpt.get(f)
        if i is not None:
            cv2.circle(img, (1334, 718), 9, self.colour(i.chaser), -1, cv2.LINE_AA)
            cv2.circle(img, (1334 + 300, 718), 9, self.colour(i.target), -1, cv2.LINE_AA)
            cv2.line(img, (1322, 752), (1352, 752), DRAGONFLY, 5, cv2.LINE_AA)
            dashed(img, np.array([[1600, 752], [1640, 752]]), CHASE, 4, dash=8)
            items += [((1354, 706), f"#{i.chaser} {self.name(i.chaser)}  cuts off", self.f_row, WHITE, "la"),
                      ((1654, 706), f"#{i.target} {self.name(i.target)}", self.f_row, WHITE, "la"),
                      ((1362, 740), f"dragonfly line  {self.secs(i.t_dragonfly)}", self.f_row, WHITE, "la"),
                      ((1652, 740), f"chasing  {self.secs(i.t_pursuit)}", self.f_row, WHITE, "la")]
        else:
            items.append(((1322, 722), "no runner to cut off right now", self.f_row, MUTED, "la"))
        items.append(((1322, 772), self.clip_stat, self.f_small, MUTED, "la"))

        items.append(((56, 846), "WHAT YOU'RE SEEING", self.f_h, WHITE, "la"))
        x, gap = 56, 40
        for name, cs in self.legend_items():
            for j, c in enumerate(cs):
                cv2.circle(img, (x + 10 + 24 * j, 908), 10, c, -1, cv2.LINE_AA)
            label = name + ("s" if len(cs) > 1 else "")
            items.append(((x + 4 + 24 * len(cs), 896), label, self.f_row, WHITE, "la"))
            x += 4 + 24 * len(cs) + int(self.f_row.getlength(label)) + gap
        for glyph, label in [("trail", "last 2 s"), ("ball", "ball"), ("fly", "dragonfly line"),
                             ("chase", "chasing (same defender, same speed)")]:
            if glyph == "trail":
                cv2.line(img, (x, 908), (x + 44, 908), WHITE, 4, cv2.LINE_AA)
            elif glyph == "ball":
                cv2.circle(img, (x + 12, 908), 10, BALL, 3, cv2.LINE_AA)
            elif glyph == "fly":
                cv2.line(img, (x, 908), (x + 44, 908), DRAGONFLY, 5, cv2.LINE_AA)
            else:
                dashed(img, np.array([[x, 908], [x + 44, 908]]), CHASE, 4, dash=8)
            items.append(((x + 56, 896), label, self.f_row, WHITE, "la"))
            x += 56 + int(self.f_row.getlength(label)) + gap
        items += [
            ((56, 944), "Positions are in metres: the pitch is matched to its regulation line markings in every "
                        "frame, so speeds and distances are real units.", self.f_row, MUTED, "la"),
            ((56, 976), "Dragonfly line: predict where the runner is going, hold the bearing constant, turn when they "
                        "turn. Chasing: run at where they are now. Both see only the present.", self.f_row, MUTED, "la"),
            ((56, 1014), self.credit, self.f_small, MUTED, "la"),
        ]
        return text(img, items)

    def vertical(self, frame: np.ndarray, f: int) -> np.ndarray:
        W, Hh = 1080, 1920
        img = np.full((Hh, W, 3), BG, np.uint8)
        sc = self.scene(frame, f)
        h, w = sc.shape[:2]
        cw, ch = 1296, 1200  # follow-cam window, same aspect as the 1080x1000 slot
        cx, cy = self.follow[f]
        x0 = int(np.clip(cx - cw / 2, 0, w - cw))
        y0 = int(np.clip(cy - ch / 2, 0, h - ch))
        img[200:1200, 0:1080] = cv2.resize(sc[y0:y0 + ch, x0:x0 + cw], (1080, 1000), interpolation=cv2.INTER_AREA)
        rad = self.radar_img(f)
        rh = int(rad.shape[0] * 1040 / rad.shape[1])
        img[1262:1262 + rh, 20:1060] = cv2.resize(rad, (1040, rh), interpolation=cv2.INTER_AREA)
        items = [
            ((W // 2, 40), "PITCHTRACK", font("bold", 72), WHITE, "ma"),
            ((W // 2, 128), "what if defenders hunted like dragonflies?", font("regular", 34), MUTED, "ma"),
            ((24, 1218), "LIVE RADAR", self.f_h, WHITE, "la"),
        ]
        i = self.icpt.get(f)
        lead = self.leaders(f, 1)
        if i is not None:
            items.append(((1056, 1218), f"dragonfly line {self.secs(i.t_dragonfly)}   vs   chasing {self.secs(i.t_pursuit)}",
                          self.f_h, DRAGONFLY, "ra"))
        elif lead:
            v, t = lead[0]
            items.append(((1056, 1218), f"fastest now  #{t}  {v:.1f} km/h", self.f_h, WHITE, "ra"))
        items.append(((W // 2, 1868), "blue: the dragonfly line   ·   dashed: chasing   ·   same defender, same speed",
                      font("regular", 26), MUTED, "ma"))
        return text(img, items)

    # ---- static summaries ----------------------------------------------------
    def trajectories_png(self, path: Path) -> None:
        R = self.radar
        img = cv2.resize(R.base, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        for t, hist in self.pos.items():
            pts = np.array([hist[g] for g in sorted(hist)])
            cv2.polylines(img, [(R.to_px(pts) * 2).astype(np.int32)], False, self.colour(t), 3, cv2.LINE_AA)
            u, v = (R.to_px(pts[-1:])[0] * 2).astype(int)
            cv2.circle(img, (u, v), 9, self.colour(t), -1, cv2.LINE_AA)
            cv2.putText(img, str(t), (u + 12, v - 8), cv2.FONT_HERSHEY_DUPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
        cv2.imwrite(str(path), img)

    def heatmap_png(self, path: Path) -> None:
        R = self.radar
        panels = []
        for g, name in sorted(self.a.names.items()):
            if g > 1:
                continue
            acc = np.zeros(R.base.shape[:2], np.float32)
            for r in self.a.rows:
                if self.a.groups.get(int(r["track"])) == g:
                    u, v = R.to_px(np.array([[r["px"], r["py"]]]))[0].astype(int)
                    if 0 <= v < acc.shape[0] and 0 <= u < acc.shape[1]:
                        acc[v, u] += 1
            acc = cv2.GaussianBlur(acc, (0, 0), 18)
            acc = (255 * acc / max(acc.max(), 1e-6)).astype(np.uint8)
            heat = cv2.applyColorMap(acc, cv2.COLORMAP_INFERNO)
            mix = R.base.copy()
            m = acc > 12
            mix[m] = cv2.addWeighted(heat, 0.75, R.base, 0.25, 0)[m]
            mix = text(mix, [((14, 10), name, self.f_h, WHITE, "la")])
            panels.append(mix)
        cv2.imwrite(str(path), np.hstack(panels) if len(panels) > 1 else panels[0])
