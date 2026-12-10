"""Pitch model: image -> metres homography, and the top-down radar drawing.

Pitch coordinates, in metres:
    x  along the goal line, 0 at the centre of the goal, positive to the right
    y  distance from the goal line into the field
Standard markings (IFAB Laws of the Game): penalty area 40.32 x 16.5 m,
goal area 18.32 x 5.5 m, penalty mark at 11 m, arc radius 9.15 m, goal 7.32 m.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Named landmarks that a calibration file can refer to.
LANDMARKS_M = {
    "penalty_top_left": (-20.16, 16.5),
    "penalty_top_right": (20.16, 16.5),
    "penalty_goalline_left": (-20.16, 0.0),
    "penalty_goalline_right": (20.16, 0.0),
    "goalarea_top_left": (-9.16, 5.5),
    "goalarea_top_right": (9.16, 5.5),
    "goalarea_goalline_left": (-9.16, 0.0),
    "goalarea_goalline_right": (9.16, 0.0),
}


@dataclass
class Pitch:
    width: float  # touchline to touchline, metres
    depth: float  # how far from the goal line the radar shows, metres
    H_ref_to_pitch: np.ndarray  # frame-0 pixels -> metres

    @classmethod
    def from_config(cls, path: str | Path) -> "Pitch":
        cfg = json.loads(Path(path).read_text())
        names = list(cfg["calibration_points"])
        img = np.array([cfg["calibration_points"][n] for n in names], np.float64)
        world = np.array([LANDMARKS_M[n] for n in names], np.float64)
        H, _ = cv2.findHomography(img, world, method=0)
        return cls(width=cfg["pitch_width_m"], depth=cfg["radar_depth_m"], H_ref_to_pitch=H)

    def marking_polylines(self, step: float = 0.5) -> list[np.ndarray]:
        """Painted markings visible in this half, densely sampled (metres)."""
        W = self.width / 2

        def poly(*corners):
            pts = []
            for (xa, ya), (xb, yb) in zip(corners[:-1], corners[1:]):
                n = max(2, int(np.hypot(xb - xa, yb - ya) / step))
                pts.append(np.c_[np.linspace(xa, xb, n), np.linspace(ya, yb, n)])
            return np.vstack(pts)

        a = np.linspace(np.radians(37), np.radians(143), 40)
        return [
            poly((-W, 120), (-W, 0), (W, 0), (W, 120)),  # touchlines + goal line
            poly((-20.16, 0), (-20.16, 16.5), (20.16, 16.5), (20.16, 0)),
            poly((-9.16, 0), (-9.16, 5.5), (9.16, 5.5), (9.16, 0)),
            np.c_[9.15 * np.cos(a), 11 + 9.15 * np.sin(a)],
        ]

    def project(self, H_img_to_ref: np.ndarray, xy_m: np.ndarray) -> np.ndarray:
        """Pitch metres -> image pixels of the frame whose camera matrix is H_img_to_ref."""
        H = np.linalg.inv(self.H_ref_to_pitch @ H_img_to_ref)
        return cv2.perspectiveTransform(np.asarray(xy_m, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)

    def ground_polygon(self, H_img_to_ref: np.ndarray, margin: float = 2.0, far: float = 120.0) -> np.ndarray:
        """Image polygon of the playing surface (touchlines, goal line, far side out of view)."""
        W = self.width / 2 + margin
        corners_m = np.array([[-W, -margin], [W, -margin], [W, far], [-W, far]], np.float64)
        H_pitch_to_img = np.linalg.inv(self.H_ref_to_pitch @ H_img_to_ref)
        return cv2.perspectiveTransform(corners_m.reshape(-1, 1, 2), H_pitch_to_img).reshape(-1, 2)

    def contains(self, xy: np.ndarray, margin: float = 1.0) -> np.ndarray:
        x, y = xy[:, 0], xy[:, 1]
        return (np.abs(x) <= self.width / 2 + margin) & (y >= -margin) & (y <= self.depth + margin)


class Radar:
    """Draws the half pitch seen from above, goal at the bottom (same as the drone view)."""

    GRASS = (34, 70, 38)
    LINE = (225, 235, 225)

    def __init__(self, pitch: Pitch, px_per_m: float = 10.0, margin: int = 24):
        self.p = pitch
        self.k = px_per_m
        self.m = margin
        self.w = int(pitch.width * px_per_m) + 2 * margin
        self.h = int(pitch.depth * px_per_m) + 2 * margin
        self.base = self._draw_base()

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy)
        u = (xy[:, 0] + self.p.width / 2) * self.k + self.m
        v = (self.p.depth - xy[:, 1]) * self.k + self.m
        return np.c_[u, v]

    def _pt(self, x, y):
        return tuple(int(round(c)) for c in self.to_px(np.array([[x, y]]))[0])

    def _draw_base(self) -> np.ndarray:
        img = np.zeros((self.h, self.w, 3), np.uint8)
        img[:] = self.GRASS
        # mowing stripes
        for i in range(0, int(self.p.depth), 5):
            if (i // 5) % 2 == 0:
                a, b = self._pt(-self.p.width / 2, i + 5), self._pt(self.p.width / 2, i)
                cv2.rectangle(img, a, b, (38, 78, 42), -1)
        L, W, t = self.LINE, self.p.width / 2, 2
        aa = cv2.LINE_AA
        cv2.rectangle(img, self._pt(-W, self.p.depth), self._pt(W, 0), L, t, aa)
        cv2.rectangle(img, self._pt(-20.16, 16.5), self._pt(20.16, 0), L, t, aa)
        cv2.rectangle(img, self._pt(-9.16, 5.5), self._pt(9.16, 0), L, t, aa)
        cv2.rectangle(img, self._pt(-3.66, 0), self._pt(3.66, -1.5), L, t, aa)  # goal
        cv2.circle(img, self._pt(0, 11), 3, L, -1, aa)
        # penalty arc: the part of the 9.15 m circle around the mark outside the box
        r = 9.15 * self.k
        cv2.ellipse(img, self._pt(0, 11), (int(r), int(r)), 0, 217, 323, L, t, aa)
        return img
