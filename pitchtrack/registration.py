"""Line-based refinement of the image -> pitch mapping.

Optical flow gives a good frame-to-frame prediction, but chaining hundreds of
small estimates drifts. Each frame we therefore project the known pitch
markings (penalty area, goal area, goal line, penalty arc) into the image,
snap every projected sample to the nearest painted white pixel (ICP using a
distance transform), and fit the similarity correction that best explains the
offsets. The markings never move, so the error cannot accumulate.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pitch import Pitch


def _model_points(step: float = 0.25) -> np.ndarray:
    """Dense samples (metres) along the markings whose size is fixed by the Laws of the Game."""
    segs = [
        ((-20.16, 0), (20.16, 0)),  # goal line across the penalty area
        ((-20.16, 0), (-20.16, 16.5)), ((20.16, 0), (20.16, 16.5)), ((-20.16, 16.5), (20.16, 16.5)),
        ((-9.16, 0), (-9.16, 5.5)), ((9.16, 0), (9.16, 5.5)), ((-9.16, 5.5), (9.16, 5.5)),
    ]
    pts = []
    for (xa, ya), (xb, yb) in segs:
        n = max(2, int(np.hypot(xb - xa, yb - ya) / step))
        pts.append(np.c_[np.linspace(xa, xb, n), np.linspace(ya, yb, n)])
    a = np.linspace(np.radians(37), np.radians(143), 60)  # penalty arc outside the area
    pts.append(np.c_[9.15 * np.cos(a), 11 + 9.15 * np.sin(a)])
    return np.vstack(pts)


class LineRefiner:
    def __init__(self, pitch: Pitch, downscale: float = 0.5, max_dist_px: float = 10.0,
                 iterations: int = 3, min_matches: int = 80):
        self.pitch = pitch
        self.s = downscale
        self.max_d = max_dist_px
        self.iters = iterations
        self.min_matches = min_matches
        self.model = _model_points()
        self.last_matches = 0

    def white_mask(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        return ((hsv[..., 1] < 70) & (hsv[..., 2] > 150)).astype(np.uint8)

    def refine(self, frame: np.ndarray, H_img_to_ref: np.ndarray, player_boxes: np.ndarray | None = None) -> np.ndarray:
        white = self.white_mask(frame)
        if player_boxes is not None:  # white socks and shirts are not pitch markings
            for x1, y1, x2, y2 in (player_boxes * self.s).astype(int):
                white[max(0, y1 - 4): y2 + 4, max(0, x1 - 4): x2 + 4] = 0
        # distance (and index of nearest) white pixel for every pixel
        dist, labels = cv2.distanceTransformWithLabels(1 - white, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(white)
        if len(xs) < self.min_matches:
            self.last_matches = 0
            return H_img_to_ref
        # label -> coordinates of that white pixel (labels are 1-based, in raster order of zero pixels)
        lut = np.zeros((labels.max() + 1, 2), np.float32)
        lut[labels[ys, xs]] = np.c_[xs, ys]

        h, w = white.shape
        S, S_inv = np.diag([self.s, self.s, 1.0]), np.diag([1 / self.s, 1 / self.s, 1.0])
        G = self.pitch.H_ref_to_pitch @ H_img_to_ref  # image -> pitch
        A_total = np.eye(3)
        for _ in range(self.iters):
            # pitch metres -> full-res image (current estimate) -> downscaled image
            proj = cv2.perspectiveTransform(self.model.reshape(-1, 1, 2), S @ A_total @ np.linalg.inv(G)).reshape(-1, 2)
            inside = (proj[:, 0] >= 0) & (proj[:, 0] < w - 1) & (proj[:, 1] >= 0) & (proj[:, 1] < h - 1)
            p = proj[inside]
            pi = p.round().astype(int)
            d = dist[pi[:, 1], pi[:, 0]]
            near = d < self.max_d
            if near.sum() < self.min_matches:
                break
            src, dst = p[near], lut[labels[pi[near, 1], pi[near, 0]]]
            self.last_residual_px = float(d[near].mean() / self.s)  # full-res pixels
            A, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if A is None:
                break
            A_total = S_inv @ np.vstack([A, [0, 0, 1]]) @ S @ A_total
            self.last_matches = int(near.sum())
        # projected = A_total @ G^-1  =>  refined G' = G @ A_total^-1
        G_ref = G @ np.linalg.inv(A_total)
        return np.linalg.inv(self.pitch.H_ref_to_pitch) @ G_ref
