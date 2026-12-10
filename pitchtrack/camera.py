"""Camera-motion compensation.

The drone pans during the clip, so a player standing still drifts across the
image. We estimate the frame-to-frame camera motion from background features
(players masked out), chain it back to the first frame, and get a 3x3 matrix
that maps any pixel of the current frame into the coordinates of frame 0.
"""

from __future__ import annotations

import cv2
import numpy as np


class CameraMotionEstimator:
    """Chains frame-to-frame similarity transforms back to frame 0.

    `ground_polygon_fn(H_img_to_ref)` should return the image polygon of the ground
    plane (the pitch). Features are only taken inside it: trees, posts and fences
    stand above the ground and shift with parallax as the drone moves, which biases
    a planar motion model and makes the chain drift.
    """

    def __init__(self, first_frame: np.ndarray, downscale: float = 0.5, mask_pad: int = 12,
                 ground_polygon_fn=None):
        self.s = downscale
        self.pad = mask_pad
        self.ground_polygon_fn = ground_polygon_fn
        self.prev_gray = self._gray(first_frame)
        self.prev_mask = None
        self._boxes = np.zeros((0, 4))
        self.H_to_ref = np.eye(3)  # current frame -> frame 0

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _mask(self, shape, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Ground mask: the pitch polygon minus (padded) player boxes."""
        if self.ground_polygon_fn is None:
            mask = np.full(shape, 255, np.uint8)
        else:
            mask = np.zeros(shape, np.uint8)
            poly = self.ground_polygon_fn(self.H_to_ref) * self.s
            cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
        for x1, y1, x2, y2 in (boxes_xyxy * self.s).astype(int):
            mask[max(0, y1 - self.pad): y2 + self.pad, max(0, x1 - self.pad): x2 + self.pad] = 0
        return mask

    def set_first_boxes(self, boxes_xyxy: np.ndarray) -> None:
        self.prev_mask = self._mask(self.prev_gray.shape, boxes_xyxy)

    def update(self, frame: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Advance one frame. Returns the current-frame -> frame-0 matrix."""
        gray = self._gray(frame)
        pts_prev = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=1000, qualityLevel=0.01, minDistance=10, mask=self.prev_mask
        )
        M = np.eye(3)
        if pts_prev is not None and len(pts_prev) >= 12:
            pts_cur, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts_prev, None,
                                                          winSize=(21, 21), maxLevel=3)
            ok = status.ravel() == 1
            if ok.sum() >= 12:
                # Similarity transform (rotation + uniform scale + translation): a near-nadir
                # drone shot is well described by it, and it is far more stable than a full
                # homography when chained over hundreds of frames.
                A, inliers = cv2.estimateAffinePartial2D(
                    pts_cur[ok], pts_prev[ok], method=cv2.RANSAC, ransacReprojThreshold=2.0
                )
                if A is not None:
                    S, S_inv = np.diag([self.s, self.s, 1.0]), np.diag([1 / self.s, 1 / self.s, 1.0])
                    M = S_inv @ np.vstack([A, [0, 0, 1]]) @ S  # back to full-resolution pixels
        self.H_to_ref = self.H_to_ref @ M
        self.prev_gray = gray
        self._boxes = boxes_xyxy
        self.prev_mask = self._mask(gray.shape, boxes_xyxy)
        return self.H_to_ref.copy()

    def correct(self, H_to_ref: np.ndarray, boxes_xyxy: np.ndarray | None = None) -> None:
        """Replace the current estimate with an externally refined one (re-anchors the chain),
        optionally with this frame's player boxes for the next frame's feature mask."""
        self.H_to_ref = H_to_ref.copy()
        if boxes_xyxy is not None:
            self._boxes = boxes_xyxy
        self.prev_mask = self._mask(self.prev_gray.shape, self._boxes)


def transform_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return pts.reshape(0, 2)
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)


def transform_boxes(H: np.ndarray, boxes_xyxy: np.ndarray) -> np.ndarray:
    """Map boxes through H by transforming their corners and taking the bounding box."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy
    x1, y1, x2, y2 = boxes_xyxy.T
    corners = np.stack([np.c_[x1, y1], np.c_[x2, y1], np.c_[x2, y2], np.c_[x1, y2]], axis=1)
    t = transform_points(H, corners.reshape(-1, 2)).reshape(-1, 4, 2)
    return np.c_[t[..., 0].min(1), t[..., 1].min(1), t[..., 0].max(1), t[..., 1].max(1)]
