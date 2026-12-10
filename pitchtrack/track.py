"""ByteTrack (Ultralytics implementation) run in camera-stabilised coordinates.

Boxes are mapped into frame-0 pixels before association, so the tracker's
Kalman filter only has to model the players' motion, not the drone's.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker


class _Boxes:
    """The minimal detections interface BYTETracker expects."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), np.float32)
        x1, y1, x2, y2 = self.xyxy.T
        self.xywh = np.c_[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        return _Boxes(self.xyxy[m], self.conf[m])


def _expand(xyxy: np.ndarray, min_side: float) -> np.ndarray:
    """Grow boxes around their centre to at least min_side px.

    Players here are ~40 px boxes moving up to ~10 px a frame, so frame-to-frame IoU
    of the raw boxes is fragile. Association on enlarged boxes tolerates that motion;
    the boxes that are drawn are the original ones.
    """
    c = np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2]
    half = np.maximum(np.c_[xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]], min_side) / 2
    return np.c_[c - half, c + half]


class StabilisedByteTrack:
    def __init__(self, fps: float = 30.0, buffer_s: float = 1.5, min_side: float = 64.0):
        # fuse_score is off: it multiplies IoU by the detection score, and colour-segmentation
        # boxes carry a fixed score, so it would only make matching stricter for no gain.
        args = SimpleNamespace(track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.3,
                               track_buffer=int(buffer_s * fps),  # frames a lost track is kept
                               match_thresh=0.8, fuse_score=False)
        self.t = BYTETracker(args)
        self.min_side = min_side

    def update(self, boxes_ref: np.ndarray, conf: np.ndarray) -> list[tuple[int, int]]:
        """boxes in frame-0 coordinates. Returns [(track_id, detection index), ...]."""
        out = self.t.update(_Boxes(_expand(np.asarray(boxes_ref, float).reshape(-1, 4), self.min_side), conf))
        if len(out) == 0:
            return []
        return [(int(r[4]), int(r[7])) for r in out]
