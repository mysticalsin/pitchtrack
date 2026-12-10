"""Player and ball detection for a top-down drone view.

A COCO-pretrained YOLO is trained on people seen from the side; from straight
above, at ~25 px tall, it finds only about two thirds of the players. A pitch is
a uniform surface, though, so anything on it that is not turf colour, not a
painted line and not shadow is a candidate. The detector combines both:

  * colour segmentation against the turf gives high recall;
  * YOLO boxes split blobs where two players touch, and YOLO finds the ball.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO

PERSON, BALL = 0, 32  # COCO class ids


@dataclass
class DetectorConfig:
    weights: str = "weights/yolo11m.pt"
    imgsz: int = 2560
    yolo_conf: float = 0.15
    downscale: float = 0.5  # colour segmentation runs at this scale
    turf_dist: float = 30.0  # Lab distance from the turf colour that counts as "not turf"
    min_area: int = 18  # blob area limits, in downscaled pixels
    max_area: int = 900
    box_pad: int = 3
    line_mask_px: int = 7  # width of the painted-line mask, in downscaled pixels
    min_kit_px: int = 6  # saturated pixels a blob needs to count as a player


class HybridDetector:
    def __init__(self, cfg: DetectorConfig = DetectorConfig(), device: str | None = None):
        self.cfg = cfg
        self.model = YOLO(cfg.weights)
        self.device = device

    # ---- colour segmentation -------------------------------------------------
    def foreground(self, frame: np.ndarray, ground_poly: np.ndarray, markings_px: list[np.ndarray]):
        """Binary mask of 'not turf' pixels on the pitch, and the saturation channel."""
        s = self.cfg.downscale
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ground = np.zeros(small.shape[:2], np.uint8)
        cv2.fillPoly(ground, [(ground_poly * s).astype(np.int32)], 1)
        # Painted lines: white pixels where the homography says a line is. Neither test
        # alone works: colour alone erases white kits, position alone erases a player
        # standing on the line.
        line_band = np.zeros_like(ground)
        cv2.polylines(line_band, [(m * s).astype(np.int32) for m in markings_px], False, 1, self.cfg.line_mask_px)

        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        turf = np.median(lab[ground.astype(bool) & ~line_band.astype(bool)], axis=0)  # adapts to light
        self.last_turf_lab = turf
        d = lab - turf
        # shadows only darken the turf: down-weight negative lightness differences
        dL = np.where(d[..., 0] < 0, 0.35 * d[..., 0], d[..., 0])
        dist = np.sqrt(dL ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)

        whitish = hsv[..., 1] < 70
        painted = line_band.astype(bool) & whitish
        grey_line = (hsv[..., 1] < 35) & (hsv[..., 2] < 130)  # dark small-sided markings
        fg = (dist > self.cfg.turf_dist) & ~painted & ~grey_line & ground.astype(bool)
        fg = fg.astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        return fg, hsv[..., 1]

    def blobs(self, frame: np.ndarray, ground_poly: np.ndarray, markings_px: list[np.ndarray]) -> np.ndarray:
        fg, sat = self.foreground(frame, ground_poly, markings_px)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        keep = []
        for i, (x, y, w, h, area) in enumerate(stats):
            if i == 0 or not (self.cfg.min_area <= area <= self.cfg.max_area and max(w, h) < 60):
                continue
            # a player wears a kit: require some saturated pixels (rejects nets, posts, line debris)
            if (sat[labels == i] > 60).sum() < self.cfg.min_kit_px:
                continue
            keep.append(i)
        if not keep:
            return np.zeros((0, 4))
        # Touching players form one blob. Estimate how many are inside from its area
        # relative to a typical player, and split it with k-means on pixel positions.
        typical = float(np.median(stats[keep, cv2.CC_STAT_AREA]))
        p, boxes = self.cfg.box_pad, []
        for i in keep:
            x, y, w, h, area = stats[i]
            k = int(round(area / typical)) if area > 1.7 * typical else 1
            if k <= 1:
                boxes.append([x - p, y - p, x + w + p, y + h + p])
                continue
            ys, xs = np.nonzero(labels == i)
            pts = np.c_[xs, ys].astype(np.float32)
            _, lab_k, _ = cv2.kmeans(pts, min(k, 3), None,
                                     (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                                     cv2.KMEANS_PP_CENTERS)
            for j in range(min(k, 3)):
                q = pts[lab_k.ravel() == j]
                if len(q) >= self.cfg.min_area // 2:
                    boxes.append([q[:, 0].min() - p, q[:, 1].min() - p, q[:, 0].max() + p, q[:, 1].max() + p])
        return np.array(boxes, np.float64).reshape(-1, 4) / self.cfg.downscale

    # ---- YOLO ----------------------------------------------------------------
    def yolo(self, frame: np.ndarray) -> sv.Detections:
        r = self.model.predict(frame, imgsz=self.cfg.imgsz, conf=self.cfg.yolo_conf,
                               classes=[PERSON, BALL], device=self.device, verbose=False)[0]
        return sv.Detections.from_ultralytics(r)

    # ---- fusion --------------------------------------------------------------
    def __call__(self, frame: np.ndarray, ground_poly: np.ndarray,
                 markings_px: list[np.ndarray]) -> tuple[sv.Detections, np.ndarray | None]:
        """Returns (player detections, ball centre in image pixels or None)."""
        blob_boxes = self.blobs(frame, ground_poly, markings_px)
        y = self.yolo(frame)
        inside_ground = cv2.pointPolygonTest
        poly = ground_poly.astype(np.float32).reshape(-1, 1, 2)

        def on_ground(box):
            c = (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))
            return inside_ground(poly, c, False) >= 0

        persons = y[(y.class_id == PERSON)]
        persons = persons[np.array([on_ground(b) for b in persons.xyxy], bool)] if len(persons) else persons
        balls = y[(y.class_id == BALL)]

        out, conf, used = [], [], np.zeros(len(persons), bool)
        pc = persons.get_anchors_coordinates(sv.Position.CENTER) if len(persons) else np.zeros((0, 2))
        for b in blob_boxes:
            hit = (pc[:, 0] >= b[0]) & (pc[:, 0] <= b[2]) & (pc[:, 1] >= b[1]) & (pc[:, 1] <= b[3]) & ~used
            if hit.sum() >= 2 or (hit.sum() == 1 and self._area(b) < 2.5 * self._area(persons.xyxy[hit][0])):
                # YOLO saw the player(s) in this blob: trust its tighter / split boxes. Two
                # independent cues agree, so the box is at least as certain as a blob alone
                # (YOLO's own score is low from above and would stall the tracker).
                out += list(persons.xyxy[hit]); conf += list(np.maximum(persons.confidence[hit], 0.8))
                used |= hit
            else:
                out.append(b); conf.append(0.8)
        # confident YOLO players the segmentation missed (e.g. low-contrast kit)
        extra = ~used & (persons.confidence > 0.35) if len(persons) else used
        out += list(persons.xyxy[extra]); conf += list(persons.confidence[extra])

        dets = sv.Detections(xyxy=np.array(out, np.float64).reshape(-1, 4), confidence=np.array(conf, np.float32),
                             class_id=np.zeros(len(out), int))
        dets = dets.with_nms(threshold=0.3, class_agnostic=True)

        ball = None
        if len(balls):
            ball = balls.get_anchors_coordinates(sv.Position.CENTER)[int(np.argmax(balls.confidence))]
        return dets, ball

    @staticmethod
    def _area(b):
        return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
