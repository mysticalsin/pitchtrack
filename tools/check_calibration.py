"""Sanity-check a calibration file and the camera-motion estimate.

Draws the standard pitch markings, projected from metres back into the image,
on frame 0 (checks the homography) and on the last frame (checks that the
camera-motion chain has not drifted). Prints the reprojection error.

    python tools/check_calibration.py data/drone_match.mp4 configs/drone_match.json outputs/
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pitchtrack.camera import CameraMotionEstimator, transform_points  # noqa: E402
from pitchtrack.pitch import LANDMARKS_M, Pitch  # noqa: E402
from pitchtrack.registration import LineRefiner  # noqa: E402


def marking_polylines(width: float, depth: float):
    W = width / 2
    rect = lambda x1, y1, x2, y2: [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)]
    arc = [(9.15 * np.cos(a), 11 + 9.15 * np.sin(a)) for a in np.linspace(np.radians(37), np.radians(143), 40)]
    return [rect(-W, 0, W, depth), rect(-20.16, 0, 20.16, 16.5), rect(-9.16, 0, 9.16, 5.5), arc]


def draw(frame, H_img_to_pitch, pitch):
    H_inv = np.linalg.inv(H_img_to_pitch)
    for line in marking_polylines(pitch.width, pitch.depth):
        dense = []
        for (xa, ya), (xb, yb) in zip(line[:-1], line[1:]):  # densify so straight lines bend with H
            dense += [(xa + (xb - xa) * t, ya + (yb - ya) * t) for t in np.linspace(0, 1, 20)]
        px = transform_points(H_inv, np.array(dense))
        cv2.polylines(frame, [px.astype(np.int32)], False, (0, 0, 255), 3, cv2.LINE_AA)
    return frame


def main(video, config, out_dir):
    pitch = Pitch.from_config(config)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    import json
    pts = json.loads(Path(config).read_text())["calibration_points"]
    img = np.array(list(pts.values()))
    world = np.array([LANDMARKS_M[k] for k in pts])
    err = np.linalg.norm(transform_points(pitch.H_ref_to_pitch, img) - world, axis=1)
    print(f"reprojection error: mean {err.mean():.3f} m, max {err.max():.3f} m")

    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cv2.imwrite(str(out / "calib_frame0.jpg"), draw(frame.copy(), pitch.H_ref_to_pitch, pitch))
    refine = "--no-refine" not in sys.argv
    cmc = CameraMotionEstimator(frame, ground_polygon_fn=pitch.ground_polygon)
    cmc.set_first_boxes(np.zeros((0, 4)))
    refiner = LineRefiner(pitch)
    n, last, residuals = 1, frame, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H = cmc.update(frame, np.zeros((0, 4)))
        if refine:
            H = refiner.refine(frame, H)
            cmc.correct(H)
            residuals.append(getattr(refiner, "last_residual_px", np.nan))
        last, n = frame, n + 1
    cv2.imwrite(str(out / "calib_lastframe.jpg"), draw(last.copy(), pitch.H_ref_to_pitch @ H, pitch))
    print(f"frames: {n}; camera moved {np.hypot(*H[:2, 2]):.0f}px, "
          f"rotation {np.degrees(np.arctan2(H[1, 0], H[0, 0])):.2f} deg, scale {np.hypot(H[0, 0], H[1, 0]):.3f}")
    if residuals:
        r = np.array(residuals)
        print(f"line residual (full-res px): median {np.nanmedian(r):.2f}, p95 {np.nanpercentile(r, 95):.2f}, "
              f"max {np.nanmax(r):.2f}; last-frame matches {refiner.last_matches}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
