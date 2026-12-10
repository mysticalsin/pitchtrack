"""Click pitch landmarks on the first frame of a new clip and write a config.

    python tools/pick_points.py data/my_clip.mp4 configs/my_clip.json --width 68

For each landmark name printed in the terminal, click it in the window
(or press 's' to skip one you cannot see). At least 4 are needed; 6+ is better.
Then check the result with tools/check_calibration.py.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pitchtrack.pitch import LANDMARKS_M  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("config")
    ap.add_argument("--width", type=float, default=68.0, help="pitch width in metres")
    ap.add_argument("--depth", type=float, default=40.0, help="how much of the half the radar shows")
    args = ap.parse_args()

    ok, frame = cv2.VideoCapture(args.video).read()
    if not ok:
        sys.exit(f"cannot read {args.video}")
    scale = min(1.0, 1600 / frame.shape[1])
    view = cv2.resize(frame, None, fx=scale, fy=scale)
    picked, click = {}, []
    cv2.namedWindow("pick", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("pick", lambda e, x, y, *_: click.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)

    for name in LANDMARKS_M:
        print(f"click: {name}   (s = skip, q = finish)")
        click.clear()
        while not click:
            cv2.imshow("pick", view)
            k = cv2.waitKey(20) & 0xFF
            if k in (ord("s"), ord("q")):
                break
        if k == ord("q"):
            break
        if click:
            x, y = click[0]
            picked[name] = [round(x / scale, 1), round(y / scale, 1)]
            cv2.circle(view, (x, y), 6, (0, 0, 255), -1)
    cv2.destroyAllWindows()
    if len(picked) < 4:
        sys.exit("need at least 4 landmarks")
    Path(args.config).write_text(json.dumps(
        {"calibration_points": picked, "pitch_width_m": args.width, "radar_depth_m": args.depth}, indent=2))
    print(f"wrote {args.config}")


if __name__ == "__main__":
    main()
