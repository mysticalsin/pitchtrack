"""python -m pitchtrack.cli --video data/drone_match.mp4 --config configs/drone_match.json --out outputs"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .pipeline import run


def main(argv=None):
    ap = argparse.ArgumentParser(description="Track football players in drone footage.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", required=True, help="pitch calibration JSON")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--weights", default="weights/yolo11m.pt")
    ap.add_argument("--device", default=None, help="cpu, mps or cuda (default: auto)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--reuse", action="store_true",
                    help="reuse cached detections (outputs/perception.pkl): re-track and re-render only")
    ap.add_argument("--defender-kmh", type=float, default=25.2, help="speed of the what-if defender")
    ap.add_argument("--credit", default="Footage: Vitaliy Haiduk via Pexels (Pexels License)")
    args = ap.parse_args(argv)

    t0, last = time.time(), [None]

    def status(stage, done, total):
        if stage != last[0]:
            print(f"{stage} ...", file=sys.stderr, flush=True)
            last[0] = stage
        elif stage == "detect" and (done % 25 == 0 or done == total):
            print(f"  frame {done}/{total}  {time.time() - t0:5.0f}s elapsed", file=sys.stderr, flush=True)

    cache = Path(args.out) / "perception.pkl" if args.reuse else None
    res = run(args.video, args.config, args.out, weights=args.weights, device=args.device,
              max_frames=args.max_frames, cache=cache, credit=args.credit, defender_kmh=args.defender_kmh,
              on_status=status)
    print(res["summary"], file=sys.stderr)
    print(f"done: {args.out}/pitchtrack_16x9.mp4, {args.out}/pitchtrack_9x16.mp4", file=sys.stderr)


if __name__ == "__main__":
    main()
