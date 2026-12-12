"""python -m pitchtrack.web [--port 8765]  ->  http://127.0.0.1:8765"""

import argparse
import os
from pathlib import Path

from .server import ROOT, App, make_server


def main():
    ap = argparse.ArgumentParser(description="PitchTrack Studio: run PitchTrack from the browser.")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    ap.add_argument("--runs", default=str(ROOT / "runs"), help="where uploads and results go")
    args = ap.parse_args()
    srv = make_server(App(Path(args.runs)), port=args.port)
    print(f"PitchTrack Studio: http://127.0.0.1:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
