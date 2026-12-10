#!/usr/bin/env bash
# Download the sample clip and the YOLO11 weights (not stored in the repo).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data weights

# "Drone Footage of a Football Match" by Vitaliy Haiduk, Pexels License (free to use and modify)
# https://www.pexels.com/video/drone-footage-of-a-football-match-16186236/
[ -f data/drone_match.mp4 ] || curl -L -A "Mozilla/5.0" -o data/drone_match.mp4 \
  "https://videos.pexels.com/video-files/16186236/uhd_30fps.mp4"

# Ultralytics YOLO11 (AGPL-3.0), COCO-pretrained
[ -f weights/yolo11m.pt ] || curl -L -o weights/yolo11m.pt \
  "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt"

ls -lh data/drone_match.mp4 weights/yolo11m.pt
