# PitchTrack

**Drone video in, every player tracked in metres out.**

PitchTrack takes a moving top-down drone shot of a football match and produces, for every player:
an ID that persists over time, a team, a position on the pitch in metres, speed in km/h and
distance covered. It renders an annotated video with a live top-down radar.
It also asks a what-if for every runner: could a defender have cut them off by flying a
[dragonfly's interception line](#dragonfly-interception) instead of chasing, and how much sooner?

![PitchTrack demo](docs/demo.gif)

Full video: [docs/pitchtrack_16x9.mp4](docs/pitchtrack_16x9.mp4)

| Annotated view + radar (16:9) | Phone cut (9:16) |
|---|---|
| ![landscape](docs/still_16x9.jpg) | ![vertical](docs/still_9x16.jpg) |

## How it works

```mermaid
flowchart LR
    V[Drone frame] --> CMC[Camera motion<br/>optical flow on the pitch plane]
    CMC --> REG[Line registration<br/>snap to painted markings]
    REG --> DET[Detection<br/>colour segmentation + YOLO11]
    DET --> TRK[ByteTrack<br/>in camera-stabilised coordinates]
    TRK --> TEAM[Team assignment<br/>kit hue clustering]
    TEAM --> KIN[Metres, km/h, distance]
    KIN --> R[Video + radar + CSV]
```

1. **Pitch calibration (once).** On frame 0, eight corners of the penalty area and goal area are
   located from the painted lines. Their real size is fixed by the Laws of the Game
   (penalty area 40.32 x 16.5 m, goal area 18.32 x 5.5 m), which gives a homography from pixels
   to metres. Reprojection error: about 2 cm.
2. **Camera-motion compensation.** The drone pans about 1,450 px during the clip. Sparse optical
   flow on the pitch, with players masked out, gives a frame-to-frame similarity transform.
   Features are only taken *on the pitch plane*: trees and posts stand above it and move with
   parallax, which biased the estimate.
3. **Line registration.** Chaining 500 small estimates still drifts (about 0.8 m by the end). So
   every frame the known markings are projected into the image and snapped to the painted white
   pixels (ICP over a distance transform). The markings never move, so the error cannot
   accumulate: median residual **under 1 px**.
4. **Detection.** COCO-trained YOLO rarely sees people from straight above; at about 25 px tall it
   found only 11 of the 16 players in frame 0. A pitch is a uniform surface, though, so anything on
   it that is not turf colour, not a painted line (we know where those are) and wears saturated
   kit colours is a candidate. Colour segmentation gives the recall; YOLO11 boxes split blobs
   where players touch, and YOLO finds the ball. Oversized blobs are split with k-means.
5. **Tracking.** ByteTrack runs on boxes mapped into frame-0 coordinates, so its Kalman filter
   models the players' motion, not the drone's. Boxes are enlarged for association because small,
   fast boxes have fragile frame-to-frame IoU.
6. **Teams.** The median kit hue of each track (bright, saturated pixels only, Lab a\*b\* plane),
   clustered into two teams on the hue circle. Goalkeepers wear their own colours, so they are
   found as *outliers* from both teams rather than as a cluster.
7. **Clean-up.** Detections at the corner flags (known from the pitch model) are dropped, as are
   tracks whose median position is off the field of play (a substitute on the touchline, a kit
   bag behind the goal). Fragments of the same player are re-linked when one ends and another
   of the same team starts within 1.5 s and within running reach (5 s for a keeper, whose
   colour is unique).
8. **Kinematics.** Positions smoothed over 0.3 s; speed from displacement over 0.5 s windows;
   distance along the path sampled at 5 Hz, so position jitter does not add up.

## Results on the sample clip

The clip (16.6 s, 2560x1440, 30 fps) shows a goal and the celebration: the pink team sprints
from the box to the corner flag.

| Metric | Value |
|---|---|
| Pitch registration residual, every frame | median 1.03 px, p95 3.2 px (about 3 cm / 8 cm) |
| Camera movement compensated | about 1,450 px pan, 2° rotation |
| Players detected per frame | 15 to 20 (YOLO11 alone found 11 of 16 in frame 0) |
| Track IDs for about 20 people | 32 (fragments come from the celebration pile) |
| Ball located | 159 of 499 frames |
| Top speed | 27.4 km/h (pink #20, sprinting to celebrate) |
| Longest distance in 16.6 s | 64.9 m (pink #5) |
| Runtime | about 12 min on a laptop CPU, no GPU |

Full per-player table: [`outputs/summary.txt`](outputs/summary.txt).

Outputs (in `outputs/`): `pitchtrack_16x9.mp4`, `pitchtrack_9x16.mp4`, `tracks.csv`, `intercepts.csv`
(frame, track, team, x/y in metres, speed), `summary.txt`, `trajectories.png`, `heatmaps.png`.

![trajectories](outputs/trajectories.png)

## Dragonfly interception

![dragonfly line vs chasing](docs/dragonfly_16x9.jpg)

A dragonfly does not fly at where its prey *is*. It predicts where the prey is going, turns onto
that collision course, and then keeps the prey at a fixed bearing: if the line of sight starts to
rotate, it turns by a multiple of that rotation. Constant bearing plus shrinking range means
contact. Engineers call it proportional navigation; guided missiles use the same law.

`pitchtrack/intercept.py` turns this into a what-if for every runner on the clip. A virtual
defender starts from a real defender's position, runs at 25 km/h against the runner's **real
tracked path**, and tries two strategies:

| Strategy | Rule |
|---|---|
| Chasing (pure pursuit) | always run straight at where the runner is now |
| Dragonfly line | 1. **predict**: head for the constant-velocity intercept point<br>2. **lock**: hold the bearing to the runner constant<br>3. **correct**: when the runner turns, turn by 4x the line-of-sight rotation |

Both strategies see only the runner's present position and velocity at each step, never the
future: the runner's velocity comes from the last 0.5 s only (a test checks that changing later
positions does not change it). "Caught" means within 1 m inside 3 s. A runner is a player at
14 km/h or faster; the defender is an opponent who starts 3 to 20 m away (closer is marking, not
intercepting). Each frame of each such pair is one "moment": 8,562 moments from 123
runner/defender pairings (632 separate episodes). Percentages are over moments, so a long
episode counts more than a short one.

| Runs on this clip | Moments | Dragonfly line | Chasing | Only the dragonfly line |
|---|---|---|---|---|
| All | 8,562 | 30% | 18% | 12% |
| Runner coming towards the defender (<45°) | 743 | 100% | 55% | 44% |
| Crossing (45 to 135°) | 3,636 | 40% | 23% | 18% |
| Running away (>135°) | 4,183 | 8% | 8% | 1% |

Chasing caught a runner the dragonfly line missed in one moment out of 8,562. When both catch, the dragonfly
line is a little sooner (median 0.10 s, up to 1.5 s). The real gain is the runs chasing never
closes: a runner coming at a defender at an angle turns a chaser into a tail-chaser at equal
speed, while the dragonfly line cuts across. Running away, geometry gives both the same answer.

The video shows one pair per moment, picked where the two strategies differ most, so the picture
is the clearest case, not a typical one. Every pair is in `outputs/intercepts.csv` and the table
above is computed from all of them.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/get_assets.sh            # sample clip (Pexels) + YOLO11 weights
python -m pitchtrack.cli --video data/drone_match.mp4 --config configs/drone_match.json --out outputs
python tools/check_calibration.py data/drone_match.mp4 configs/drone_match.json outputs/   # optional
python -m pytest -q tests
```

Detection results are cached in `outputs/perception.pkl`; add `--reuse` to re-track and re-render
in a minute without running detection again. `--device mps` or `--device cuda` speeds up YOLO.

**Your own clip:** run `python tools/pick_points.py data/clip.mp4 configs/clip.json --width 68`,
click the landmarks it asks for, then check the overlay with `tools/check_calibration.py`.

## Limitations (honest ones)

- Built for a **near-vertical drone view** with a visible penalty area. A broadcast camera angle
  needs a full homography and a different detector (a fine-tuned YOLO model).
- Colour segmentation assumes kits differ from the turf. A green kit on grass would need YOLO only.
- When players pile up (the celebration), tracks break and IDs can swap: 32 IDs for about 20 people. There is no appearance re-identification.
- The ball is small and often missed from this height; it is shown only when detected.
- Pitch width is measured from one touchline (about 74.5 m); positions along the width beyond
  the penalty area depend on it.
- Tested on one 16-second clip. Numbers above describe that clip, not a benchmark.
- The interception what-if assumes a defender at a constant 25 km/h with instant turns and no
  acceleration, and treats the runner's tracked path as given (the runner does not react).
  It compares two strategies fairly; it does not say what a real defender should have done.
  Where a track has a short gap, the runner's path is interpolated between detections; that
  shapes the runner's path for both strategies equally.
  Much of the clip is the goal celebration, so most runs there are celebrations, not attacks.

## Credits

- Footage: [Drone Footage of a Football Match](https://www.pexels.com/video/drone-footage-of-a-football-match-16186236/)
  by Vitaliy Haiduk, Pexels License. Not stored in this repo; `scripts/get_assets.sh` downloads it.
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0) for detection and
  its ByteTrack implementation. ByteTrack: Zhang et al., ECCV 2022.
- [supervision](https://github.com/roboflow/supervision), OpenCV, scikit-learn.

PitchTrack's own code is MIT licensed. It depends on Ultralytics, which is AGPL-3.0: check what
that means for your use before you ship it in a product.
