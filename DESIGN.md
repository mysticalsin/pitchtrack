# PitchTrack Studio: design

A local web page for running PitchTrack on your own clip and watching it work.

    python -m pitchtrack.web          # then open http://127.0.0.1:8765

## Goals

- Bring your own clip: drag and drop it, pick a file, or paste a path on this machine.
- Calibrate in the browser: click the pitch landmarks on the first frame instead of using the
  OpenCV window tool. See the regulation markings drawn back onto the frame before running.
- Watch it live: every processed frame streams to the page as it is done (detections, the
  pitch lines the camera registration found, a radar of positions in metres), then the final
  render streams the same way.
- Get the results on the same page: both videos, the per-player table, the dragonfly
  interception table, and every file to download.

## Non-goals

- Real-time camera input. Detection runs at under 1 frame per second on a laptop CPU (0.4 to 0.7 measured), so a
  live feed would fall behind at once. "Live" means watching the processing as it happens.
- Hosting or sharing. The server binds to 127.0.0.1 only and has no accounts.
- Several jobs at once. One CPU-bound job at a time; a second start is refused until it ends.

## Flow

```mermaid
flowchart LR
  A[1 Clip<br/>drop, pick, path or sample] --> B[2 Calibrate<br/>click landmarks, check overlay]
  B --> C[3 Run<br/>live frames, progress, ETA]
  C --> D[4 Results<br/>videos, tables, downloads]
```

1. **Clip.** Upload (raw `PUT` of the file body, streamed to disk) or register a local path.
   The server opens the clip with OpenCV and returns size, fps, frame count and duration, or a
   clear error. The bundled sample clip is always offered.
2. **Calibrate.** The first frame is shown full width. A small pitch diagram highlights the
   landmark to click next (penalty area and goal area corners). Each click is placed at the
   frame's real pixel position; landmarks you cannot see can be skipped; undo is one click.
   At four or more points the server fits the homography and returns the frame with the
   regulation markings drawn back on, plus the mean landmark error in metres, so a bad click
   is visible before anything runs. Pitch width is an input (default 68 m).
3. **Run.** Options: how many seconds of the clip to process (default all), and the dragonfly
   defender speed. The live view is an MJPEG stream of the latest frame. Status is polled
   twice a second: stage, frame n of N, frames per second, ETA. Cancel stops between frames.
   For the sample clip with its stock calibration, cached detections are reused, so the demo
   reaches the render in seconds.
4. **Results.** 16:9 and 9:16 videos (served with HTTP range support so they seek), the
   summary, the interception table, trajectories, heatmaps, `tracks.csv`, `intercepts.csv`.

## Architecture

- `pitchtrack/pipeline.py`: the whole run as one function, `run(...)`, with two optional hooks:
  `on_status(stage, done, total)` and `on_preview(bgr_image)`. The CLI and the web server both
  call it, so there is one pipeline. `perceive` gains an `on_frame` hook; nothing else changes.
- `pitchtrack/web/server.py`: Python standard library only (`ThreadingHTTPServer`): no new
  dependencies. In-memory registries of clips and jobs; the job runs in a worker thread.
- `pitchtrack/web/static/`: one HTML page, one CSS file, one JS file. No build step, no
  framework.
- Files: uploads in `runs/uploads/`, each job in `runs/<job id>/` (git-ignored).

### API

| Method | Path | Does |
|---|---|---|
| GET | `/` , `/static/*` | the page |
| GET | `/api/clips` | known clips (the sample first) |
| PUT | `/api/upload?name=clip.mp4` | stream the body to disk, register the clip |
| POST | `/api/clips` `{path}` | register a clip already on this machine |
| GET | `/api/clips/<id>/frame.jpg` | first frame, full resolution |
| GET | `/api/landmarks` | landmark names, metres, and the sample's stock clicks |
| POST | `/api/calibrate` `{clip, points, width}` | homography check: overlay image + error |
| POST | `/api/jobs` `{clip, points, width, max_seconds, defender_kmh}` | start a run |
| GET | `/api/jobs/<id>` | status, and results when done |
| GET | `/api/jobs/<id>/live.mjpg` | live frames |
| POST | `/api/jobs/<id>/cancel` | stop |
| GET | `/runs/<id>/<file>` | outputs, with range requests |

### Safety

- Binds to 127.0.0.1. Files are only served from `static/` and `runs/`, after resolving the
  path and checking it stays inside; anything else is a 404.
- Uploads get a generated name; only video extensions are accepted; size is capped (8 GB).
- A registered local path must be an existing file with a video extension that OpenCV can read.

## Visual design

Same language as the rendered video, so the page and the output feel like one product.

- Background `#0d0f11`, cards `#1b1e22`, hairlines `#2c3036`, text `#f5f5f5`, muted `#9a9a9a`.
- Accent: the dragonfly blue `#00d2ff` for the primary action, the current step and the live
  indicator. Team colours appear only in data.
- Type: system UI stack; numbers in tabular figures; headings in caps with letter spacing, as
  in the video cards.
- Layout: a step rail on top (1 Clip, 2 Calibrate, 3 Run, 4 Results), one card per step below,
  max width 1280 px. The live view takes the full card width; the status column sits beside it
  on wide screens and below it on narrow ones.
- States: every button has a disabled and a busy state; errors appear in the card that caused
  them, in plain words, with what to do next.

## Testing

- Server tests with a fake pipeline injected: upload a generated clip, register a path, path
  traversal refused, calibration check returns a small error for the stock sample clicks,
  fewer than four points refused, a job streams previews and ends with results.
- Pipeline hook test: the real pipeline on the first frames of the sample clip calls
  `on_status` and `on_preview`.
- End to end in a real browser: sample clip with cached detections, then a short live
  detection run.
