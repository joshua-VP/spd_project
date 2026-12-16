# Football Match Analysis — Computer Vision Pipeline

Takes broadcast football footage and produces an annotated video plus match analytics: every player, referee and the ball tracked with persistent IDs, players grouped into teams by shirt colour, ball possession per team, and a heat map of where the ball spent its time, shown as a mini pitch in the corner of the video.

Built with YOLOv8 (Ultralytics), ByteTrack (supervision), OpenCV, scikit-learn, pandas and NumPy.

## What it produces

| Output | Made by | Contents |
|---|---|---|
| `output_videos/output_video.avi` | `main.py` | Annotated match: team-coloured ellipses and ID badges under players, referee badges, ball and possession markers, team possession HUD |
| `output_videos/<video>_ball_heatmap.avi` | `run_ball_heatmap.py` | The same video with a mini pitch heat map in the bottom-right corner, above the possession HUD, building up as the clip plays |
| `output_videos/<video>_ball_minimap.png` | `run_ball_heatmap.py` | Top-down pitch with the final ball heat map |
| `output_videos/<video>_ball_heatmap.png` | `run_ball_heatmap.py` | The heat map drawn over a panorama stitched from the whole clip |

## Team and responsibilities

The work is split into three areas. The data passed between them is defined in [`docs/CONTRACT.md`](docs/CONTRACT.md), and the open integration items are tracked in [`INTEGRATION_TODO.md`](INTEGRATION_TODO.md).

### Person A — Detection, Tracking and Camera

- **Model training** (`training/`): YOLOv8 fine-tuned on a 612-image Roboflow football dataset with four classes (ball, goalkeeper, player, referee). Colab notebook and `train.py`; weights in `models/best.pt`.
- **Tracker** (`trackers/tracker.py`): batch YOLO inference, ByteTrack persistent IDs, goalkeepers merged into players, cached results in `stubs/`.
- **Player ID stabilisation**: motion- and colour-aware matching that keeps a player's ID through crossings, tackles and occlusions.
- **Camera movement** (`camera_movement_estimator/`): Lucas-Kanade optical flow on the advertising boards to measure camera pan.
- **Pipeline integration** (`main.py`): wiring of all stages, data-contract checks, FPS read from the video, possession HUD.
- Demo and verification scripts: `demo_person_a.py`, `run_person_a_on_real_video.py`, `generate_sample_match.py`, `tests/test_person_a.py`.

### Person B — Analytics and Video Output

- **Data contract** (`docs/CONTRACT.md`): the shared `tracks` format and who owns which keys.
- **Utilities** (`utils/`): video reading and writing, FPS detection, bounding-box geometry.
- **Test data**: `generate_dummy_stub.py` creates a synthetic match with known ground truth; `dev_run.py` runs the analytics half on it without needing the detector.
- **Annotation layer** (`annotations/annotator.py`): semi-transparent team-coloured ellipses, ID badges, referee badges, ball and possession triangles, depth-sorted so foreground players draw on top.
- **Team assignment** (`team_assigner/`): K-Means clustering of shirt colours into two teams.
- **Ball possession** (`player_ball_assigner/`): assigns the ball to the nearest player and records which team has it each frame.
- Integration tracking (`INTEGRATION_TODO.md`) and tests for the utilities and annotator.

### Person C — Ball Heat Map and Pitch Mapping

- **Full camera tracking** (`heatmap/camera_homography.py`): a per-frame homography covering pan, tilt and zoom, tracked from keyframes. Players, the ball and fixed on-screen graphics are masked out.
- **Pitch calibration and mini pitch** (`heatmap/pitch_minimap.py`): maps pixels to metres on a 105 × 68 m pitch from hand-located pitch markings (mean error 0.34 m on the sample clip) and draws the top-down mini pitch.
- **Ball in the air** (`heatmap/ground_path.py`, `flag_airborne`): one camera cannot see height, so a lofted ball maps too far away. Between two player touches, a path that bows away from the camera is replaced with the straight ground path; other airborne or off-pitch stretches are dropped.
- **Heat map and runner** (`heatmap/ball_heatmap.py`, `run_ball_heatmap.py`): density map, stitched panorama, video overlay; streams the video frame by frame so memory stays low.
- Tests for all four heat map modules.

## How the pipeline works

`main.py` runs these stages in order:

1. Read the video and its real frame rate.
2. Detect and track players, referees and the ball (or load cached tracks from `stubs/`).
3. Check the tracks against the data contract.
4. Measure camera movement and adjust positions for it.
5. Assign teams and stabilise player IDs.
6. Fill in missed ball detections by interpolation.
7. Work out which player and team has the ball in each frame.
8. Draw annotations and the possession HUD, and save the video.

`run_ball_heatmap.py` then builds the ball heat map from the same cached tracks:

1. Track the camera through the clip (cached as `stubs/<video>_camera_homography_stub.pkl`).
2. Map every ball position to metres on the pitch.
3. Find player touches and straighten ball-in-the-air stretches between them.
4. Build the heat map and draw it as a mini pitch onto the video.

## Project structure

```
spd_project/
├── main.py                        # Full pipeline entry point
├── run_ball_heatmap.py            # Ball heat map and mini pitch
├── dev_run.py                     # Analytics half on synthetic data
├── generate_dummy_stub.py         # Synthetic match + ground truth
├── requirements.txt
├── INTEGRATION_TODO.md            # Open integration items
├── docs/CONTRACT.md               # Shared data format
│
├── training/                      # YOLO training (Colab notebook, train.py)
├── models/best.pt                 # Fine-tuned YOLO weights
├── input_videos/08fd33_4.mp4      # Sample match clip (30 s, 25 fps, 1080p)
├── stubs/                         # Cached tracks and camera data
├── output_videos/                 # Generated videos and images (not in git)
│
├── trackers/tracker.py            # Detection, ByteTrack, ID stabilisation
├── camera_movement_estimator/     # Optical-flow camera pan
├── team_assigner/                 # K-Means team colours
├── player_ball_assigner/          # Ball possession
├── annotations/annotator.py       # On-screen drawing
├── utils/                         # Video I/O, bbox geometry
├── heatmap/
│   ├── camera_homography.py       # Per-frame camera homography
│   ├── ball_heatmap.py            # Density map, panorama, overlay
│   ├── pitch_minimap.py           # Pitch calibration, mini pitch, airborne filter
│   └── ground_path.py             # Touch-anchored ground path
│
└── tests/                         # pytest suite
```

## Setup

Python 3.11 in a virtual environment is recommended. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt "numpy<2" pytest
```

- `numpy<2` is needed because the pinned Ultralytics and OpenCV versions were built against NumPy 1.x.
- If activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

Newer PyTorch versions refuse to load the older YOLO weights file by default. If you trust `models/best.pt`, allow it for the current terminal:

```powershell
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
```

## Running

**Full pipeline** on the sample clip (uses the cached tracks in `stubs/`, so YOLO does not need to run):

```powershell
python main.py --input input_videos\08fd33_4.mp4 --output output_videos\output_video.avi
```

**Ball heat map**, drawn onto the annotated video above the possession HUD:

```powershell
python run_ball_heatmap.py --base-video output_videos\output_video.avi
```

| Option | Effect |
|---|---|
| `--input <video>` | Clip to use (its tracks stub must exist: run `main.py` on it first) |
| `--base-video <video>` | Draw onto this video instead of the raw input |
| `--output-video <file>` | Output file name (use a new name if the old file is open in a player) |
| `--no-touch-anchor` | Drop ball-in-the-air stretches instead of straightening them |
| `--keep-airborne` | No airborne handling at all |
| `--max-gap <frames>` | Longest missed-ball gap to fill in (default 12; `-1` fills all) |
| `--pitch-overlay` | Also tint the pitch itself in the video |
| `--no-video` | Only write the still images |

**Analytics half on synthetic data** (no detector needed):

```powershell
python generate_dummy_stub.py
python dev_run.py
```

Videos are written as `.avi`. Open them with, for example, `start output_videos\output_video.avi`.

**New clips:** the first run of `main.py` on a new video runs YOLO on every frame, which is slow on a CPU. The pipeline loads the whole clip into memory, about 6 MB per 1080p frame, so keep clips short (roughly a minute or less on a 16 GB machine).

## Tests

```powershell
python -m pytest -q
```

138 tests cover the utilities, annotator, tracker, camera homography, heat map, mini pitch and touch-anchored ground path.

## Detection classes

| ID | Class | Tracking |
|----|------------|----------|
| 0 | Ball | Fixed ID 1, interpolated over short gaps |
| 1 | Goalkeeper | Merged into the player class |
| 2 | Player | ByteTrack persistent IDs, stabilised |
| 3 | Referee | ByteTrack persistent IDs |

## Known limitations

- **Mini pitch needs a calibration per video.** Only `08fd33_4` has hand-located pitch markings; other clips get the panorama heat map but no mini pitch until a per-frame pitch detector (planned homography step) replaces the hand calibration.
- **Ball in the air is inferred, not measured.** Lofted balls are found from player touches and the shape of the path. A missed touch (for example an undetected header) can hide a flight, and the settings were tuned on the sample clip.
- **Team assignment** can fail when both kits are similar colours (seen on a second test clip with two reddish kits).
- **Speed and distance per player** and the real-world homography step are planned but not built yet.

See [`INTEGRATION_TODO.md`](INTEGRATION_TODO.md) for the full list of open items.
