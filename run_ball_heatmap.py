"""
Ball heat map runner — Person B.

Builds a heat map of where the ball spends time in a clip, from Person A's
cached tracks stub. No YOLO run is needed.

Outputs:
  1. <video>_ball_heatmap.png  heat map over a panorama stitched from the video.
  2. <video>_ball_minimap.png  the same heat map on a top-down pitch
                               (only for videos with a pitch calibration).
  3. <video>_ball_heatmap.avi  video with a mini pitch in the bottom-right
                               corner whose heat builds up as the clip plays.

Usage (PowerShell, venv active):
  python run_ball_heatmap.py
  python run_ball_heatmap.py --base-video output_videos\\output_video.avi
      (draw the mini pitch onto main.py's annotated video, above the
       possession HUD — this is how it looks in the final product)
  python run_ball_heatmap.py --pitch-overlay   (also tint the pitch itself)
  python run_ball_heatmap.py --max-gap -1      (fill every ball gap)

Camera movement: by default this re-runs Person A's CameraMovementEstimator
with minimum_distance = 0 (see heatmap/ball_heatmap.py for why) and caches
the result as stubs/<video>_camera_movement_fine_stub.pkl. Pass
--camera-stub to use a specific stub instead.

The video is streamed frame by frame, so memory stays low even for long clips.
"""

import argparse
import os
import pickle

import cv2

from heatmap import (
    PitchCanvas,
    accumulate_counts,
    ball_reference_points,
    build_panorama,
    calibration_for,
    colourise,
    cumulative_camera_offsets,
    density_for_frame,
    draw_pitch,
    drop_long_gaps,
    on_pitch,
    overlay_minimap,
    pitch_counts,
    pitch_density,
    pitch_zone_shares,
    possession_hud_offset,
    reference_canvas,
    render_minimap,
    smooth_and_normalise,
    to_pitch,
    zone_shares,
)
from heatmap.ball_heatmap import DEFAULT_MAX_GAP
from utils import get_video_fps

LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_COLOR = (255, 255, 255)
LABEL_SHADOW = (0, 0, 0)
MINIMAP_STILL_WIDTH = 900  # px, size of the standalone mini map image


def iter_frames(video_path):
    """Yield frames one at a time instead of loading the whole video."""
    cap = cv2.VideoCapture(video_path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


class LazyFrames:
    """
    List-like view of a video that reads frames on demand.

    Person A's CameraMovementEstimator indexes frames[0], frames[1], ... in
    order, so this keeps one frame in memory instead of the whole video.
    """

    def __init__(self, video_path, num_frames):
        self._cap = cv2.VideoCapture(video_path)
        self._n = num_frames
        self._idx = -1
        self._frame = None

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        if i < 0 or i >= self._n:
            raise IndexError(i)
        if i != self._idx:
            if i != self._idx + 1:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = self._cap.read()
            if not ok:
                raise IndexError(f"could not read frame {i}")
            self._idx, self._frame = i, frame
        return self._frame

    def release(self):
        self._cap.release()


def fine_camera_movement(video_path, num_frames, stub_path):
    """
    Camera movement that keeps small shifts, cached to stub_path.

    Uses Person A's estimator unchanged except for this instance's
    minimum_distance, so his own pipeline is not affected.
    """
    if os.path.exists(stub_path):
        with open(stub_path, "rb") as f:
            return pickle.load(f)

    from camera_movement_estimator import CameraMovementEstimator

    print("Computing fine camera movement (one-off, about a minute)...")
    frames = LazyFrames(video_path, num_frames)
    try:
        estimator = CameraMovementEstimator(frames[0])
        estimator.minimum_distance = 0
        movement = estimator.get_camera_movement(frames, read_from_stub=False, stub_path=stub_path)
    finally:
        frames.release()
    return movement


def interpolate_ball(ball_tracks):
    """
    Fill missed ball frames with Person A's interpolation (CONTRACT.md section 4).

    Imported here so the heat map module itself does not depend on the tracker.
    """
    from trackers import Tracker

    return Tracker(model_path=None).interpolate_ball_positions(ball_tracks)


def draw_label(frame, text, org, scale=0.8):
    cv2.putText(frame, text, (org[0] + 2, org[1] + 2), LABEL_FONT, scale, LABEL_SHADOW, 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, LABEL_FONT, scale, LABEL_COLOR, 2, cv2.LINE_AA)


def add_title_bar(minimap, text):
    """Mini map with a small dark title strip on top."""
    bar_h = 24
    out = cv2.copyMakeBorder(minimap, bar_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(out, text, (8, 17), LABEL_FONT, 0.5, LABEL_COLOR, 1, cv2.LINE_AA)
    return out


def pct(x):
    return f"{100 * x:.0f}%"


def main():
    parser = argparse.ArgumentParser(description="Ball heat map")
    parser.add_argument("--input", default="input_videos/08fd33_4.mp4")
    parser.add_argument("--tracks-stub", default=None, help="default: stubs/<video>_tracks_stub.pkl")
    parser.add_argument("--camera-stub", default=None,
                        help="default: stubs/<video>_camera_movement_fine_stub.pkl (computed if missing)")
    parser.add_argument("--max-gap", type=int, default=DEFAULT_MAX_GAP,
                        help=f"longest ball gap in frames to fill (default {DEFAULT_MAX_GAP}; -1 fills all)")
    parser.add_argument("--base-video", default=None,
                        help="draw the mini pitch onto this video (e.g. main.py's annotated output) "
                             "instead of the raw input, stacked above the possession HUD")
    parser.add_argument("--pitch-overlay", action="store_true", help="also tint the pitch itself in the video")
    parser.add_argument("--output-image", default=None, help="default: output_videos/<video>_ball_heatmap.png")
    parser.add_argument("--output-video", default=None, help="default: output_videos/<video>_ball_heatmap.avi")
    parser.add_argument("--no-video", action="store_true", help="only write the still images")
    args = parser.parse_args()

    name = os.path.splitext(os.path.basename(args.input))[0]
    tracks_stub = args.tracks_stub or f"stubs/{name}_tracks_stub.pkl"
    out_image = args.output_image or f"output_videos/{name}_ball_heatmap.png"
    out_minimap = os.path.join(os.path.dirname(out_image) or ".", f"{name}_ball_minimap.png")
    out_video = args.output_video or f"output_videos/{name}_ball_heatmap.avi"
    max_gap = None if args.max_gap < 0 else args.max_gap

    for path in [args.input, tracks_stub] + ([args.base_video] if args.base_video else []):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path!r} not found. Run main.py on this video first.")

    with open(tracks_stub, "rb") as f:
        tracks = pickle.load(f)
    raw_ball = tracks["ball"]
    num_frames = len(raw_ball)

    if args.camera_stub:
        with open(args.camera_stub, "rb") as f:
            camera_movement = pickle.load(f)
    else:
        camera_movement = fine_camera_movement(
            args.input, num_frames, f"stubs/{name}_camera_movement_fine_stub.pkl"
        )

    cap = cv2.VideoCapture(args.input)
    frame_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    fps = get_video_fps(args.input)

    detected = sum(1 for d in raw_ball if 1 in d)
    ball = drop_long_gaps(raw_ball, interpolate_ball(raw_ball), max_gap)
    used = sum(1 for d in ball if 1 in d)

    points, point_frames = ball_reference_points(ball, camera_movement)
    origin, canvas_size = reference_canvas(frame_size, camera_movement)
    density = smooth_and_normalise(accumulate_counts(points, origin, canvas_size))

    gap_text = "all gaps filled" if max_gap is None else f"gaps up to {max_gap} frames filled"
    print(f"Video: {args.input}  ({num_frames} frames @ {fps:.2f} fps, {frame_size[0]}x{frame_size[1]})")
    print(f"Ball detected in {detected}/{num_frames} frames ({pct(detected / max(1, num_frames))}).")
    print(f"Frames used: {used}/{num_frames} ({detected} detected + {used - detected} interpolated; {gap_text}).")

    # --- pitch (mini map) ----------------------------------------------------
    homography = calibration_for(name)
    points_m = None
    if homography is None:
        print(f"No pitch calibration for '{name}': skipping the mini pitch "
              f"(add one to PITCH_CALIBRATIONS in heatmap/pitch_minimap.py).")
        shares = zone_shares(points, origin, canvas_size)
        print(f"Ball time by third of the covered area: left {pct(shares['left'])} | "
              f"centre {pct(shares['centre'])} | right {pct(shares['right'])}")
    else:
        points_m = to_pitch(points, homography)
        keep = on_pitch(points_m)
        print(f"Points on the pitch: {int(keep.sum())}/{len(points_m)} "
              f"({len(points_m) - int(keep.sum())} off the pitch, e.g. false detections in the crowd, dropped)")
        shares = pitch_zone_shares(points_m[keep])
        t, ch = shares["thirds"], shares["channels"]
        print(f"Ball time by pitch third (as seen on screen): left {pct(t['left'])} | "
              f"middle {pct(t['middle'])} | right {pct(t['right'])}")
        print(f"Ball time by channel: far side {pct(ch['far'])} | centre {pct(ch['centre'])} | "
              f"near side {pct(ch['near'])}")

        big = PitchCanvas(MINIMAP_STILL_WIDTH, padding=20)
        still_map = render_minimap(draw_pitch(big), big, pitch_density(pitch_counts(points_m)))
        cv2.imwrite(out_minimap, add_title_bar(still_map, f"Ball heat map  ({num_frames / fps:.0f}s)"))
        print(f"Saved mini pitch image: {out_minimap}")

    # --- panorama still ------------------------------------------------------
    os.makedirs(os.path.dirname(out_image) or ".", exist_ok=True)
    panorama = build_panorama(iter_frames(args.input), camera_movement, origin, canvas_size)
    still = colourise(panorama, density)
    draw_label(still, f"Ball heat map  ({num_frames / fps:.0f}s, {used} of {num_frames} frames)",
               (20, canvas_size[1] - 25))
    cv2.imwrite(out_image, still)
    print(f"Saved panorama image: {out_image}")

    if args.no_video:
        return

    # --- video ---------------------------------------------------------------
    offsets = cumulative_camera_offsets(camera_movement)
    point_at = dict(zip(point_frames.tolist(), points.tolist()))
    pitch_at = dict(zip(point_frames.tolist(), points_m.tolist())) if points_m is not None else {}
    canvas = PitchCanvas()
    pitch_img = draw_pitch(canvas)
    bottom_offset = possession_hud_offset(frame_size[1]) if args.base_video else 0
    source = args.base_video or args.input

    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"XVID"), fps, frame_size)
    if not writer.isOpened():
        raise OSError(
            f"Could not write {out_video!r}. If it is open in a video player, close it "
            f"or pass --output-video with a different name."
        )
    running_px, running_m = None, None
    try:
        for frame_num, frame in enumerate(iter_frames(source)):
            if frame_num >= num_frames:
                break
            out = frame
            if frame_num in point_at:
                running_px = accumulate_counts([point_at[frame_num]], origin, canvas_size, grid=running_px)
            if args.pitch_overlay and running_px is not None:
                out = colourise(out, density_for_frame(
                    smooth_and_normalise(running_px), frame_num, camera_movement, origin,
                    frame_size, offsets=offsets))

            if homography is not None:
                ball_m = pitch_at.get(frame_num)
                if ball_m is not None:
                    running_m = pitch_counts([ball_m], grid=running_m)
                dens = pitch_density(running_m) if running_m is not None else pitch_density(pitch_counts([]))
                mini = add_title_bar(render_minimap(pitch_img, canvas, dens, ball_m), "Ball heat map")
                out = overlay_minimap(out, mini, bottom_offset=bottom_offset)
            elif not args.pitch_overlay and running_px is not None:
                # no calibration: fall back to tinting the pitch so the video still shows something
                out = colourise(out, density_for_frame(
                    smooth_and_normalise(running_px), frame_num, camera_movement, origin,
                    frame_size, offsets=offsets))
            writer.write(out)
    finally:
        writer.release()
    print(f"Saved video: {out_video}")


if __name__ == "__main__":
    main()
