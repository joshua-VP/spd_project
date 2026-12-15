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
  python run_ball_heatmap.py --keep-airborne   (no airborne handling at all)
  python run_ball_heatmap.py --no-touch-anchor (only drop airborne stretches)

Ball in the air: between two player touches, a stretch that bows towards
the far side is replaced by the straight ground path (heatmap/ground_path.py);
anything left that still looks airborne is dropped (flag_airborne).

Camera: a full per-frame homography (pan, tilt and zoom) is estimated with
heatmap/camera_homography.py and cached as
stubs/<video>_camera_homography_stub.pkl. The first run takes about a minute.

The video is streamed frame by frame, so memory stays low even for long clips.
"""

import argparse
import os
import pickle

import cv2
import numpy as np

from heatmap import (
    PitchCanvas,
    accumulate_counts,
    apply_homography,
    ball_reference_points_h,
    build_panorama_h,
    calibration_for,
    colourise,
    density_for_frame_h,
    draw_pitch,
    drop_long_gaps,
    estimate_frame_homographies,
    flag_airborne,
    on_pitch,
    overlay_minimap,
    pitch_counts,
    pitch_density,
    pitch_zone_shares,
    possession_hud_offset,
    reference_canvas_h,
    render_minimap,
    smooth_and_normalise,
    static_overlay_mask,
    to_pitch,
    zone_shares,
)
from heatmap.ball_heatmap import DEFAULT_MAX_GAP
from heatmap.ground_path import (
    find_touches,
    player_feet_on_pitch,
    touch_anchored_path,
    upscreen_directions,
)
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

    Sequential access (frames[0], frames[1], ...) keeps one frame in memory;
    other access seeks, which is slower but fine for occasional samples.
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


def camera_homographies(video_path, num_frames, tracks, stub_path):
    """Per-frame frame -> frame-0 homographies, cached to stub_path."""
    if os.path.exists(stub_path):
        with open(stub_path, "rb") as f:
            stored = pickle.load(f)
        if len(stored) == num_frames:
            return [np.asarray(g, dtype=np.float64) for g in stored]

    print("Tracking the camera (one-off, about a minute)...")
    frames = LazyFrames(video_path, num_frames)
    try:
        overlay = static_overlay_mask(frames, num_frames)
    finally:
        frames.release()
    frames = LazyFrames(video_path, num_frames)
    try:
        homographies = estimate_frame_homographies(frames, num_frames, tracks, overlay)
    finally:
        frames.release()
    os.makedirs(os.path.dirname(stub_path) or ".", exist_ok=True)
    with open(stub_path, "wb") as f:
        pickle.dump([g.tolist() for g in homographies], f, protocol=4)
    return homographies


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
    parser.add_argument("--max-gap", type=int, default=DEFAULT_MAX_GAP,
                        help=f"longest ball gap in frames to fill (default {DEFAULT_MAX_GAP}; -1 fills all)")
    parser.add_argument("--keep-airborne", action="store_true",
                        help="use raw positions even where the ball looks airborne")
    parser.add_argument("--no-touch-anchor", action="store_true",
                        help="drop airborne stretches instead of straightening them between touches")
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

    frame_to_ref = camera_homographies(
        args.input, num_frames, tracks, f"stubs/{name}_camera_homography_stub.pkl"
    )

    cap = cv2.VideoCapture(args.input)
    frame_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    fps = get_video_fps(args.input)

    detected_mask = [1 in d for d in raw_ball]
    detected = sum(detected_mask)
    ball = drop_long_gaps(raw_ball, interpolate_ball(raw_ball), max_gap)
    used = sum(1 for d in ball if 1 in d)

    points, point_frames = ball_reference_points_h(ball, frame_to_ref)
    origin, canvas_size = reference_canvas_h(frame_size, frame_to_ref)

    gap_text = "all gaps filled" if max_gap is None else f"gaps up to {max_gap} frames filled"
    print(f"Video: {args.input}  ({num_frames} frames @ {fps:.2f} fps, {frame_size[0]}x{frame_size[1]})")
    print(f"Ball detected in {detected}/{num_frames} frames ({pct(detected / max(1, num_frames))}).")
    print(f"Frames with a ball position: {used}/{num_frames} "
          f"({detected} detected + {used - detected} interpolated; {gap_text}).")

    # --- pitch mapping, off-pitch and airborne filtering ----------------------
    homography = calibration_for(name, frame_to_ref)
    keep = np.ones(len(points), bool)
    points_m = None
    if homography is None:
        print(f"No pitch calibration for '{name}': skipping the mini pitch "
              f"(add one to PITCH_CALIBRATIONS in heatmap/pitch_minimap.py).")
    else:
        points_m = to_pitch(points, homography)
        corrected = np.zeros(len(points), bool)

        if not args.keep_airborne and not args.no_touch_anchor:
            # Touch-anchored ground path: between two touches, a ball that bows
            # towards the far side was in the air; use the straight line instead.
            det = np.array([detected_mask[f] for f in point_frames], bool)
            ball_px = np.array([((ball[f][1]["bbox"][0] + ball[f][1]["bbox"][2]) / 2.0,
                                 (ball[f][1]["bbox"][1] + ball[f][1]["bbox"][3]) / 2.0)
                                for f in point_frames]).reshape(-1, 2)
            feet = player_feet_on_pitch(tracks["players"], frame_to_ref, homography)
            touches = find_touches(point_frames, points_m, det, feet, fps)
            path = touch_anchored_path(
                point_frames, points_m,
                upscreen_directions(ball_px, point_frames, frame_to_ref, homography),
                touches, fps,
            )
            point_frames, points_m, corrected = path["frames"], path["points"], path["corrected"]
            points = apply_homography(points_m, np.linalg.inv(homography))
            print(f"Found {len(touches)} touches; straightened {len(path['segments'])} "
                  f"ball-in-the-air stretches ({int(corrected.sum())} frames)"
                  + (f": {[(a, b) for a, b, _ in path['segments']]}" if path["segments"] else "") + ".")
            for a, b, reason in path["skipped"]:
                print(f"  left frames {a}-{b} alone ({reason}).")

        off = ~on_pitch(points_m)
        interpolated = np.array([not detected_mask[f] for f in point_frames], bool) & ~corrected
        airborne = np.zeros(len(points), bool) if args.keep_airborne else \
            flag_airborne(points_m, point_frames, interpolated, fps) & ~corrected
        keep = ~off & ~airborne
        print(f"Dropped {int(off.sum())} off-pitch positions and "
              f"{int((airborne & ~off).sum())} more as ball-in-the-air"
              f"{' (disabled)' if args.keep_airborne else ''}; {int(keep.sum())} used.")

    density = smooth_and_normalise(accumulate_counts(points[keep], origin, canvas_size))

    if points_m is not None:
        shares = pitch_zone_shares(points_m[keep])
        t, ch = shares["thirds"], shares["channels"]
        print(f"Ball time by pitch third (as seen on screen): left {pct(t['left'])} | "
              f"middle {pct(t['middle'])} | right {pct(t['right'])}")
        print(f"Ball time by channel: far side {pct(ch['far'])} | centre {pct(ch['centre'])} | "
              f"near side {pct(ch['near'])}")
        big = PitchCanvas(MINIMAP_STILL_WIDTH, padding=20)
        still_map = render_minimap(draw_pitch(big), big, pitch_density(pitch_counts(points_m[keep])))
        cv2.imwrite(out_minimap, add_title_bar(still_map, f"Ball heat map  ({num_frames / fps:.0f}s)"))
        print(f"Saved mini pitch image: {out_minimap}")
    else:
        shares = zone_shares(points, origin, canvas_size)
        print(f"Ball time by third of the covered area: left {pct(shares['left'])} | "
              f"centre {pct(shares['centre'])} | right {pct(shares['right'])}")

    # --- panorama still ------------------------------------------------------
    os.makedirs(os.path.dirname(out_image) or ".", exist_ok=True)
    panorama = build_panorama_h(iter_frames(args.input), frame_to_ref, origin, canvas_size)
    still = colourise(panorama, density)
    draw_label(still, f"Ball heat map  ({num_frames / fps:.0f}s, {int(keep.sum())} of {num_frames} frames)",
               (20, canvas_size[1] - 25))
    cv2.imwrite(out_image, still)
    print(f"Saved panorama image: {out_image}")

    if args.no_video:
        return

    # --- video ---------------------------------------------------------------
    kept_frames = point_frames[keep].tolist()
    point_at = dict(zip(kept_frames, points[keep].tolist()))
    pitch_at = dict(zip(kept_frames, points_m[keep].tolist())) if points_m is not None else {}
    canvas = PitchCanvas()
    pitch_img = draw_pitch(canvas)
    empty_density = pitch_density(pitch_counts([]))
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
            tint = args.pitch_overlay or homography is None
            if tint and running_px is not None:
                out = colourise(out, density_for_frame_h(
                    smooth_and_normalise(running_px), frame_num, frame_to_ref, origin, frame_size))

            if homography is not None:
                ball_m = pitch_at.get(frame_num)
                if ball_m is not None:
                    running_m = pitch_counts([ball_m], grid=running_m)
                dens = pitch_density(running_m) if running_m is not None else empty_density
                # heat only: no marker for the ball's current position
                mini = add_title_bar(render_minimap(pitch_img, canvas, dens), "Ball heat map")
                out = overlay_minimap(out, mini, bottom_offset=bottom_offset)
            writer.write(out)
    finally:
        writer.release()
    print(f"Saved video: {out_video}")


if __name__ == "__main__":
    main()
