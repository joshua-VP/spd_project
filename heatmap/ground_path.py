"""
Touch-anchored ground path for the ball — Person B (analytics).

The problem
-----------
The pitch mapping assumes the ball is on the grass. One camera cannot see
height, so a ball in the air is drawn too far from the camera: its mapped
path bows out towards the far side and comes back.

The idea
--------
When a player touches the ball, it is at their feet, on the grass, and the
mapping is right there. Between two touches the ball either rolls along the
grass or flies through the air, and in both cases its ground track (seen from
above) is close to a straight line from the first touch to the second.

1. Touches. A "contact" is a detected (not interpolated) ball within
   TOUCH_RADIUS_M of a player's feet on the pitch. Contacts no more than
   TOUCH_FRAME_GAP frames apart form one run. A run is a touch if the ball
   is slow somewhere in it (<= TOUCH_MAX_SPEED, measured between detected
   positions only), or if it lasts MIN_FAST_TOUCH_FRAMES contacts or more
   (a landing or one-touch pass is fast but stays at the player's feet for a
   few frames; a ball flying past a player does not).
2. Between two touches, measure how far the mapped positions stray from the
   straight line joining them, *in the up-the-screen direction*: the only
   way height can push a mapped position. Within FAR_SIDE_TOLERANCE_M the
   ball was rolling: keep the measured positions.
3. Beyond it, the ball was in the air: replace every frame between the two
   touches with positions along the straight line at constant speed (a
   flying ball's horizontal speed is roughly constant).

Guards against a missed touch (a header, a player the tracker missed) joining
two flights into one wrong straight line: the stretch must be at most
MAX_SEGMENT_S long and at least MIN_COVERAGE of its frames must have a ball
position. Stretches that fail, and those before the first or after the last
touch, are left to the older rules in flag_airborne().

Measured on 08fd33_4 (frames checked by eye): the lofted balls at frames
~293-364 and ~418-448 are corrected; the cross-and-clearance at ~512-609 is
left alone.

Nothing in this module mutates its inputs.
"""

import cv2
import numpy as np

TOUCH_RADIUS_M = 3.0          # on 08fd33_4 the ball sits 1-3 m from the mapped feet of the
                              # player who has it (feet = bottom of the player box)
TOUCH_MAX_SPEED = 12.0        # m/s: a ball under control moves slowly
MIN_TOUCH_FRAMES = 2          # contacts needed for a slow touch
MIN_FAST_TOUCH_FRAMES = 3     # contacts needed when the ball is fast throughout
TOUCH_FRAME_GAP = 3           # contacts this close count as one run
MAX_SEGMENT_S = 3.0           # longer stretches between touches are not corrected
MIN_COVERAGE = 0.5            # share of frames in a stretch that must have a ball position
FAR_SIDE_TOLERANCE_M = 2.5    # bow towards the far side beyond this = ball in the air
UPSCREEN_PROBE_PX = 10.0      # pixel step used to find the up-the-screen direction


def _to_pitch_per_frame(points_px, frame_num, frame_to_ref, ref_to_pitch):
    """Map (n, 2) pixel points of one frame to pitch metres."""
    p = np.asarray(points_px, np.float64).reshape(-1, 1, 2)
    if len(p) == 0:
        return np.zeros((0, 2))
    m = np.asarray(ref_to_pitch, np.float64) @ np.asarray(frame_to_ref[frame_num], np.float64)
    return cv2.perspectiveTransform(p, m).reshape(-1, 2)


def player_feet_on_pitch(player_tracks, frame_to_ref, ref_to_pitch):
    """
    Feet (bottom-centre of each player box) on the pitch, per frame.

    Returns:
        list[np.ndarray]: one (k, 2) array of metres per frame.
    """
    out = []
    for f, players in enumerate(player_tracks):
        feet = [((b[0] + b[2]) / 2.0, b[3]) for b in
                (info.get("bbox") for info in players.values() if info) if b is not None]
        out.append(_to_pitch_per_frame(feet, f, frame_to_ref, ref_to_pitch))
    return out


def upscreen_directions(ball_px, frames, frame_to_ref, ref_to_pitch, probe=UPSCREEN_PROBE_PX):
    """
    For each ball position, the unit direction on the pitch in which a rise in
    height would push it (straight up the screen, mapped to the pitch).

    Returns:
        np.ndarray: (n, 2) unit vectors in metres.
    """
    out = np.zeros((len(frames), 2))
    for i, (f, (x, y)) in enumerate(zip(frames, np.asarray(ball_px, float).reshape(-1, 2))):
        a, b = _to_pitch_per_frame([(x, y), (x, y - probe)], int(f), frame_to_ref, ref_to_pitch)
        d = b - a
        n = np.linalg.norm(d)
        out[i] = d / n if n > 0 else (0.0, -1.0)
    return out


def detected_speeds(frames, points_m, detected, fps):
    """
    Apparent speed (m/s) at each detected position, from its neighbouring
    detected positions (filled-in positions are ignored). 0 where unknown.
    """
    fr = np.asarray(frames, float)
    p = np.asarray(points_m, float).reshape(-1, 2)
    det = np.flatnonzero(np.asarray(detected, bool))
    out = np.zeros(len(p))
    for k, i in enumerate(det):
        lo, hi = det[max(0, k - 1)], det[min(len(det) - 1, k + 1)]
        dt = (fr[hi] - fr[lo]) / float(fps)
        if hi != lo and 0 < dt <= 0.5:
            out[i] = np.linalg.norm(p[hi] - p[lo]) / dt
    return out


def find_touches(frames, points_m, detected, feet_by_frame, fps,
                 radius=TOUCH_RADIUS_M, max_speed=TOUCH_MAX_SPEED,
                 min_frames=MIN_TOUCH_FRAMES, min_fast_frames=MIN_FAST_TOUCH_FRAMES,
                 frame_gap=TOUCH_FRAME_GAP):
    """
    Runs of frames where a player has the ball at their feet.

    Args:
        frames (np.ndarray): (n,) frame of each ball position, increasing.
        points_m (np.ndarray): (n, 2) ball positions in metres.
        detected (np.ndarray): (n,) bool; only detected positions can be contacts.
        feet_by_frame (list[np.ndarray]): from player_feet_on_pitch().
        fps (float): frame rate.

    Returns:
        list[tuple[int, int]]: (first_frame, last_frame) of each touch, in order.
    """
    fr = np.asarray(frames, int)
    p = np.asarray(points_m, float).reshape(-1, 2)
    det = np.asarray(detected, bool)
    speed = detected_speeds(fr, p, det, fps)

    contacts = []                                     # (frame, speed)
    for i, f in enumerate(fr):
        if not det[i] or f >= len(feet_by_frame) or len(feet_by_frame[f]) == 0:
            continue
        if np.min(np.linalg.norm(feet_by_frame[f] - p[i], axis=1)) <= radius:
            contacts.append((int(f), speed[i]))

    def accept(run):
        slow = any(0 < v <= max_speed for _, v in run)
        return (slow and len(run) >= min_frames) or len(run) >= min_fast_frames

    touches, run = [], []
    for c in contacts:
        if run and c[0] - run[-1][0] > frame_gap:
            if accept(run):
                touches.append((run[0][0], run[-1][0]))
            run = []
        run.append(c)
    if run and accept(run):
        touches.append((run[0][0], run[-1][0]))
    return touches


def _far_side_deviation(p, a, b, up):
    """How far p lies beyond the a->b segment in the `up` direction (metres)."""
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom == 0 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float((p - (a + t * ab)) @ up)


def touch_anchored_path(frames, points_m, up_dirs, touches, fps,
                        max_segment_s=MAX_SEGMENT_S, min_coverage=MIN_COVERAGE,
                        tolerance=FAR_SIDE_TOLERANCE_M):
    """
    Replace airborne stretches between touches with the straight ground path.

    Args:
        frames (np.ndarray): (n,) frame of each ball position, increasing.
        points_m (np.ndarray): (n, 2) ball positions in metres.
        up_dirs (np.ndarray): (n, 2) from upscreen_directions().
        touches (list[tuple]): from find_touches().
        fps (float): frame rate.

    Returns:
        dict with
          "frames": (m,) frames; a superset of the input, because frames inside
                    a corrected stretch that had no position are filled in,
          "points": (m, 2) metres,
          "corrected": (m,) bool, True where the straight ground path was used,
          "segments": list of (first_frame, last_frame, max_deviation_m)
                      that were corrected,
          "skipped": list of (first_frame, last_frame, reason) of stretches
                     between touches that bowed but were left alone.
    """
    fr = np.asarray(frames, int)
    pm = np.asarray(points_m, float).reshape(-1, 2)
    up = np.asarray(up_dirs, float).reshape(-1, 2)
    pos = {int(f): pm[i] for i, f in enumerate(fr)}
    index = {int(f): i for i, f in enumerate(fr)}

    replaced, segments, skipped = {}, [], []
    for (_, a), (b, _) in zip(touches[:-1], touches[1:]):
        if b - a < 2 or a not in pos or b not in pos:
            continue
        inside = [f for f in range(a + 1, b) if f in pos]
        if not inside:
            continue
        pa, pb = pos[a], pos[b]
        dev = max(_far_side_deviation(pos[f], pa, pb, up[index[f]]) for f in inside)
        if dev <= tolerance:
            continue                                   # stayed on the line: rolling
        if (b - a) / float(fps) > max_segment_s:
            skipped.append((a + 1, b - 1, "too long"))
            continue
        if len(inside) / float(b - a - 1) < min_coverage:
            skipped.append((a + 1, b - 1, "too few ball positions"))
            continue
        for f in range(a + 1, b):
            replaced[f] = pa + (pb - pa) * (f - a) / float(b - a)
        segments.append((a + 1, b - 1, dev))

    all_frames = sorted(set(pos) | set(replaced))
    points = np.array([replaced.get(f, pos.get(f)) for f in all_frames], float).reshape(-1, 2)
    corrected = np.array([f in replaced for f in all_frames], bool)
    return {
        "frames": np.asarray(all_frames, int),
        "points": points,
        "corrected": corrected,
        "segments": segments,
        "skipped": skipped,
    }
