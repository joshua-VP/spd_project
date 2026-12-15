"""
Mini pitch heat map — Person B (analytics).

Draws a small top-down pitch with the ball heat map on it, for the
bottom-right corner of the output video (stacked above the possession HUD).

Pitch coordinates
-----------------
Positions on the mini pitch are in metres: x along the length (0 = left goal
line as seen on screen, 105 = right goal line), y across the width
(0 = far touchline, 68 = near touchline).

Ball positions arrive in frame-0 reference pixels (see camera_homography.py
and ball_heatmap.py). They are mapped to metres with a homography fitted to
pitch markings located by hand. Each marking is stored as a pixel position in
one particular frame, and moved to the reference plane with that frame's
camera homography, so the calibration does not depend on how the reference
canvas happens to be laid out.

The ground-plane mapping assumes the ball is on the grass. A ball in the air
appears higher on screen and maps too far away, often past the far touchline;
flag_airborne() removes those stretches before they reach the heat map.

TODO(A-PUSH): replace the hand calibration with Person A's homography. Once
"position_transformed" exists in the tracks, feed those metres straight into
pitch_heat() and delete PITCH_CALIBRATIONS.

Nothing in this module mutates its inputs.
"""

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Pitch geometry (metres) — FIFA standard 105 x 68
# ---------------------------------------------------------------------------
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
PENALTY_AREA_DEPTH = 16.5
PENALTY_AREA_WIDTH = 40.32
GOAL_AREA_DEPTH = 5.5
GOAL_AREA_WIDTH = 18.32
CENTRE_CIRCLE_RADIUS = 9.15
PENALTY_SPOT_DISTANCE = 11.0

# ---------------------------------------------------------------------------
# Look (BGR)
# ---------------------------------------------------------------------------
MINIMAP_WIDTH = 400               # px, pitch drawing width inside the box
MINIMAP_PADDING = 10              # px of pitch-green border around the lines
PITCH_GREEN = (60, 140, 70)
PITCH_LINE = (235, 235, 235)
PITCH_LINE_THICKNESS = 1
HEAT_COLD = (0, 235, 255)         # yellow
HEAT_HOT = (0, 30, 230)           # red
HEAT_MAX_ALPHA = 0.85
HEAT_MIN_VISIBLE = 0.05
HEAT_SIGMA_M = 2.5                # smoothing radius in metres
HEAT_CELLS_PER_M = 4              # density grid resolution
BALL_DOT_COLOR = (255, 255, 255)
BALL_DOT_OUTLINE = (0, 0, 0)
BOX_ALPHA = 0.92                  # opacity of the mini map over the video
BOX_MARGIN = 20                   # px from the frame edge (matches the HUD)
OUTSIDE_MARGIN_M = 2.0            # keep points this far outside the lines

# Airborne-ball rule (see flag_airborne)
AIRBORNE_JUMP_SPEED = 45.0        # m/s: faster apparent motion is not a ball on the grass
AIRBORNE_SETTLE_SPEED = 15.0      # m/s: grow a flagged stretch while motion stays above this
                                  # (at the top of a long ball the apparent speed dips to ~20)
AIRBORNE_MAX_STEP_S = 1.0         # s: points further apart in time are not compared
AIRBORNE_SMOOTH_POINTS = 5        # moving average over this many points before measuring speed

# Hand-located pitch markings per video, as (frame, x_px, y_px, x_m, y_m).
# Measured on the homography panorama of 08fd33_4: fit error mean 0.34 m,
# max 0.79 m. Fitted without the left-side points, it still predicts them
# within 2.7 m, which checks the camera tracking across the whole pan.
# TODO(A-PUSH): remove once Person A's homography provides "position_transformed".
PITCH_CALIBRATIONS = {
    "08fd33_4": {
        "observations": [
            # left penalty area, seen in frame 200
            (200, 439.6, 354.4, 16.5, 13.84),    # far corner
            (200, 336.9, 413.5, 16.5, 26.69),    # penalty arc meets the box line
            (200, 174.2, 503.6, 16.5, 41.31),    # penalty arc meets the box line
            (200, 120.9, 450.9, 11.0, 34.0),     # penalty spot
            # halfway line, seen in frame 749
            (749, 588.7, 325.5, 52.5, 0.0),      # at far touchline
            (749, 660.0, 850.7, 52.5, 68.0),     # at near touchline
            (749, 602.3, 423.4, 52.5, 24.85),    # centre circle, far edge
            (749, 617.9, 539.3, 52.5, 43.15),    # centre circle, near edge
            (749, 610.5, 479.2, 52.5, 34.0),     # centre spot
            # right penalty and goal areas, seen in frame 749
            (749, 1339.3, 349.8, 88.5, 13.84),   # penalty area far corner
            (749, 1809.5, 582.2, 88.5, 54.16),   # penalty area near corner
            (749, 1658.9, 385.1, 99.5, 24.84),   # goal area far corner
            (749, 1911.8, 483.5, 99.5, 43.16),   # goal area near corner
        ],
    },
}


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def fit_homography(reference_px, pitch_m):
    """
    Least-squares homography from reference pixels to pitch metres.

    Args:
        reference_px (list[tuple]): at least 4 points, no 3 collinear.
        pitch_m (list[tuple]): matching pitch positions in metres.

    Returns:
        np.ndarray: 3x3 homography matrix.
    """
    src = np.asarray(reference_px, dtype=np.float32).reshape(-1, 2)
    dst = np.asarray(pitch_m, dtype=np.float32).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 matching point pairs")
    h, _ = cv2.findHomography(src, dst, 0)
    if h is None:
        raise ValueError("points are degenerate (e.g. collinear)")
    return h


def calibration_for(video_name, frame_to_ref):
    """
    Reference-pixels -> metres homography for a known video, or None.

    Args:
        video_name (str): file name without extension, e.g. "08fd33_4".
        frame_to_ref (list[np.ndarray]): per-frame homographies from
            camera_homography.estimate_frame_homographies(), used to move
            each marking from its frame onto the reference plane.
    """
    cal = PITCH_CALIBRATIONS.get(video_name)
    if cal is None:
        return None
    ref_px, pitch_m = [], []
    for frame, x, y, xm, ym in cal["observations"]:
        if frame >= len(frame_to_ref):
            continue
        p = cv2.perspectiveTransform(np.float64([[[x, y]]]), np.asarray(frame_to_ref[frame], np.float64))
        ref_px.append(p[0, 0])
        pitch_m.append((xm, ym))
    if len(ref_px) < 4:
        return None
    return fit_homography(ref_px, pitch_m)


def _smooth_runs(p, frames, window):
    """Centred moving average of positions, only within runs of consecutive frames."""
    if window <= 1 or len(p) == 0:
        return p.copy()
    out = p.copy()
    half = window // 2
    breaks = np.flatnonzero(np.diff(frames) != 1) + 1
    for run in np.split(np.arange(len(p)), breaks):
        for k, i in enumerate(run):
            lo, hi = max(0, k - half), min(len(run), k + half + 1)
            out[i] = p[run[lo:hi]].mean(axis=0)
    return out


def flag_airborne(points_m, frames, interpolated, fps,
                  jump_speed=AIRBORNE_JUMP_SPEED, settle_speed=AIRBORNE_SETTLE_SPEED,
                  max_step_s=AIRBORNE_MAX_STEP_S, margin=OUTSIDE_MARGIN_M,
                  smooth_points=AIRBORNE_SMOOTH_POINTS):
    """
    Flag ball positions that are probably in the air (or are false detections).

    The pitch mapping assumes the ball is on the grass, so a lofted ball shows
    up as a fast run out towards (and past) the far touchline and back. Rules:

    1. Points off the pitch are flagged. Speeds are then measured only
       between on-pitch points, so one wild point cannot make its
       neighbours look fast.
    2. Seeds: both ends of any step faster than `jump_speed` (no ball on the
       grass moves that fast), and the on-pitch point next to an off-pitch
       stretch if the ball is moving faster than `settle_speed` there.
    3. Grow each seed backwards and forwards while the (smoothed) apparent
       speed stays above `settle_speed` (the climb and fall of the ball).
    4. Interpolated positions are straight lines between two detections, so
       if a point at either end is flagged, the whole filled gap is too.

    Args:
        points_m (np.ndarray): (n, 2) pitch positions in metres, in frame order.
        frames (np.ndarray): (n,) frame index of each point.
        interpolated (np.ndarray): (n,) bool, True where the point was filled in.
        fps (float): video frame rate.

    Returns:
        np.ndarray: (n,) bool, True = drop from the heat map.
    """
    p = np.asarray(points_m, dtype=float).reshape(-1, 2)
    fr = np.asarray(frames, dtype=int)
    interp = np.asarray(interpolated, dtype=bool)
    n = len(p)
    off = ~on_pitch(p, margin) if n else np.zeros(0, bool)
    grown = off.copy()

    # --- work on the on-pitch points only ---
    valid = np.flatnonzero(~off)
    m = len(valid)
    if m >= 2:
        q, fq = p[valid], fr[valid]
        dt = np.diff(fq) / float(fps)
        ok = (dt > 0) & (dt <= max_step_s)

        def speeds(pts):
            s = np.zeros(m)
            step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            s[1:][ok] = step[ok] / dt[ok]
            return s

        raw_speed = speeds(q)                                   # finds sudden jumps
        speed = speeds(_smooth_runs(q, fq, smooth_points))      # jitter removed, for growth

        seed = np.zeros(m, bool)
        fast = raw_speed > jump_speed
        seed |= fast
        seed[:-1] |= fast[1:]
        # on-pitch neighbours of an off-pitch stretch, if moving fast towards/away from it
        for k in range(m):
            i = valid[k]
            if i + 1 < n and off[i + 1] and speed[k] > settle_speed:
                seed[k] = True
            if i > 0 and off[i - 1] and k + 1 < m and speed[k + 1] > settle_speed:
                seed[k] = True

        flag = seed.copy()
        for k in np.flatnonzero(seed):
            j = k
            while j > 0 and speed[j] > settle_speed and not flag[j - 1]:
                flag[j - 1] = True
                j -= 1
            j = k
            while j + 1 < m and speed[j + 1] > settle_speed and not flag[j + 1]:
                flag[j + 1] = True
                j += 1
        grown[valid[flag]] = True

    # --- filled gaps inherit from the points at their ends ---
    i = 0
    while i < n:
        if not interp[i]:
            i += 1
            continue
        start = i
        while i < n and interp[i]:
            i += 1
        left = start - 1 if start > 0 else None
        right = i if i < n else None
        if (left is not None and grown[left]) or (right is not None and grown[right]):
            grown[start:i] = True
    return grown


def to_pitch(points, homography):
    """Map (n, 2) reference-space points to (n, 2) pitch metres."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), homography).reshape(-1, 2)


def on_pitch(points_m, margin=OUTSIDE_MARGIN_M):
    """Boolean mask of points inside the pitch (plus a margin)."""
    p = np.asarray(points_m, dtype=float).reshape(-1, 2)
    return (
        (p[:, 0] >= -margin) & (p[:, 0] <= PITCH_LENGTH + margin)
        & (p[:, 1] >= -margin) & (p[:, 1] <= PITCH_WIDTH + margin)
    )


def pitch_zone_shares(points_m):
    """
    Share of ball time by thirds of the pitch length and by channel.

    Returns:
        dict: {"thirds": {"left", "middle", "right"},
               "channels": {"far", "centre", "near"}}; fractions of the
        points given (all 0.0 when empty).
    """
    p = np.asarray(points_m, dtype=float).reshape(-1, 2)
    if len(p) == 0:
        zero = {"left": 0.0, "middle": 0.0, "right": 0.0}
        return {"thirds": zero, "channels": {"far": 0.0, "centre": 0.0, "near": 0.0}}
    x, y = p[:, 0], p[:, 1]
    left, right = float(np.mean(x < PITCH_LENGTH / 3)), float(np.mean(x >= 2 * PITCH_LENGTH / 3))
    far, near = float(np.mean(y < PITCH_WIDTH / 3)), float(np.mean(y >= 2 * PITCH_WIDTH / 3))
    return {
        "thirds": {"left": left, "middle": 1.0 - left - right, "right": right},
        "channels": {"far": far, "centre": 1.0 - far - near, "near": near},
    }


# ---------------------------------------------------------------------------
# Heat
# ---------------------------------------------------------------------------
def pitch_grid_shape(cells_per_m=HEAT_CELLS_PER_M):
    return int(round(PITCH_WIDTH * cells_per_m)), int(round(PITCH_LENGTH * cells_per_m))


def pitch_counts(points_m, cells_per_m=HEAT_CELLS_PER_M, grid=None):
    """
    Count pitch positions into a grid. Points off the pitch are ignored.

    Args:
        points_m: (n, 2) metres.
        grid (np.ndarray, optional): grid to add to (copied, not modified).

    Returns:
        np.ndarray: float32 grid, shape pitch_grid_shape().
    """
    rows, cols = pitch_grid_shape(cells_per_m)
    out = np.zeros((rows, cols), np.float32) if grid is None else grid.astype(np.float32, copy=True)
    p = np.asarray(points_m, dtype=float).reshape(-1, 2)
    if len(p) == 0:
        return out
    gx = np.floor(p[:, 0] * cells_per_m).astype(int)
    gy = np.floor(p[:, 1] * cells_per_m).astype(int)
    inside = (gx >= 0) & (gx < cols) & (gy >= 0) & (gy < rows)
    np.add.at(out, (gy[inside], gx[inside]), 1.0)
    return out


def pitch_density(counts, sigma_m=HEAT_SIGMA_M, cells_per_m=HEAT_CELLS_PER_M):
    """Blur pitch counts and scale to 0..1. All zeros if there are no counts."""
    blurred = cv2.GaussianBlur(counts.astype(np.float32), (0, 0), max(0.5, sigma_m * cells_per_m))
    peak = float(blurred.max())
    return blurred / peak if peak > 0 else blurred


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
class PitchCanvas:
    """Pixel layout of the mini pitch: metres <-> pixels."""

    def __init__(self, width=MINIMAP_WIDTH, padding=MINIMAP_PADDING):
        self.padding = padding
        self.scale = (width - 2 * padding) / PITCH_LENGTH        # px per metre
        self.width = int(width)
        self.height = int(round(PITCH_WIDTH * self.scale + 2 * padding))

    def px(self, x_m, y_m):
        return (int(round(self.padding + x_m * self.scale)),
                int(round(self.padding + y_m * self.scale)))


def draw_pitch(canvas):
    """Plain pitch diagram (green with white lines) as a BGR image."""
    img = np.full((canvas.height, canvas.width, 3), PITCH_GREEN, np.uint8)
    c, t = canvas, PITCH_LINE_THICKNESS
    line = lambda a, b: cv2.line(img, c.px(*a), c.px(*b), PITCH_LINE, t, cv2.LINE_AA)
    rect = lambda a, b: cv2.rectangle(img, c.px(*a), c.px(*b), PITCH_LINE, t, cv2.LINE_AA)

    rect((0, 0), (PITCH_LENGTH, PITCH_WIDTH))
    line((PITCH_LENGTH / 2, 0), (PITCH_LENGTH / 2, PITCH_WIDTH))
    centre = c.px(PITCH_LENGTH / 2, PITCH_WIDTH / 2)
    cv2.circle(img, centre, int(round(CENTRE_CIRCLE_RADIUS * c.scale)), PITCH_LINE, t, cv2.LINE_AA)
    cv2.circle(img, centre, 2, PITCH_LINE, -1, cv2.LINE_AA)

    mid = PITCH_WIDTH / 2
    for goal_x, sign in ((0.0, 1), (PITCH_LENGTH, -1)):
        pa = goal_x + sign * PENALTY_AREA_DEPTH
        ga = goal_x + sign * GOAL_AREA_DEPTH
        rect((goal_x, mid - PENALTY_AREA_WIDTH / 2), (pa, mid + PENALTY_AREA_WIDTH / 2))
        rect((goal_x, mid - GOAL_AREA_WIDTH / 2), (ga, mid + GOAL_AREA_WIDTH / 2))
        spot_x = goal_x + sign * PENALTY_SPOT_DISTANCE
        cv2.circle(img, c.px(spot_x, mid), 2, PITCH_LINE, -1, cv2.LINE_AA)
        # penalty arc: the part of the 9.15 m circle outside the penalty area
        r = CENTRE_CIRCLE_RADIUS
        half = float(np.degrees(np.arccos((PENALTY_AREA_DEPTH - PENALTY_SPOT_DISTANCE) / r)))
        start = -half if sign == 1 else 180 - half
        cv2.ellipse(img, c.px(spot_x, mid), (int(round(r * c.scale)),) * 2, 0,
                    start, start + 2 * half, PITCH_LINE, t, cv2.LINE_AA)
    return img


def render_minimap(pitch_img, canvas, density, ball_m=None):
    """
    Heat map on the pitch diagram, styled yellow (some time) to red (most time).

    Args:
        pitch_img (np.ndarray): from draw_pitch(canvas); not modified.
        canvas (PitchCanvas): layout used for pitch_img.
        density (np.ndarray): 0..1 grid from pitch_density().
        ball_m (tuple, optional): current ball position in metres; drawn as a dot.

    Returns:
        np.ndarray: new BGR image, same size as pitch_img.
    """
    out = pitch_img.astype(np.float32)
    inner_w = int(round(PITCH_LENGTH * canvas.scale))
    inner_h = int(round(PITCH_WIDTH * canvas.scale))
    d = cv2.resize(np.clip(density, 0, 1).astype(np.float32), (inner_w, inner_h),
                   interpolation=cv2.INTER_LINEAR)
    cold = np.array(HEAT_COLD, np.float32)
    hot = np.array(HEAT_HOT, np.float32)
    colour = cold + (hot - cold) * d[..., None]
    alpha = np.clip(d * 1.6, 0, 1) * HEAT_MAX_ALPHA
    alpha[d < HEAT_MIN_VISIBLE] = 0
    alpha = alpha[..., None]

    p = canvas.padding
    region = out[p:p + inner_h, p:p + inner_w]
    out[p:p + inner_h, p:p + inner_w] = region * (1 - alpha) + colour * alpha
    out = np.clip(out, 0, 255).astype(np.uint8)

    # lines back on top so the pitch stays readable through the heat
    lines = cv2.inRange(pitch_img, np.array(PITCH_LINE) - 10, np.array(PITCH_LINE) + 20) > 0
    out[lines] = pitch_img[lines]

    if ball_m is not None and on_pitch([ball_m])[0]:
        centre = canvas.px(*ball_m)
        cv2.circle(out, centre, 5, BALL_DOT_OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(out, centre, 3, BALL_DOT_COLOR, -1, cv2.LINE_AA)
    return out


def overlay_minimap(frame, minimap, margin=BOX_MARGIN, bottom_offset=0, alpha=BOX_ALPHA):
    """
    Place the mini map in the bottom-right corner of a frame. Returns a new frame.

    Args:
        bottom_offset (int): extra px above the bottom margin, e.g. the height
            of the possession HUD plus a gap, so the two boxes stack.
    """
    out = frame.copy()
    fh, fw = out.shape[:2]
    mh, mw = minimap.shape[:2]
    x2, y2 = fw - margin, fh - margin - bottom_offset
    x1, y1 = x2 - mw, y2 - mh
    if x1 < 0 or y1 < 0:
        return out
    roi = out[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = (roi * (1 - alpha) + minimap.astype(np.float32) * alpha).astype(np.uint8)
    cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), (255, 255, 255), 1, cv2.LINE_AA)
    return out


def possession_hud_offset(frame_height, gap=10):
    """
    Bottom offset that stacks the mini map just above the possession HUD.

    Mirrors the HUD box in trackers/tracker.py draw_team_ball_control
    (height = 12% of the frame, 20 px from the bottom).
    TODO(A-PUSH): read this from the HUD code if it moves into annotations/.
    """
    return int(frame_height * 0.12) + gap
