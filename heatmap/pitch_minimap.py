"""
Mini pitch heat map — Person B (analytics).

Draws a small top-down pitch with the ball heat map on it, for the
bottom-right corner of the output video (stacked above the possession HUD).

Pitch coordinates
-----------------
Positions on the mini pitch are in metres: x along the length (0 = left goal
line as seen on screen, 105 = right goal line), y across the width
(0 = far touchline, 68 = near touchline).

Ball positions arrive in camera-compensated reference pixels (see
ball_heatmap.py). They are mapped to metres with a homography fitted to pitch
markings that were located by hand on the stitched panorama of each video.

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

# Hand-located pitch markings per video: reference-space pixels -> metres.
# TODO(A-PUSH): remove once Person A's homography provides "position_transformed".
PITCH_CALIBRATIONS = {
    "08fd33_4": {
        "reference_px": [
            (1255, 330), (1328, 858),   # halfway line at far / near touchline
            (1272, 430), (1284, 542),   # halfway line at centre-circle edges
            (2010, 357), (2480, 590),   # right penalty area, far / near corner
            (2870, 528),                # right penalty area near edge at goal line
            (2570, 490),                # right goal area, near front corner
        ],
        "pitch_m": [
            (52.5, 0.0), (52.5, 68.0),
            (52.5, 24.85), (52.5, 43.15),
            (88.5, 13.84), (88.5, 54.16),
            (105.0, 54.16),
            (99.5, 43.16),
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


def calibration_for(video_name):
    """Homography for a known video name, or None if it has no calibration."""
    cal = PITCH_CALIBRATIONS.get(video_name)
    if cal is None:
        return None
    return fit_homography(cal["reference_px"], cal["pitch_m"])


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
