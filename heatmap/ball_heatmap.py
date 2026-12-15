"""
Ball heat map — Person B (analytics).

Shows where the ball spends time over a clip. Every frame contributes one
ball position, so a hot area means the ball was there for a long time.

Coordinate space
----------------
The broadcast camera pans, so raw pixel positions from different frames are
not comparable. Each ball position is shifted into the *reference space* of
frame 0 by subtracting the cumulative camera movement up to that frame:

    reference_xy = pixel_xy - sum(camera_movement[0..frame])

Person A's camera stub stores the per-frame shift of static features
(new - old), so the running sum is the total scene shift since frame 0.

The result is camera-compensated PIXELS, not metres. The far side of the
pitch is compressed by perspective, so areas there look smaller than they are.

TODO(A-PUSH): once Person A's homography writes "position_transformed"
(metres), build the heat map from that key and draw it on a pitch diagram
instead of a video panorama.

Camera movement must keep small per-frame shifts. Person A's estimator drops
any shift under 5 px per frame (minimum_distance), which is harmless for one
frame but adds up to hundreds of pixels of drift over a clip. The runner
re-runs his estimator with minimum_distance = 0 on its own instance.

Nothing in this module mutates its inputs.
"""

import math

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HEATMAP_SCALE = 0.25          # density grid resolution relative to full pixels
HEATMAP_SIGMA_PX = 40.0       # Gaussian smoothing radius in full-res pixels
HEATMAP_ALPHA = 0.65          # max opacity of the heat colour over the image
HEATMAP_MIN_VISIBLE = 0.04    # normalised density below this is not drawn
HEATMAP_COLORMAP = cv2.COLORMAP_JET
PANORAMA_FRAME_STEP = 5       # paste every Nth frame when building the panorama
BALL_TRACK_ID = 1             # CONTRACT.md: ball is always key 1
DEFAULT_MAX_GAP = 12          # frames (~0.5 s at 25 fps); longer gaps are not filled


# ---------------------------------------------------------------------------
# Camera compensation
# ---------------------------------------------------------------------------
def cumulative_camera_offsets(camera_movement):
    """
    Turn per-frame camera shifts into total shift since frame 0.

    Args:
        camera_movement (list[list[float]]): [[dx, dy], ...], one per frame.

    Returns:
        np.ndarray: shape (num_frames, 2). Row 0 is always (0, 0).
    """
    arr = np.asarray(camera_movement, dtype=float).reshape(-1, 2)
    if len(arr) == 0:
        return np.zeros((0, 2))
    offsets = np.cumsum(arr, axis=0)
    return offsets - offsets[0]


def ball_reference_points(ball_tracks, camera_movement):
    """
    Ball centre per frame, moved into frame-0 reference space.

    Frames with no ball entry (absent key, empty dict, or a None bbox) are
    skipped. Pass interpolated ball tracks to get one point per frame.

    Args:
        ball_tracks (list[dict]): tracks["ball"], one dict per frame.
        camera_movement (list[list[float]]): per-frame [dx, dy].

    Returns:
        tuple[np.ndarray, np.ndarray]: points of shape (n, 2) as floats, and
        the frame index of each point, shape (n,).
    """
    if len(ball_tracks) != len(camera_movement):
        raise ValueError(
            f"ball_tracks has {len(ball_tracks)} frames but camera_movement "
            f"has {len(camera_movement)}"
        )
    offsets = cumulative_camera_offsets(camera_movement)

    points, frames = [], []
    for frame_num, frame_dict in enumerate(ball_tracks):
        info = (frame_dict or {}).get(BALL_TRACK_ID)
        bbox = info.get("bbox") if info else None
        if bbox is None or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if any(math.isnan(v) for v in (x1, y1, x2, y2)):
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        points.append((cx - offsets[frame_num, 0], cy - offsets[frame_num, 1]))
        frames.append(frame_num)

    return np.asarray(points, dtype=float).reshape(-1, 2), np.asarray(frames, dtype=int)


def drop_long_gaps(raw_ball_tracks, interpolated_ball_tracks, max_gap=DEFAULT_MAX_GAP):
    """
    Keep interpolated ball positions only inside short detection gaps.

    A straight line across a long gap is a guess, and it piles fake heat along
    that line. Frames inside a gap longer than `max_gap` frames become absent
    ({}) again. Frames before the first or after the last detection count as
    gaps too.

    Args:
        raw_ball_tracks (list[dict]): ball tracks before interpolation.
        interpolated_ball_tracks (list[dict]): same frames after interpolation.
        max_gap (int | None): longest gap (in frames) to keep. None keeps all.

    Returns:
        list[dict]: new list; the inputs are not modified.
    """
    if len(raw_ball_tracks) != len(interpolated_ball_tracks):
        raise ValueError("raw and interpolated ball tracks differ in length")
    out = [dict(d) for d in interpolated_ball_tracks]
    if max_gap is None:
        return out

    detected = [BALL_TRACK_ID in (d or {}) for d in raw_ball_tracks]
    start = None
    for i, seen in enumerate(detected + [True]):
        if not seen and start is None:
            start = i
        elif seen and start is not None:
            if i - start > max_gap:
                for j in range(start, i):
                    out[j] = {}
            start = None
    return out


def reference_canvas(frame_size, camera_movement):
    """
    Size and origin of a canvas that covers every frame in reference space.

    Args:
        frame_size (tuple[int, int]): (width, height) of the video.
        camera_movement (list[list[float]]): per-frame [dx, dy].

    Returns:
        tuple: origin (x, y) of the canvas in reference space, and
        canvas size (width, height) in pixels.
    """
    width, height = frame_size
    offsets = cumulative_camera_offsets(camera_movement)
    if len(offsets) == 0:
        return (0, 0), (int(width), int(height))
    x_min = math.floor(float(np.min(-offsets[:, 0])))
    y_min = math.floor(float(np.min(-offsets[:, 1])))
    x_max = math.ceil(float(np.max(width - offsets[:, 0])))
    y_max = math.ceil(float(np.max(height - offsets[:, 1])))
    return (x_min, y_min), (x_max - x_min, y_max - y_min)


# ---------------------------------------------------------------------------
# Density
# ---------------------------------------------------------------------------
def grid_shape(canvas_size, scale=HEATMAP_SCALE):
    """(rows, cols) of the density grid for a canvas of (width, height)."""
    width, height = canvas_size
    return max(1, math.ceil(height * scale)), max(1, math.ceil(width * scale))


def accumulate_counts(points, origin, canvas_size, scale=HEATMAP_SCALE, grid=None):
    """
    Count points into a coarse grid. Points outside the canvas are ignored.

    Args:
        points (np.ndarray): (n, 2) reference-space positions.
        origin (tuple[int, int]): canvas origin in reference space.
        canvas_size (tuple[int, int]): (width, height).
        scale (float): grid cells per pixel.
        grid (np.ndarray, optional): existing grid to add to (copied, not
            modified). Used to build the heat map up frame by frame.

    Returns:
        np.ndarray: float32 grid of counts, shape grid_shape(canvas_size).
    """
    rows, cols = grid_shape(canvas_size, scale)
    out = np.zeros((rows, cols), np.float32) if grid is None else grid.astype(np.float32, copy=True)
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return out
    gx = np.floor((pts[:, 0] - origin[0]) * scale).astype(int)
    gy = np.floor((pts[:, 1] - origin[1]) * scale).astype(int)
    inside = (gx >= 0) & (gx < cols) & (gy >= 0) & (gy < rows)
    np.add.at(out, (gy[inside], gx[inside]), 1.0)
    return out


def smooth_and_normalise(counts, sigma_px=HEATMAP_SIGMA_PX, scale=HEATMAP_SCALE):
    """
    Blur the count grid and scale it to 0..1 (1 = where the ball spent most time).

    Returns an all-zero grid when there are no counts.
    """
    sigma = max(0.5, sigma_px * scale)
    blurred = cv2.GaussianBlur(counts.astype(np.float32), (0, 0), sigma)
    peak = float(blurred.max())
    return blurred / peak if peak > 0 else blurred


def zone_shares(points, origin, canvas_size):
    """
    Share of ball time in the left, centre and right thirds of the area seen.

    Thirds are of the camera's covered area in reference space, which is only
    an approximation of the pitch until homography is available.

    Returns:
        dict: {"left": f, "centre": f, "right": f}, fractions summing to 1
        (all 0.0 when there are no points).
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return {"left": 0.0, "centre": 0.0, "right": 0.0}
    rel = (pts[:, 0] - origin[0]) / float(canvas_size[0])
    left = float(np.mean(rel < 1 / 3))
    right = float(np.mean(rel >= 2 / 3))
    return {"left": left, "centre": 1.0 - left - right, "right": right}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def colourise(image, density, alpha=HEATMAP_ALPHA, colormap=HEATMAP_COLORMAP,
              min_visible=HEATMAP_MIN_VISIBLE):
    """
    Blend a 0..1 density map over a BGR image. Returns a new image.

    Opacity grows with density, so cold areas stay see-through and the
    underlying image remains readable.
    """
    h, w = image.shape[:2]
    d = density if density.shape[:2] == (h, w) else cv2.resize(density, (w, h), interpolation=cv2.INTER_LINEAR)
    d = np.clip(d, 0.0, 1.0).astype(np.float32)
    heat = cv2.applyColorMap((d * 255).astype(np.uint8), colormap).astype(np.float32)
    a = alpha * d
    a[d < min_visible] = 0.0
    a = a[..., None]
    out = image.astype(np.float32) * (1.0 - a) + heat * a
    return np.clip(out, 0, 255).astype(np.uint8)


def build_panorama(frames, camera_movement, origin, canvas_size, step=PANORAMA_FRAME_STEP):
    """
    Stitch frames into one wide background image using the camera offsets.

    Only translation is modelled, so zoom changes leave small seams. Areas
    the camera never saw stay black.

    Args:
        frames (Iterable[np.ndarray]): frames in order, starting at frame 0.
            Can be a generator, so the whole video never has to be in memory.
        camera_movement (list[list[float]]): per-frame [dx, dy].
        origin, canvas_size: from reference_canvas().
        step (int): paste every Nth frame (the last frame is always pasted).

    Returns:
        np.ndarray: BGR panorama of shape (canvas_h, canvas_w, 3).
    """
    offsets = cumulative_camera_offsets(camera_movement)
    cw, ch = canvas_size
    canvas = np.zeros((ch, cw, 3), np.uint8)
    last = len(offsets) - 1
    for frame_num, frame in enumerate(frames):
        if frame_num > last:
            break
        if frame_num % step and frame_num != last:
            continue
        fh, fw = frame.shape[:2]
        x0 = int(round(-offsets[frame_num, 0] - origin[0]))
        y0 = int(round(-offsets[frame_num, 1] - origin[1]))
        cx1, cy1 = max(0, x0), max(0, y0)
        cx2, cy2 = min(cw, x0 + fw), min(ch, y0 + fh)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        canvas[cy1:cy2, cx1:cx2] = frame[cy1 - y0:cy2 - y0, cx1 - x0:cx2 - x0]
    return canvas


def density_for_frame(density_grid, frame_num, camera_movement, origin, frame_size,
                      scale=HEATMAP_SCALE, offsets=None):
    """
    Cut the part of a reference-space density grid that frame `frame_num`
    shows, at full frame resolution, so it lines up with that frame.

    Args:
        density_grid (np.ndarray): 0..1 grid from smooth_and_normalise().
        frame_num (int): frame to align to.
        camera_movement: per-frame [dx, dy] (ignored if offsets given).
        origin: canvas origin from reference_canvas().
        frame_size (tuple[int, int]): (width, height).
        offsets (np.ndarray, optional): precomputed cumulative_camera_offsets().

    Returns:
        np.ndarray: float32 density of shape (height, width).
    """
    if offsets is None:
        offsets = cumulative_camera_offsets(camera_movement)
    width, height = frame_size
    # grid cell gx is at reference x = gx/scale + origin_x, which appears in
    # this frame at x = gx/scale + origin_x + offset_x.
    x_shift = origin[0] + offsets[frame_num, 0]
    y_shift = origin[1] + offsets[frame_num, 1]
    m = np.float32([[1.0 / scale, 0, x_shift], [0, 1.0 / scale, y_shift]])
    return cv2.warpAffine(density_grid.astype(np.float32), m, (int(width), int(height)),
                          flags=cv2.INTER_LINEAR, borderValue=0)


# ---------------------------------------------------------------------------
# Full camera model: one 3x3 homography per frame (frame px -> frame-0 px)
# ---------------------------------------------------------------------------
# These replace the sideways-shift functions above when a per-frame
# homography is available (see heatmap/camera_homography.py). A pure shift
# is a special case, so translation_homographies(camera_movement) passed to
# these gives the same result as the functions above.

MAX_CANVAS_PX = 8000           # guard against a runaway homography


def _translate(dx, dy):
    m = np.eye(3)
    m[0, 2], m[1, 2] = dx, dy
    return m


def ball_reference_points_h(ball_tracks, frame_to_ref):
    """
    Ball centre per frame, mapped into frame-0 reference space by homography.

    Same contract as ball_reference_points(), but frame_to_ref is a list of
    3x3 matrices (one per frame) instead of per-frame shifts.
    """
    if len(ball_tracks) != len(frame_to_ref):
        raise ValueError(
            f"ball_tracks has {len(ball_tracks)} frames but frame_to_ref has {len(frame_to_ref)}"
        )
    points, frames = [], []
    for frame_num, frame_dict in enumerate(ball_tracks):
        info = (frame_dict or {}).get(BALL_TRACK_ID)
        bbox = info.get("bbox") if info else None
        if bbox is None or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if any(math.isnan(v) for v in (x1, y1, x2, y2)):
            continue
        p = np.array([[[(x1 + x2) / 2.0, (y1 + y2) / 2.0]]], np.float64)
        q = cv2.perspectiveTransform(p, np.asarray(frame_to_ref[frame_num], np.float64))[0, 0]
        points.append((float(q[0]), float(q[1])))
        frames.append(frame_num)
    return np.asarray(points, dtype=float).reshape(-1, 2), np.asarray(frames, dtype=int)


def reference_canvas_h(frame_size, frame_to_ref, max_px=MAX_CANVAS_PX):
    """
    Origin and size of a canvas covering every frame's footprint in reference space.

    Raises ValueError if the footprint is implausibly large (a broken homography).
    """
    width, height = frame_size
    if len(frame_to_ref) == 0:
        return (0, 0), (int(width), int(height))
    corners = np.float64([[[0, 0]], [[width, 0]], [[width, height]], [[0, height]]])
    pts = np.concatenate([
        cv2.perspectiveTransform(corners, np.asarray(g, np.float64)).reshape(-1, 2)
        for g in frame_to_ref
    ])
    x_min, y_min = math.floor(pts[:, 0].min()), math.floor(pts[:, 1].min())
    x_max, y_max = math.ceil(pts[:, 0].max()), math.ceil(pts[:, 1].max())
    size = (x_max - x_min, y_max - y_min)
    if max(size) > max_px:
        raise ValueError(f"reference canvas {size} exceeds {max_px} px; camera tracking likely failed")
    return (x_min, y_min), size


def build_panorama_h(frames, frame_to_ref, origin, canvas_size, step=PANORAMA_FRAME_STEP):
    """
    Stitch frames into one background image by warping each with its homography.

    Later frames are drawn over earlier ones. Areas never seen stay black.
    """
    cw, ch = canvas_size
    canvas = np.zeros((ch, cw, 3), np.uint8)
    shift = _translate(-origin[0], -origin[1])
    last = len(frame_to_ref) - 1
    for frame_num, frame in enumerate(frames):
        if frame_num > last:
            break
        if frame_num % step and frame_num != last:
            continue
        m = shift @ np.asarray(frame_to_ref[frame_num], np.float64)
        warped = cv2.warpPerspective(frame, m, (cw, ch), flags=cv2.INTER_LINEAR)
        cover = cv2.warpPerspective(np.full(frame.shape[:2], 255, np.uint8), m, (cw, ch),
                                    flags=cv2.INTER_NEAREST)
        canvas[cover > 0] = warped[cover > 0]
    return canvas


def density_for_frame_h(density_grid, frame_num, frame_to_ref, origin, frame_size,
                        scale=HEATMAP_SCALE):
    """
    Warp a reference-space density grid into frame `frame_num`'s pixels.

    Grid cell (gx, gy) sits at reference (gx/scale + ox, gy/scale + oy);
    the inverse of frame_to_ref[frame_num] takes reference to frame pixels.
    """
    width, height = frame_size
    grid_to_ref = np.array([[1.0 / scale, 0, origin[0]], [0, 1.0 / scale, origin[1]], [0, 0, 1]])
    m = np.linalg.inv(np.asarray(frame_to_ref[frame_num], np.float64)) @ grid_to_ref
    return cv2.warpPerspective(density_grid.astype(np.float32), m, (int(width), int(height)),
                               flags=cv2.INTER_LINEAR, borderValue=0)
