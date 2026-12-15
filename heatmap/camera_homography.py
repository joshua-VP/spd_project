"""
Full camera tracking for the heat map — Person B.

Why this exists
---------------
A broadcast camera pans by *rotating* and also zooms. Between two frames of
a rotating/zooming camera, every static point (pitch lines, banners, stands)
moves by one 3x3 homography. Treating the motion as a sideways shift (what
Person A's estimator measures) is only close for small pans; after a few
hundred pixels of pan the error reaches several metres on the pitch.

This module estimates, for every frame f, the homography G[f] that maps
frame-f pixels to frame-0 pixels (the "reference" plane).

How
---
* Features are tracked with pyramidal Lucas-Kanade from a *keyframe*, not
  frame-to-frame, and a new keyframe is only started when too few features
  survive. Errors then add up once per keyframe instead of once per frame.
* Players, referees and the ball are masked out (they move on their own),
  using the bounding boxes in the tracks stub.
* On-screen graphics (score boxes, watermarks) never move when the camera
  does, so they would pull the estimate towards "no motion". They are found
  as pixels whose value hardly changes over the clip, and masked out.
* RANSAC rejects whatever moving points are left.

TODO(A-PUSH): camera motion is Person A's area. If his estimator moves to a
full homography (or his per-frame pitch homography lands), the heat map
should use that and this module can go.

Nothing here mutates its inputs.
"""

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OVERLAY_SAMPLES = 40              # frames sampled to find static screen graphics
OVERLAY_STD_THRESHOLD = 4.0       # grey-level std below this = screen overlay
OVERLAY_DILATE_PX = 15
OBJECT_PAD_PX = 12                # extra margin around player/ball boxes
MAX_CORNERS = 800
CORNER_QUALITY = 0.01
CORNER_MIN_DISTANCE = 12
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)
FB_MAX_ERROR_PX = 1.0             # forward-backward tracking check
RANSAC_REPROJ_PX = 3.0
REKEY_MIN_INLIERS = 120           # start a new keyframe below this...
REKEY_MIN_FRACTION = 0.5          # ...or below this share of the keyframe's points
MIN_INLIERS = 12                  # fewer than this: keep the last estimate


def to_gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def static_overlay_mask(frames, num_frames, samples=OVERLAY_SAMPLES,
                        threshold=OVERLAY_STD_THRESHOLD, dilate=OVERLAY_DILATE_PX):
    """
    Pixels that barely change over the clip: on-screen graphics.

    Args:
        frames: indexable sequence of frames (frames[i]); sampled evenly.
        num_frames (int): number of frames available.

    Returns:
        np.ndarray: uint8 mask, 255 where a screen overlay is.
    """
    idx = np.linspace(0, num_frames - 1, min(samples, num_frames)).astype(int)
    stack = np.stack([to_gray(frames[int(i)]).astype(np.float32) for i in idx])
    overlay = (stack.std(axis=0) < threshold).astype(np.uint8) * 255
    if dilate > 0:
        overlay = cv2.dilate(overlay, np.ones((dilate, dilate), np.uint8))
    return overlay


def object_mask(shape, boxes, pad=OBJECT_PAD_PX):
    """uint8 mask, 255 inside any of the given [x1, y1, x2, y2] boxes (padded)."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for b in boxes:
        x1, y1 = max(0, int(b[0]) - pad), max(0, int(b[1]) - pad)
        x2, y2 = min(w, int(b[2]) + pad), min(h, int(b[3]) + pad)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255
    return mask


def frame_boxes(tracks, frame_num):
    """All player, referee and ball boxes in one frame of a tracks dict."""
    boxes = []
    for key in ("players", "referees", "ball"):
        if key in tracks and frame_num < len(tracks[key]):
            for info in tracks[key][frame_num].values():
                if info and info.get("bbox") is not None:
                    boxes.append(info["bbox"])
    return boxes


def detect_features(gray, overlay, boxes):
    """Corners on static scenery only (no overlays, no players, no ball)."""
    allowed = cv2.bitwise_not(cv2.bitwise_or(overlay, object_mask(gray.shape, boxes)))
    pts = cv2.goodFeaturesToTrack(gray, maxCorners=MAX_CORNERS, qualityLevel=CORNER_QUALITY,
                                  minDistance=CORNER_MIN_DISTANCE, mask=allowed)
    return np.zeros((0, 1, 2), np.float32) if pts is None else pts.astype(np.float32)


def track_lk(prev_gray, gray, pts):
    """Forward-backward checked Lucas-Kanade. Returns new points and a keep mask."""
    if len(pts) == 0:
        return pts, np.zeros(0, bool)
    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, **LK_PARAMS)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt, None, **LK_PARAMS)
    fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
    keep = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < FB_MAX_ERROR_PX)
    return nxt, keep


def estimate_frame_homographies(frames, num_frames, tracks=None, overlay=None, progress=None):
    """
    Homography from each frame to frame 0, via keyframe-based KLT tracking.

    Args:
        frames: indexable sequence of BGR frames, read in order (frames[0],
            frames[1], ...). A lazy reader works: only two frames are held.
        num_frames (int): number of frames.
        tracks (dict, optional): tracks dict, used to mask out players,
            referees and the ball.
        overlay (np.ndarray, optional): precomputed static_overlay_mask().
        progress (callable, optional): called as progress(frame_num).

    Returns:
        list[np.ndarray]: num_frames 3x3 float64 matrices; [0] is identity.
        Each maps pixel coords of that frame to frame-0 pixel coords.
    """
    if num_frames == 0:
        return []
    tracks = tracks or {}
    first = frames[0]
    gray = to_gray(first)
    if overlay is None:
        overlay = np.zeros(gray.shape, np.uint8)

    g_key = np.eye(3)                       # keyframe -> frame 0
    key_pts = detect_features(gray, overlay, frame_boxes(tracks, 0))
    cur_pts = key_pts.copy()
    key_count = len(key_pts)
    prev_gray = gray
    last_h = np.eye(3)                      # current frame -> keyframe
    result = [np.eye(3)]

    for f in range(1, num_frames):
        gray = to_gray(frames[f])
        nxt, keep = track_lk(prev_gray, gray, cur_pts)

        # drop points that now sit on a player/ball
        if keep.any():
            occupied = object_mask(gray.shape, frame_boxes(tracks, f), pad=0)
            xy = nxt.reshape(-1, 2)
            xi = np.clip(xy[:, 0].astype(int), 0, gray.shape[1] - 1)
            yi = np.clip(xy[:, 1].astype(int), 0, gray.shape[0] - 1)
            keep &= occupied[yi, xi] == 0

        key_pts, cur_pts = key_pts[keep], nxt[keep]
        h, inliers = None, 0
        if len(cur_pts) >= MIN_INLIERS:
            h, mask = cv2.findHomography(cur_pts, key_pts, cv2.RANSAC, RANSAC_REPROJ_PX)
            if h is not None:
                inl = mask.ravel().astype(bool)
                inliers = int(inl.sum())
                key_pts, cur_pts = key_pts[inl], cur_pts[inl]
        if h is None or inliers < MIN_INLIERS:
            h = last_h                       # lost track: assume no change this frame
        last_h = h
        g = g_key @ h
        result.append(g / g[2, 2])

        if inliers < max(REKEY_MIN_INLIERS, REKEY_MIN_FRACTION * key_count):
            g_key = result[-1]
            key_pts = detect_features(gray, overlay, frame_boxes(tracks, f))
            cur_pts = key_pts.copy()
            key_count = len(key_pts)
            last_h = np.eye(3)
        prev_gray = gray
        if progress:
            progress(f)
    return result


def translation_homographies(camera_movement):
    """
    Express Person A's per-frame [dx, dy] shifts as frame -> frame-0 homographies.

    Lets the older sideways-shift data run through the same code.
    """
    arr = np.asarray(camera_movement, dtype=float).reshape(-1, 2)
    if len(arr) == 0:
        return []
    off = np.cumsum(arr, axis=0)
    off -= off[0]
    out = []
    for dx, dy in off:
        m = np.eye(3)
        m[0, 2], m[1, 2] = -dx, -dy
        out.append(m)
    return out


def apply_homography(points, h):
    """Map (n, 2) points through a 3x3 homography."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(p.reshape(-1, 1, 2), np.asarray(h, dtype=np.float64)).reshape(-1, 2)
