"""Tests for heatmap/camera_homography.py and the homography heat map functions (Person B)."""

import cv2
import numpy as np
import pytest

from heatmap import (
    accumulate_counts,
    apply_homography,
    ball_reference_points,
    ball_reference_points_h,
    build_panorama,
    build_panorama_h,
    density_for_frame,
    density_for_frame_h,
    estimate_frame_homographies,
    reference_canvas,
    reference_canvas_h,
    smooth_and_normalise,
    static_overlay_mask,
    translation_homographies,
)
from heatmap.camera_homography import object_mask


def textured_world(w=1400, h=500, seed=0):
    """Random blobs: plenty of corners for the tracker, like a stadium."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(40, 200, (h // 4 + 1, w // 4 + 1, 3)).astype(np.uint8)
    img = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)  # dense texture everywhere
    for _ in range(900):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(3, 14)), y + int(rng.integers(3, 14))), c, -1)
    return img


def camera_frames(world, homographies, size=(400, 300)):
    """Frame i = world seen through world->frame homography i."""
    return [cv2.warpPerspective(world, h, size, flags=cv2.INTER_LINEAR) for h in homographies]


def world_to_frame(i):
    """A camera panning right 6 px/frame while zooming in slightly."""
    s = 1.0 + 0.004 * i
    tx = 100 + 6 * i
    return np.array([[s, 0, -tx * s], [0, s, -100 * s + 0.0], [0, 0, 1.0]])


class TestEstimateFrameHomographies:
    def test_recovers_pan_and_zoom(self):
        n = 40
        w2f = [world_to_frame(i) for i in range(n)]
        frames = camera_frames(textured_world(), w2f)
        got = estimate_frame_homographies(frames, n)
        assert len(got) == n
        np.testing.assert_allclose(got[0], np.eye(3), atol=1e-9)
        # truth: frame i -> world -> frame 0
        probe = np.float64([[50, 50], [350, 60], [200, 250]])
        for i in (10, 25, 39):
            truth = w2f[0] @ np.linalg.inv(w2f[i])
            err = np.linalg.norm(apply_homography(probe, got[i]) - apply_homography(probe, truth), axis=1)
            assert err.max() < 1.5, (i, err)

    def test_moving_object_masked_by_tracks_does_not_bias_estimate(self):
        n = 20
        w2f = [world_to_frame(i) for i in range(n)]
        frames = camera_frames(textured_world(seed=3), w2f)
        tracks = {"players": []}
        for i, f in enumerate(frames):
            # a big textured "player" moving against the camera
            x = 300 - 8 * i
            f[100:200, x:x + 60] = textured_world(60, 100, seed=99 + i)
            tracks["players"].append({7: {"bbox": [float(x), 100.0, float(x + 60), 200.0]}})
        got = estimate_frame_homographies(frames, n, tracks)
        truth = w2f[0] @ np.linalg.inv(w2f[n - 1])
        err = np.linalg.norm(apply_homography([[200, 150]], got[-1]) - apply_homography([[200, 150]], truth))
        assert err < 1.5

    def test_static_scene_stays_identity(self):
        frames = [textured_world(400, 300)] * 5
        for g in estimate_frame_homographies(frames, 5):
            np.testing.assert_allclose(g, np.eye(3), atol=1e-3)

    def test_empty(self):
        assert estimate_frame_homographies([], 0) == []


class TestMasks:
    def test_overlay_mask_finds_static_graphic(self):
        n = 12
        frames = camera_frames(textured_world(seed=5), [world_to_frame(3 * i) for i in range(n)])
        for f in frames:
            f[10:40, 300:390] = (0, 0, 0)          # a fixed on-screen box
        mask = static_overlay_mask(frames, n, samples=n, dilate=0)
        assert mask[20:30, 310:380].all()
        assert mask[150:250, 50:250].mean() < 10   # moving scenery is not overlay

    def test_object_mask_pads_and_clips(self):
        m = object_mask((100, 100), [[90, 90, 120, 120]], pad=5)
        assert m[95, 95] == 255 and m[80, 80] == 0 and m.shape == (100, 100)


class TestHomographyVersionsMatchShiftVersions:
    CAM = [[0, 0], [12, 3], [7, -2], [20, 0]]
    SIZE = (200, 120)

    def test_translation_homographies(self):
        hs = translation_homographies(self.CAM)
        np.testing.assert_allclose(apply_homography([[50, 50]], hs[2]), [[50 - 19, 50 - 1]])

    def test_ball_points_match(self):
        ball = [{1: {"bbox": [40.0 + 5 * i, 30.0, 50.0 + 5 * i, 40.0]}} for i in range(4)]
        ball[1] = {}
        p1, f1 = ball_reference_points(ball, self.CAM)
        p2, f2 = ball_reference_points_h(ball, translation_homographies(self.CAM))
        np.testing.assert_allclose(p1, p2, atol=1e-9)
        assert f1.tolist() == f2.tolist()

    def test_canvas_matches(self):
        assert reference_canvas(self.SIZE, self.CAM) == reference_canvas_h(self.SIZE, translation_homographies(self.CAM))

    def test_density_for_frame_matches(self):
        hs = translation_homographies(self.CAM)
        origin, size = reference_canvas(self.SIZE, self.CAM)
        g = smooth_and_normalise(accumulate_counts([[80, 60]], origin, size, scale=1.0), sigma_px=3, scale=1.0)
        a = density_for_frame(g, 3, self.CAM, origin, self.SIZE, scale=1.0)
        b = density_for_frame_h(g, 3, hs, origin, self.SIZE, scale=1.0)
        np.testing.assert_allclose(a, b, atol=1e-4)

    def test_panorama_matches(self):
        frames = [np.full((120, 200, 3), 40 * (i + 1), np.uint8) for i in range(4)]
        origin, size = reference_canvas(self.SIZE, self.CAM)
        a = build_panorama(iter(frames), self.CAM, origin, size, step=1)
        b = build_panorama_h(iter(frames), translation_homographies(self.CAM), origin, size, step=1)
        assert (a == b).mean() > 0.99            # edge pixels may differ by rounding

    def test_ball_points_length_mismatch(self):
        with pytest.raises(ValueError):
            ball_reference_points_h([{}], [np.eye(3), np.eye(3)])

    def test_runaway_canvas_is_refused(self):
        crazy = [np.eye(3), np.array([[50.0, 0, 0], [0, 50, 0], [0, 0, 1]])]
        with pytest.raises(ValueError):
            reference_canvas_h((1920, 1080), crazy)
