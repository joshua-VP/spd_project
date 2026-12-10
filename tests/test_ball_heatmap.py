"""Tests for heatmap/ball_heatmap.py (Person B)."""

import copy

import numpy as np
import pytest

from heatmap import (
    accumulate_counts,
    ball_reference_points,
    build_panorama,
    colourise,
    cumulative_camera_offsets,
    density_for_frame,
    drop_long_gaps,
    grid_shape,
    reference_canvas,
    smooth_and_normalise,
    zone_shares,
)


def ball_at(cx, cy, r=5.0):
    return {1: {"bbox": [cx - r, cy - r, cx + r, cy + r]}}


# --- camera compensation -----------------------------------------------------

class TestCumulativeOffsets:
    def test_running_sum_starting_at_zero(self):
        off = cumulative_camera_offsets([[0, 0], [3, 1], [2, -1]])
        np.testing.assert_allclose(off, [[0, 0], [3, 1], [5, 0]])

    def test_frame_zero_is_reference_even_if_nonzero(self):
        off = cumulative_camera_offsets([[4, 4], [1, 0]])
        np.testing.assert_allclose(off, [[0, 0], [1, 0]])

    def test_empty(self):
        assert cumulative_camera_offsets([]).shape == (0, 2)


class TestBallReferencePoints:
    def test_static_ball_stays_put_while_camera_pans(self):
        # Scene shifts +10 px per frame, so a ball fixed on the pitch appears
        # 10 px further right each frame. In reference space it must not move.
        cam = [[0, 0]] + [[10, 0]] * 4
        ball = [ball_at(100 + 10 * f, 50) for f in range(5)]
        pts, frames = ball_reference_points(ball, cam)
        np.testing.assert_allclose(pts, [[100, 50]] * 5)
        assert frames.tolist() == [0, 1, 2, 3, 4]

    def test_absent_and_none_frames_are_skipped(self):
        ball = [ball_at(10, 10), {}, {1: None}, {1: {"bbox": None}}, ball_at(20, 20)]
        pts, frames = ball_reference_points(ball, [[0, 0]] * 5)
        assert frames.tolist() == [0, 4]
        np.testing.assert_allclose(pts, [[10, 10], [20, 20]])

    def test_nan_bbox_is_skipped(self):
        ball = [{1: {"bbox": [np.nan] * 4}}, ball_at(5, 5)]
        _, frames = ball_reference_points(ball, [[0, 0]] * 2)
        assert frames.tolist() == [1]

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            ball_reference_points([ball_at(1, 1)], [[0, 0], [0, 0]])

    def test_does_not_mutate_inputs(self):
        ball = [ball_at(10, 10), {}]
        cam = [[0, 0], [1, 1]]
        ball_copy, cam_copy = copy.deepcopy(ball), copy.deepcopy(cam)
        ball_reference_points(ball, cam)
        assert ball == ball_copy and cam == cam_copy


class TestDropLongGaps:
    def _raw_and_filled(self, pattern):
        """pattern: string of 'D' (detected) and '.' (missed), one per frame."""
        raw = [ball_at(i, 0) if c == "D" else {} for i, c in enumerate(pattern)]
        filled = [ball_at(i, 0) for i in range(len(pattern))]
        return raw, filled

    def present(self, tracks):
        return "".join("X" if 1 in d else "." for d in tracks)

    def test_short_gap_kept_long_gap_dropped(self):
        raw, filled = self._raw_and_filled("D..D.....D")
        out = drop_long_gaps(raw, filled, max_gap=2)
        assert self.present(out) == "XXXX.....X"

    def test_gap_equal_to_limit_is_kept(self):
        raw, filled = self._raw_and_filled("D...D")
        assert self.present(drop_long_gaps(raw, filled, max_gap=3)) == "XXXXX"

    def test_leading_and_trailing_gaps_count(self):
        raw, filled = self._raw_and_filled("...DD....")
        assert self.present(drop_long_gaps(raw, filled, max_gap=3)) == "XXXXX...."

    def test_none_keeps_everything(self):
        raw, filled = self._raw_and_filled("D.........D")
        assert self.present(drop_long_gaps(raw, filled, max_gap=None)) == "X" * 11

    def test_inputs_not_mutated(self):
        raw, filled = self._raw_and_filled("D.....D")
        raw_copy, filled_copy = copy.deepcopy(raw), copy.deepcopy(filled)
        drop_long_gaps(raw, filled, max_gap=1)
        assert raw == raw_copy and filled == filled_copy

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            drop_long_gaps([{}], [{}, {}], max_gap=1)


class TestReferenceCanvas:
    def test_no_movement_is_frame_size(self):
        origin, size = reference_canvas((100, 50), [[0, 0]] * 3)
        assert origin == (0, 0) and size == (100, 50)

    def test_pan_widens_canvas(self):
        # Scene shifts right by 30 total, so the camera saw 30 px further left.
        origin, size = reference_canvas((100, 50), [[0, 0], [30, 0]])
        assert origin == (-30, 0) and size == (130, 50)


# --- density -----------------------------------------------------------------

class TestDensity:
    def test_counts_land_in_right_cell(self):
        g = accumulate_counts([[10, 10], [10, 10], [90, 40]], (0, 0), (100, 50), scale=0.1)
        assert g.shape == grid_shape((100, 50), 0.1) == (5, 10)
        assert g[1, 1] == 2 and g[4, 9] == 1 and g.sum() == 3

    def test_points_outside_canvas_ignored(self):
        g = accumulate_counts([[-5, 10], [500, 10]], (0, 0), (100, 50), scale=0.1)
        assert g.sum() == 0

    def test_running_grid_is_not_modified(self):
        g1 = accumulate_counts([[10, 10]], (0, 0), (100, 50), scale=0.1)
        before = g1.copy()
        g2 = accumulate_counts([[10, 10]], (0, 0), (100, 50), scale=0.1, grid=g1)
        np.testing.assert_array_equal(g1, before)
        assert g2.sum() == 2

    def test_normalised_peak_is_one_at_hotspot(self):
        g = accumulate_counts([[50, 25]] * 10 + [[5, 5]], (0, 0), (100, 50), scale=0.5)
        d = smooth_and_normalise(g, sigma_px=6, scale=0.5)
        assert d.max() == pytest.approx(1.0)
        assert np.unravel_index(np.argmax(d), d.shape) == (12, 25)

    def test_empty_grid_stays_zero(self):
        d = smooth_and_normalise(np.zeros((5, 5), np.float32))
        assert d.max() == 0


class TestZoneShares:
    def test_thirds(self):
        pts = [[10, 0], [10, 0], [50, 0], [95, 0]]
        s = zone_shares(pts, (0, 0), (100, 10))
        assert s == pytest.approx({"left": 0.5, "centre": 0.25, "right": 0.25})

    def test_empty(self):
        assert zone_shares([], (0, 0), (100, 10)) == {"left": 0.0, "centre": 0.0, "right": 0.0}


# --- rendering ---------------------------------------------------------------

class TestColourise:
    def test_cold_areas_unchanged_and_input_not_mutated(self):
        img = np.full((20, 30, 3), 100, np.uint8)
        dens = np.zeros((20, 30), np.float32)
        dens[5, 5] = 1.0
        before = img.copy()
        out = colourise(img, dens)
        np.testing.assert_array_equal(img, before)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert (out[15, 25] == 100).all()      # zero density: untouched
        assert not (out[5, 5] == 100).all()    # hot spot: coloured

    def test_resizes_small_density(self):
        out = colourise(np.zeros((40, 60, 3), np.uint8), np.ones((4, 6), np.float32))
        assert out.shape == (40, 60, 3)


class TestPanorama:
    def test_frames_placed_by_camera_offset(self):
        # frame 0 is all 50, frame 1 all 200; scene moved +10 px between them,
        # so frame 1 covers reference x from -10 to 90.
        cam = [[0, 0], [10, 0]]
        origin, size = reference_canvas((100, 20), cam)
        frames = [np.full((20, 100, 3), 50, np.uint8), np.full((20, 100, 3), 200, np.uint8)]
        pano = build_panorama(iter(frames), cam, origin, size, step=1)
        assert pano.shape == (20, 110, 3)
        assert (pano[:, :100] == 200).all()    # later frame on top
        assert (pano[:, 100:] == 50).all()     # only frame 0 saw x 90..100


class TestDensityForFrame:
    def test_hotspot_follows_camera(self):
        # Ball fixed at reference x=60. After the scene shifts +20, it must
        # appear 20 px further right in frame 1.
        cam = [[0, 0], [20, 0]]
        frame_size = (100, 40)
        origin, size = reference_canvas(frame_size, cam)
        g = accumulate_counts([[60, 20]], origin, size, scale=1.0)
        d = smooth_and_normalise(g, sigma_px=2, scale=1.0)
        f0 = density_for_frame(d, 0, cam, origin, frame_size, scale=1.0)
        f1 = density_for_frame(d, 1, cam, origin, frame_size, scale=1.0)
        assert f0.shape == (40, 100)
        assert np.argmax(f0.max(axis=0)) == 60
        assert np.argmax(f1.max(axis=0)) == 80
