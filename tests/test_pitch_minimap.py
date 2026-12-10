"""Tests for heatmap/pitch_minimap.py (Person B)."""

import numpy as np
import pytest

from heatmap import (
    PitchCanvas,
    calibration_for,
    draw_pitch,
    fit_homography,
    on_pitch,
    overlay_minimap,
    pitch_counts,
    pitch_density,
    pitch_zone_shares,
    possession_hud_offset,
    render_minimap,
    to_pitch,
)
from heatmap.pitch_minimap import PITCH_CALIBRATIONS, PITCH_LENGTH, PITCH_WIDTH


class TestHomography:
    def test_recovers_a_known_scale_and_shift(self):
        # pixels = 10 * metres + (100, 50)
        metres = [(0, 0), (105, 0), (105, 68), (0, 68), (52.5, 34)]
        pixels = [(10 * x + 100, 10 * y + 50) for x, y in metres]
        h = fit_homography(pixels, metres)
        np.testing.assert_allclose(to_pitch(pixels, h), metres, atol=1e-3)

    def test_too_few_points(self):
        with pytest.raises(ValueError):
            fit_homography([(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 0), (1, 1)])

    def test_unknown_video_has_no_calibration(self):
        assert calibration_for("no_such_video") is None

    def test_shipped_calibration_fits_its_own_points_within_3m(self):
        cal = PITCH_CALIBRATIONS["08fd33_4"]
        h = calibration_for("08fd33_4")
        err = np.linalg.norm(to_pitch(cal["reference_px"], h) - np.array(cal["pitch_m"]), axis=1)
        assert err.max() < 3.0

    def test_to_pitch_empty(self):
        assert to_pitch([], np.eye(3)).shape == (0, 2)


class TestZones:
    def test_on_pitch_margin(self):
        mask = on_pitch([(50, 30), (-1, 30), (-5, 30), (50, 75)], margin=2)
        assert mask.tolist() == [True, True, False, False]

    def test_thirds_and_channels(self):
        pts = [(10, 5), (10, 5), (50, 34), (100, 60)]
        s = pitch_zone_shares(pts)
        assert s["thirds"] == pytest.approx({"left": 0.5, "middle": 0.25, "right": 0.25})
        assert s["channels"] == pytest.approx({"far": 0.5, "centre": 0.25, "near": 0.25})

    def test_empty(self):
        s = pitch_zone_shares([])
        assert sum(s["thirds"].values()) == 0 and sum(s["channels"].values()) == 0


class TestPitchHeat:
    def test_counts_and_off_pitch_ignored(self):
        g = pitch_counts([(10, 10), (10, 10), (-5, 10), (200, 10)], cells_per_m=1)
        assert g.shape == (68, 105)
        assert g[10, 10] == 2 and g.sum() == 2

    def test_running_grid_not_modified(self):
        g1 = pitch_counts([(10, 10)], cells_per_m=1)
        before = g1.copy()
        pitch_counts([(20, 20)], cells_per_m=1, grid=g1)
        np.testing.assert_array_equal(g1, before)

    def test_density_peak(self):
        d = pitch_density(pitch_counts([(30, 20)] * 5, cells_per_m=1), sigma_m=2, cells_per_m=1)
        assert d.max() == pytest.approx(1.0)
        assert np.unravel_index(np.argmax(d), d.shape) == (20, 30)


class TestDrawing:
    def test_canvas_keeps_pitch_proportions(self):
        c = PitchCanvas(width=400, padding=10)
        assert c.width == 400
        assert c.height == round(PITCH_WIDTH * c.scale + 20)
        assert c.px(0, 0) == (10, 10)
        assert c.px(PITCH_LENGTH, PITCH_WIDTH) == (390, c.height - 10)

    def test_draw_pitch_has_lines(self):
        c = PitchCanvas()
        img = draw_pitch(c)
        assert img.shape == (c.height, c.width, 3)
        assert (img == 235).all(axis=2).any()           # white lines present

    def test_render_heat_and_ball_dot_without_mutating(self):
        c = PitchCanvas()
        pitch = draw_pitch(c)
        before = pitch.copy()
        dens = pitch_density(pitch_counts([(80, 20)] * 10))
        out = render_minimap(pitch, c, dens, ball_m=(30, 40))
        np.testing.assert_array_equal(pitch, before)
        hx, hy = c.px(80, 20)
        assert out[hy, hx, 2] > 150 and out[hy, hx, 1] < 120   # red-ish at hot spot
        bx, by = c.px(30, 40)
        assert (out[by, bx] == 255).all()                     # white ball dot

    def test_ball_dot_skipped_off_pitch(self):
        c = PitchCanvas()
        pitch = draw_pitch(c)
        empty = pitch_density(pitch_counts([]))
        np.testing.assert_array_equal(render_minimap(pitch, c, empty, ball_m=(-50, -50)), pitch)


class TestOverlay:
    def test_bottom_right_placement_and_no_mutation(self):
        frame = np.zeros((200, 300, 3), np.uint8)
        mini = np.full((40, 60, 3), 200, np.uint8)
        out = overlay_minimap(frame, mini, margin=10, alpha=1.0)
        assert frame.sum() == 0
        assert (out[155:185, 235:285] == 200).all()        # inside the box (border excluded)
        assert out[:100, :200].sum() == 0                   # rest untouched

    def test_bottom_offset_stacks_above(self):
        frame = np.zeros((200, 300, 3), np.uint8)
        mini = np.full((40, 60, 3), 200, np.uint8)
        out = overlay_minimap(frame, mini, margin=10, bottom_offset=50, alpha=1.0)
        assert out[170:190].sum() == 0                      # HUD area left free
        assert (out[105:135, 235:285] == 200).all()        # box ends at y=140, above the offset

    def test_too_big_is_skipped(self):
        frame = np.zeros((50, 50, 3), np.uint8)
        out = overlay_minimap(frame, np.full((100, 100, 3), 9, np.uint8))
        assert out.sum() == 0

    def test_hud_offset_matches_hud_height(self):
        assert possession_hud_offset(1080, gap=10) == int(1080 * 0.12) + 10
