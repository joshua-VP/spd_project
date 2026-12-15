"""Tests for heatmap/pitch_minimap.py (Person B)."""

import numpy as np
import pytest

from heatmap import (
    PitchCanvas,
    calibration_for,
    draw_pitch,
    flag_airborne,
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
        assert calibration_for("no_such_video", [np.eye(3)]) is None

    def test_calibration_moves_markings_through_their_frame_homography(self, monkeypatch):
        # frame 1 is frame 0 shifted 100 px right, so a marking seen at x in
        # frame 1 lies at x - 100 on the reference plane
        shift = np.array([[1.0, 0, -100], [0, 1, 0], [0, 0, 1]])
        metres = [(0, 0), (105, 0), (105, 68), (0, 68)]
        obs = [(1, 10 * x + 100, 10 * y, x, y) for x, y in metres]
        monkeypatch.setitem(PITCH_CALIBRATIONS, "fake", {"observations": obs})
        h = calibration_for("fake", [np.eye(3), shift])
        np.testing.assert_allclose(to_pitch([(10 * 52.5, 10 * 34)], h), [(52.5, 34)], atol=1e-3)

    def test_shipped_calibration_covers_both_halves(self):
        obs = PITCH_CALIBRATIONS["08fd33_4"]["observations"]
        xs = [o[3] for o in obs]
        assert min(xs) < 20 and max(xs) > 85 and len(obs) >= 8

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


class TestFlagAirborne:
    FPS = 25.0

    def run(self, pts, interp=None):
        pts = np.asarray(pts, float)
        frames = np.arange(len(pts))
        interp = np.zeros(len(pts), bool) if interp is None else np.asarray(interp, bool)
        return flag_airborne(pts, frames, interp, self.FPS)

    def test_slow_ground_ball_is_kept(self):
        pts = [(30 + 0.3 * i, 30) for i in range(30)]          # 7.5 m/s
        assert not self.run(pts).any()

    def test_off_pitch_point_is_flagged(self):
        pts = [(30, 30)] * 5 + [(30, -10)] + [(30, 30)] * 5
        assert self.run(pts)[5]

    def test_flight_grows_from_a_seed_until_the_ball_slows(self):
        # rolling at 5 m/s, then a fast stretch at 25 m/s containing one
        # impossible jump, then rolling again
        pts, x = [], 20.0
        for _ in range(10):
            x += 0.2; pts.append((x, 30))
        for i in range(20):
            x += 1.0; pts.append((x, 30))
            if i == 10:
                pts[-1] = (x, 30 + 5)                          # 5 m sideways in 1 frame
        for _ in range(10):
            x += 0.2; pts.append((x, 30))
        bad = self.run(pts)
        assert bad[10:30].sum() >= 16                           # most of the flight
        assert not bad[:7].any() and not bad[-6:].any()         # rolling parts kept

    def test_filled_gap_next_to_a_flagged_detection_is_flagged(self):
        pts = [(30, 30)] * 3 + [(30, -10)] + [(31, 30), (32, 30), (33, 30)] + [(34, 30)] * 3
        interp = [False] * 4 + [True] * 3 + [False] * 3
        bad = self.run(pts, interp)
        assert bad[3:7].all() and not bad[:3].any()

    def test_empty_and_single(self):
        assert self.run(np.zeros((0, 2))).shape == (0,)
        assert not self.run([(30, 30)]).any()
