"""Tests for heatmap/ground_path.py (Person B)."""

import copy

import numpy as np
import pytest

from heatmap.ground_path import (
    detected_speeds,
    find_touches,
    player_feet_on_pitch,
    touch_anchored_path,
    upscreen_directions,
)

FPS = 25.0
UP = (0.0, -1.0)          # with identity mappings, "up the screen" is -y


def eye_frames(n):
    return [np.eye(3)] * n


class TestMappingHelpers:
    def test_feet_are_bottom_centre_of_boxes(self):
        players = [{1: {"bbox": [10.0, 20.0, 30.0, 60.0]}, 2: {"bbox": [0.0, 0.0, 4.0, 8.0]}}, {}]
        feet = player_feet_on_pitch(players, eye_frames(2), np.eye(3))
        np.testing.assert_allclose(sorted(feet[0].tolist()), [[2, 8], [20, 60]])
        assert feet[1].shape == (0, 2)

    def test_upscreen_is_minus_y_for_identity(self):
        d = upscreen_directions([(5, 5), (50, 80)], [0, 1], eye_frames(2), np.eye(3))
        np.testing.assert_allclose(d, [UP, UP], atol=1e-9)

    def test_upscreen_follows_the_mapping(self):
        swap = np.array([[0.0, 1, 0], [1, 0, 0], [0, 0, 1]])       # pitch x = screen y
        d = upscreen_directions([(5, 5)], [0], eye_frames(1), swap)
        np.testing.assert_allclose(d, [(-1.0, 0.0)], atol=1e-9)


class TestSpeeds:
    def test_uses_detected_neighbours_only(self):
        frames = np.arange(5)
        pts = [(0, 0), (99, 99), (2, 0), (99, 99), (4, 0)]      # 1 and 3 are filled-in junk
        det = [True, False, True, False, True]
        v = detected_speeds(frames, pts, det, FPS)
        assert v[2] == pytest.approx(4 / (4 / FPS))                # 25 m/s, junk ignored
        assert v[1] == 0 and v[3] == 0


class TestFindTouches:
    def feet_at(self, n, xy):
        return [np.array([xy], float)] * n

    def test_slow_ball_at_feet_is_a_touch(self):
        n = 6
        pts = [(10 + 0.1 * i, 10) for i in range(n)]               # 2.5 m/s
        t = find_touches(np.arange(n), pts, [True] * n, self.feet_at(n, (10, 11)), FPS)
        assert t == [(0, n - 1)]

    def test_ball_far_from_feet_is_not(self):
        n = 6
        pts = [(10, 10)] * n
        assert find_touches(np.arange(n), pts, [True] * n, self.feet_at(n, (20, 10)), FPS) == []

    def test_fast_flyby_for_two_frames_is_not(self):
        # 1 m/frame = 25 m/s, within 3 m of the feet for only 2 frames
        pts = [(10 + i, 10) for i in range(12)]
        feet = [np.array([(15.5, 10.0)])] * 12
        det = [True] * 12
        t = find_touches(np.arange(12), pts, det, feet, FPS, radius=1.0)
        assert t == []

    def test_fast_ball_staying_three_frames_is_a_touch(self):
        pts = [(10 + i, 10) for i in range(12)]
        feet = [np.array([(15.0, 10.0)])] * 12
        t = find_touches(np.arange(12), pts, [True] * 12, feet, FPS, radius=1.5)
        assert t == [(14 - 10, 16 - 10)]

    def test_interpolated_positions_never_count(self):
        n = 6
        t = find_touches(np.arange(n), [(10, 10)] * n, [False] * n, self.feet_at(n, (10, 10)), FPS)
        assert t == []


def flight(n_between=20, bow=6.0, direction=-1.0, gap=None):
    """Touch at frame 0-1 at (0, 30), touch at the end at (20, 30); a bow in between."""
    frames, pts = [], []
    last = n_between + 2
    for f in range(last + 2):
        if gap and gap[0] <= f <= gap[1]:
            continue
        x = 20.0 * min(1.0, max(0.0, (f - 1) / float(last - 1)))
        s = (f - 1) / float(last - 1)
        y = 30.0 + (direction * bow * 4 * s * (1 - s) if 1 < f < last else 0.0)
        frames.append(f)
        pts.append((x, y))
    touches = [(0, 1), (last, last + 1)]
    return np.array(frames), np.array(pts), touches


class TestTouchAnchoredPath:
    def run(self, frames, pts, touches, **kw):
        up = np.tile(UP, (len(frames), 1))
        return touch_anchored_path(frames, pts, up, touches, FPS, **kw)

    def test_far_side_bow_is_straightened(self):
        frames, pts, touches = flight(bow=6.0)
        r = self.run(frames, pts, touches)
        assert len(r["segments"]) == 1
        inner = r["corrected"]
        assert inner.sum() == 20
        np.testing.assert_allclose(r["points"][inner][:, 1], 30.0)  # on the straight line
        xs = r["points"][inner][:, 0]
        assert np.all(np.diff(xs) > 0)                               # steady progress

    def test_rolling_ball_is_kept(self):
        frames, pts, touches = flight(bow=1.0)
        r = self.run(frames, pts, touches)
        assert r["segments"] == [] and not r["corrected"].any()
        np.testing.assert_allclose(r["points"], pts)

    def test_near_side_bow_is_kept(self):
        # height can only push a position up the screen, so a bow the other
        # way is something else (a curl or a deflection) and is left alone
        frames, pts, touches = flight(bow=6.0, direction=+1.0)
        assert self.run(frames, pts, touches)["segments"] == []

    def test_missing_frames_inside_a_corrected_stretch_are_filled(self):
        frames, pts, touches = flight(bow=6.0, gap=(8, 12))
        r = self.run(frames, pts, touches)
        assert set(range(8, 13)) <= set(r["frames"].tolist())

    def test_too_long_is_skipped(self):
        frames, pts, touches = flight(n_between=100, bow=6.0)
        r = self.run(frames, pts, touches, max_segment_s=3.0)
        assert r["segments"] == [] and r["skipped"][0][2] == "too long"

    def test_mostly_unseen_is_skipped(self):
        frames, pts, touches = flight(n_between=20, bow=6.0, gap=(3, 18))
        r = self.run(frames, pts, touches)
        assert r["segments"] == [] and r["skipped"][0][2] == "too few ball positions"

    def test_inputs_not_mutated(self):
        frames, pts, touches = flight(bow=6.0)
        f0, p0, t0 = frames.copy(), pts.copy(), copy.deepcopy(touches)
        self.run(frames, pts, touches)
        np.testing.assert_array_equal(frames, f0)
        np.testing.assert_array_equal(pts, p0)
        assert touches == t0

    def test_no_touches_changes_nothing(self):
        frames, pts, _ = flight(bow=6.0)
        r = self.run(frames, pts, [])
        np.testing.assert_allclose(r["points"], pts)
        assert not r["corrected"].any()
