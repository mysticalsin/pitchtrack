import numpy as np
import pytest

from pitchtrack.intercept import chase, intercept_point, velocity

DT = 1 / 30


def straight(p0, v, seconds=6.0):
    t = np.arange(0, seconds, DT)[:, None]
    return np.asarray(p0, float) + t * np.asarray(v, float)


def test_intercept_point_closed_form():
    # target at (10, 0) running (0, 5) m/s, chaser at origin at 10 m/s:
    # |(10, 5t)| = 10t  ->  t = sqrt(100 / 75)
    t, p = intercept_point(np.array([10.0, 0.0]), np.array([0.0, 5.0]), np.zeros(2), 10.0)
    assert t == pytest.approx(np.sqrt(100 / 75))
    assert p == pytest.approx([10.0, 5 * np.sqrt(100 / 75)])


def test_intercept_impossible_when_target_faster_and_running_away():
    assert intercept_point(np.array([10.0, 0.0]), np.array([8.0, 0.0]), np.zeros(2), 7.0) is None


def test_pursuit_matches_textbook_tail_chase():
    # target runs straight away: pure pursuit closes at s - v, so 10 m at 7 vs 5 m/s takes 5 s
    t, _ = chase(np.zeros(2), 7.0, straight([10, 0], [5, 0], 8), DT, "pursuit", capture_m=0.05)
    assert t == pytest.approx(5.0, abs=0.05)


def test_dragonfly_meets_crossing_runner_at_predicted_point_and_beats_pursuit():
    target = straight([10, 0], [0, 5])
    t_star, _ = intercept_point(target[0], np.array([0.0, 5.0]), np.zeros(2), 7.0)
    t_fly, path = chase(np.zeros(2), 7.0, target, DT, "dragonfly", v_target=np.array([0.0, 5.0]),
                        capture_m=0.3)
    t_chase, _ = chase(np.zeros(2), 7.0, target, DT, "pursuit", capture_m=0.3)
    assert t_fly == pytest.approx(t_star, abs=0.1)
    assert t_chase > t_fly + 0.3


def test_dragonfly_holds_a_constant_bearing():
    target = straight([10, 0], [0, 5])
    t_fly, path = chase(np.zeros(2), 7.0, target, DT, "dragonfly", v_target=np.array([0.0, 5.0]))
    n = len(path) - 3  # skip the last steps, where the bearing is undefined at contact
    los = target[:n] - path[:n]
    bearing = np.degrees(np.arctan2(los[:, 1], los[:, 0]))
    assert np.ptp(bearing) < 1.0


def test_dragonfly_corrects_when_the_runner_turns():
    # runner cuts inside halfway: prediction alone would miss, steering on the bearing recovers
    a = straight([10, 0], [0, 5], 1.0)
    b = straight(a[-1] + np.array([0, 5 * DT]), [-4, 3], 5.0)
    target = np.vstack([a, b])
    t_fly, _ = chase(np.zeros(2), 7.0, target, DT, "dragonfly", v_target=np.array([0.0, 5.0]))
    assert t_fly is not None and t_fly < 2.5


def test_no_capture_when_runner_is_faster():
    t, path = chase(np.zeros(2), 5.0, straight([5, 0], [8, 0], 3), DT, "dragonfly",
                    v_target=np.array([8.0, 0.0]))
    assert t is None and len(path) == 90


def test_velocity_uses_only_the_past():
    xy = straight([0, 0], [3, 4], 2.0)
    v = velocity(xy, 30, 15, DT)
    assert v == pytest.approx([3, 4])
    future_changed = xy.copy()
    future_changed[31:] += 50.0  # what happens next must not change what is known now
    assert velocity(future_changed, 30, 15, DT) == pytest.approx(v)
    assert velocity(xy, 0, 15, DT) == pytest.approx([0, 0])
