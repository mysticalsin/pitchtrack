"""Fast checks of the geometry and team logic (no video, no model needed)."""

import json

import numpy as np

from pitchtrack.camera import transform_boxes, transform_points
from pitchtrack.pitch import LANDMARKS_M, Pitch
from pitchtrack.teams import assign_teams
from pitchtrack.track import _expand


def _pitch(tmp_path, H_true):
    """A config whose landmarks are the true pitch points seen through H_true^-1."""
    H_inv = np.linalg.inv(H_true)
    pts = {n: transform_points(H_inv, np.array([xy], float))[0].tolist() for n, xy in LANDMARKS_M.items()}
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"calibration_points": pts, "pitch_width_m": 70, "radar_depth_m": 40}))
    return Pitch.from_config(p)


def test_homography_recovers_landmarks(tmp_path):
    H = np.array([[0.026, 0.0004, -22.0], [0.0003, -0.026, 24.0], [0.0, 0.0, 1.0]])  # ~38 px/m, y flipped
    pitch = _pitch(tmp_path, H)
    for name, xy in LANDMARKS_M.items():
        img = transform_points(np.linalg.inv(H), np.array([xy], float))
        assert np.allclose(transform_points(pitch.H_ref_to_pitch, img)[0], xy, atol=1e-6), name


def test_project_is_inverse_of_pitch_mapping(tmp_path):
    H = np.array([[0.026, 0.0, -22.0], [0.0, -0.026, 24.0], [0.0, 0.0, 1.0]])
    pitch = _pitch(tmp_path, H)
    cam = np.array([[1.0, 0.02, 300.0], [-0.02, 1.0, -40.0], [0, 0, 1]])  # camera moved since frame 0
    xy = np.array([[0.0, 11.0], [-20.16, 16.5], [5.0, 30.0]])
    img = pitch.project(cam, xy)
    assert np.allclose(transform_points(pitch.H_ref_to_pitch @ cam, img), xy, atol=1e-6)


def test_transform_boxes_identity_and_shift():
    b = np.array([[10.0, 20.0, 30.0, 60.0]])
    assert np.allclose(transform_boxes(np.eye(3), b), b)
    T = np.array([[1, 0, 5.0], [0, 1, -3.0], [0, 0, 1]])
    assert np.allclose(transform_boxes(T, b), b + [5, -3, 5, -3])


def test_expand_keeps_centre_and_min_size():
    out = _expand(np.array([[100.0, 100.0, 120.0, 140.0]]), 64)
    assert np.allclose(out, [[78.0, 88.0, 142.0, 152.0]])


def test_teams_and_keepers_from_measured_kit_colours():
    # median Lab (a*, b*) per track, measured on the sample clip:
    # yellow kits, pink kits, one orange keeper (10) and one lime keeper (14)
    tc = {1: (132, 161), 2: (138, 159), 3: (166, 130), 4: (126, 166), 5: (136, 156), 6: (157, 126),
          7: (134, 154), 9: (132, 164), 10: (152, 150), 11: (132, 158), 12: (156, 121), 13: (156, 138),
          14: (86, 144), 15: (133, 159), 16: (125, 175), 17: (174, 128)}
    groups, colours, names = assign_teams({k: np.array(v, float) for k, v in tc.items()})
    label = {t: names[groups[t]] for t in tc}
    yellow, pink = {1, 2, 4, 5, 7, 9, 11, 15, 16}, {3, 6, 12, 13, 17}
    assert {label[t] for t in yellow} == {"Yellow"}
    assert {label[t] for t in pink} == {"Pink"}
    assert label[10] == label[14] == "Keeper" and groups[10] != groups[14]
