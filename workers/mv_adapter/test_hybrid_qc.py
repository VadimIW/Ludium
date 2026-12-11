"""CPU tests for the image-only comparison. Run in the Ludium camera test environment."""
import numpy as np

from hybrid_qc import _base_angle, choose, lower_gap, normalize, overlap, relief, repeated_feature


def test_local_projection_beyond_the_main_wall_is_measurable():
    body = np.zeros((120, 144), dtype=bool)
    body[10:110, 30:110] = True
    assert relief(body, True) == 0
    body[52:72, 110:130] = True
    assert abs(relief(body, True) - .2) < .001
    assert abs(relief(body[:, ::-1], False) - .2) < .001
    assert relief(body, False) == 0


def test_doorway_and_handle_are_different():
    shape = np.ones((100, 100), dtype=bool)
    shape[22:, 24:76] = False
    assert lower_gap(shape) > .9
    shape[70:] = True
    assert lower_gap(shape) == 0


def test_repeated_focal_color_requires_a_matching_mark_on_the_other_face():
    mask = np.ones((96, 96), dtype=bool)
    blank = np.full((96, 96, 3), [25, 84, 95])
    marked = blank.copy()
    marked[34:69, 26:53] = [230, 160, 30]
    assert repeated_feature((marked, mask), (marked[:, ::-1], mask)) == 1
    assert repeated_feature((marked, mask), (blank, mask)) == 0
    assert repeated_feature((blank, mask), (blank, mask)) == 0


def test_tilt_and_aspect_are_preserved_by_the_screen():
    y, x = np.indices((96, 96))
    tilted = (y >= 12) & (y < 62 + x / 5)
    assert 10 < _base_angle(tilted) < 13
    assert -13 < _base_angle(tilted[:, ::-1]) < -10
    tall = np.ones((90, 20), dtype=bool)
    assert overlap(normalize(tall), normalize(tall.T)) < .2


def test_do_not_silently_prefer_a_high_score_with_a_known_defect():
    bad = {"score": .99, "review": ["missing_volume"]}
    ok = {"score": .77, "review": []}
    assert choose({"a": bad, "b": ok}) == "b"
