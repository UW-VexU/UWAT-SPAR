"""Click calibration on a synthetic livestream camera whose true homography is known."""

import numpy as np
import pytest

from spar_perception.calib.clicks import fit_clicks, homography
from spar_perception.calib.homography import image_to_field
from spar_schema import ClickCalibration, read_calibration, write_calibration

# A made-up field: corners, a centered square, and one point off the floor.
LANDMARKS = {
    "near_left": (-1.5, -1.5, 0.0),
    "near_right": (1.5, -1.5, 0.0),
    "far_right": (1.5, 1.5, 0.0),
    "far_left": (-1.5, 1.5, 0.0),
    "left": (-0.5, 0.0, 0.0),
    "right": (0.5, 0.0, 0.0),
    "near": (0.0, -0.5, 0.0),
    "far": (0.0, 0.5, 0.0),
    "post_top": (1.5, 1.5, 0.3),
    "unmeasured": "TODO",
}


def camera_field_to_image(position, target, focal_px=1400.0, size=(1920, 1080)):
    """The field-to-image homography of a pinhole camera at `position` looking at `target` (m)."""
    position, target = np.asarray(position, float), np.asarray(target, float)
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.vstack([right, down, forward])
    t = -R @ position
    K = np.array([[focal_px, 0, size[0] / 2], [0, focal_px, size[1] / 2], [0, 0, 1]])
    G = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return G / G[2, 2]


G = camera_field_to_image(position=[0.3, -4.0, 2.6], target=[0.0, 0.2, 0.0])


def click(name, noise=(0.0, 0.0)):
    x, y, _ = LANDMARKS[name]
    q = G @ [x, y, 1.0]
    return (float(q[0] / q[2] + noise[0]), float(q[1] / q[2] + noise[1]))


def calibration(names, held_out=(), **changed):
    clicks = {name: click(name) for name in names}
    clicks.update(changed)
    return ClickCalibration(
        stream_id="s1",
        scene="made_up",
        frame="frame.png",
        image_size=(1920, 1080),
        clicks=clicks,
        held_out=list(held_out),
    )


FLOOR = ["near_left", "near_right", "far_right", "far_left", "left", "right", "near", "far"]


def test_exact_clicks_recover_the_camera_and_score_held_out_ones():
    fitted = fit_clicks(calibration(FLOOR, held_out=["left", "far"]), LANDMARKS)
    assert fitted.fit.rms_px < 1e-3
    assert fitted.fit.rejected == []
    assert set(fitted.fit.error_px) == set(FLOOR)
    assert fitted.fit.held_out_rms_px(fitted.held_out) < 1e-3
    pixel = click("left")
    assert np.allclose(image_to_field(homography(fitted), [pixel]), [[-0.5, 0.0]], atol=1e-6)


def test_a_misplaced_click_is_rejected_and_the_rest_still_fit():
    wrong = click("far_right", noise=(40.0, -25.0))
    fitted = fit_clicks(calibration(FLOOR, far_right=wrong), LANDMARKS)
    assert fitted.fit.rejected == ["far_right"]
    assert fitted.fit.rms_px < 1e-3
    assert fitted.fit.error_px["far_right"] > 40


def test_small_click_noise_is_kept_not_rejected():
    rng = np.random.default_rng(3)
    noisy = {name: click(name, rng.normal(0.0, 2.0, 2)) for name in FLOOR}
    fitted = fit_clicks(calibration(FLOOR, **noisy), LANDMARKS)
    assert fitted.fit.rejected == []
    assert 0.5 < fitted.fit.rms_px < 4.0


def test_landmarks_off_the_floor_or_unknown_are_refused():
    with pytest.raises(ValueError, match="floor"):
        fit_clicks(calibration(FLOOR, post_top=(10.0, 10.0)), LANDMARKS)
    with pytest.raises(ValueError, match="floor"):
        fit_clicks(calibration(FLOOR, unmeasured=(10.0, 10.0)), LANDMARKS)
    with pytest.raises(ValueError, match="not landmarks"):
        fit_clicks(calibration(FLOOR, nowhere=(10.0, 10.0)), LANDMARKS)


def test_fewer_than_four_clicks_to_fit_is_an_error():
    with pytest.raises(ValueError, match="at least 4"):
        fit_clicks(calibration(FLOOR[:5], held_out=FLOOR[:2]), LANDMARKS)


def test_held_out_must_be_clicked():
    with pytest.raises(ValueError, match="held_out"):
        calibration(FLOOR[:4], held_out=["far"])


def test_the_file_round_trips(tmp_path):
    fitted = fit_clicks(calibration(FLOOR, held_out=["near"]), LANDMARKS)
    path = tmp_path / "calib" / "s1.yaml"
    write_calibration(fitted, path)
    assert read_calibration(path) == fitted
    assert "near_left: [" in path.read_text()  # points stay on one line


def test_click_session_places_skips_and_goes_back():
    from spar_perception.calib.clicks import ClickSession

    session = ClickSession(["a", "b", "c"], start={"c": (9.0, 9.0)})
    session.click(1, 10.04, 20.0)  # a
    session.click(3, 0.0, 0.0)  # skip b
    session.key("u")  # back to b
    session.click(1, 30.0, 40.0)  # b
    session.key("s")  # keep the earlier c
    session.click(1, 99.0, 99.0)  # past the end: ignored
    session.key("enter")
    assert session.finished
    assert session.result() == {"a": (10.0, 20.0), "b": (30.0, 40.0), "c": (9.0, 9.0)}
    session.key("u")  # back to c removes it
    assert session.result() == {"a": (10.0, 20.0), "b": (30.0, 40.0)}


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_click_window_opens_and_returns_earlier_clicks_without_a_display():
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")  # show() returns at once
    from spar_perception.calib.clicks import click_landmarks

    image = np.zeros((40, 60, 3), dtype=np.uint8)
    floor = {"a": (0.0, 0.0), "b": (1.0, 1.0)}
    assert click_landmarks(image, ["a", "b"], floor, start={"b": (5.0, 6.0)}) == {"b": (5.0, 6.0)}
    plt.close("all")
