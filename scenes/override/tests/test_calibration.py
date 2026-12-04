"""Field calibration on the five livestream screenshots in tests/fixtures/frames/.

The landmark clicks are in tests/fixtures/calib/Screenshot_<n>.yaml. Each file keeps a few clicks
out of the fit; their error is the check (docs/field_calibration.md, step 1). The grid overlay
for a file is drawn by:

    uv run spar viz overlay tests/fixtures/calib/Screenshot_1.yaml \
        tests/fixtures/frames/Screenshot_1.jpg --out /tmp/grid.png
"""

from pathlib import Path

import numpy as np
import pytest

from spar_perception.calib.clicks import fit_clicks, homography
from spar_perception.calib.homography import image_to_field
from spar_schema import load_scene, read_calibration
from spar_viz.grid import field_drawing

SCENE = load_scene(Path(__file__).parents[1])
ROOT = Path(__file__).parents[3]
CALIB = sorted((ROOT / "tests" / "fixtures" / "calib").glob("Screenshot_*.yaml"))

FIT_RMS_PX = 4.0
HELD_OUT_RMS_PX = 6.0


def test_every_screenshot_has_clicks():
    assert [path.stem for path in CALIB] == [f"Screenshot_{n}" for n in range(1, 6)]


@pytest.mark.parametrize("path", CALIB, ids=lambda p: p.stem)
def test_click_fit_is_tight_and_held_out_landmarks_agree(path):
    stored = read_calibration(path)
    assert (ROOT / "tests" / "fixtures" / "frames" / stored.frame).is_file()
    fitted = fit_clicks(stored, SCENE.landmarks)
    assert fitted.fit.rejected == []
    assert fitted.fit.rms_px < FIT_RMS_PX
    assert len(fitted.held_out) >= 2
    assert fitted.fit.held_out_rms_px(fitted.held_out) < HELD_OUT_RMS_PX
    # The file's fit is current: someone changed the clicks without running calib-fit otherwise.
    assert np.allclose(fitted.fit.H, stored.fit.H, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("path", CALIB, ids=lambda p: p.stem)
def test_the_field_center_is_under_the_midfield_goal(path):
    calibration = read_calibration(path)
    if "goal_M" not in calibration.clicks:
        pytest.skip("the Midfield Goal is hidden in this frame")
    center = image_to_field(homography(calibration), [calibration.clicks["goal_M"]])[0]
    assert np.hypot(*center) < 0.03  # meters


def test_the_screenshots_share_one_camera():
    # Screen captures of one stream, offset by a few pixels: the fields should agree closely.
    fields = []
    for path in CALIB:
        calibration = read_calibration(path)
        fields.append(image_to_field(homography(calibration), [calibration.clicks["goal_R2"]])[0])
    spread = np.ptp(np.array(fields), axis=0)
    assert np.all(spread < 0.03)


def test_junction_landmarks_sit_on_the_tape_they_name():
    landmarks = SCENE.landmarks
    corners = {name: np.array(landmarks[name][:2]) for name in landmarks}
    for a, b in [("red", "far"), ("red", "near"), ("blue", "far"), ("blue", "near")]:
        middle = (corners[f"midfield_{a}"] + corners[f"midfield_{b}"]) / 2
        assert np.allclose(corners[f"midfield_{a}_{b}"], middle, atol=1e-4)
    # The two on the Autonomous Line lie on the diagonal y = -x.
    for name in ("midfield_red_far", "midfield_blue_near"):
        assert corners[name][0] == pytest.approx(-corners[name][1])


def test_the_drawing_has_the_tile_grid_tape_and_every_element():
    drawing = field_drawing(SCENE)
    assert len(drawing.of_kind("tiles")) == 10  # 0, +-1, +-2 tiles, both ways
    assert len(drawing.of_kind("regions")) == 5  # the Midfield and four Quadrants
    assert len(drawing.of_kind("lines")) == 2  # the Autonomous Line pair
    kinds = {marker.cls for marker in drawing.markers}
    assert kinds == {"goal", "toggle", "loader"}
    assert len(drawing.markers) == 17
