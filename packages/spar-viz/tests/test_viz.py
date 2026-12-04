"""The field drawing from a scene, the grid projected through a known camera, and the 2D view."""

from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pytest
from typer.testing import CliRunner

from spar_schema import (
    TRACKS_SCHEMA,
    ClickCalibration,
    ClickFit,
    EpisodeKind,
    EpisodeMeta,
    EpisodeReader,
    EpisodeWriter,
    RosterEntry,
    load_scene,
    write_calibration,
)
from spar_viz.cli import app
from spar_viz.field2d import FieldView
from spar_viz.grid import field_drawing
from spar_viz.overlay import draw_field, project

TOY_SCENE = Path(__file__).parents[2] / "spar-schema" / "tests" / "fixtures" / "toy_scene"
SCENE = load_scene(TOY_SCENE, strict=True)


def camera_field_to_image(position, target, focal_px=900.0, size=(1280, 720)):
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


G = camera_field_to_image(position=[0.0, -2.6, 1.6], target=[0.0, 0.1, 0.0])
H = np.linalg.inv(G)
H /= H[2, 2]


def test_drawing_has_walls_regions_and_markers_but_no_tiles_without_tile_size():
    drawing = field_drawing(SCENE)
    assert drawing.size_m == (2.0, 2.0)
    assert len(drawing.of_kind("walls")) == 1
    assert drawing.of_kind("tiles") == []
    assert len(drawing.of_kind("regions")) == 1  # the toy scene's one zone, closed
    assert np.allclose(drawing.of_kind("regions")[0].points[[0, -1]], [[-0.5, -0.5]] * 2)
    assert {m.name for m in drawing.markers} == {"red", "blue"}


def test_tile_seams_and_paired_lines_come_from_the_scene():
    spec = SCENE.spec.model_copy(deep=True)
    spec.field.tile_m = 0.6
    spec.field.regions["start"] = {"line": [[-1.0, 1.0], [1.0, -1.0]], "gap_m": 0.1}
    drawing = field_drawing(type(SCENE)(**{**SCENE.__dict__, "spec": spec}))
    tiles = drawing.of_kind("tiles")
    vertical = [line.points[0, 0] for line in tiles if line.points[0, 0] == line.points[1, 0]]
    assert np.allclose(sorted(vertical), [-0.6, 0.0, 0.6])  # inside the walls at +-1 m
    assert len(tiles) == 6
    pair = drawing.of_kind("lines")
    assert len(pair) == 2
    gap = abs(np.dot(pair[1].points[0] - pair[0].points[0], [1, 1] / np.sqrt(2)))
    assert gap == pytest.approx(0.1)


def test_projection_matches_the_camera_and_marks_points_behind_it():
    pixels, front = project(H, [[0.0, 0.0], [1.0, 1.0], [0.0, -5.0]])
    q = np.c_[[[0.0, 0.0], [1.0, 1.0]], np.ones(2)] @ G.T
    assert np.allclose(pixels[:2], q[:, :2] / q[:, 2:3])
    assert front.tolist() == [True, True, False]  # 5 m toward the audience is behind the camera


def test_the_drawn_walls_land_where_the_camera_sees_them():
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    draw_field(image, H, field_drawing(SCENE), kinds=("walls",), markers=False)
    pixels, _ = project(H, [[-1.0, 1.0], [1.0, 1.0], [0.0, 1.0]])
    for u, v in pixels:
        assert image[round(v) - 2 : round(v) + 3, round(u) - 2 : round(u) + 3].any()
    assert not image[5:40, 5:40].any()  # above the far wall stays empty


def write_episode(root: Path) -> Path:
    rows = []
    for step in range(31):
        t = step / 10
        rows.append({"t": t, "agent_id": "red_1", "x": -0.5 + 0.2 * t, "y": 0.0, "heading": 0.0})
        rows.append({"t": t, "agent_id": "blue_1", "x": 0.5, "y": 0.5, "heading": np.pi / 2})
    for row in rows:
        row["provenance"] = "simulated"
    table = pa.table(
        {name: [row.get(name) for row in rows] for name in TRACKS_SCHEMA.names},
        schema=TRACKS_SCHEMA,
    )
    meta = EpisodeMeta(
        episode_id="toy_1",
        kind=EpisodeKind.SIMULATED,
        scene="toy",
        rules_version="v1",
        program="solo",
        roster={
            "red_1": RosterEntry(alliance="red", team="1A"),
            "blue_1": RosterEntry(alliance="blue"),
        },
    )
    path = root / "toy_1"
    with EpisodeWriter(path, SCENE, meta) as writer:
        writer.write_tracks(table)
    return path


def test_field_view_puts_robots_where_their_tracks_say(tmp_path):
    view = FieldView(SCENE, px_per_m=100)
    image = view.episode_frame(EpisodeReader(write_episode(tmp_path)), 2.0)
    assert image.shape == (view.height, view.width, 3)
    red = np.round(view.to_px([(-0.1, 0.0)])[0]).astype(int)  # red_1 at t = 2: x = -0.5 + 0.4
    blue = np.round(view.to_px([(0.5, 0.5)])[0]).astype(int)
    # Sample beside the center, clear of the white heading line.
    b, g, r = image[red[1] + 8, red[0]].astype(int)
    assert r > 150 and b < 100
    b, g, r = image[blue[1], blue[0] + 8].astype(int)
    assert b > 150 and r < 100


def test_field_command_writes_a_frame_and_a_video(tmp_path):
    episode = write_episode(tmp_path)
    runner = CliRunner()
    png = tmp_path / "end.png"
    result = runner.invoke(
        app, ["field", str(episode), "--out", str(png), "--scene", str(TOY_SCENE)]
    )
    assert result.exit_code == 0, result.output
    assert cv2.imread(str(png)) is not None
    mp4 = tmp_path / "all.mp4"
    args = ["field", str(episode), "--out", str(mp4), "--fps", "5", "--scene", str(TOY_SCENE)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "16 frames" in result.output  # 0 to 3 s at 5 fps
    video = cv2.VideoCapture(str(mp4))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == 16


def test_overlay_draws_grid_and_clicks(tmp_path, monkeypatch):
    scenes = tmp_path / "scenes"
    scenes.mkdir()
    (scenes / "toy").symlink_to(TOY_SCENE, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    frame = tmp_path / "frame.png"
    cv2.imwrite(str(frame), np.zeros((720, 1280, 3), dtype=np.uint8))
    q = np.array([0.0, 0.0, 1.0]) @ G.T
    calibration = ClickCalibration(
        stream_id="s",
        scene="toy",
        frame="frame.png",
        image_size=(1280, 720),
        clicks={"center": (float(q[0] / q[2]), float(q[1] / q[2]))},
        fit=ClickFit(H=H.ravel().tolist(), rms_px=0.0),
    )
    write_calibration(calibration, tmp_path / "s.yaml")
    out = tmp_path / "grid.png"
    result = CliRunner().invoke(app, ["overlay", "s.yaml", str(frame), "--out", str(out)])
    assert result.exit_code == 0, result.output
    drawn = cv2.imread(str(out))
    assert drawn.any()
    u, v = np.round(q[:2] / q[2]).astype(int)
    assert drawn[v - 3 : v + 4, u - 3 : u + 4].any()  # the click's cross
