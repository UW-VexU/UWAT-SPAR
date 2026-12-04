"""`spar viz` subcommands: overlay (the grid over a calibrated frame) and field (the 2D view)."""

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(help="QA drawings: field grid overlay, 2D field view.", no_args_is_help=True)

INCH_M = 0.0254


@app.command()
def overlay(
    calibration_file: Annotated[Path, typer.Argument(help="A click calibration file.")],
    image: Annotated[Path, typer.Argument(help="The frame it was clicked on, or another one.")],
    out: Annotated[Path | None, typer.Option(help="Defaults to <image>.grid.png.")] = None,
    clicks: Annotated[bool, typer.Option(help="Also draw the clicks and their errors.")] = True,
) -> None:
    """Draw the field's walls, tile seams, tape and object markers over a frame."""
    import cv2

    from spar_schema import load_scene, read_calibration
    from spar_viz.grid import field_drawing
    from spar_viz.overlay import draw_clicks, draw_field

    calibration = read_calibration(calibration_file)
    if calibration.fit is None:
        raise typer.BadParameter(f"{calibration_file} has no fit; run spar perception calib-fit")
    scene = load_scene(Path("scenes") / calibration.scene)
    frame = cv2.imread(str(image))
    if frame is None:
        raise typer.BadParameter(f"can't read an image from {image}")
    if (frame.shape[1], frame.shape[0]) != tuple(calibration.image_size):
        typer.echo(f"warning: {image} is not the size the clicks were made on", err=True)

    import numpy as np

    H = np.asarray(calibration.fit.H, dtype=np.float64).reshape(3, 3)
    label = f"{calibration.stream_id}  fit rms {calibration.fit.rms_px:.1f} px"
    held = calibration.fit.held_out_rms_px(calibration.held_out)
    if held is not None:
        label += f"  held-out rms {held:.1f} px"
    draw_field(frame, H, field_drawing(scene), label=label)
    if clicks:
        floor = {k: (v[0], v[1]) for k, v in scene.landmarks.items() if not isinstance(v, str)}
        draw_clicks(frame, H, calibration.clicks, floor, held_out=calibration.held_out)
    path = out or image.with_suffix(".grid.png")
    cv2.imwrite(str(path), frame)
    typer.echo(f"wrote {path}")


@app.command()
def field(
    episode: Annotated[Path, typer.Argument(help="An episode folder.")],
    out: Annotated[
        Path, typer.Option(help="A .png for one moment, or a .mp4 for the whole episode.")
    ],
    at: Annotated[float | None, typer.Option(help="Seconds; for a .png. Default: the end.")] = None,
    fps: Annotated[float, typer.Option(help="Frames per second, for a .mp4.")] = 10.0,
    trail: Annotated[float, typer.Option(help="Seconds of trail behind each robot.")] = 3.0,
    scene: Annotated[
        Path | None, typer.Option(help="The scene folder. Defaults to scenes/<episode's scene>.")
    ] = None,
) -> None:
    """The top-down field view of an episode's robot tracks."""
    import cv2

    from spar_schema import EpisodeReader, load_scene
    from spar_viz.field2d import DEFAULT_ROBOT_RADIUS_M, EpisodeTracks, FieldView

    reader = EpisodeReader(episode)
    meta = reader.meta
    loaded = load_scene(scene or Path("scenes") / meta.scene, rules_version=meta.rules_version)
    sizes = (
        loaded.programs[meta.program].robot_sizes_in if meta.program in loaded.programs else None
    )
    radius = max(sizes) * INCH_M / 2 if sizes else DEFAULT_ROBOT_RADIUS_M
    view = FieldView(loaded, robot_radius_m=radius)
    tracks = EpisodeTracks(reader)
    if tracks.empty:
        raise typer.BadParameter(f"{episode} has no tracks")

    if out.suffix.lower() == ".mp4":
        writer = cv2.VideoWriter(
            str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (view.width, view.height)
        )
        count = 0
        for _, image in view.episode_frames(reader, fps=fps, trail_s=trail):
            writer.write(image)
            count += 1
        writer.release()
        typer.echo(f"wrote {out} ({count} frames)")
    else:
        t = tracks.t1 if at is None else at
        cv2.imwrite(str(out), view.episode_frame(tracks, t, trail_s=trail))
        typer.echo(f"wrote {out}")
