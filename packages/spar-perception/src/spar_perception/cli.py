"""`spar perception` subcommands: calib-click and calib-fit, with autolabel and run to come."""

import os
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(
    help="Auto-labeling, detector training, tracking, field calibration.", no_args_is_help=True
)

Scene = Annotated[str, typer.Option(help="Scene folder name under scenes/.")]


@app.command("calib-click")
def calib_click(
    source: Annotated[Path, typer.Argument(help="A frame image, or a video with --at.")],
    stream: Annotated[str, typer.Option(help="Stream ID, such as the YouTube video ID.")],
    scene: Scene = "override",
    at: Annotated[
        float | None, typer.Option(help="Seconds into the video to take the frame from.")
    ] = None,
    recorded_on: Annotated[
        str | None,
        typer.Option(help="Date the video was recorded (YYYY-MM-DD). Required for a video."),
    ] = None,
    landmarks: Annotated[
        str | None,
        typer.Option(help="Comma-separated landmarks to ask for, in order. Default: all floor."),
    ] = None,
    hold_out: Annotated[
        str | None, typer.Option(help="Comma-separated landmarks to leave out of the fit.")
    ] = None,
    out: Annotated[
        Path | None, typer.Option(help="Defaults to $SPAR_DATA/calib/<stream>.yaml.")
    ] = None,
) -> None:
    """Click floor landmarks on one frame, fit the homography and save it for the stream.

    If the file already exists its clicks are shown and can be redone.
    """
    from spar_perception.calib.clicks import click_landmarks, fit_clicks, scene_floor_landmarks
    from spar_schema import ClickCalibration, load_scene, read_calibration, write_calibration

    loaded = load_scene(Path("scenes") / scene)
    floor = scene_floor_landmarks(loaded.landmarks)
    names = _names(landmarks) or list(floor)
    unknown = [n for n in names if n not in floor]
    if unknown:
        raise typer.BadParameter(f"not floor landmarks of {scene}: {unknown}")
    image, frame = _frame(source, at, recorded_on)
    path = out or _data_root() / "calib" / f"{stream}.yaml"

    start = read_calibration(path).clicks if path.exists() else {}
    clicks = click_landmarks(image, names, floor, start=start, field_size=loaded.spec.field.size_m)
    calibration = ClickCalibration(
        stream_id=stream,
        scene=scene,
        frame=frame,
        image_size=(image.shape[1], image.shape[0]),
        clicks=clicks,
        held_out=[n for n in _names(hold_out) if n in clicks],
    )
    if len(calibration.fit_names) >= 4:
        calibration = fit_clicks(calibration, loaded.landmarks)
    else:
        typer.echo(f"only {len(calibration.fit_names)} landmarks to fit; saving without a fit")
    write_calibration(calibration, path)
    typer.echo(f"saved {path}")
    _report(calibration)


@app.command("calib-fit")
def calib_fit(
    calibration_file: Annotated[Path, typer.Argument(help="A click calibration file.")],
    hold_out: Annotated[
        str | None,
        typer.Option(help="Comma-separated landmarks to leave out. Default: as in the file."),
    ] = None,
) -> None:
    """Refit a click calibration (after editing it, or to hold out other landmarks) and save it."""
    from spar_perception.calib.clicks import fit_clicks
    from spar_schema import ClickCalibration, load_scene, read_calibration, write_calibration

    calibration = read_calibration(calibration_file)
    if hold_out is not None:
        data = {**calibration.model_dump(), "held_out": _names(hold_out)}
        calibration = ClickCalibration.model_validate(data)
    loaded = load_scene(Path("scenes") / calibration.scene)
    calibration = fit_clicks(calibration, loaded.landmarks)
    write_calibration(calibration, calibration_file)
    _report(calibration)


def _report(calibration) -> None:
    fit = calibration.fit
    if fit is None:
        return
    for name, error in fit.error_px.items():
        tag = (
            "held out"
            if name in calibration.held_out
            else "rejected"
            if name in fit.rejected
            else "fit"
        )
        typer.echo(f"  {name:<22} {error:6.1f} px  {tag}")
    line = f"fit rms {fit.rms_px:.1f} px over {len(calibration.fit_names) - len(fit.rejected)}"
    held = fit.held_out_rms_px(calibration.held_out)
    if held is not None:
        line += f", held-out rms {held:.1f} px over {len(calibration.held_out)}"
    typer.echo(line)


def _names(text: str | None) -> list[str]:
    return [n.strip() for n in (text or "").split(",") if n.strip()]


def _frame(source: Path, at: float | None, recorded_on: str | None):
    """The RGB frame to click on, and how to name it in the calibration file."""
    import cv2

    if at is None:
        image = cv2.imread(str(source))
        if image is None:
            raise typer.BadParameter(f"can't read an image from {source}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), source.name

    from spar_schema import CutoffPolicy, require_processable

    if recorded_on is None:
        raise typer.BadParameter("give --recorded-on for a video, for the training data cutoff")
    require_processable(recorded_on, CutoffPolicy.load("configs/eval/prereg.yaml"))
    video = cv2.VideoCapture(str(source))
    video.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
    ok, image = video.read()
    video.release()
    if not ok:
        raise typer.BadParameter(f"can't read a frame at {at} s from {source}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), f"{source.name}@{at:g}s"


def _data_root() -> Path:
    root = os.environ.get("SPAR_DATA")
    if not root:
        raise typer.BadParameter("SPAR_DATA is not set; point it at the data root, or give --out")
    return Path(root)
