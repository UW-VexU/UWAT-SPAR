"""Click calibration files: floor landmarks someone clicked on one frame of a stream.

Saved as $SPAR_DATA/calib/<stream_id>.yaml by `spar perception calib-click`, and reused for the
whole stream, since livestream cameras barely move. spar-perception fits the homography and writes
it back into the file; spar-viz reads the file to draw the field grid over the frame.

    stream_id: dQw4w9WgXcQ
    scene: override
    frame: Screenshot_1.jpg          # the image clicked, or "<video>@<seconds>s"
    image_size: [1895, 946]          # width, height in pixels
    clicks:                          # landmark name (landmarks.yaml) -> pixel (u, v)
      corner_red_far: [497.0, 300.5]
      ...
    held_out: [goal_B1]              # clicked but left out of the fit, to check it
    fit:                             # written by the fit, absent until then
      H: [...]                       # image-to-field homography, 9 numbers, row major
      rms_px: 1.8                    # over the fit's inliers
      error_px: {corner_red_far: 1.2, goal_B1: 3.4, ...}   # every click, held out included
      rejected: []                   # landmarks RANSAC dropped from the fit
"""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from spar_schema.version import SCHEMA_VERSION, check_compatible


class ClickFit(BaseModel):
    """The homography fitted from a ClickCalibration's clicks, and how well it fits them."""

    model_config = ConfigDict(extra="allow")

    H: list[float] = Field(min_length=9, max_length=9)  # image to field, row major
    rms_px: float
    error_px: dict[str, float] = {}  # reprojection error per clicked landmark
    rejected: list[str] = []  # dropped by RANSAC

    def held_out_rms_px(self, held_out: list[str]) -> float | None:
        """Root mean square error over the held-out landmarks, or None if there are none."""
        errors = [self.error_px[name] for name in held_out if name in self.error_px]
        if not errors:
            return None
        return (sum(e * e for e in errors) / len(errors)) ** 0.5


class ClickCalibration(BaseModel):
    """$SPAR_DATA/calib/<stream_id>.yaml."""

    # Unknown keys are kept, so files from a newer minor schema version still load.
    model_config = ConfigDict(extra="allow")

    schema_version: str = SCHEMA_VERSION
    stream_id: str
    scene: str
    frame: str
    image_size: tuple[int, int]  # width, height
    clicks: dict[str, tuple[float, float]] = {}
    held_out: list[str] = []
    fit: ClickFit | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        check_compatible(self.schema_version)
        missing = [name for name in self.held_out if name not in self.clicks]
        if missing:
            raise ValueError(f"held_out names landmarks that were not clicked: {missing}")
        return self

    @property
    def fit_names(self) -> list[str]:
        """The clicked landmarks that go into the fit: all but the held-out ones."""
        return [name for name in self.clicks if name not in self.held_out]


def read_calibration(path: str | Path) -> ClickCalibration:
    with open(path, encoding="utf-8") as f:
        return ClickCalibration.model_validate(yaml.safe_load(f))


def write_calibration(calibration: ClickCalibration, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = calibration.model_dump(mode="json", exclude_none=True)
    text = yaml.dump(data, Dumper=_Dumper, sort_keys=False, width=100)
    path.write_text(text, encoding="utf-8")


class _Dumper(yaml.SafeDumper):
    """Writes lists of numbers on one line, like [491.0, 283.0], so points stay readable."""


def _represent_list(dumper: yaml.SafeDumper, value: list) -> yaml.Node:
    flow = all(isinstance(v, int | float) for v in value)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", value, flow_style=flow)


_Dumper.add_representer(list, _represent_list)
