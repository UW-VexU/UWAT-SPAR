"""The field's lines and markers in the field frame (meters), read from a scene.

Both views draw from this: overlay.py projects it onto a stream frame through the homography, and
field2d.py draws it top-down. Everything comes from scene.yaml, so no game is named here:

- walls: the field outline, field.size_m, centered on the origin
- tiles: tile seams on multiples of field.tile_m from the center, if the scene gives it
- regions: the edges of every polygon in field.regions, which are tape lines or follow them
- lines: field.regions entries with a `line` (two points) and an optional `gap_m`, drawn as a
  pair of lines gap_m apart when it is given
- markers: every object instance with an xy (Goals, Toggles, ...), labeled by its ID
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from spar_schema import Scene

LineKind = Literal["walls", "tiles", "regions", "lines"]


@dataclass(frozen=True)
class Line:
    kind: LineKind
    points: np.ndarray  # (N, 2) polyline in meters


@dataclass(frozen=True)
class Marker:
    name: str  # instance ID, for example a Goal's
    cls: str  # object class
    xy: tuple[float, float]
    kind: str | None = None  # the instance's `kind`, if it has one


@dataclass(frozen=True)
class FieldDrawing:
    size_m: tuple[float, float]
    lines: list[Line]
    markers: list[Marker]

    def of_kind(self, kind: LineKind) -> list[Line]:
        return [line for line in self.lines if line.kind == kind]


def field_drawing(scene: Scene) -> FieldDrawing:
    field = scene.spec.field
    hx, hy = field.size_m[0] / 2, field.size_m[1] / 2
    lines = [Line("walls", np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]]))]

    if field.tile_m:
        for x in _seams(hx, field.tile_m):
            lines.append(Line("tiles", np.array([[x, -hy], [x, hy]])))
        for y in _seams(hy, field.tile_m):
            lines.append(Line("tiles", np.array([[-hx, y], [hx, y]])))

    for polygon in scene.regions.values():
        points = np.asarray(polygon, dtype=np.float64)
        lines.append(Line("regions", np.vstack([points, points[:1]])))

    for value in _line_regions(field.regions):
        a, b = np.asarray(value["line"], dtype=np.float64)
        gap = float(value.get("gap_m") or 0.0)
        if gap:
            normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
            for side in (-0.5, 0.5):
                lines.append(Line("lines", np.array([a, b]) + side * gap * normal))
        else:
            lines.append(Line("lines", np.array([a, b])))

    markers = []
    for cls, spec in scene.spec.objects.items():
        for name, instance in (spec.get("instances") or {}).items():
            if isinstance(instance, dict) and "xy" in instance:
                xy = (float(instance["xy"][0]), float(instance["xy"][1]))
                markers.append(Marker(name, cls, xy, instance.get("kind")))
    return FieldDrawing(size_m=(2 * hx, 2 * hy), lines=lines, markers=markers)


def densify(points: np.ndarray, step_m: float = 0.05) -> np.ndarray:
    """The polyline with extra points every step_m, so it stays a curve if the view bends it."""
    out = [points[:1]]
    for a, b in zip(points[:-1], points[1:], strict=True):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.vstack(out)


def _seams(half: float, tile: float) -> list[float]:
    """Seam positions strictly inside the walls: 0, ±tile, ±2 tile, ..."""
    k = int(np.floor(half / tile - 1e-9))
    return [i * tile for i in range(-k, k + 1)]


def _line_regions(regions: dict) -> list[dict]:
    found = []
    for value in regions.values():
        if isinstance(value, dict) and "line" in value:
            found.append(value)
        elif isinstance(value, dict):
            found += [v for v in value.values() if isinstance(v, dict) and "line" in v]
    return found
