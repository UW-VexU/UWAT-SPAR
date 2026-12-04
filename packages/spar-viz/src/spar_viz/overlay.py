"""The field drawn back onto a stream frame through the image-to-field homography.

This is the calibration check: if the drawn walls, tile seams and tape lines sit on the real
ones, the homography is right. Images are BGR, as OpenCV reads them; drawing is in place.
"""

from collections.abc import Mapping

import cv2
import numpy as np

from spar_viz.grid import FieldDrawing, densify

# BGR. Tape on the field is white and the tiles gray, so the drawn lines avoid both.
COLORS = {
    "walls": (255, 0, 255),
    "tiles": (255, 255, 0),
    "regions": (0, 200, 0),
    "lines": (0, 200, 0),
    "marker": (0, 140, 255),
    "fit": (255, 255, 0),
    "held_out": (0, 0, 255),
    "text": (255, 255, 255),
}
THICKNESS = {"walls": 2, "tiles": 1, "regions": 2, "lines": 1}
SHIFT = 4  # fixed-point bits for subpixel drawing
FAR_PX = 8.0  # points this many image sizes off-screen are not drawn


def project(H: np.ndarray, field_points) -> tuple[np.ndarray, np.ndarray]:
    """Field points (N, 2) in meters to pixels (N, 2) through the image-to-field homography H.

    Also returns which points are in front of the camera. A homography maps points behind the
    camera too, mirrored; those must not be drawn. The field origin is taken to be in front.
    """
    G = np.linalg.inv(H)
    p = np.asarray(field_points, dtype=np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ G.T
    front = np.sign(G[2, 2]) * q[:, 2] > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = q[:, :2] / q[:, 2:3]
    return pixels, front


def draw_field(
    image: np.ndarray,
    H: np.ndarray,
    drawing: FieldDrawing,
    *,
    kinds=("tiles", "regions", "lines", "walls"),
    markers: bool = True,
    label: str | None = None,
) -> np.ndarray:
    """Draw the field's lines (and object markers with their IDs) onto image through H."""
    for kind in kinds:
        for line in drawing.of_kind(kind):
            _polyline(image, H, densify(line.points), COLORS[kind], THICKNESS[kind])
    if markers:
        for marker in drawing.markers:
            (u, v), front = (a[0] for a in project(H, [marker.xy]))
            if front and _on_canvas(image, u, v, margin=0):
                center = (round(u), round(v))
                cv2.circle(image, center, 6, COLORS["marker"], 2, cv2.LINE_AA)
                _text(image, marker.name, (center[0] + 8, center[1] - 8), COLORS["marker"])
    if label:
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(image, (0, image.shape[0] - h - 20), (w + 20, image.shape[0]), (0, 0, 0), -1)
        cv2.putText(
            image,
            label,
            (10, image.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COLORS["text"],
            1,
            cv2.LINE_AA,
        )
    return image


def draw_clicks(
    image: np.ndarray,
    H: np.ndarray,
    clicks: Mapping[str, tuple[float, float]],
    floor: Mapping[str, tuple[float, float]],
    held_out=(),
) -> np.ndarray:
    """Each clicked landmark (a cross) joined to where the fit puts it (a circle), with its error.

    Clicks used in the fit are cyan and held-out ones red; a long joining line is a bad click or
    a bad fit.
    """
    for name, (u, v) in clicks.items():
        color = COLORS["held_out" if name in held_out else "fit"]
        (pu, pv), front = (a[0] for a in project(H, [floor[name]]))
        click = (round(u), round(v))
        cv2.drawMarker(image, click, color, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        error = float("nan")
        if front and _on_canvas(image, pu, pv, margin=image.shape[1]):
            cv2.circle(image, (round(pu), round(pv)), 5, color, 1, cv2.LINE_AA)
            cv2.line(image, click, (round(pu), round(pv)), color, 1, cv2.LINE_AA)
            error = float(np.hypot(pu - u, pv - v))
        _text(image, f"{name} {error:.1f}px", (click[0] + 9, click[1] + 16), color)
    return image


def _polyline(image, H, points, color, thickness) -> None:
    pixels, front = project(H, points)
    h, w = image.shape[:2]
    keep = front & (np.abs(pixels[:, 0] - w / 2) < FAR_PX * w)
    keep &= np.abs(pixels[:, 1] - h / 2) < FAR_PX * h
    # Draw each unbroken run of drawable points.
    edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(np.int8), 0]))
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop - start < 2:
            continue
        run = np.round(pixels[start:stop] * (1 << SHIFT)).astype(np.int32)
        cv2.polylines(image, [run], False, color, thickness, cv2.LINE_AA, SHIFT)


def _on_canvas(image, u, v, *, margin) -> bool:
    h, w = image.shape[:2]
    return -margin <= u < w + margin and -margin <= v < h + margin


def _text(image, text, origin, color, scale=0.45) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, text, origin, font, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, font, scale, color, 1, cv2.LINE_AA)
