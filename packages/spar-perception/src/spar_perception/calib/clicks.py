"""Click calibration: someone clicks floor landmarks on one frame, and a homography is fit.

The fallback when the field can't be found automatically, and the hand-checked reference that the
automatic fits are tested against (docs/field_calibration.md, step 1). One file per stream, saved
as $SPAR_DATA/calib/<stream_id>.yaml (spar_schema.ClickCalibration) and reused for the whole
stream, since livestream cameras barely move.

fit_clicks() is plain math and is tested. click_landmarks() is the interactive window: matplotlib,
because it works the same on Linux, macOS and Windows, and the headless OpenCV build has no GUI.
"""

from collections.abc import Mapping, Sequence

import numpy as np

from spar_perception.calib.homography import field_to_image, fit_homography, floor_landmarks
from spar_schema import ClickCalibration, ClickFit

# Hand clicks are a few pixels off, and goal bases more than that. A click this far off the fit is
# dropped and listed.
CLICK_OUTLIER_PX = 12.0


def scene_floor_landmarks(landmarks: Mapping[str, object]) -> dict[str, tuple[float, float]]:
    """The scene's landmarks on the floor, as (x, y), skipping any still TODO."""
    return floor_landmarks({k: v for k, v in landmarks.items() if not isinstance(v, str)})


def fit_clicks(
    calibration: ClickCalibration,
    landmarks: Mapping[str, object],
    *,
    outlier_px: float = CLICK_OUTLIER_PX,
) -> ClickCalibration:
    """Fit the homography to the clicks, leaving out the held-out ones, and score every click.

    The fit is least squares over the clicks. To find a bad click, each one is left out in turn
    and the rest refit; the click whose removal leaves the best fit is the suspect, and it is
    dropped (listed in `fit.rejected`) if it is more than outlier_px from that fit. Repeat until
    none is. Judging by the fit without the click matters: a bad corner click pulls a least
    squares fit toward itself, hiding its own error and making the opposite corner look wrong.
    This beats RANSAC here: with a dozen clicks bunched in the middle of the field, RANSAC's
    four-point samples extrapolate badly to the edges and it throws away good clicks there.

    landmarks is the scene's landmark table (Scene.landmarks). Returns a copy of calibration with
    `fit` filled in. Raises ValueError if a click names a landmark that isn't on the floor, or
    fewer than 4 clicks are left for the fit.
    """
    floor = scene_floor_landmarks(landmarks)
    unknown = [name for name in calibration.clicks if name not in landmarks]
    if unknown:
        raise ValueError(f"not landmarks of scene {calibration.scene!r}: {unknown}")
    off_floor = [name for name in calibration.clicks if name not in floor]
    if off_floor:
        raise ValueError(f"only floor landmarks (z = 0) can be fit, not {off_floor}")

    names = list(calibration.fit_names)
    rejected: list[str] = []
    # With 5 clicks, leaving any one out fits the other 4 exactly, so nothing can be told apart.
    while len(names) > 5:
        others_rms, off_px = _leave_one_out(
            [calibration.clicks[n] for n in names], [floor[n] for n in names]
        )
        suspect = int(np.argmin(others_rms))  # the one whose removal leaves the best fit
        if off_px[suspect] <= outlier_px:
            break
        rejected.append(names.pop(suspect))
    fit = fit_homography(
        [calibration.clicks[n] for n in names], [floor[n] for n in names], ransac_px=None
    )
    clicked = list(calibration.clicks)
    projected = field_to_image(fit.H, [floor[n] for n in clicked])
    pixels = np.array([calibration.clicks[n] for n in clicked])
    errors = np.linalg.norm(projected - pixels, axis=1)
    result = ClickFit(
        H=[float(v) for v in fit.H.ravel()],
        rms_px=fit.rms_px,
        error_px={name: round(float(e), 2) for name, e in zip(clicked, errors, strict=True)},
        rejected=rejected,
    )
    return calibration.model_copy(update={"fit": result})


def _leave_one_out(pixels, field_points) -> tuple[np.ndarray, np.ndarray]:
    """For each point, fit all the others: their rms, and this point's distance from that fit."""
    pixels = np.asarray(pixels, dtype=np.float64)
    field_points = np.asarray(field_points, dtype=np.float64)
    others_rms, off_px = np.empty(len(pixels)), np.empty(len(pixels))
    for i in range(len(pixels)):
        others = np.arange(len(pixels)) != i
        fit = fit_homography(pixels[others], field_points[others], ransac_px=None)
        others_rms[i] = fit.rms_px
        off_px[i] = np.linalg.norm(field_to_image(fit.H, field_points[i : i + 1])[0] - pixels[i])
    return others_rms, off_px


def homography(calibration: ClickCalibration) -> np.ndarray:
    """The fitted image-to-field homography as a 3x3 array."""
    if calibration.fit is None:
        raise ValueError(f"calibration for {calibration.stream_id!r} has not been fit yet")
    return np.asarray(calibration.fit.H, dtype=np.float64).reshape(3, 3)


def click_landmarks(
    image: np.ndarray,
    names: Sequence[str],
    floor: Mapping[str, tuple[float, float]],
    *,
    start: Mapping[str, tuple[float, float]] | None = None,
    field_size: tuple[float, float] | None = None,
) -> dict[str, tuple[float, float]]:
    """Open a window and ask for each landmark in `names` in turn. Returns name -> pixel (u, v).

    image is RGB. floor gives each landmark's field position, for the small map that shows which
    one is wanted. start holds earlier clicks, which are shown and can be redone.

    Keys: left click places the point, right click or s skips it, u or backspace goes back one,
    enter or q finishes. Clicks are ignored while the toolbar's zoom or pan tool is on, so zoom in
    for precise clicks and turn the tool off again before clicking.
    """
    import matplotlib.pyplot as plt

    # matplotlib binds s (save), q (quit) and backspace (back) by default; this tool uses them.
    keys = {"keymap.save": [], "keymap.quit": [], "keymap.back": ["left"]}
    with plt.rc_context(keys):
        return _click_window(plt, image, names, floor, dict(start or {}), field_size)


class ClickSession:
    """What the click window does with each click and key, apart from drawing it."""

    def __init__(self, names: Sequence[str], start: Mapping[str, tuple[float, float]]) -> None:
        self.names = list(names)
        self.clicks = dict(start)
        self.i = 0  # the landmark being asked for
        self.finished = False

    @property
    def current(self) -> str | None:
        return self.names[self.i] if self.i < len(self.names) else None

    def click(self, button: int, x: float, y: float) -> None:
        """Left (1) places the current landmark, right (3) skips it; both move to the next."""
        if self.current is None:
            return
        if button == 1:
            self.clicks[self.current] = (round(float(x), 1), round(float(y), 1))
        self.i += 1

    def key(self, key: str) -> None:
        if key in ("u", "backspace") and self.i > 0:
            self.i -= 1
            self.clicks.pop(self.names[self.i], None)
        elif key == "s" and self.current is not None:
            self.i += 1
        elif key in ("enter", "q"):
            self.finished = True

    def result(self) -> dict[str, tuple[float, float]]:
        return {n: self.clicks[n] for n in self.names if n in self.clicks}


def _click_window(plt, image, names, floor, start, field_size) -> dict[str, tuple[float, float]]:
    session = ClickSession(names, start)
    fig, (ax, ax_map) = plt.subplots(
        1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [4, 1]}, layout="constrained"
    )
    ax.imshow(image)
    ax.set_axis_off()
    marks = ax.plot([], [], "+", color="#00e5ff", markersize=14, markeredgewidth=1.5)[0]
    labels: list = []

    half = (max(abs(p[0]) for p in floor.values()), max(abs(p[1]) for p in floor.values()))
    if field_size is not None:
        half = (field_size[0] / 2, field_size[1] / 2)
    ax_map.add_patch(
        plt.Rectangle((-half[0], -half[1]), 2 * half[0], 2 * half[1], fill=False, color="#455a64")
    )
    xy = np.array([floor[n] for n in names])
    ax_map.plot(xy[:, 0], xy[:, 1], "o", color="#b0bec5", markersize=5)
    current = ax_map.plot([], [], "o", color="#d32f2f", markersize=10)[0]
    ax_map.set_aspect("equal")
    ax_map.set_xlim(-half[0] * 1.1, half[0] * 1.1)
    ax_map.set_ylim(-half[1] * 1.25, half[1] * 1.1)
    ax_map.text(0, -half[1] * 1.15, "near side (y < 0)", ha="center", fontsize=8)
    ax_map.set_xticks([])
    ax_map.set_yticks([])

    def redraw() -> None:
        for label in labels:
            label.remove()
        labels.clear()
        done = session.result()
        marks.set_data([p[0] for p in done.values()], [p[1] for p in done.values()])
        for name, point in done.items():
            labels.append(
                ax.annotate(
                    name,
                    point,
                    xytext=(6, -6),
                    textcoords="offset points",
                    color="#00e5ff",
                    fontsize=8,
                )
            )
        name = session.current
        if name is not None:
            current.set_data([floor[name][0]], [floor[name][1]])
            again = " (clicked; click again to move)" if name in session.clicks else ""
            ax.set_title(
                f"{session.i + 1}/{len(names)}: click {name}{again}\n"
                "right click or s: skip   u: back   enter or q: finish",
                fontsize=10,
            )
        else:
            current.set_data([], [])
            ax.set_title("All landmarks asked. u: back   enter or q: finish", fontsize=10)
        fig.canvas.draw_idle()

    def on_click(event) -> None:
        toolbar = fig.canvas.toolbar
        if event.inaxes is not ax or (toolbar is not None and toolbar.mode):
            return  # outside the frame, or zooming or panning
        session.click(event.button, event.xdata, event.ydata)
        redraw()

    def on_key(event) -> None:
        session.key(event.key)
        if session.finished:
            plt.close(fig)
        else:
            redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()
    return session.result()
