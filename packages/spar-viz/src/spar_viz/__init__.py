"""spar-viz: what a person checks by eye. The field grid drawn over a stream frame through its
homography, the top-down field view of an episode, and (to come) the side-by-side QA video.

It reads scenes, calibration files and episode files only, so it draws real, rendered and
simulated episodes the same way.
"""

from spar_viz.field2d import EpisodeTracks, FieldView, RobotPose
from spar_viz.grid import FieldDrawing, Line, Marker, field_drawing
from spar_viz.overlay import draw_clicks, draw_field, project

__all__ = [
    "FieldDrawing",
    "EpisodeTracks",
    "FieldView",
    "Line",
    "Marker",
    "RobotPose",
    "draw_clicks",
    "draw_field",
    "field_drawing",
    "project",
]
