"""The top-down field view: the field from the scene, and robots from an episode's tracks.

Robots are circles with a heading line, a short trail, and their agent ID and team number,
colored by alliance (the scene's first alliance red, the second blue). Object instances are
colored by kind: a kind that names an alliance gets that alliance's color.

    view = FieldView(scene)
    for t, image in view.episode_frames(EpisodeReader(path), fps=10):
        ...
"""

from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from spar_schema import EpisodeReader, Scene
from spar_viz.grid import densify, field_drawing

ALLIANCE_COLORS = [(40, 40, 210), (200, 100, 20), (30, 150, 30), (20, 140, 200)]  # BGR
FLOOR = (118, 118, 118)
TILE = (100, 100, 100)
TAPE = (235, 235, 235)
WALL = (40, 40, 40)
NEUTRAL = (35, 35, 35)
DEFAULT_ROBOT_RADIUS_M = 0.2


@dataclass(frozen=True)
class RobotPose:
    agent_id: str
    alliance: str
    x: float
    y: float
    heading: float  # radians, counterclockwise from +x
    team: str | None = None


class FieldView:
    def __init__(
        self,
        scene: Scene,
        *,
        px_per_m: float = 160.0,
        margin_px: int = 36,
        robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
    ) -> None:
        self.scene = scene
        self.drawing = field_drawing(scene)
        self.scale = px_per_m
        self.margin = margin_px
        self.robot_radius_m = robot_radius_m
        self.half = (self.drawing.size_m[0] / 2, self.drawing.size_m[1] / 2)
        # Extra room on the right for the labels of things on the right wall.
        self.width = round(2 * self.half[0] * px_per_m) + 2 * margin_px + 70
        self.height = round(2 * self.half[1] * px_per_m) + 2 * margin_px + 28  # title line
        self.alliance_color = {
            name: ALLIANCE_COLORS[i % len(ALLIANCE_COLORS)]
            for i, name in enumerate(scene.alliances)
        }
        self.base = self._draw_base()

    def to_px(self, xy) -> np.ndarray:
        """Field points (N, 2) in meters to view pixels (N, 2), with +y (far side) up."""
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        u = self.margin + (p[:, 0] + self.half[0]) * self.scale
        v = self.margin + 28 + (self.half[1] - p[:, 1]) * self.scale
        return np.c_[u, v]

    def frame(
        self,
        robots: list[RobotPose],
        *,
        trails: dict[str, np.ndarray] | None = None,
        title: str | None = None,
    ) -> np.ndarray:
        """One view: the field, each robot's trail (agent ID -> (N, 2) meters) and the robots."""
        image = self.base.copy()
        alliance = {robot.agent_id: robot.alliance for robot in robots}
        for agent, path in (trails or {}).items():
            if len(path) >= 2:
                color = self._color(alliance.get(agent))
                points = np.round(self.to_px(path) * 16).astype(np.int32)
                cv2.polylines(image, [points], False, color, 2, cv2.LINE_AA, 4)
        radius = self.robot_radius_m * self.scale
        for robot in robots:
            color = self._color(robot.alliance)
            (u, v) = self.to_px([(robot.x, robot.y)])[0]
            center = (round(u), round(v))
            cv2.circle(image, center, round(radius), color, -1, cv2.LINE_AA)
            cv2.circle(image, center, round(radius), (255, 255, 255), 1, cv2.LINE_AA)
            tip = (
                round(u + radius * np.cos(robot.heading)),
                round(v - radius * np.sin(robot.heading)),
            )
            cv2.line(image, center, tip, (255, 255, 255), 2, cv2.LINE_AA)
            label = robot.agent_id if robot.team is None else f"{robot.agent_id} {robot.team}"
            _text(image, label, (center[0] + round(radius) + 3, center[1] + 4), (255, 255, 255))
        if title:
            _text(image, title, (self.margin, 24), (30, 30, 30), scale=0.6, outline=False)
        return image

    def episode_frames(
        self, episode: EpisodeReader, *, fps: float = 10.0, trail_s: float = 3.0
    ) -> Iterator[tuple[float, np.ndarray]]:
        """(t, view) every 1/fps seconds over the episode's tracks."""
        tracks = EpisodeTracks(episode)
        if tracks.empty:
            return
        for t in np.arange(tracks.t0, tracks.t1 + 1e-9, 1.0 / fps):
            yield float(t), self.episode_frame(tracks, float(t), trail_s=trail_s)

    def episode_frame(self, tracks, t: float, *, trail_s: float = 3.0) -> np.ndarray:
        """The view at time t. tracks is an EpisodeReader, or the EpisodeTracks made from one."""
        if isinstance(tracks, EpisodeReader):
            tracks = EpisodeTracks(tracks)
        robots, trails = tracks.at(t, trail_s)
        return self.frame(robots, trails=trails, title=f"{tracks.title}  t = {t:5.1f} s")

    def _color(self, alliance: str | None) -> tuple[int, int, int]:
        return self.alliance_color.get(alliance, (160, 160, 160))

    def _draw_base(self) -> np.ndarray:
        image = np.full((self.height, self.width, 3), 245, dtype=np.uint8)
        corners = self.to_px([(-self.half[0], -self.half[1]), (self.half[0], self.half[1])])
        (u0, v1), (u1, v0) = np.round(corners).astype(int)
        cv2.rectangle(image, (u0, v0), (u1, v1), FLOOR, -1)
        style = {"tiles": (TILE, 1), "regions": (TAPE, 2), "lines": (TAPE, 1), "walls": (WALL, 3)}
        for kind, (color, thickness) in style.items():
            for line in self.drawing.of_kind(kind):
                points = np.round(self.to_px(densify(line.points)) * 16).astype(np.int32)
                cv2.polylines(image, [points], False, color, thickness, cv2.LINE_AA, 4)
        for marker in self.drawing.markers:
            u, v = np.round(self.to_px([marker.xy])[0]).astype(int)
            color = next(
                (c for a, c in self.alliance_color.items() if marker.kind and a in marker.kind),
                NEUTRAL,
            )
            cv2.circle(image, (u, v), 9, color, -1, cv2.LINE_AA)
            cv2.circle(image, (u, v), 9, (230, 230, 230), 1, cv2.LINE_AA)
            _text(image, marker.name, (u + 11, v - 7), (20, 20, 20), scale=0.38, outline=False)
        return image


class EpisodeTracks:
    """An episode's tracks, per agent and sorted by time, for sampling at any t."""

    def __init__(self, episode: EpisodeReader) -> None:
        meta = episode.meta
        self.title = meta.match_name or meta.episode_id
        table = episode.tracks
        self.empty = table is None or table.num_rows == 0
        self.agents: dict[str, dict[str, np.ndarray]] = {}
        self.roster = meta.roster
        if self.empty:
            return
        columns = {name: table.column(name).to_numpy() for name in ("t", "x", "y", "heading")}
        agent_ids = table.column("agent_id").to_pylist()
        for agent in dict.fromkeys(agent_ids):
            rows = np.array([a == agent for a in agent_ids])
            order = np.argsort(columns["t"][rows])
            track = {k: v[rows][order].astype(np.float64) for k, v in columns.items()}
            track["heading"] = np.unwrap(track["heading"])
            self.agents[agent] = track
        self.t0 = min(float(track["t"][0]) for track in self.agents.values())
        self.t1 = max(float(track["t"][-1]) for track in self.agents.values())

    def at(self, t: float, trail_s: float) -> tuple[list[RobotPose], dict[str, np.ndarray]]:
        robots, trails = [], {}
        for agent, track in self.agents.items():
            times = track["t"]
            if not times[0] <= t <= times[-1]:
                continue  # not tracked at this time
            entry = self.roster.get(agent)
            robots.append(
                RobotPose(
                    agent_id=agent,
                    alliance=entry.alliance if entry else "",
                    x=float(np.interp(t, times, track["x"])),
                    y=float(np.interp(t, times, track["y"])),
                    heading=float(np.interp(t, times, track["heading"])),
                    team=entry.team if entry else None,
                )
            )
            recent = (times >= t - trail_s) & (times <= t)
            trail = np.c_[track["x"][recent], track["y"][recent]]
            trails[agent] = np.vstack([trail, [robots[-1].x, robots[-1].y]])
        return robots, trails


def _text(image, text, origin, color, scale=0.45, outline=True) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    if outline:
        cv2.putText(image, text, origin, font, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, font, scale, color, 1, cv2.LINE_AA)
