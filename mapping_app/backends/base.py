from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Protocol

import cv2
import numpy as np


@dataclass
class MappingState:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    heading: float = 0.0
    frame_index: int = 0
    tracked_points: int = 0
    fps: float = 0.0
    last_motion: tuple[float, float] = (0.0, 0.0)
    trajectory: list[tuple[float, float]] = field(default_factory=lambda: [(0.0, 0.0)])
    backend: str = "unknown"
    mode: str = "unknown"
    quality: str = "unknown"
    status: str = ""
    warning: str = ""
    metric_scale: bool = False
    pose_source: str = ""


@dataclass(frozen=True)
class BackendAvailability:
    name: str
    available: bool
    reason: str = ""


class MappingBackend(Protocol):
    name: str
    precision_label: str

    def update(self, frame: np.ndarray, telemetry: Any | None = None) -> tuple[np.ndarray, np.ndarray, MappingState]:
        ...

    def render_map(self) -> np.ndarray:
        ...

    def reset(self) -> None:
        ...

    def close(self) -> None:
        ...

    def availability(self) -> BackendAvailability:
        ...


class FpsMeter:
    def __init__(self) -> None:
        self.last_time = time.perf_counter()
        self.value = 0.0

    def reset(self) -> None:
        self.last_time = time.perf_counter()
        self.value = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        dt = max(1e-6, now - self.last_time)
        instant = 1.0 / dt
        self.value = instant if self.value <= 0 else self.value * 0.85 + instant * 0.15
        self.last_time = now
        return self.value


def append_trajectory(state: MappingState, *, min_step: float = 0.003, limit: int = 5000) -> None:
    if not state.trajectory:
        state.trajectory.append((state.x, state.y))
        return
    last_x, last_y = state.trajectory[-1]
    if math.hypot(state.x - last_x, state.y - last_y) >= min_step:
        state.trajectory.append((state.x, state.y))
    if len(state.trajectory) > limit:
        state.trajectory = state.trajectory[-limit:]


def draw_top_down_map(
    state: MappingState,
    *,
    map_size: int = 560,
    title: str = "Metric map",
    subtitle: str = "",
    metric: bool = True,
) -> np.ndarray:
    canvas = np.full((map_size, map_size, 3), 248, dtype=np.uint8)
    center = (map_size // 2, map_size // 2)
    grid_step = 40
    for x in range(0, map_size, grid_step):
        cv2.line(canvas, (x, 0), (x, map_size), (225, 231, 238), 1)
    for y in range(0, map_size, grid_step):
        cv2.line(canvas, (0, y), (map_size, y), (225, 231, 238), 1)
    cv2.line(canvas, (center[0], 0), (center[0], map_size), (190, 202, 216), 1)
    cv2.line(canvas, (0, center[1]), (map_size, center[1]), (190, 202, 216), 1)

    points = [_world_to_map(state, px, py, map_size) for px, py in state.trajectory]
    if len(points) > 1:
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, (56, 117, 196), 2, cv2.LINE_AA)

    pos = _world_to_map(state, state.x, state.y, map_size)
    cv2.circle(canvas, pos, 8, (20, 40, 230), -1, cv2.LINE_AA)
    heading_end = (
        int(pos[0] + 22 * math.cos(state.heading)),
        int(pos[1] - 22 * math.sin(state.heading)),
    )
    cv2.line(canvas, pos, heading_end, (20, 40, 230), 2, cv2.LINE_AA)

    unit = "m" if metric else "relative"
    cv2.putText(canvas, title[:36], (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 47, 62), 2, cv2.LINE_AA)
    status = subtitle or state.status or state.quality
    cv2.putText(canvas, status[:58], (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (78, 91, 108), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"x={state.x:+.3f}{unit} y={state.y:+.3f}{unit} fps={state.fps:.1f}",
        (16, map_size - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (74, 85, 104),
        1,
        cv2.LINE_AA,
    )
    return canvas


def draw_status_overlay(frame: np.ndarray, lines: list[str], *, warning: bool = False) -> None:
    x, y = 14, 26
    color = (70, 220, 255) if warning else (245, 248, 252)
    shadow = (20, 20, 20)
    for line in lines:
        cv2.putText(frame, line[:86], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, shadow, 3, cv2.LINE_AA)
        cv2.putText(frame, line[:86], (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)
        y += 24


def _world_to_map(state: MappingState, x: float, y: float, map_size: int) -> tuple[int, int]:
    scale = 120.0 if state.metric_scale else 1.0
    if state.trajectory:
        max_extent = max(max(abs(px), abs(py)) for px, py in state.trajectory)
        if max_extent > 1e-9:
            target = map_size * 0.42
            scale = min(scale, target / max_extent) if state.metric_scale else target / max(1.0, max_extent)
    cx = map_size // 2
    cy = map_size // 2
    return int(cx + x * scale), int(cy - y * scale)
