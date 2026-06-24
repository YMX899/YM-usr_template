from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from .backends.base import BackendAvailability, MappingState


class VisualOdometryMapper:
    """OpenCV image-mosaic fallback mapper.

    This backend is still relative-only and has no loop closure, but it builds
    a real stitched image mosaic instead of drawing only an optical-flow path.
    """

    name = "opencv_fallback"
    precision_label = "visual mosaic map fallback; relative scale, no loop closure"

    def __init__(
        self,
        *,
        map_size: int = 520,
        pixels_to_map: float = 0.75,
        max_points: int = 360,
        min_points: int = 70,
        mosaic_size: int = 2400,
    ) -> None:
        self.map_size = int(map_size)
        self.pixels_to_map = float(pixels_to_map)
        self.max_points = int(max_points)
        self.min_points = int(min_points)
        self.mosaic_size = int(max(1200, mosaic_size))
        self.prev_gray: np.ndarray | None = None
        self.prev_points: np.ndarray | None = None
        self.frame_size: tuple[int, int] | None = None
        self.current_to_mosaic = np.eye(3, dtype=np.float64)
        self.reference_yaw_rad: float | None = None
        self.last_yaw_rad: float | None = None
        self.last_altitude_m: float | None = None
        self.last_telemetry_summary = ""
        self.mosaic = np.full((self.mosaic_size, self.mosaic_size, 3), 242, dtype=np.uint8)
        self.mosaic_weight = np.zeros((self.mosaic_size, self.mosaic_size), dtype=np.uint8)
        self.state = self._new_state("waiting for first frame")
        self._last_time = time.perf_counter()
        self.feature_params: dict[str, Any] = {
            "maxCorners": self.max_points,
            "qualityLevel": 0.01,
            "minDistance": 8,
            "blockSize": 7,
        }
        self.lk_params: dict[str, Any] = {
            "winSize": (25, 25),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 28, 0.025),
        }

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_points = None
        self.frame_size = None
        self.current_to_mosaic = np.eye(3, dtype=np.float64)
        self.reference_yaw_rad = None
        self.last_yaw_rad = None
        self.last_altitude_m = None
        self.last_telemetry_summary = ""
        self.mosaic = np.full((self.mosaic_size, self.mosaic_size, 3), 242, dtype=np.uint8)
        self.mosaic_weight = np.zeros((self.mosaic_size, self.mosaic_size), dtype=np.uint8)
        self.state = self._new_state("mosaic reset; waiting for first frame")
        self._last_time = time.perf_counter()

    def availability(self) -> BackendAvailability:
        return BackendAvailability(self.name, True, "OpenCV mosaic fallback is always available")

    def close(self) -> None:
        return None

    def update(self, frame: np.ndarray, telemetry: object | None = None) -> tuple[np.ndarray, np.ndarray, MappingState]:
        frame = self._resize_frame(frame)
        self._update_telemetry_state(telemetry)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        debug = frame.copy()

        if self.prev_gray is None:
            self._initialize_mosaic(frame)
            self.prev_gray = gray
            self.prev_points = self._detect_features(gray)
            self.state.tracked_points = int(0 if self.prev_points is None else len(self.prev_points))
            self.state.frame_index += 1
            self.state.status = "mosaic initialized"
            self._update_fps()
            self._draw_overlay(debug)
            return debug, self.render_map(), self.state

        if self.prev_points is None or len(self.prev_points) < self.min_points:
            self.prev_points = self._detect_features(self.prev_gray)

        motion = (0.0, 0.0)
        good_new = np.empty((0, 2), dtype=np.float32)
        good_old = np.empty((0, 2), dtype=np.float32)
        frame_transform = np.eye(3, dtype=np.float64)
        inliers = 0
        if self.prev_points is not None and len(self.prev_points) > 0:
            next_points, status, _err = cv2.calcOpticalFlowPyrLK(
                self.prev_gray,
                gray,
                self.prev_points,
                None,
                **self.lk_params,
            )
            if next_points is not None and status is not None:
                valid = status.reshape(-1) == 1
                good_new = next_points.reshape(-1, 2)[valid]
                good_old = self.prev_points.reshape(-1, 2)[valid]
                motion = self._robust_motion(good_old, good_new)
                frame_transform, inliers = self._estimate_prev_to_current_transform(good_old, good_new, motion)

        frame_transform = self._apply_inertial_rotation_hint(frame_transform, telemetry)

        self._integrate_transform(frame_transform)
        self._blend_frame_into_mosaic(frame)
        self._update_pose_from_transform(motion)
        self._draw_tracks(debug, good_old, good_new)
        self.prev_gray = gray
        if len(good_new) < self.min_points:
            self.prev_points = self._detect_features(gray)
        else:
            self.prev_points = good_new.reshape(-1, 1, 2).astype(np.float32)
        self.state.tracked_points = int(0 if self.prev_points is None else len(self.prev_points))
        self.state.frame_index += 1
        self.state.last_motion = motion
        explored = int(np.count_nonzero(self.mosaic_weight))
        imu_suffix = f"; {self.last_telemetry_summary}" if self.last_telemetry_summary else ""
        self.state.status = f"stitched visual-inertial mosaic; inliers={inliers} explored={explored // 1000}k px{imu_suffix}"
        self._update_fps()
        self._draw_overlay(debug)
        return debug, self.render_map(), self.state

    def render_map(self) -> np.ndarray:
        view = self.mosaic.copy()
        self._draw_mosaic_guides(view)
        bounds = self._active_bounds(margin=90)
        x0, y0, x1, y1 = bounds
        cropped = view[y0:y1, x0:x1].copy()
        self._draw_map_overlay(cropped, offset=(x0, y0))
        return cropped

    def _new_state(self, status: str) -> MappingState:
        return MappingState(
            backend=self.name,
            mode="mosaic_fallback",
            quality=self.precision_label,
            status=status,
            warning="relative-only mosaic, no metric scale or loop closure",
            metric_scale=False,
            pose_source="opencv_lk_affine_mosaic",
        )

    def _initialize_mosaic(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        self.frame_size = (width, height)
        cx = self.mosaic_size * 0.5 - width * 0.5
        cy = self.mosaic_size * 0.5 - height * 0.5
        self.current_to_mosaic = np.asarray([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        self._blend_frame_into_mosaic(frame)
        self.state.x = 0.0
        self.state.y = 0.0
        self.state.heading = 0.0
        self.state.trajectory = [(0.0, 0.0)]

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            return np.zeros((360, 640, 3), dtype=np.uint8)
        height, width = frame.shape[:2]
        target_width = 640
        if width == target_width:
            return frame
        scale = target_width / max(1, width)
        return cv2.resize(frame, (target_width, int(height * scale)), interpolation=cv2.INTER_AREA)

    def _detect_features(self, gray: np.ndarray) -> np.ndarray | None:
        return cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)

    def _estimate_prev_to_current_transform(
        self,
        old: np.ndarray,
        new: np.ndarray,
        motion: tuple[float, float],
    ) -> tuple[np.ndarray, int]:
        if len(old) >= 8 and len(new) >= 8:
            affine, inlier_mask = cv2.estimateAffinePartial2D(
                old,
                new,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0,
                maxIters=2000,
                confidence=0.98,
                refineIters=10,
            )
            if affine is not None and self._affine_is_sane(affine):
                transform = np.eye(3, dtype=np.float64)
                transform[:2, :] = affine.astype(np.float64)
                inliers = int(0 if inlier_mask is None else np.count_nonzero(inlier_mask))
                return transform, inliers

        dx, dy = motion
        transform = np.asarray([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
        return transform, int(len(old))

    def _affine_is_sane(self, affine: np.ndarray) -> bool:
        if not np.isfinite(affine).all():
            return False
        a, b, tx = float(affine[0, 0]), float(affine[0, 1]), float(affine[0, 2])
        c, d, ty = float(affine[1, 0]), float(affine[1, 1]), float(affine[1, 2])
        scale_x = math.hypot(a, c)
        scale_y = math.hypot(b, d)
        max_dim = max(self.frame_size or (640, 360))
        return 0.65 <= scale_x <= 1.45 and 0.65 <= scale_y <= 1.45 and abs(tx) <= max_dim and abs(ty) <= max_dim

    def _integrate_transform(self, prev_to_current: np.ndarray) -> None:
        try:
            current_to_prev = np.linalg.inv(prev_to_current)
        except np.linalg.LinAlgError:
            current_to_prev = np.eye(3, dtype=np.float64)
        self.current_to_mosaic = self.current_to_mosaic @ current_to_prev

    def _apply_inertial_rotation_hint(self, prev_to_current: np.ndarray, telemetry: object | None) -> np.ndarray:
        yaw_rad = getattr(telemetry, "yaw_rad", None) if telemetry is not None else None
        if yaw_rad is None:
            return prev_to_current
        if self.last_yaw_rad is None:
            self.last_yaw_rad = float(yaw_rad)
            return prev_to_current
        delta_yaw = _wrap_angle(float(yaw_rad) - self.last_yaw_rad)
        self.last_yaw_rad = float(yaw_rad)
        if abs(delta_yaw) < math.radians(0.2):
            return prev_to_current
        if abs(delta_yaw) > math.radians(35.0):
            return prev_to_current
        visual_yaw = math.atan2(float(prev_to_current[1, 0]), float(prev_to_current[0, 0]))
        error = _wrap_angle(delta_yaw - visual_yaw)
        if abs(error) < math.radians(1.0):
            return prev_to_current
        corrected_yaw = visual_yaw + error * 0.65
        scale = max(0.7, min(1.3, math.hypot(float(prev_to_current[0, 0]), float(prev_to_current[1, 0]))))
        tx = float(prev_to_current[0, 2])
        ty = float(prev_to_current[1, 2])
        c = math.cos(corrected_yaw) * scale
        s = math.sin(corrected_yaw) * scale
        corrected = prev_to_current.copy()
        corrected[0, 0] = c
        corrected[0, 1] = -s
        corrected[1, 0] = s
        corrected[1, 1] = c
        corrected[0, 2] = tx
        corrected[1, 2] = ty
        return corrected

    def _update_telemetry_state(self, telemetry: object | None) -> None:
        if telemetry is None or not getattr(telemetry, "is_fresh", False):
            self.last_telemetry_summary = ""
            return
        yaw_rad = getattr(telemetry, "yaw_rad", None)
        if yaw_rad is not None and self.reference_yaw_rad is None:
            self.reference_yaw_rad = float(yaw_rad)
            self.last_yaw_rad = float(yaw_rad)
        altitude = getattr(telemetry, "altitude_m", None)
        if altitude is not None:
            if self.last_altitude_m is not None:
                self.state.z = float(altitude) - self.last_altitude_m
            else:
                self.state.z = 0.0
            self.last_altitude_m = float(altitude)
        self.last_telemetry_summary = telemetry.summary()

    def _blend_frame_into_mosaic(self, frame: np.ndarray) -> None:
        self._ensure_current_view_inside(frame.shape[:2])
        size = (self.mosaic_size, self.mosaic_size)
        warped = cv2.warpPerspective(
            frame,
            self.current_to_mosaic,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        mask_source = np.full(frame.shape[:2], 255, dtype=np.uint8)
        mask = cv2.warpPerspective(
            mask_source,
            self.current_to_mosaic,
            size,
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        active = mask > 0
        if not np.any(active):
            return
        fresh = active & (self.mosaic_weight == 0)
        overlap = active & (self.mosaic_weight > 0)
        self.mosaic[fresh] = warped[fresh]
        if np.any(overlap):
            self.mosaic[overlap] = (self.mosaic[overlap].astype(np.float32) * 0.72 + warped[overlap].astype(np.float32) * 0.28).astype(np.uint8)
        self.mosaic_weight[active] = np.clip(self.mosaic_weight[active].astype(np.uint16) + 1, 0, 255).astype(np.uint8)

    def _ensure_current_view_inside(self, frame_shape: tuple[int, int]) -> None:
        corners = self._project_frame_corners(frame_shape)
        if corners.size == 0:
            return
        margin = 180.0
        min_xy = corners.min(axis=0)
        max_xy = corners.max(axis=0)
        dx = 0.0
        dy = 0.0
        if min_xy[0] < margin:
            dx = margin - min_xy[0]
        elif max_xy[0] > self.mosaic_size - margin:
            dx = self.mosaic_size - margin - max_xy[0]
        if min_xy[1] < margin:
            dy = margin - min_xy[1]
        elif max_xy[1] > self.mosaic_size - margin:
            dy = self.mosaic_size - margin - max_xy[1]
        if abs(dx) > 0.5 or abs(dy) > 0.5:
            self._shift_mosaic(dx, dy)

    def _shift_mosaic(self, dx: float, dy: float) -> None:
        shift = np.asarray([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
        size = (self.mosaic_size, self.mosaic_size)
        self.mosaic = cv2.warpPerspective(
            self.mosaic,
            shift,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(242, 242, 242),
        )
        self.mosaic_weight = cv2.warpPerspective(
            self.mosaic_weight,
            shift,
            size,
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        self.current_to_mosaic = shift @ self.current_to_mosaic
        self.state.x += dx
        self.state.y += dy
        self.state.trajectory = [(x + dx, y + dy) for x, y in self.state.trajectory]

    def _update_pose_from_transform(self, motion: tuple[float, float]) -> None:
        if self.frame_size is None:
            return
        width, height = self.frame_size
        center = self._project_points(np.asarray([[width * 0.5, height * 0.5]], dtype=np.float64))[0]
        axis = self._project_points(np.asarray([[width * 0.5 + 45.0, height * 0.5]], dtype=np.float64))[0]
        origin = self.mosaic_size * 0.5
        self.state.x = float(center[0] - origin)
        self.state.y = float(center[1] - origin)
        self.state.heading = float(math.atan2(axis[1] - center[1], axis[0] - center[0]))
        dx, dy = motion
        if len(self.state.trajectory) == 0:
            self.state.trajectory.append((self.state.x, self.state.y))
        else:
            last_x, last_y = self.state.trajectory[-1]
            threshold = max(1.5, math.hypot(dx, dy) * self.pixels_to_map * 0.2)
            if math.hypot(self.state.x - last_x, self.state.y - last_y) >= threshold:
                self.state.trajectory.append((self.state.x, self.state.y))
        if len(self.state.trajectory) > 5000:
            self.state.trajectory = self.state.trajectory[-5000:]

    def _robust_motion(self, old: np.ndarray, new: np.ndarray) -> tuple[float, float]:
        if len(old) < 8:
            return 0.0, 0.0
        delta = new - old
        median = np.median(delta, axis=0)
        distance = np.linalg.norm(delta - median, axis=1)
        threshold = max(2.5, float(np.percentile(distance, 70)) * 1.8)
        inliers = delta[distance <= threshold]
        if len(inliers) == 0:
            return float(median[0]), float(median[1])
        motion = np.median(inliers, axis=0)
        return float(motion[0]), float(motion[1])

    def _project_frame_corners(self, frame_shape: tuple[int, int]) -> np.ndarray:
        height, width = frame_shape
        points = np.asarray(
            [[0.0, 0.0], [float(width), 0.0], [float(width), float(height)], [0.0, float(height)]],
            dtype=np.float64,
        )
        return self._project_points(points)

    def _project_points(self, points: np.ndarray) -> np.ndarray:
        homogeneous = np.column_stack([points.astype(np.float64), np.ones(len(points), dtype=np.float64)])
        projected = (self.current_to_mosaic @ homogeneous.T).T
        denom = np.maximum(1e-9, projected[:, 2:3])
        return projected[:, :2] / denom

    def _active_bounds(self, *, margin: int) -> tuple[int, int, int, int]:
        ys, xs = np.where(self.mosaic_weight > 0)
        if len(xs) == 0 or len(ys) == 0:
            center = self.mosaic_size // 2
            half = min(self.map_size, self.mosaic_size) // 2
            return center - half, center - half, center + half, center + half
        x0 = int(max(0, xs.min() - margin))
        y0 = int(max(0, ys.min() - margin))
        x1 = int(min(self.mosaic_size, xs.max() + margin))
        y1 = int(min(self.mosaic_size, ys.max() + margin))
        return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)

    def _draw_mosaic_guides(self, image: np.ndarray) -> None:
        origin = self.mosaic_size * 0.5
        points = [(int(origin + x), int(origin + y)) for x, y in self.state.trajectory]
        if len(points) > 1:
            cv2.polylines(image, [np.asarray(points, dtype=np.int32)], False, (44, 116, 214), 4, cv2.LINE_AA)
        if self.frame_size is not None:
            corners = self._project_frame_corners((self.frame_size[1], self.frame_size[0])).astype(np.int32)
            cv2.polylines(image, [corners], True, (32, 40, 230), 3, cv2.LINE_AA)
        pos = (int(origin + self.state.x), int(origin + self.state.y))
        cv2.circle(image, pos, 10, (20, 30, 230), -1, cv2.LINE_AA)
        heading_end = (
            int(pos[0] + 34 * math.cos(self.state.heading)),
            int(pos[1] + 34 * math.sin(self.state.heading)),
        )
        cv2.line(image, pos, heading_end, (20, 30, 230), 3, cv2.LINE_AA)

    def _draw_map_overlay(self, image: np.ndarray, *, offset: tuple[int, int]) -> None:
        del offset
        height, width = image.shape[:2]
        panel_h = 86
        cv2.rectangle(image, (0, 0), (width, panel_h), (245, 248, 252), -1)
        cv2.line(image, (0, panel_h), (width, panel_h), (205, 214, 226), 1)
        lines = [
            "Stitched visual map",
            self.state.status,
            f"x={self.state.x:+.1f}px y={self.state.y:+.1f}px fps={self.state.fps:.1f}",
        ]
        y = 27
        for index, line in enumerate(lines):
            size = 0.7 if index == 0 else 0.48
            thickness = 2 if index == 0 else 1
            color = (32, 45, 63) if index == 0 else (78, 91, 108)
            cv2.putText(image, line[:86], (16, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)
            y += 24

    def _draw_tracks(self, frame: np.ndarray, old: np.ndarray, new: np.ndarray) -> None:
        if len(old) == 0:
            return
        step = max(1, len(old) // 90)
        for old_pt, new_pt in zip(old[::step], new[::step]):
            a, b = new_pt.astype(int)
            c, d = old_pt.astype(int)
            cv2.line(frame, (c, d), (a, b), (70, 180, 110), 1, cv2.LINE_AA)
            cv2.circle(frame, (a, b), 2, (40, 90, 230), -1)

    def _draw_overlay(self, frame: np.ndarray) -> None:
        explored = int(np.count_nonzero(self.mosaic_weight))
        lines = [
            "OpenCV visual-inertial mosaic map",
            f"FPS {self.state.fps:4.1f}",
            f"features {self.state.tracked_points}",
            f"map explored {explored // 1000}k px",
            f"motion dx={self.state.last_motion[0]:+.2f} dy={self.state.last_motion[1]:+.2f}",
        ]
        if self.last_telemetry_summary:
            lines.append(self.last_telemetry_summary[:86])
        x, y = 14, 24
        for line in lines:
            cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 248, 252), 1, cv2.LINE_AA)
            y += 24

    def _update_fps(self) -> None:
        now = time.perf_counter()
        dt = max(1e-6, now - self._last_time)
        instant = 1.0 / dt
        self.state.fps = instant if self.state.fps <= 0 else self.state.fps * 0.85 + instant * 0.15
        self._last_time = now


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
