from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from .backends.base import BackendAvailability, MappingState, draw_status_overlay


class OpticalFlowTrajectoryMapper:
    """Relative aircraft trajectory from robust sparse optical flow.

    The tracker uses Shi-Tomasi corners, pyramidal Lucas-Kanade optical flow,
    forward/backward consistency filtering, and RANSAC affine estimation. It
    intentionally does not stitch frames or build a map.
    """

    name = "optical_flow"
    precision_label = "PyrLK optical-flow aircraft trajectory; relative scale"

    def __init__(
        self,
        *,
        trajectory_size: int = 560,
        target_width: int = 320,
        max_points: int = 650,
        min_points: int = 55,
        redetect_below: int = 260,
        max_track_error: float = 1.2,
        suppress_grid_features: bool = True,
        freeze_yaw_rate_dps: float = 80.0,
        attenuate_yaw_rate_dps: float = 40.0,
        freeze_angular_rate_dps: float = 120.0,
        attenuate_angular_rate_dps: float = 60.0,
    ) -> None:
        self.trajectory_size = int(max(320, trajectory_size))
        self.target_width = int(max(320, target_width))
        self.max_points = int(max(80, max_points))
        self.min_points = int(max(12, min_points))
        self.redetect_below = int(max(self.min_points, redetect_below))
        self.max_track_error = float(max_track_error)
        self.suppress_grid_features = bool(suppress_grid_features)
        self.freeze_yaw_rate_dps = float(max(1.0, freeze_yaw_rate_dps))
        self.attenuate_yaw_rate_dps = float(max(0.5, min(self.freeze_yaw_rate_dps, attenuate_yaw_rate_dps)))
        self.freeze_angular_rate_dps = float(max(1.0, freeze_angular_rate_dps))
        self.attenuate_angular_rate_dps = float(
            max(0.5, min(self.freeze_angular_rate_dps, attenuate_angular_rate_dps))
        )
        self.feature_params: dict[str, Any] = {
            "maxCorners": self.max_points,
            "qualityLevel": 0.018,
            "minDistance": 9,
            "blockSize": 7,
        }
        self.lk_params: dict[str, Any] = {
            "winSize": (31, 31),
            "maxLevel": 4,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 32, 0.01),
            "flags": 0,
            "minEigThreshold": 1e-4,
        }
        self.prev_gray: np.ndarray | None = None
        self.prev_points: np.ndarray | None = None
        self.frame_size: tuple[int, int] | None = None
        self.world_from_current = np.eye(3, dtype=np.float64)
        self.reference_center: tuple[float, float] | None = None
        self.reference_yaw_rad: float | None = None
        self.last_yaw_rad: float | None = None
        self.last_altitude_m: float | None = None
        self.last_telemetry_summary = ""
        self.last_motion_confidence = 1.0
        self.last_imu_delta_yaw = 0.0
        self.last_turn_mode = "track"
        self.state = self._new_state("waiting for first frame")
        self._last_time = time.perf_counter()

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_points = None
        self.frame_size = None
        self.world_from_current = np.eye(3, dtype=np.float64)
        self.reference_center = None
        self.reference_yaw_rad = None
        self.last_yaw_rad = None
        self.last_altitude_m = None
        self.last_telemetry_summary = ""
        self.last_motion_confidence = 1.0
        self.last_imu_delta_yaw = 0.0
        self.last_turn_mode = "track"
        self.state = self._new_state("trajectory reset; waiting for first frame")
        self._last_time = time.perf_counter()

    def availability(self) -> BackendAvailability:
        return BackendAvailability(self.name, True, "OpenCV PyrLK optical flow is always available")

    def close(self) -> None:
        return None

    def update(self, frame: np.ndarray, telemetry: object | None = None) -> tuple[np.ndarray, np.ndarray, MappingState]:
        frame = self._resize_frame(frame)
        self._update_telemetry_state(telemetry)
        gray = self._preprocess_gray(frame)
        debug = frame.copy()

        if self.prev_gray is None:
            self.frame_size = (frame.shape[1], frame.shape[0])
            self.reference_center = (frame.shape[1] * 0.5, frame.shape[0] * 0.5)
            self.prev_gray = gray
            self.prev_points = self._detect_features(gray)
            self.state.tracked_points = int(0 if self.prev_points is None else len(self.prev_points))
            self.state.frame_index += 1
            self.state.status = "trajectory initialized"
            self._update_fps()
            self._draw_overlay(debug)
            return debug, self.render_map(), self.state

        if self.prev_points is None or len(self.prev_points) < self.min_points:
            self.prev_points = self._detect_features(self.prev_gray)

        old_points, new_points, track_errors = self._track_points(self.prev_gray, gray, self.prev_points)
        delta_yaw = self._consume_inertial_delta_yaw(telemetry)
        compensated_old = self._rotate_points_around_center(old_points, delta_yaw)
        motion = self._robust_motion(compensated_old, new_points)
        residual_transform, inliers, residual_spread = self._estimate_prev_to_current_transform(
            compensated_old,
            new_points,
            motion,
        )
        self.last_motion_confidence = self._motion_confidence(
            residual_spread=residual_spread,
            inliers=inliers,
            tracked=len(new_points),
            delta_yaw=delta_yaw,
        )
        turn_scale, turn_mode = self._turn_translation_scale(
            telemetry=telemetry,
            delta_yaw=delta_yaw,
            residual_spread=residual_spread,
        )
        self.last_turn_mode = turn_mode
        translation_scale = self.last_motion_confidence * turn_scale
        if inliers < max(8, self.min_points // 3):
            fallback = self._phase_correlation_transform(self.prev_gray, gray)
            residual_transform = self._blend_translation(residual_transform, fallback, visual_weight=0.25)
        if turn_mode in {"freeze", "unstable"}:
            residual_transform = np.eye(3, dtype=np.float64)
        elif turn_mode == "attenuate":
            residual_transform = self._blend_linear_toward_identity(residual_transform, turn_scale)
        residual_transform[0, 2] *= translation_scale
        residual_transform[1, 2] *= translation_scale
        frame_transform = residual_transform
        if abs(delta_yaw) > 1e-6:
            frame_transform = residual_transform @ self._centered_rotation_matrix(delta_yaw)

        previous_xy = (self.state.x, self.state.y)
        self._integrate_transform(frame_transform)
        self._update_pose(previous_xy)

        self._draw_tracks(debug, old_points, new_points, track_errors)
        self.prev_gray = gray
        self.prev_points = self._refresh_features(gray, new_points)
        self.state.tracked_points = int(0 if self.prev_points is None else len(self.prev_points))
        self.state.frame_index += 1
        imu_suffix = f"; {self.last_telemetry_summary}" if self.last_telemetry_summary else ""
        self.state.status = (
            f"optical flow inliers={inliers} tracked={self.state.tracked_points}"
            f" conf={self.last_motion_confidence:.2f} turn={self.last_turn_mode}"
            f" path={len(self.state.trajectory)}{imu_suffix}"
        )
        self._update_fps()
        self._draw_overlay(debug)
        return debug, self.render_map(), self.state

    def render_map(self) -> np.ndarray:
        return self.render_trajectory()

    def render_trajectory(self) -> np.ndarray:
        size = self.trajectory_size
        canvas = np.full((size, size, 3), 248, dtype=np.uint8)
        center = (size // 2, size // 2)
        for x in range(0, size, 40):
            cv2.line(canvas, (x, 0), (x, size), (224, 231, 239), 1)
        for y in range(0, size, 40):
            cv2.line(canvas, (0, y), (size, y), (224, 231, 239), 1)
        cv2.line(canvas, (center[0], 0), (center[0], size), (186, 199, 214), 1)
        cv2.line(canvas, (0, center[1]), (size, center[1]), (186, 199, 214), 1)

        points = [self._trajectory_to_canvas(x, y, size) for x, y in self.state.trajectory]
        if len(points) > 1:
            cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, (52, 112, 202), 3, cv2.LINE_AA)
        if points:
            cv2.circle(canvas, points[0], 6, (80, 150, 80), -1, cv2.LINE_AA)
        pos = self._trajectory_to_canvas(self.state.x, self.state.y, size)
        cv2.circle(canvas, pos, 9, (24, 42, 225), -1, cv2.LINE_AA)
        heading_end = (
            int(pos[0] + 28 * math.cos(self.state.heading)),
            int(pos[1] - 28 * math.sin(self.state.heading)),
        )
        cv2.line(canvas, pos, heading_end, (24, 42, 225), 2, cv2.LINE_AA)

        cv2.putText(canvas, "Aircraft trajectory", (16, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (34, 47, 63), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            self.state.status[:62],
            (16, 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (76, 88, 106),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"x={self.state.x:+.1f}px y={self.state.y:+.1f}px fps={self.state.fps:.1f}",
            (16, size - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (74, 85, 104),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _new_state(self, status: str) -> MappingState:
        return MappingState(
            backend=self.name,
            mode="trajectory_only",
            quality=self.precision_label,
            status=status,
            warning="relative optical-flow trajectory; no metric scale without calibration/sensor fusion",
            metric_scale=False,
            pose_source="opencv_pyrlk_ransac_trajectory",
        )

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            return np.zeros((360, 640, 3), dtype=np.uint8)
        height, width = frame.shape[:2]
        if width == self.target_width:
            return frame
        scale = self.target_width / max(1, width)
        interpolation = cv2.INTER_LINEAR if scale > 1.0 else cv2.INTER_AREA
        return cv2.resize(frame, (self.target_width, max(1, int(height * scale))), interpolation=interpolation)

    @staticmethod
    def _preprocess_gray(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        return cv2.GaussianBlur(gray, (3, 3), 0)

    def _detect_features(self, gray: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray | None:
        quality_mask = self._feature_quality_mask(gray)
        if mask is not None:
            quality_mask = cv2.bitwise_and(quality_mask, mask)
        points = cv2.goodFeaturesToTrack(gray, mask=quality_mask, **self.feature_params)
        if points is None or len(points) == 0:
            return None
        return self._filter_feature_points(gray, points)

    def _feature_quality_mask(self, gray: np.ndarray) -> np.ndarray:
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        border = max(6, min(gray.shape[:2]) // 48)
        mask[:border, :] = 0
        mask[-border:, :] = 0
        mask[:, :border] = 0
        mask[:, -border:] = 0

        if not self.suppress_grid_features:
            return mask

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        abs_gx = np.abs(gx)
        abs_gy = np.abs(gy)
        strong_x = abs_gx > max(8.0, float(np.percentile(abs_gx, 88)))
        strong_y = abs_gy > max(8.0, float(np.percentile(abs_gy, 88)))

        width = gray.shape[1]
        height = gray.shape[0]
        grid_mask = np.zeros(gray.shape, dtype=np.uint8)
        line_mask = self._long_axis_line_mask(strong_x, strong_y)
        if line_mask is not None:
            grid_mask[line_mask > 0] = 255
        block_mask = self._periodic_block_boundary_mask(abs_gx, abs_gy)
        if block_mask is not None:
            grid_mask[block_mask > 0] = 255
        if np.any(grid_mask):
            radius = max(3, int(round(min(width, height) / 150)))
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (radius * 2 + 1, radius * 2 + 1))
            grid_mask = cv2.dilate(grid_mask, kernel, iterations=1)
            mask[grid_mask > 0] = 0

        texture = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        texture_energy = cv2.blur(np.abs(texture), (9, 9))
        texture_threshold = max(1.8, float(np.percentile(texture_energy, 38)))
        mask[texture_energy < texture_threshold] = 0
        return mask

    def _long_axis_line_mask(self, strong_x: np.ndarray, strong_y: np.ndarray) -> np.ndarray | None:
        height, width = strong_x.shape[:2]
        edges = ((strong_x | strong_y).astype(np.uint8)) * 255
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        min_length = max(24, int(min(width, height) * 0.16))
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=max(18, int(min(width, height) * 0.06)),
            minLineLength=min_length,
            maxLineGap=max(4, int(min(width, height) * 0.025)),
        )
        if lines is None:
            return None

        mask = np.zeros((height, width), dtype=np.uint8)
        long_axis_count = 0
        for line in lines.reshape(-1, 4):
            x1, y1, x2, y2 = [int(v) for v in line]
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            length = math.hypot(dx, dy)
            if length < min_length:
                continue
            horizontal = dy <= max(2, dx * 0.12)
            vertical = dx <= max(2, dy * 0.12)
            if not (horizontal or vertical):
                continue
            long_axis_count += 1
            cv2.line(mask, (x1, y1), (x2, y2), 255, max(3, int(round(min(width, height) / 150))))
        return mask if long_axis_count >= 2 else None

    def _periodic_block_boundary_mask(self, abs_gx: np.ndarray, abs_gy: np.ndarray) -> np.ndarray | None:
        height, width = abs_gx.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        line_count = 0
        for axis, gradient, length in (("x", abs_gx, width), ("y", abs_gy, height)):
            profile = gradient.mean(axis=0 if axis == "x" else 1)
            if profile.size < 32:
                continue
            baseline = float(np.median(profile))
            spread = float(np.percentile(profile, 92) - baseline)
            threshold = baseline + max(2.0, spread * 0.55)
            peaks = np.flatnonzero(profile > threshold)
            if len(peaks) < 3:
                continue
            groups: list[tuple[int, int]] = []
            start = int(peaks[0])
            prev = int(peaks[0])
            for value in peaks[1:]:
                current = int(value)
                if current - prev <= 2:
                    prev = current
                    continue
                groups.append((start, prev))
                start = current
                prev = current
            groups.append((start, prev))
            centers = np.asarray([(a + b) * 0.5 for a, b in groups], dtype=np.float32)
            if len(centers) < 3:
                continue
            gaps = np.diff(centers)
            useful_gaps = gaps[(gaps >= 5.0) & (gaps <= 80.0)]
            if len(useful_gaps) < 2:
                continue
            median_gap = float(np.median(useful_gaps))
            regular = np.abs(useful_gaps - median_gap) <= max(2.5, median_gap * 0.22)
            regularity = float(np.count_nonzero(regular) / max(1, len(useful_gaps)))
            if regularity < 0.55:
                continue
            for center in centers:
                pos = int(round(float(center)))
                if axis == "x":
                    cv2.line(mask, (pos, 0), (pos, height - 1), 255, 3)
                else:
                    cv2.line(mask, (0, pos), (width - 1, pos), 255, 3)
                line_count += 1
        return mask if line_count >= 3 else None

    def _filter_feature_points(self, gray: np.ndarray, points: np.ndarray) -> np.ndarray | None:
        flat = points.reshape(-1, 2)
        kept: list[np.ndarray] = []
        height, width = gray.shape[:2]
        for point in flat:
            x = int(round(float(point[0])))
            y = int(round(float(point[1])))
            if x < 6 or y < 6 or x >= width - 6 or y >= height - 6:
                continue
            patch = gray[y - 7 : y + 8, x - 7 : x + 8]
            if patch.shape != (15, 15):
                continue
            if self._looks_like_grid_or_block_corner(patch):
                continue
            kept.append(point)
        if not kept:
            return None
        return np.asarray(kept, dtype=np.float32).reshape(-1, 1, 2)

    @staticmethod
    def _looks_like_grid_or_block_corner(patch: np.ndarray) -> bool:
        patch_f = patch.astype(np.float32)
        gx = cv2.Sobel(patch_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch_f, cv2.CV_32F, 0, 1, ksize=3)
        abs_gx = np.abs(gx)
        abs_gy = np.abs(gy)
        total = float(abs_gx.sum() + abs_gy.sum())
        if total < 1e-3:
            return True
        vertical_share = float(abs_gx.sum() / total)
        horizontal_share = float(abs_gy.sum() / total)
        mid = patch.shape[0] // 2
        center_col_energy = float(abs_gx[:, mid - 1 : mid + 2].sum() / max(1e-3, abs_gx.sum()))
        center_row_energy = float(abs_gy[mid - 1 : mid + 2, :].sum() / max(1e-3, abs_gy.sum()))
        vertical_profile = abs_gx.mean(axis=0)
        horizontal_profile = abs_gy.mean(axis=1)
        vertical_peak_ratio = float(vertical_profile.max() / max(1e-3, np.median(vertical_profile) + 1e-3))
        horizontal_peak_ratio = float(horizontal_profile.max() / max(1e-3, np.median(horizontal_profile) + 1e-3))
        local_std = float(np.std(patch_f))

        is_cross = center_col_energy > 0.48 and center_row_energy > 0.48 and abs(vertical_share - horizontal_share) < 0.22
        is_single_axis_block = max(vertical_share, horizontal_share) > 0.82 and local_std < 38.0
        is_hard_rect_edge = max(vertical_peak_ratio, horizontal_peak_ratio) > 5.5 and local_std < 48.0
        return is_cross or is_single_axis_block or is_hard_rect_edge

    def _track_points(
        self,
        prev_gray: np.ndarray,
        gray: np.ndarray,
        prev_points: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        empty_points = np.empty((0, 2), dtype=np.float32)
        empty_errors = np.empty((0,), dtype=np.float32)
        if prev_points is None or len(prev_points) == 0:
            return empty_points, empty_points, empty_errors

        next_points, status, errors = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_points, None, **self.lk_params)
        if next_points is None or status is None:
            return empty_points, empty_points, empty_errors
        back_points, back_status, _back_errors = cv2.calcOpticalFlowPyrLK(gray, prev_gray, next_points, None, **self.lk_params)
        if back_points is None or back_status is None:
            return empty_points, empty_points, empty_errors

        old = prev_points.reshape(-1, 2)
        new = next_points.reshape(-1, 2)
        back = back_points.reshape(-1, 2)
        fb_error = np.linalg.norm(old - back, axis=1)
        lk_error = np.zeros(len(old), dtype=np.float32) if errors is None else errors.reshape(-1).astype(np.float32)
        valid = (status.reshape(-1) == 1) & (back_status.reshape(-1) == 1) & np.isfinite(new).all(axis=1)
        valid &= fb_error <= self.max_track_error
        if np.any(valid):
            relaxed_error = max(18.0, float(np.percentile(lk_error[valid], 82)) * 1.8)
            valid &= lk_error <= relaxed_error
        return old[valid].astype(np.float32), new[valid].astype(np.float32), lk_error[valid].astype(np.float32)

    def _estimate_prev_to_current_transform(
        self,
        old: np.ndarray,
        new: np.ndarray,
        motion: tuple[float, float],
    ) -> tuple[np.ndarray, int, float]:
        residual_spread = self._motion_residual_spread(old, new, motion)
        if len(old) >= 8 and len(new) >= 8:
            affine, inlier_mask = cv2.estimateAffinePartial2D(
                old,
                new,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0,
                maxIters=2500,
                confidence=0.99,
                refineIters=12,
            )
            if affine is not None and self._affine_is_sane(affine):
                transform = np.eye(3, dtype=np.float64)
                transform[:2, :] = affine.astype(np.float64)
                inliers = int(0 if inlier_mask is None else np.count_nonzero(inlier_mask))
                if inlier_mask is not None:
                    inlier_values = inlier_mask.reshape(-1).astype(bool)
                    residual_spread = self._motion_residual_spread(old[inlier_values], new[inlier_values], motion)
                return transform, inliers, residual_spread

        dx, dy = motion
        transform = np.asarray([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
        return transform, int(len(old)), residual_spread

    def _motion_residual_spread(self, old: np.ndarray, new: np.ndarray, motion: tuple[float, float]) -> float:
        if len(old) < 4 or len(new) < 4:
            return 999.0
        residual = (new - old) - np.asarray(motion, dtype=np.float32)
        distance = np.linalg.norm(residual, axis=1)
        return float(np.percentile(distance, 75))

    def _phase_correlation_transform(self, prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
        transform = np.eye(3, dtype=np.float64)
        try:
            prev_float = np.float32(prev_gray)
            gray_float = np.float32(gray)
            window = cv2.createHanningWindow((prev_gray.shape[1], prev_gray.shape[0]), cv2.CV_32F)
            shift, response = cv2.phaseCorrelate(prev_float, gray_float, window)
            if response >= 0.02 and math.isfinite(shift[0]) and math.isfinite(shift[1]):
                transform[0, 2] = float(shift[0])
                transform[1, 2] = float(shift[1])
        except cv2.error:
            pass
        return transform

    @staticmethod
    def _blend_translation(visual: np.ndarray, fallback: np.ndarray, *, visual_weight: float) -> np.ndarray:
        result = visual.copy()
        weight = max(0.0, min(1.0, float(visual_weight)))
        result[0, 2] = float(visual[0, 2]) * weight + float(fallback[0, 2]) * (1.0 - weight)
        result[1, 2] = float(visual[1, 2]) * weight + float(fallback[1, 2]) * (1.0 - weight)
        return result

    @staticmethod
    def _blend_linear_toward_identity(transform: np.ndarray, scale: float) -> np.ndarray:
        result = transform.copy()
        amount = max(0.0, min(1.0, float(scale)))
        identity = np.eye(2, dtype=np.float64)
        result[:2, :2] = identity + (result[:2, :2] - identity) * amount
        return result

    def _affine_is_sane(self, affine: np.ndarray) -> bool:
        if not np.isfinite(affine).all():
            return False
        a, b, tx = float(affine[0, 0]), float(affine[0, 1]), float(affine[0, 2])
        c, d, ty = float(affine[1, 0]), float(affine[1, 1]), float(affine[1, 2])
        scale_x = math.hypot(a, c)
        scale_y = math.hypot(b, d)
        max_dim = max(self.frame_size or (640, 360))
        return 0.72 <= scale_x <= 1.32 and 0.72 <= scale_y <= 1.32 and abs(tx) <= max_dim * 0.55 and abs(ty) <= max_dim * 0.55

    def _integrate_transform(self, prev_to_current: np.ndarray) -> None:
        try:
            current_to_prev = np.linalg.inv(prev_to_current)
        except np.linalg.LinAlgError:
            current_to_prev = np.eye(3, dtype=np.float64)
        self.world_from_current = self.world_from_current @ current_to_prev

    def _consume_inertial_delta_yaw(self, telemetry: object | None) -> float:
        yaw_rad = getattr(telemetry, "yaw_rad", None) if telemetry is not None else None
        if yaw_rad is not None:
            if self.last_yaw_rad is None:
                self.last_yaw_rad = float(yaw_rad)
                self.last_imu_delta_yaw = 0.0
                return 0.0
            delta = _wrap_angle(float(yaw_rad) - self.last_yaw_rad)
            self.last_yaw_rad = float(yaw_rad)
        else:
            gz_dps = getattr(telemetry, "gz_dps", None) if telemetry is not None else None
            if gz_dps is None:
                self.last_imu_delta_yaw = 0.0
                return 0.0
            fps = self.state.fps if self.state.fps > 1.0 else 30.0
            delta = math.radians(float(gz_dps)) / max(1.0, fps)

        if not math.isfinite(delta) or abs(delta) > math.radians(45.0):
            delta = 0.0
        self.last_imu_delta_yaw = float(delta)
        return float(delta)

    def _rotate_points_around_center(self, points: np.ndarray, delta_yaw: float) -> np.ndarray:
        if len(points) == 0 or abs(delta_yaw) < 1e-6:
            return points
        matrix = self._centered_rotation_matrix(delta_yaw)
        homogeneous = np.column_stack([points.astype(np.float64), np.ones(len(points), dtype=np.float64)])
        rotated = (matrix @ homogeneous.T).T
        return rotated[:, :2].astype(np.float32)

    def _centered_rotation_matrix(self, delta_yaw: float) -> np.ndarray:
        if self.frame_size is None:
            return np.eye(3, dtype=np.float64)
        width, height = self.frame_size
        cx = width * 0.5
        cy = height * 0.5
        c = math.cos(delta_yaw)
        s = math.sin(delta_yaw)
        return np.asarray(
            [
                [c, s, (1.0 - c) * cx - s * cy],
                [-s, c, s * cx + (1.0 - c) * cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _motion_confidence(*, residual_spread: float, inliers: int, tracked: int, delta_yaw: float) -> float:
        if tracked <= 0:
            return 0.0
        inlier_ratio = max(0.0, min(1.0, inliers / max(1, tracked)))
        residual_penalty = max(0.0, min(1.0, (residual_spread - 1.2) / 6.0))
        yaw_penalty = max(0.0, min(1.0, (abs(math.degrees(delta_yaw)) - 2.0) / 18.0))
        confidence = inlier_ratio * (1.0 - residual_penalty) * (1.0 - yaw_penalty * 0.45)
        return max(0.08, min(1.0, confidence))

    def _turn_translation_scale(self, *, telemetry: object | None, delta_yaw: float, residual_spread: float) -> tuple[float, str]:
        if telemetry is None or not getattr(telemetry, "is_fresh", False):
            return 1.0, "no_imu"
        gx_dps = _finite_float(getattr(telemetry, "gx_dps", None))
        gy_dps = _finite_float(getattr(telemetry, "gy_dps", None))
        gz_dps = _finite_float(getattr(telemetry, "gz_dps", None))
        yaw_step_deg = abs(math.degrees(delta_yaw))
        yaw_rate = abs(gz_dps) if gz_dps is not None else 0.0
        angular_components = [value for value in (gx_dps, gy_dps, gz_dps) if value is not None]
        angular_rate = math.sqrt(sum(value * value for value in angular_components)) if angular_components else 0.0

        freeze_step_deg = max(0.35, self.freeze_yaw_rate_dps / 30.0)
        attenuate_step_deg = max(0.18, self.attenuate_yaw_rate_dps / 32.0)
        if (
            yaw_rate >= self.freeze_yaw_rate_dps
            or yaw_step_deg >= freeze_step_deg
            or angular_rate >= self.freeze_angular_rate_dps
        ):
            return 0.0, "freeze"
        if (
            yaw_rate >= self.attenuate_yaw_rate_dps
            or yaw_step_deg >= attenuate_step_deg
            or angular_rate >= self.attenuate_angular_rate_dps
        ):
            return 0.18 if residual_spread <= 3.5 else 0.0, "attenuate"
        if residual_spread > 8.0 and (
            yaw_rate >= self.attenuate_yaw_rate_dps * 0.55
            or yaw_step_deg >= attenuate_step_deg * 0.65
            or angular_rate >= self.attenuate_angular_rate_dps * 0.55
        ):
            return 0.0, "unstable"
        return 1.0, "track"

    def _update_pose(self, previous_xy: tuple[float, float]) -> None:
        if self.frame_size is None or self.reference_center is None:
            return
        width, height = self.frame_size
        center = self._project_current_points(np.asarray([[width * 0.5, height * 0.5]], dtype=np.float64))[0]
        axis = self._project_current_points(np.asarray([[width * 0.5 + 45.0, height * 0.5]], dtype=np.float64))[0]
        ref_x, ref_y = self.reference_center
        self.state.x = float(center[0] - ref_x)
        self.state.y = float(-(center[1] - ref_y))
        axis_x = float(axis[0] - ref_x)
        axis_y = float(-(axis[1] - ref_y))
        self.state.heading = float(math.atan2(axis_y - self.state.y, axis_x - self.state.x))
        self.state.last_motion = (self.state.x - previous_xy[0], self.state.y - previous_xy[1])

        if not self.state.trajectory:
            self.state.trajectory.append((self.state.x, self.state.y))
        else:
            last_x, last_y = self.state.trajectory[-1]
            step = math.hypot(self.state.x - last_x, self.state.y - last_y)
            threshold = max(1.0, min(8.0, math.hypot(*self.state.last_motion) * 0.35))
            if step >= threshold:
                self.state.trajectory.append((self.state.x, self.state.y))
        if len(self.state.trajectory) > 5000:
            self.state.trajectory = self.state.trajectory[-5000:]

    def _project_current_points(self, points: np.ndarray) -> np.ndarray:
        homogeneous = np.column_stack([points.astype(np.float64), np.ones(len(points), dtype=np.float64)])
        projected = (self.world_from_current @ homogeneous.T).T
        denom = np.maximum(1e-9, projected[:, 2:3])
        return projected[:, :2] / denom

    def _refresh_features(self, gray: np.ndarray, current_points: np.ndarray) -> np.ndarray | None:
        if len(current_points) >= self.redetect_below:
            return current_points.reshape(-1, 1, 2).astype(np.float32)

        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for point in current_points.astype(np.int32):
            cv2.circle(mask, (int(point[0]), int(point[1])), 9, 0, -1)
        detected = self._detect_features(gray, mask=mask)
        if detected is None or len(detected) == 0:
            return current_points.reshape(-1, 1, 2).astype(np.float32) if len(current_points) else None
        if len(current_points) == 0:
            return detected.astype(np.float32)
        combined = np.vstack([current_points.reshape(-1, 2), detected.reshape(-1, 2)])
        if len(combined) > self.max_points:
            combined = combined[: self.max_points]
        return combined.reshape(-1, 1, 2).astype(np.float32)

    def _robust_motion(self, old: np.ndarray, new: np.ndarray) -> tuple[float, float]:
        if len(old) == 0:
            return 0.0, 0.0
        delta = new - old
        if len(delta) < 8:
            median = np.median(delta, axis=0)
            return float(median[0]), float(median[1])
        median = np.median(delta, axis=0)
        distance = np.linalg.norm(delta - median, axis=1)
        threshold = max(2.0, float(np.percentile(distance, 70)) * 1.7)
        inliers = delta[distance <= threshold]
        if len(inliers) == 0:
            return float(median[0]), float(median[1])
        motion = np.median(inliers, axis=0)
        return float(motion[0]), float(motion[1])

    def _update_telemetry_state(self, telemetry: object | None) -> None:
        if telemetry is None or not getattr(telemetry, "is_fresh", False):
            self.last_telemetry_summary = ""
            return
        yaw_rad = getattr(telemetry, "yaw_rad", None)
        if yaw_rad is not None and self.reference_yaw_rad is None:
            self.reference_yaw_rad = float(yaw_rad)
        altitude = getattr(telemetry, "altitude_m", None)
        if altitude is not None:
            if self.last_altitude_m is not None:
                self.state.z = float(altitude) - self.last_altitude_m
            else:
                self.state.z = 0.0
            self.last_altitude_m = float(altitude)
        self.last_telemetry_summary = telemetry.summary()

    def _trajectory_to_canvas(self, x: float, y: float, size: int) -> tuple[int, int]:
        if self.state.trajectory:
            max_extent = max(max(abs(px), abs(py)) for px, py in self.state.trajectory)
        else:
            max_extent = max(abs(x), abs(y))
        scale = (size * 0.42) / max(1.0, max_extent)
        return int(size * 0.5 + x * scale), int(size * 0.5 - y * scale)

    def _draw_tracks(self, frame: np.ndarray, old: np.ndarray, new: np.ndarray, errors: np.ndarray) -> None:
        if len(old) == 0:
            return
        del errors
        step = max(1, len(old) // 120)
        for old_pt, new_pt in zip(old[::step], new[::step]):
            x0, y0 = old_pt.astype(int)
            x1, y1 = new_pt.astype(int)
            cv2.line(frame, (x0, y0), (x1, y1), (65, 185, 118), 1, cv2.LINE_AA)
            cv2.circle(frame, (x1, y1), 2, (35, 80, 230), -1, cv2.LINE_AA)

    def _draw_overlay(self, frame: np.ndarray) -> None:
        lines = [
            "Optical-flow aircraft trajectory",
            f"FPS {self.state.fps:4.1f}",
            f"features {self.state.tracked_points}",
            f"x={self.state.x:+.1f}px y={self.state.y:+.1f}px",
            f"motion dx={self.state.last_motion[0]:+.2f} dy={self.state.last_motion[1]:+.2f}",
        ]
        if self.last_telemetry_summary:
            lines.append(self.last_telemetry_summary[:86])
        draw_status_overlay(frame, lines)

    def _update_fps(self) -> None:
        now = time.perf_counter()
        dt = max(1e-6, now - self._last_time)
        instant = 1.0 / dt
        self.state.fps = instant if self.state.fps <= 0 else self.state.fps * 0.85 + instant * 0.15
        self._last_time = now


VisualOdometryMapper = OpticalFlowTrajectoryMapper


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _finite_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
