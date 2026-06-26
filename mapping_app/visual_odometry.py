from __future__ import annotations

import math
import threading
import time
from typing import Any

import cv2
import numpy as np

from .backends.base import BackendAvailability, MappingState
from experiments.offline_stitching.pipeline import (
    _build_ecc_candidates,
    auto_crop_panorama,
)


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
        max_points: int = 220,
        min_points: int = 45,
        mosaic_size: int = 2400,
        history_limit: int = 9,
        recompose_interval: int = 30,
        target_width: int = 480,
        align_interval: int = 5,
        mosaic_interval: int = 4,
        high_quality_interval: int = 90,
    ) -> None:
        self.map_size = int(map_size)
        self.pixels_to_map = float(pixels_to_map)
        self.max_points = int(max_points)
        self.min_points = int(min_points)
        self.mosaic_size = int(max(1200, mosaic_size))
        self.history_limit = int(max(4, history_limit))
        self.recompose_interval = int(max(1, recompose_interval))
        self.target_width = int(max(320, target_width))
        self.align_interval = int(max(1, align_interval))
        self.mosaic_interval = int(max(1, mosaic_interval))
        self.high_quality_interval = int(max(self.recompose_interval, high_quality_interval))
        self.prev_gray: np.ndarray | None = None
        self.prev_align_gray: np.ndarray | None = None
        self.prev_points: np.ndarray | None = None
        self.frame_size: tuple[int, int] | None = None
        self.current_to_mosaic = np.eye(3, dtype=np.float64)
        self.reference_yaw_rad: float | None = None
        self.last_yaw_rad: float | None = None
        self.last_altitude_m: float | None = None
        self.last_telemetry_summary = ""
        self.mosaic = np.full((self.mosaic_size, self.mosaic_size, 3), 242, dtype=np.uint8)
        self.mosaic_weight = np.zeros((self.mosaic_size, self.mosaic_size), dtype=np.uint8)
        self.mosaic_confidence = np.zeros((self.mosaic_size, self.mosaic_size), dtype=np.float32)
        self.live_panorama = np.full((self.map_size, self.map_size, 3), 242, dtype=np.uint8)
        self.live_variant = "booting"
        self.live_explored_pixels = 0
        self.frame_history: list[np.ndarray] = []
        self.transform_history: list[np.ndarray] = []
        self._pending_history_transform = np.eye(3, dtype=np.float64)
        self._hq_lock = threading.Lock()
        self._hq_thread: threading.Thread | None = None
        self._hq_result: tuple[np.ndarray, str, int] | None = None
        self._hq_generation = 0
        self._last_hq_request_frame = -10_000
        self._frame_confidence_cache: dict[tuple[int, int], np.ndarray] = {}
        self._quality_mask_cache: np.ndarray | None = None
        self._quality_pixels_cache = 0
        self._quality_bounds_cache: tuple[int, int, int, int] | None = None
        self._quality_dirty = True
        self.state = self._new_state("waiting for first frame")
        self._last_time = time.perf_counter()
        self.feature_params: dict[str, Any] = {
            "maxCorners": self.max_points,
            "qualityLevel": 0.01,
            "minDistance": 8,
            "blockSize": 7,
        }
        self.lk_params: dict[str, Any] = {
            "winSize": (21, 21),
            "maxLevel": 2,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.03),
        }

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_align_gray = None
        self.prev_points = None
        self.frame_size = None
        self.current_to_mosaic = np.eye(3, dtype=np.float64)
        self.reference_yaw_rad = None
        self.last_yaw_rad = None
        self.last_altitude_m = None
        self.last_telemetry_summary = ""
        self.mosaic = np.full((self.mosaic_size, self.mosaic_size, 3), 242, dtype=np.uint8)
        self.mosaic_weight = np.zeros((self.mosaic_size, self.mosaic_size), dtype=np.uint8)
        self.mosaic_confidence = np.zeros((self.mosaic_size, self.mosaic_size), dtype=np.float32)
        self.live_panorama = np.full((self.map_size, self.map_size, 3), 242, dtype=np.uint8)
        self.live_variant = "booting"
        self.live_explored_pixels = 0
        self.frame_history = []
        self.transform_history = []
        self._pending_history_transform = np.eye(3, dtype=np.float64)
        with self._hq_lock:
            self._hq_generation += 1
            self._hq_result = None
            self._last_hq_request_frame = -10_000
        self._frame_confidence_cache.clear()
        self._invalidate_quality_cache()
        self.state = self._new_state("mosaic reset; waiting for first frame")
        self._last_time = time.perf_counter()

    def availability(self) -> BackendAvailability:
        return BackendAvailability(self.name, True, "OpenCV mosaic fallback is always available")

    def close(self) -> None:
        with self._hq_lock:
            self._hq_generation += 1
            self._hq_result = None
        return None

    def update(self, frame: np.ndarray, telemetry: object | None = None) -> tuple[np.ndarray, np.ndarray, MappingState]:
        frame = self._resize_frame(frame)
        self._update_telemetry_state(telemetry)
        frame_index = self.state.frame_index
        build_map_this_frame = (
            frame_index == 0
            or (frame_index % self.mosaic_interval) == 0
            or (frame_index % self.recompose_interval) == 0
        )
        align_this_frame = frame_index > 0 and (frame_index % self.align_interval) == 0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        align_gray = self._quick_align_gray(frame)
        map_frame = self._prepare_map_frame(frame) if build_map_this_frame else None
        debug = frame.copy()

        if self.prev_gray is None:
            first_map_frame = map_frame if map_frame is not None else self._prepare_map_frame(frame)
            self._initialize_mosaic(first_map_frame)
            self.prev_gray = gray
            self.prev_align_gray = align_gray
            self.prev_points = self._detect_features(gray)
            self.frame_history = [first_map_frame.copy()]
            self.transform_history = [np.eye(3, dtype=np.float64)]
            self._pending_history_transform = np.eye(3, dtype=np.float64)
            self._refresh_live_panorama(force=True)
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

        if align_this_frame and self.prev_align_gray is not None:
            align_scale = frame.shape[1] / max(1, align_gray.shape[1])
            ecc_transform = self._estimate_fast_ecc_transform(self.prev_align_gray, align_gray, scale=align_scale)
            ecc_motion = math.hypot(float(ecc_transform[0, 2]), float(ecc_transform[1, 2]))
            if ecc_motion <= 28.0:
                frame_transform = self._blend_live_transform(frame_transform, ecc_transform)

        frame_transform = self._apply_inertial_rotation_hint(frame_transform, telemetry)

        self._integrate_transform(frame_transform)
        if build_map_this_frame and map_frame is not None:
            self._blend_frame_into_mosaic(map_frame)
        self._update_pose_from_transform(motion)
        self._pending_history_transform = frame_transform @ self._pending_history_transform
        if build_map_this_frame and map_frame is not None:
            self._append_live_history(
                map_frame,
                self._pending_history_transform,
                force=(frame_index % self.recompose_interval) == 0,
            )
            self._pending_history_transform = np.eye(3, dtype=np.float64)
        else:
            self._apply_high_quality_result()
        self._draw_tracks(debug, good_old, good_new)
        self.prev_gray = gray
        self.prev_align_gray = align_gray
        if len(good_new) < self.min_points:
            self.prev_points = self._detect_features(gray)
        else:
            self.prev_points = good_new.reshape(-1, 1, 2).astype(np.float32)
        self.state.tracked_points = int(0 if self.prev_points is None else len(self.prev_points))
        self.state.frame_index += 1
        self.state.last_motion = motion
        explored = self._quality_pixels()
        imu_suffix = f"; {self.last_telemetry_summary}" if self.last_telemetry_summary else ""
        self.state.status = (
            f"live best-map {self.live_variant}; inliers={inliers} explored={self.live_explored_pixels // 1000}k px"
            f"; fallback={explored // 1000}k px{imu_suffix}"
        )
        self._update_fps()
        self._draw_overlay(debug)
        return debug, self.render_map(), self.state

    def render_map(self) -> np.ndarray:
        if self.live_panorama is not None and self.live_panorama.size > 0 and self.live_explored_pixels > 0:
            return self.live_panorama.copy()
        stable = self._quality_mask()
        x0, y0, x1, y1 = self._active_bounds(margin=90)
        cropped = self.mosaic[y0:y1, x0:x1].copy()
        stable_crop = stable[y0:y1, x0:x1]
        cropped[~stable_crop] = 242
        self._draw_mosaic_guides(cropped, offset=(x0, y0))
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
        target_width = self.target_width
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

    def _blend_live_transform(self, visual: np.ndarray, ecc: np.ndarray) -> np.ndarray:
        result = visual.copy()
        result[0, 2] = float(visual[0, 2]) * 0.35 + float(ecc[0, 2]) * 0.65
        result[1, 2] = float(visual[1, 2]) * 0.35 + float(ecc[1, 2]) * 0.65
        return result

    def _quick_align_gray(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape[1] > 240:
            scale = 240.0 / float(gray.shape[1])
            gray = cv2.resize(gray, (240, max(1, int(gray.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        gray = cv2.equalizeHist(gray)
        return cv2.GaussianBlur(gray, (3, 3), 0)

    def _prepare_map_frame(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        p2, p995 = np.percentile(l_channel, [2.0, 99.5])
        stretched = np.clip((l_channel.astype(np.float32) - p2) * (150.0 / max(1.0, p995 - p2)) + 10.0, 0.0, 190.0)
        stretched_u8 = stretched.astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=0.9, tileGridSize=(8, 8))
        l_out = clahe.apply(stretched_u8)
        l_out = cv2.bilateralFilter(l_out, 5, 28, 28)
        return cv2.cvtColor(cv2.merge([l_out, a_channel, b_channel]), cv2.COLOR_LAB2BGR)

    def _estimate_fast_ecc_transform(self, prev_gray: np.ndarray, gray: np.ndarray, *, scale: float) -> np.ndarray:
        warp = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 1e-4)
        try:
            shift, response = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(gray))
            if response >= 0.02:
                warp[0, 2] = float(shift[0])
                warp[1, 2] = float(shift[1])
                cv2.findTransformECC(prev_gray, gray, warp, cv2.MOTION_TRANSLATION, criteria, None, 3)
        except cv2.error:
            warp[:] = np.eye(2, 3, dtype=np.float32)
        transform = np.eye(3, dtype=np.float64)
        transform[:2, :] = warp.astype(np.float64)
        transform[0, 2] *= float(scale)
        transform[1, 2] *= float(scale)
        return transform

    def _append_live_history(self, frame: np.ndarray, prev_to_current: np.ndarray, *, force: bool = False) -> None:
        if not self.transform_history:
            self.transform_history = [np.eye(3, dtype=np.float64)]
        try:
            current_to_prev = np.linalg.inv(prev_to_current)
        except np.linalg.LinAlgError:
            current_to_prev = np.eye(3, dtype=np.float64)
        absolute = self.transform_history[-1] @ current_to_prev
        self.frame_history.append(frame.copy())
        self.transform_history.append(absolute)
        if len(self.frame_history) > self.history_limit:
            self.frame_history = self.frame_history[-self.history_limit :]
            self.transform_history = self.transform_history[-self.history_limit :]
            anchor_inv = np.linalg.inv(self.transform_history[0])
            self.transform_history = [anchor_inv @ transform for transform in self.transform_history]
        self._refresh_live_panorama(force=force)

    def _refresh_live_panorama(self, *, force: bool = False) -> None:
        self._apply_high_quality_result()
        if len(self.frame_history) < 2:
            if self.frame_history:
                self.live_panorama = self._fit_map_output(self.frame_history[-1])
                self.live_explored_pixels = int(np.count_nonzero(cv2.cvtColor(self.live_panorama, cv2.COLOR_BGR2GRAY) > 6))
                self.live_variant = "single_frame"
            return
        if not force and (self.state.frame_index % self.recompose_interval) != 0:
            self._maybe_start_high_quality_recompose()
            return
        candidates = _build_ecc_candidates(
            self.frame_history,
            self.transform_history,
            include_heavy_candidates=False,
            only_variants={"strip_hard_clean"},
        )
        if not candidates:
            return
        best = self._select_live_candidate(candidates)
        panorama = self._crop_live_panorama(best["panorama"])
        self.live_panorama = self._fit_map_output(panorama)
        self.live_variant = str(best["variant"])
        gray = cv2.cvtColor(self.live_panorama, cv2.COLOR_BGR2GRAY)
        self.live_explored_pixels = int(np.count_nonzero(gray > 6))
        self._maybe_start_high_quality_recompose()

    def _maybe_start_high_quality_recompose(self) -> None:
        if self.state.frame_index < self.recompose_interval:
            return
        if len(self.frame_history) < min(6, self.history_limit):
            return
        if self.state.frame_index - self._last_hq_request_frame < self.high_quality_interval:
            return
        with self._hq_lock:
            running = self._hq_thread is not None and self._hq_thread.is_alive()
            if running:
                return
            self._last_hq_request_frame = self.state.frame_index
            generation = self._hq_generation
        frames = [frame.copy() for frame in self.frame_history]
        transforms = [transform.copy() for transform in self.transform_history]
        worker = threading.Thread(
            target=self._run_high_quality_recompose,
            args=(frames, transforms, generation),
            name="mapping-graphcut-worker",
            daemon=True,
        )
        with self._hq_lock:
            self._hq_thread = worker
        worker.start()

    def _run_high_quality_recompose(
        self,
        frames: list[np.ndarray],
        transforms: list[np.ndarray],
        generation: int,
    ) -> None:
        try:
            candidates = _build_ecc_candidates(
                frames,
                transforms,
                include_heavy_candidates=False,
                only_variants={"strip_hard_clean"},
            )
        except Exception:
            candidates = []
        if not candidates:
            return
        best = candidates[0]
        panorama = self._crop_live_panorama(best["panorama"])
        fitted = self._fit_map_output(panorama)
        gray = cv2.cvtColor(fitted, cv2.COLOR_BGR2GRAY)
        explored_pixels = int(np.count_nonzero(gray > 6))
        variant = str(best["variant"])
        with self._hq_lock:
            if generation != self._hq_generation:
                return
            self._hq_result = (fitted, variant, explored_pixels)

    def _apply_high_quality_result(self) -> None:
        with self._hq_lock:
            result = self._hq_result
            self._hq_result = None
        if result is None:
            return
        panorama, variant, explored_pixels = result
        if explored_pixels <= 0:
            return
        self.live_panorama = panorama
        self.live_variant = variant
        self.live_explored_pixels = explored_pixels

    def _select_live_candidate(self, candidates: list[dict[str, object]]) -> dict[str, object]:
        strip_candidates = [candidate for candidate in candidates if str(candidate.get("variant", "")).startswith("strip")]
        gray_frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in self.frame_history[-min(4, len(self.frame_history)) :]]
        texture = float(np.median([gray.std() for gray in gray_frames])) if gray_frames else 0.0
        stable_candidates = [candidate for candidate in candidates if candidate.get("variant") == "strip_stable"]
        if texture >= 24.0 and stable_candidates:
            return stable_candidates[0]
        if texture >= 18.0 and strip_candidates:
            return max(strip_candidates, key=lambda item: float(item.get("score_anti_ghost", item["score"])))
        return max(candidates, key=lambda item: float(item.get("score_anti_ghost", item["score"])))

    def _fit_map_output(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            return np.full((self.map_size, self.map_size, 3), 242, dtype=np.uint8)
        image = self._crop_display_content(image)
        h, w = image.shape[:2]
        scale = min(self.map_size / max(1, w), self.map_size / max(1, h))
        resized = cv2.resize(
            image,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.full((self.map_size, self.map_size, 3), 242, dtype=np.uint8)
        rh, rw = resized.shape[:2]
        y0 = (self.map_size - rh) // 2
        x0 = (self.map_size - rw) // 2
        canvas[y0 : y0 + rh, x0 : x0 + rw] = resized
        return self._enhance_map_display(canvas)

    def _crop_display_content(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        valid = (gray > 5) & (gray < 245)
        if int(np.count_nonzero(valid)) < 600:
            return image
        kernel = np.ones((5, 5), dtype=np.uint8)
        valid = cv2.morphologyEx(valid.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel) > 0
        ys, xs = np.where(valid)
        if len(xs) == 0 or len(ys) == 0:
            return image
        margin = 3
        x0 = int(max(0, xs.min() - margin))
        y0 = int(max(0, ys.min() - margin))
        x1 = int(min(image.shape[1], xs.max() + margin + 1))
        y1 = int(min(image.shape[0], ys.max() + margin + 1))
        if x1 - x0 < 24 or y1 - y0 < 24:
            return image
        return image[y0:y1, x0:x1].copy()

    def _crop_live_panorama(self, image: np.ndarray) -> np.ndarray:
        cropped = auto_crop_panorama(image)
        if cropped is None or cropped.size == 0:
            return cropped
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        mask = (gray > 4) & (gray < 245)
        if int(np.count_nonzero(mask)) < 800:
            return cropped
        kernel = np.ones((5, 5), dtype=np.uint8)
        core = cv2.erode(mask.astype(np.uint8) * 255, kernel, iterations=1) > 0
        ys, xs = np.where(core if np.any(core) else mask)
        if len(xs) == 0 or len(ys) == 0:
            return cropped
        x0 = int(max(0, xs.min() - 2))
        y0 = int(max(0, ys.min() - 2))
        x1 = int(min(cropped.shape[1], xs.max() + 3))
        y1 = int(min(cropped.shape[0], ys.max() + 3))
        if x1 <= x0 or y1 <= y0:
            return cropped
        result = cropped[y0:y1, x0:x1].copy()
        return self._trim_dirty_border(result)

    def _trim_dirty_border(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if h < 80 or w < 80:
            return image
        trim_x = min(max(4, int(round(w * 0.055))), max(4, w // 8))
        trim_y = min(max(4, int(round(h * 0.05))), max(4, h // 8))
        if w - trim_x * 2 < 48 or h - trim_y * 2 < 48:
            return image
        return image[trim_y : h - trim_y, trim_x : w - trim_x].copy()

    def _enhance_map_display(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        valid = (gray > 4) & (gray < 235)
        if int(np.count_nonzero(valid)) < 800:
            return image
        kernel = np.ones((7, 7), dtype=np.uint8)
        valid = cv2.erode(valid.astype(np.uint8) * 255, kernel, iterations=1) > 0
        if int(np.count_nonzero(valid)) < 800:
            return image
        valid = self._largest_valid_component(valid)

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        valid_luma = l_channel[valid]
        low, high = np.percentile(valid_luma, [3.0, 98.5])
        if high - low < 18.0:
            center = float(np.median(valid_luma))
            low = max(0.0, center - 18.0)
            high = min(255.0, center + 62.0)
        stretched = np.clip((l_channel.astype(np.float32) - low) * (190.0 / max(1.0, high - low)) + 14.0, 0.0, 210.0)
        stretched_u8 = stretched.astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=0.85, tileGridSize=(8, 8))
        enhanced_luma = clahe.apply(stretched_u8)

        l_out = l_channel.copy()
        l_out[valid] = enhanced_luma[valid]
        a_out = a_channel.copy()
        b_out = b_channel.copy()
        a_out[valid] = np.clip(128.0 + (a_out[valid].astype(np.float32) - 128.0) * 0.72, 0.0, 255.0).astype(np.uint8)
        b_out[valid] = np.clip(128.0 + (b_out[valid].astype(np.float32) - 128.0) * 0.72, 0.0, 255.0).astype(np.uint8)
        enhanced = cv2.cvtColor(cv2.merge([l_out, a_out, b_out]), cv2.COLOR_LAB2BGR)
        smoothed = cv2.bilateralFilter(enhanced, 5, 36, 36)
        output = image.copy()
        output[valid] = smoothed[valid]
        output[~valid] = 242
        return output

    def _largest_valid_component(self, valid: np.ndarray) -> np.ndarray:
        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(valid.astype(np.uint8), 8)
        if count <= 1:
            return valid
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[largest, cv2.CC_STAT_AREA])
        if area < 800:
            return valid
        return labels == largest

    def _blend_frame_into_mosaic(self, frame: np.ndarray) -> None:
        self._ensure_current_view_inside(frame.shape[:2])
        roi = self._current_frame_roi(frame.shape[:2], margin=3)
        if roi is None:
            return
        x0, y0, x1, y1 = roi
        roi_width = x1 - x0
        roi_height = y1 - y0
        local_transform = self.current_to_mosaic.copy()
        local_transform[0, 2] -= x0
        local_transform[1, 2] -= y0
        size = (roi_width, roi_height)
        warped = cv2.warpPerspective(
            frame,
            local_transform,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        mask_source = np.full(frame.shape[:2], 255, dtype=np.uint8)
        mask = cv2.warpPerspective(
            mask_source,
            local_transform,
            size,
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        confidence = self._frame_confidence(frame.shape[:2])
        warped_confidence = cv2.warpPerspective(
            confidence,
            local_transform,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        active = (mask > 0) & (warped_confidence > 1e-3)
        if not np.any(active):
            return
        mosaic_view = self.mosaic[y0:y1, x0:x1]
        weight_view = self.mosaic_weight[y0:y1, x0:x1]
        confidence_view = self.mosaic_confidence[y0:y1, x0:x1]
        fresh = active & (weight_view == 0)
        if np.any(fresh):
            mosaic_view[fresh] = warped[fresh]
            confidence_view[fresh] = warped_confidence[fresh]
        overlap = active & (weight_view > 0)
        if np.any(overlap):
            overlap_idx = np.flatnonzero(overlap)
            mosaic_flat = mosaic_view.reshape(-1, 3)
            warped_flat = warped.reshape(-1, 3)
            confidence_flat = confidence_view.reshape(-1)
            warped_confidence_flat = warped_confidence.reshape(-1)

            existing_confidence = confidence_flat[overlap_idx]
            incoming_confidence = warped_confidence_flat[overlap_idx]
            existing_rgb = mosaic_flat[overlap_idx].astype(np.float32)
            incoming_rgb = warped_flat[overlap_idx].astype(np.float32)
            confidence_gap = incoming_confidence - existing_confidence
            color_gap = np.linalg.norm(incoming_rgb - existing_rgb, axis=1)

            replace_new = (confidence_gap > 0.08) | ((color_gap > 28.0) & (confidence_gap > 0.0))
            blend = (~replace_new) & (np.abs(confidence_gap) <= 0.08) & (color_gap < 28.0)

            if np.any(replace_new):
                replace_idx = overlap_idx[replace_new]
                mosaic_flat[replace_idx] = warped_flat[replace_idx]
                confidence_flat[replace_idx] = warped_confidence_flat[replace_idx]

            if np.any(blend):
                blend_idx = overlap_idx[blend]
                alpha = warped_confidence_flat[blend_idx] / np.maximum(
                    1e-6,
                    warped_confidence_flat[blend_idx] + confidence_flat[blend_idx],
                )
                blended = (
                    mosaic_flat[blend_idx].astype(np.float32) * (1.0 - alpha[:, None])
                    + warped_flat[blend_idx].astype(np.float32) * alpha[:, None]
                )
                mosaic_flat[blend_idx] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
                confidence_flat[blend_idx] = np.maximum(confidence_flat[blend_idx], warped_confidence_flat[blend_idx])
        weight_view[active] = np.clip(weight_view[active].astype(np.uint16) + 1, 0, 255).astype(np.uint8)
        self._invalidate_quality_cache()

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
        self.mosaic_confidence = cv2.warpPerspective(
            self.mosaic_confidence,
            shift,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        self._invalidate_quality_cache()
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

    def _active_bounds(self, *, margin: int, active_mask: np.ndarray | None = None) -> tuple[int, int, int, int]:
        if active_mask is None:
            if self._quality_bounds_cache is None:
                mask = self._quality_mask()
                ys, xs = np.where(mask)
                if len(xs) == 0 or len(ys) == 0:
                    center = self.mosaic_size // 2
                    half = min(self.map_size, self.mosaic_size) // 2
                    self._quality_bounds_cache = (center - half, center - half, center + half, center + half)
                else:
                    self._quality_bounds_cache = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            base_x0, base_y0, base_x1, base_y1 = self._quality_bounds_cache
            x0 = int(max(0, base_x0 - margin))
            y0 = int(max(0, base_y0 - margin))
            x1 = int(min(self.mosaic_size, base_x1 + margin))
            y1 = int(min(self.mosaic_size, base_y1 + margin))
            return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)

        ys, xs = np.where(active_mask)
        if len(xs) == 0 or len(ys) == 0:
            center = self.mosaic_size // 2
            half = min(self.map_size, self.mosaic_size) // 2
            return center - half, center - half, center + half, center + half
        x0 = int(max(0, xs.min() - margin))
        y0 = int(max(0, ys.min() - margin))
        x1 = int(min(self.mosaic_size, xs.max() + margin))
        y1 = int(min(self.mosaic_size, ys.max() + margin))
        return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)

    def _frame_confidence(self, frame_shape: tuple[int, int]) -> np.ndarray:
        cached = self._frame_confidence_cache.get(frame_shape)
        if cached is not None:
            return cached

        height, width = frame_shape
        window_y = np.hanning(height) if height > 2 else np.ones(height, dtype=np.float32)
        window_x = np.hanning(width) if width > 2 else np.ones(width, dtype=np.float32)
        confidence = np.outer(window_y, window_x).astype(np.float32)
        max_value = float(confidence.max())
        if max_value <= 1e-6:
            confidence.fill(1.0)
        else:
            confidence /= max_value
        confidence = 0.08 + confidence * 0.92
        self._frame_confidence_cache[frame_shape] = confidence
        return confidence

    def _quality_mask(self) -> np.ndarray:
        if self._quality_mask_cache is None or self._quality_dirty:
            self._quality_mask_cache = (self.mosaic_confidence >= 0.16) | (
                (self.mosaic_weight >= 3) & (self.mosaic_confidence >= 0.08)
            )
            self._quality_pixels_cache = int(np.count_nonzero(self._quality_mask_cache))
            self._quality_dirty = False
        return self._quality_mask_cache

    def _quality_pixels(self) -> int:
        self._quality_mask()
        return self._quality_pixels_cache

    def _invalidate_quality_cache(self) -> None:
        self._quality_mask_cache = None
        self._quality_pixels_cache = 0
        self._quality_bounds_cache = None
        self._quality_dirty = True

    def _current_frame_roi(self, frame_shape: tuple[int, int], *, margin: int = 0) -> tuple[int, int, int, int] | None:
        corners = self._project_frame_corners(frame_shape)
        if corners.size == 0:
            return None
        min_xy = np.floor(corners.min(axis=0) - margin).astype(np.int32)
        max_xy = np.ceil(corners.max(axis=0) + margin).astype(np.int32)
        x0 = int(max(0, min_xy[0]))
        y0 = int(max(0, min_xy[1]))
        x1 = int(min(self.mosaic_size, max_xy[0]))
        y1 = int(min(self.mosaic_size, max_xy[1]))
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    def _draw_mosaic_guides(self, image: np.ndarray, *, offset: tuple[int, int] = (0, 0)) -> None:
        origin = self.mosaic_size * 0.5
        ox, oy = offset
        points = [(int(origin + x - ox), int(origin + y - oy)) for x, y in self.state.trajectory]
        if len(points) > 1:
            cv2.polylines(image, [np.asarray(points, dtype=np.int32)], False, (44, 116, 214), 4, cv2.LINE_AA)
        if self.frame_size is not None:
            corners = self._project_frame_corners((self.frame_size[1], self.frame_size[0])).astype(np.int32)
            corners[:, 0] -= ox
            corners[:, 1] -= oy
            cv2.polylines(image, [corners], True, (32, 40, 230), 3, cv2.LINE_AA)
        pos = (int(origin + self.state.x - ox), int(origin + self.state.y - oy))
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
        explored = self._quality_pixels()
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
