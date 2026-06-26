from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time
import tkinter as tk
from typing import Any

import cv2
import numpy as np
import yaml

from mapping_app.sources import SOURCE_CHOICES, build_source, resolve_video_source_config


DEFAULT_CONTROL_HOST = "madflight.local"
DEFAULT_CONTROL_PORT = 4210
DISCOVERY_HOSTS = {"madflight.local", "madflight"}
FALLBACK_CONTROL_HOSTS = ("192.168.10.20", "192.168.4.1")
RENESAS_AGENT_SRC = Path(r"D:\KAI\Desktop\Project\RA-rensen\renesas-agent\upmachine_demo_pre\src")
TARGET_MODE_CHOICES = ("red-ball", "roi")
TRACKER_CHOICES = ("auto", "uetrack-auto", "uetrack", "csrt", "kcf", "mil", "mosse")
UE_TRACK_ROOT = Path("external") / "UETrack"
DEFAULT_UETRACK_CONFIG = "uetrack_tiny"
DEFAULT_UETRACK_MODEL_DIR = Path(r"E:\AI\models\UETrack\hf\uetrack")


@dataclass(frozen=True)
class RedBallDetection:
    found: bool
    center_x: float = 0.0
    center_y: float = 0.0
    radius: float = 0.0
    area: float = 0.0
    confidence: float = 0.0
    circularity: float = 0.0
    fill_ratio: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass(frozen=True)
class ControlCommand:
    armed: bool = False
    flightmode: int = 2
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    vspeed: float = 0.0
    target_found: bool = False
    reason: str = "idle"


class RedBallDetector:
    """Detect a solid red ball with HSV thresholding and contour scoring."""

    def __init__(
        self,
        *,
        sat_min: int = 80,
        val_min: int = 45,
        min_area: float = 120.0,
        max_area_ratio: float = 0.35,
        min_radius: float = 5.0,
        min_circularity: float = 0.45,
        min_red_fill: float = 0.52,
        min_red_dominance: float = 22.0,
        morphology: int = 5,
    ) -> None:
        self.sat_min = int(sat_min)
        self.val_min = int(val_min)
        self.min_area = float(min_area)
        self.max_area_ratio = float(max_area_ratio)
        self.min_radius = float(min_radius)
        self.min_circularity = float(min_circularity)
        self.min_red_fill = float(min_red_fill)
        self.min_red_dominance = float(min_red_dominance)
        self.morphology = int(morphology)

    def detect(self, frame: np.ndarray) -> RedBallDetection:
        if frame is None or frame.size == 0:
            return RedBallDetection(found=False)

        height, width = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        lower_red_1 = np.array([0, self.sat_min, self.val_min], dtype=np.uint8)
        upper_red_1 = np.array([12, 255, 255], dtype=np.uint8)
        lower_red_2 = np.array([168, self.sat_min, self.val_min], dtype=np.uint8)
        upper_red_2 = np.array([179, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_red_1, upper_red_1) | cv2.inRange(hsv, lower_red_2, upper_red_2)

        if self.morphology > 1:
            kernel_size = self.morphology if self.morphology % 2 == 1 else self.morphology + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(max(1, width * height))
        max_area = frame_area * self.max_area_ratio

        best: RedBallDetection | None = None
        best_score = -1.0
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area or area > max_area:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius < self.min_radius:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 0.0:
                continue
            circularity = float(4.0 * math.pi * area / (perimeter * perimeter))
            if circularity < self.min_circularity:
                continue
            circle_area = max(1.0, math.pi * radius * radius)
            fill_ratio = max(0.0, min(1.0, area / circle_area))
            if fill_ratio < 0.35:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            roi = frame[y : y + h, x : x + w]
            roi_mask = mask[y : y + h, x : x + w]
            red_pixels = int(cv2.countNonZero(roi_mask))
            red_fill = red_pixels / max(1.0, float(w * h))
            if red_fill < self.min_red_fill:
                continue
            if roi.size:
                red_region = roi[roi_mask > 0]
                if red_region.size:
                    mean_bgr = np.mean(red_region, axis=0)
                    red_dominance = float(mean_bgr[2] - max(mean_bgr[1], mean_bgr[0]))
                    if red_dominance < self.min_red_dominance:
                        continue
            area_score = min(1.0, area / max(self.min_area * 10.0, 1.0))
            confidence = max(
                0.0,
                min(
                    1.0,
                    0.40 * area_score
                    + 0.35 * min(1.0, circularity)
                    + 0.15 * min(1.0, fill_ratio / 0.75)
                    + 0.10 * min(1.0, red_fill / 0.75),
                ),
            )
            score = area * (0.30 + 0.35 * min(1.0, circularity) + 0.20 * fill_ratio + 0.15 * min(1.0, red_fill))
            detection = RedBallDetection(
                found=True,
                center_x=float(cx),
                center_y=float(cy),
                radius=float(radius),
                area=area,
                confidence=confidence,
                circularity=circularity,
                fill_ratio=fill_ratio,
                bbox=(int(x), int(y), int(w), int(h)),
            )
            if score > best_score:
                best_score = score
                best = detection

        return best or RedBallDetection(found=False)


class SelectedObjectTracker:
    """Track a user-selected ROI with UETrack or an OpenCV fallback."""

    def __init__(
        self,
        *,
        tracker_type: str = "auto",
        min_size: int = 12,
        max_center_jump_ratio: float = 0.75,
        max_area_ratio_change: float = 3.0,
        edge_margin_px: int = 8,
        min_confidence: float = 0.35,
        min_edge_confidence: float = 0.55,
        appearance_blend: float = 0.20,
        min_hist_similarity: float = 0.35,
        reacquire_search_scale: float = 3.0,
        reacquire_step_px: int = 8,
        reacquire_min_hist_similarity: float = 0.45,
        uetrack_root: Path | None = None,
        uetrack_config: str = DEFAULT_UETRACK_CONFIG,
        uetrack_checkpoint: str = "",
        uetrack_device: str = "auto",
    ) -> None:
        self.tracker_type = tracker_type
        self.min_size = max(4, int(min_size))
        self.max_center_jump_ratio = max(0.05, float(max_center_jump_ratio))
        self.max_area_ratio_change = max(1.05, float(max_area_ratio_change))
        self.edge_margin_px = max(0, int(edge_margin_px))
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self.min_edge_confidence = max(self.min_confidence, min(1.0, float(min_edge_confidence)))
        self.appearance_blend = max(0.0, min(1.0, float(appearance_blend)))
        self.min_hist_similarity = max(0.0, min(1.0, float(min_hist_similarity)))
        self.reacquire_search_scale = max(1.1, float(reacquire_search_scale))
        self.reacquire_step_px = max(4, int(reacquire_step_px))
        self.reacquire_min_hist_similarity = max(
            self.min_hist_similarity,
            min(1.0, float(reacquire_min_hist_similarity)),
        )
        self.uetrack_root = Path(uetrack_root) if uetrack_root is not None else UE_TRACK_ROOT
        self.uetrack_config = str(uetrack_config or DEFAULT_UETRACK_CONFIG).strip() or DEFAULT_UETRACK_CONFIG
        self.uetrack_checkpoint = str(uetrack_checkpoint or "").strip()
        self.uetrack_device = str(uetrack_device or "auto").strip().lower() or "auto"
        self._lock = threading.Lock()
        self._tracker: Any = None
        self._bbox: tuple[int, int, int, int] | None = None
        self._pending_bbox: tuple[int, int, int, int] | None = None
        self._last_good_bbox: tuple[int, int, int, int] | None = None
        self._reference_hist: np.ndarray | None = None
        self.active_tracker_name = ""
        self.last_backend_error = ""

    def request_selection(self, bbox: tuple[int, int, int, int]) -> bool:
        clean = self._sanitize_bbox(bbox)
        if clean is None:
            return False
        with self._lock:
            self._pending_bbox = clean
        return True

    def clear(self) -> None:
        with self._lock:
            self._tracker = None
            self._bbox = None
            self._pending_bbox = None
            self._last_good_bbox = None
            self._reference_hist = None
            self.active_tracker_name = ""
            self.last_backend_error = ""

    def has_selection(self) -> bool:
        with self._lock:
            return self._pending_bbox is not None or self._bbox is not None or self._last_good_bbox is not None

    def detect(self, frame: np.ndarray) -> RedBallDetection:
        if frame is None or frame.size == 0:
            return RedBallDetection(found=False)
        with self._lock:
            pending_bbox = self._pending_bbox
            if pending_bbox is not None:
                self._pending_bbox = None
                if self._initialize_locked(frame, pending_bbox):
                    return _detection_from_bbox(self._bbox, confidence=1.0)
                return RedBallDetection(found=False)
            tracker = self._tracker
            previous_bbox = self._bbox
            last_good_bbox = self._last_good_bbox
        if tracker is None:
            return self._try_reacquire(frame, last_good_bbox)
        ok, bbox, confidence = self._tracker_update(tracker, frame)
        if not ok:
            return self._try_reacquire(frame, last_good_bbox)
        clean = self._sanitize_bbox(_round_bbox(bbox), frame_shape=frame.shape)
        if clean is None:
            return self._try_reacquire(frame, last_good_bbox)
        if not self._accept_candidate(frame, clean, previous_bbox, frame.shape, confidence):
            return self._try_reacquire(frame, last_good_bbox)
        with self._lock:
            self._bbox = clean
            self._last_good_bbox = clean
            self._update_reference_hist_locked(frame, clean)
        return _detection_from_bbox(clean, confidence=max(self.min_confidence, confidence))

    def _initialize_locked(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> bool:
        clean = self._sanitize_bbox(bbox, frame_shape=frame.shape)
        if clean is None:
            self._tracker = None
            self._bbox = None
            self.active_tracker_name = ""
            self.last_backend_error = ""
            return False
        tracker, tracker_name, backend_error = self._build_tracker(clean, frame)
        self.last_backend_error = backend_error
        self._tracker = tracker
        self._bbox = clean
        self._last_good_bbox = clean
        self._reference_hist = self._extract_histogram(frame, clean)
        self.active_tracker_name = tracker_name
        return True

    def _build_tracker(
        self,
        bbox: tuple[int, int, int, int],
        frame: np.ndarray,
    ) -> tuple[Any, str, str]:
        normalized = str(self.tracker_type or "auto").strip().lower()
        backend_error = ""
        if normalized in {"uetrack", "uetrack-auto", "auto"}:
            preferred = normalized in {"uetrack", "uetrack-auto"}
            try:
                tracker = _UETrackAdapter(
                    root=self.uetrack_root,
                    config_name=self.uetrack_config,
                    checkpoint_path=self.uetrack_checkpoint,
                    device=self.uetrack_device,
                )
                tracker.init(frame, bbox)
                return tracker, f"uetrack-{tracker.runtime_device}", ""
            except Exception as exc:
                backend_error = _first_line(exc)
                if preferred and normalized == "uetrack":
                    raise RuntimeError(f"UETrack init failed: {backend_error}") from exc
        fallback_type = normalized
        if fallback_type in {"auto", "uetrack-auto", "uetrack"}:
            fallback_type = "auto"
        tracker, tracker_name = _build_opencv_tracker(fallback_type)
        tracker.init(frame, bbox)
        if backend_error:
            tracker_name = f"{tracker_name}-fallback"
        return tracker, tracker_name, backend_error

    def _sanitize_bbox(
        self,
        bbox: tuple[int, int, int, int] | tuple[float, float, float, float],
        *,
        frame_shape: tuple[int, ...] | None = None,
    ) -> tuple[int, int, int, int] | None:
        try:
            x, y, w, h = [int(round(float(value))) for value in bbox]
        except (TypeError, ValueError):
            return None
        if frame_shape is not None:
            height, width = frame_shape[:2]
            x = max(0, min(width - 1, x))
            y = max(0, min(height - 1, y))
            w = min(w, width - x)
            h = min(h, height - y)
        if w < self.min_size or h < self.min_size:
            return None
        return x, y, w, h

    def _tracker_update(self, tracker: Any, frame: np.ndarray) -> tuple[bool, tuple[int, int, int, int], float]:
        output = tracker.update(frame)
        if not isinstance(output, tuple) or not output:
            return False, (0, 0, 0, 0), 0.0
        if len(output) >= 3:
            ok, bbox, confidence = output[0], output[1], output[2]
        else:
            ok, bbox = output[0], output[1]
            confidence = 0.98
        try:
            score = float(confidence)
        except (TypeError, ValueError):
            score = 0.0
        return bool(ok), _round_bbox(bbox), max(0.0, min(1.0, score))

    def _accept_candidate(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
        previous_bbox: tuple[int, int, int, int] | None,
        frame_shape: tuple[int, ...],
        confidence: float,
    ) -> bool:
        if previous_bbox is None:
            return confidence >= self.min_confidence
        if confidence < self.min_confidence:
            return False
        prev_x, prev_y, prev_w, prev_h = previous_bbox
        x, y, w, h = bbox
        prev_cx = prev_x + prev_w / 2.0
        prev_cy = prev_y + prev_h / 2.0
        cx = x + w / 2.0
        cy = y + h / 2.0
        jump = math.hypot(cx - prev_cx, cy - prev_cy)
        jump_limit = max(prev_w, prev_h, w, h) * self.max_center_jump_ratio
        if jump > jump_limit:
            return False
        prev_area = max(1.0, float(prev_w * prev_h))
        area = max(1.0, float(w * h))
        area_ratio = max(area / prev_area, prev_area / area)
        if area_ratio > self.max_area_ratio_change:
            return False
        if self._touches_edge(bbox, frame_shape) and confidence < self.min_edge_confidence:
            return False
        reference_hist = self._reference_hist
        if reference_hist is not None:
            hist = self._extract_histogram(frame, bbox)
            if hist is None:
                return False
            similarity = cv2.compareHist(reference_hist, hist, cv2.HISTCMP_CORREL)
            if similarity < self.min_hist_similarity:
                return False
        return True

    def _update_reference_hist_locked(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> None:
        hist = self._extract_histogram(frame, bbox)
        if hist is None:
            return
        if self._reference_hist is None or self.appearance_blend <= 0.0:
            self._reference_hist = hist
            return
        self._reference_hist = cv2.addWeighted(
            self._reference_hist,
            1.0 - self.appearance_blend,
            hist,
            self.appearance_blend,
            0.0,
        )

    def _try_reacquire(
        self,
        frame: np.ndarray,
        last_good_bbox: tuple[int, int, int, int] | None,
    ) -> RedBallDetection:
        with self._lock:
            self._tracker = None
            self._bbox = None
        if last_good_bbox is None or self._reference_hist is None:
            return RedBallDetection(found=False)
        reacquired = self._search_near_last_bbox(frame, last_good_bbox)
        if reacquired is None:
            return RedBallDetection(found=False)
        with self._lock:
            if not self._initialize_locked(frame, reacquired):
                return RedBallDetection(found=False)
        return _detection_from_bbox(reacquired, confidence=self.reacquire_min_hist_similarity)

    def _search_near_last_bbox(
        self,
        frame: np.ndarray,
        anchor_bbox: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int] | None:
        reference_hist = self._reference_hist
        if reference_hist is None:
            return None
        height, width = frame.shape[:2]
        ax, ay, aw, ah = anchor_bbox
        cx = ax + aw / 2.0
        cy = ay + ah / 2.0
        search_w = max(aw, int(round(aw * self.reacquire_search_scale)))
        search_h = max(ah, int(round(ah * self.reacquire_search_scale)))
        left = max(0, int(round(cx - search_w / 2.0)))
        top = max(0, int(round(cy - search_h / 2.0)))
        right = min(width, int(round(cx + search_w / 2.0)))
        bottom = min(height, int(round(cy + search_h / 2.0)))
        best_bbox: tuple[int, int, int, int] | None = None
        best_similarity = -1.0
        step = self.reacquire_step_px
        max_x = max(left, right - aw)
        max_y = max(top, bottom - ah)
        for y in range(top, max_y + 1, step):
            for x in range(left, max_x + 1, step):
                candidate = self._sanitize_bbox((x, y, aw, ah), frame_shape=frame.shape)
                if candidate is None:
                    continue
                hist = self._extract_histogram(frame, candidate)
                if hist is None:
                    continue
                similarity = float(cv2.compareHist(reference_hist, hist, cv2.HISTCMP_CORREL))
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_bbox = candidate
        if best_bbox is not None:
            bx, by, _bw, _bh = best_bbox
            fine_left = max(left, bx - step)
            fine_top = max(top, by - step)
            fine_right = min(max_x, bx + step)
            fine_bottom = min(max_y, by + step)
            for y in range(fine_top, fine_bottom + 1, 2):
                for x in range(fine_left, fine_right + 1, 2):
                    candidate = self._sanitize_bbox((x, y, aw, ah), frame_shape=frame.shape)
                    if candidate is None:
                        continue
                    hist = self._extract_histogram(frame, candidate)
                    if hist is None:
                        continue
                    similarity = float(cv2.compareHist(reference_hist, hist, cv2.HISTCMP_CORREL))
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_bbox = candidate
        if best_bbox is None or best_similarity < self.reacquire_min_hist_similarity:
            return None
        return best_bbox

    def _extract_histogram(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        x, y, w, h = bbox
        if w <= 1 or h <= 1:
            return None
        roi = frame[y : y + h, x : x + w]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        if hist is None:
            return None
        cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
        return hist

    def _touches_edge(self, bbox: tuple[int, int, int, int], frame_shape: tuple[int, ...]) -> bool:
        x, y, w, h = bbox
        height, width = frame_shape[:2]
        margin = self.edge_margin_px
        return (
            x <= margin
            or y <= margin
            or x + w >= width - margin
            or y + h >= height - margin
        )


class RedBallFollower:
    """Map image target error into bounded MFUDP1 control axes."""

    def __init__(
        self,
        *,
        max_axis: float = 0.35,
        yaw_gain: float = 0.65,
        vertical_gain: float = 0.55,
        pitch_gain: float = 0.45,
        deadband: float = 0.07,
        distance_deadband: float = 0.12,
        target_radius_ratio: float = 0.12,
        confidence_min: float = 0.45,
        vertical_axis: str = "vspeed",
        distance_axis: str = "pitch",
        smoothing: float = 0.45,
    ) -> None:
        self.max_axis = abs(float(max_axis))
        self.yaw_gain = float(yaw_gain)
        self.vertical_gain = float(vertical_gain)
        self.pitch_gain = float(pitch_gain)
        self.deadband = abs(float(deadband))
        self.distance_deadband = abs(float(distance_deadband))
        self.target_radius_ratio = max(0.0, float(target_radius_ratio))
        self.confidence_min = float(confidence_min)
        self.vertical_axis = vertical_axis
        self.distance_axis = distance_axis
        self.smoothing = max(0.0, min(1.0, float(smoothing)))
        self._last_roll = 0.0
        self._last_pitch = 0.0
        self._last_yaw = 0.0
        self._last_vspeed = 0.0

    def control_for(
        self,
        frame_shape: tuple[int, ...],
        detection: RedBallDetection,
        *,
        armed: bool,
        flightmode: int,
    ) -> ControlCommand:
        if not detection.found:
            self._reset_filter()
            return ControlCommand(armed=armed, flightmode=flightmode, reason="target_lost")
        if detection.confidence < self.confidence_min:
            self._reset_filter()
            return ControlCommand(armed=armed, flightmode=flightmode, reason="low_confidence")

        height, width = frame_shape[:2]
        half_w = max(1.0, width / 2.0)
        half_h = max(1.0, height / 2.0)

        error_x = (detection.center_x - half_w) / half_w
        error_y = (half_h - detection.center_y) / half_h
        yaw = self._axis(error_x, self.yaw_gain, self.deadband)
        vertical = self._axis(error_y, self.vertical_gain, self.deadband)

        roll = 0.0
        pitch = 0.0
        vspeed = 0.0
        if self.vertical_axis == "vspeed":
            vspeed = vertical
        elif self.vertical_axis == "pitch":
            pitch = vertical

        if self.distance_axis == "pitch" and self.vertical_axis != "pitch" and self.target_radius_ratio > 0.0:
            target_radius = max(1.0, min(width, height) * self.target_radius_ratio)
            distance_error = (target_radius - detection.radius) / target_radius
            pitch = self._axis(distance_error, self.pitch_gain, self.distance_deadband)

        roll, pitch, yaw, vspeed = self._smooth(roll, pitch, yaw, vspeed)
        return ControlCommand(
            armed=armed,
            flightmode=flightmode,
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            vspeed=vspeed,
            target_found=True,
            reason="tracking",
        )

    def _axis(self, error: float, gain: float, deadband: float) -> float:
        if abs(error) < deadband:
            return 0.0
        return _clamp(error * gain, -self.max_axis, self.max_axis)

    def _smooth(self, roll: float, pitch: float, yaw: float, vspeed: float) -> tuple[float, float, float, float]:
        alpha = self.smoothing
        if alpha >= 1.0:
            self._last_roll, self._last_pitch, self._last_yaw, self._last_vspeed = roll, pitch, yaw, vspeed
        else:
            self._last_roll = self._last_roll * (1.0 - alpha) + roll * alpha
            self._last_pitch = self._last_pitch * (1.0 - alpha) + pitch * alpha
            self._last_yaw = self._last_yaw * (1.0 - alpha) + yaw * alpha
            self._last_vspeed = self._last_vspeed * (1.0 - alpha) + vspeed * alpha
        return self._last_roll, self._last_pitch, self._last_yaw, self._last_vspeed

    def _reset_filter(self) -> None:
        self._last_roll = 0.0
        self._last_pitch = 0.0
        self._last_yaw = 0.0
        self._last_vspeed = 0.0


class GroundTargetFollower:
    """Map calibrated down-looking image directions into roll/pitch control."""

    def __init__(
        self,
        *,
        frame_width: float = 320.0,
        frame_height: float = 240.0,
        center_x: float = 160.0,
        center_y: float = 135.0,
        front_y: float = 54.0,
        back_y: float = 212.4,
        left_x: float = 50.9,
        right_x: float = 270.6,
        max_axis: float = 0.55,
        roll_gain: float = 1.8,
        pitch_gain: float = 1.8,
        deadband: float = 0.04,
        confidence_min: float = 0.45,
        smoothing: float = 0.45,
    ) -> None:
        self.frame_width = max(1.0, float(frame_width))
        self.frame_height = max(1.0, float(frame_height))
        self.center_x = float(center_x)
        self.center_y = float(center_y)
        self.front_y = float(front_y)
        self.back_y = float(back_y)
        self.left_x = float(left_x)
        self.right_x = float(right_x)
        self.max_axis = abs(float(max_axis))
        self.roll_gain = float(roll_gain)
        self.pitch_gain = float(pitch_gain)
        self.deadband = abs(float(deadband))
        self.confidence_min = float(confidence_min)
        self.smoothing = max(0.0, min(1.0, float(smoothing)))
        self._last_roll = 0.0
        self._last_pitch = 0.0

    def control_for(
        self,
        frame_shape: tuple[int, ...],
        detection: RedBallDetection,
        *,
        armed: bool,
        flightmode: int,
    ) -> ControlCommand:
        if not detection.found:
            self._reset_filter()
            return ControlCommand(armed=armed, flightmode=flightmode, reason="target_lost")
        if detection.confidence < self.confidence_min:
            self._reset_filter()
            return ControlCommand(armed=armed, flightmode=flightmode, reason="low_confidence")

        x, y = self._scale_detection(frame_shape, detection)
        roll_error = self._axis_error(x, self.center_x, self.left_x, self.right_x)
        pitch_error = -self._axis_error(y, self.center_y, self.front_y, self.back_y)
        roll = self._axis(roll_error, self.roll_gain)
        pitch = self._axis(pitch_error, self.pitch_gain)
        roll, pitch = self._smooth(roll, pitch)
        return ControlCommand(
            armed=armed,
            flightmode=flightmode,
            roll=roll,
            pitch=pitch,
            yaw=0.0,
            vspeed=0.0,
            target_found=True,
            reason="ground_tracking",
        )

    def _scale_detection(self, frame_shape: tuple[int, ...], detection: RedBallDetection) -> tuple[float, float]:
        height, width = frame_shape[:2]
        x = detection.center_x * self.frame_width / max(1.0, float(width))
        y = detection.center_y * self.frame_height / max(1.0, float(height))
        return x, y

    def _axis_error(self, value: float, center: float, negative_point: float, positive_point: float) -> float:
        if value >= center:
            span = abs(positive_point - center)
            if span < 1.0:
                return 0.0
            return (value - center) / span
        span = abs(center - negative_point)
        if span < 1.0:
            return 0.0
        return -((center - value) / span)

    def _axis(self, error: float, gain: float) -> float:
        if abs(error) < self.deadband:
            return 0.0
        return _clamp(error * gain * self.max_axis, -self.max_axis, self.max_axis)

    def _smooth(self, roll: float, pitch: float) -> tuple[float, float]:
        alpha = self.smoothing
        if alpha >= 1.0:
            self._last_roll, self._last_pitch = roll, pitch
        else:
            self._last_roll = self._last_roll * (1.0 - alpha) + roll * alpha
            self._last_pitch = self._last_pitch * (1.0 - alpha) + pitch * alpha
        return self._last_roll, self._last_pitch

    def _reset_filter(self) -> None:
        self._last_roll = 0.0
        self._last_pitch = 0.0


class MfudpFlightControlClient:
    """Small compatible sender for RA-rensen UDP MFUDP1 control packets."""

    def __init__(self, host: str = DEFAULT_CONTROL_HOST, *, port: int = DEFAULT_CONTROL_PORT, timeout: float = 0.3) -> None:
        self.host = _normalize_host(host)
        self.port = int(port)
        self.timeout = float(timeout)
        self.seq = 0
        self.client_id = ((os.getpid() << 8) ^ time.time_ns()) & 0x7FFFFFFF or 1

    def send(self, command: ControlCommand) -> dict[str, Any]:
        self.seq += 1
        packet = self.build_packet(
            armed=command.armed,
            flightmode=command.flightmode,
            roll=command.roll,
            pitch=command.pitch,
            yaw=command.yaw,
            vspeed=command.vspeed,
            client_id=self.client_id,
            seq=self.seq,
        )
        last_error: OSError | None = None
        for host in self._candidate_hosts():
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    sock.settimeout(self.timeout)
                    sock.sendto(packet.encode("ascii"), (host, self.port))
            except OSError as exc:
                last_error = exc
                continue
            self.host = host
            return {"ok": True, "endpoint": f"{host}:{self.port}", "packet": packet, "transport": "udp"}
        if last_error is not None:
            raise last_error
        raise OSError("no UDP control endpoint is configured")

    @staticmethod
    def build_packet(
        *,
        armed: bool = False,
        flightmode: int = 0,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        vspeed: float = 0.0,
        client_id: int = 1,
        seq: int = 1,
    ) -> str:
        return ",".join(
            [
                "MFUDP1",
                str(int(client_id)),
                str(int(seq)),
                "1" if armed else "0",
                str(int(flightmode)),
                f"{_clamp(vspeed, -1.0, 1.0):.4f}",
                f"{_clamp(roll, -1.0, 1.0):.4f}",
                f"{_clamp(pitch, -1.0, 1.0):.4f}",
                f"{_clamp(yaw, -1.0, 1.0):.4f}",
            ]
        )

    def _candidate_hosts(self) -> tuple[str, ...]:
        primary = self.host
        if primary.lower().rstrip(".") not in DISCOVERY_HOSTS:
            return (primary,)
        candidates = [primary]
        for host in FALLBACK_CONTROL_HOSTS:
            if host not in candidates:
                candidates.append(host)
        return tuple(candidates)


class UpmachineFlightControlClient:
    """Use the same yueming_sdk.flight control path as the RA-rensen upper computer."""

    def __init__(self, *, control_host: str, control_port: int, timeout: float) -> None:
        if RENESAS_AGENT_SRC.exists() and str(RENESAS_AGENT_SRC) not in sys.path:
            sys.path.insert(0, str(RENESAS_AGENT_SRC))
        import yueming_sdk.flight as flight

        self.flight = flight
        self.transport = "yueming_sdk.flight"
        config: dict[str, Any] = {}
        if control_host:
            config["control_host"] = control_host
            config["base_url"] = f"http://{control_host}"
        if control_port:
            config["control_port"] = int(control_port)
        if timeout:
            config["timeout"] = float(timeout)
        self.config = flight.configure(**config)

    def send(self, command: ControlCommand) -> dict[str, Any]:
        payload = self.flight.control(
            armed=command.armed,
            flightmode=command.flightmode,
            roll=command.roll,
            pitch=command.pitch,
            yaw=command.yaw,
            vspeed=command.vspeed,
        )
        if isinstance(payload, dict):
            payload.setdefault("transport", self.transport)
            return payload
        return {"ok": True, "value": payload, "transport": self.transport}


class FlightControlAdapter:
    def __init__(
        self,
        *,
        backend: str,
        control_host: str,
        control_port: int,
        timeout: float,
    ) -> None:
        self.local = MfudpFlightControlClient(control_host, port=control_port, timeout=timeout)
        self.backend = backend
        self.impl: Any = self.local
        self.transport = "local-mfudp"
        self.last_packet = ""
        if backend in {"upmachine", "auto"}:
            try:
                self.impl = UpmachineFlightControlClient(
                    control_host=control_host,
                    control_port=control_port,
                    timeout=timeout,
                )
                self.transport = "yueming_sdk.flight"
            except Exception as exc:
                if backend == "upmachine":
                    raise RuntimeError(f"Cannot load upmachine flight SDK: {exc}") from exc
                self.transport = "local-mfudp"
        elif backend != "local":
            raise RuntimeError(f"Unknown control backend: {backend}")

    def send(self, command: ControlCommand) -> dict[str, Any]:
        payload = self.impl.send(command)
        packet = str(payload.get("packet", "")) if isinstance(payload, dict) else ""
        if packet:
            self.last_packet = packet
        elif not self.last_packet:
            self.last_packet = MfudpFlightControlClient.build_packet(
                armed=command.armed,
                flightmode=command.flightmode,
                roll=command.roll,
                pitch=command.pitch,
                yaw=command.yaw,
                vspeed=command.vspeed,
            )
        if isinstance(payload, dict):
            payload.setdefault("transport", self.transport)
            return payload
        return {"ok": True, "transport": self.transport}

    def dry_packet(self, command: ControlCommand, *, seq: int) -> str:
        return MfudpFlightControlClient.build_packet(
            armed=command.armed,
            flightmode=command.flightmode,
            roll=command.roll,
            pitch=command.pitch,
            yaw=command.yaw,
            vspeed=command.vspeed,
            seq=seq,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track a red ball or a mouse-selected object in the aircraft image and follow it with MFUDP1 control.")
    parser.add_argument("--mode", choices=("ground", "camera"), default="ground", help="ground uses calibrated front/back/left/right roll/pitch mapping; camera uses yaw/vspeed centering")
    parser.add_argument("--target-mode", choices=TARGET_MODE_CHOICES, default="red-ball", help="red-ball uses HSV red-object detection; roi uses a mouse-selected box or --roi")
    parser.add_argument("--tracker", choices=TRACKER_CHOICES, default="auto", help="ROI tracker backend; use uetrack or uetrack-auto for the stronger model")
    parser.add_argument("--roi", default="", help="initial ROI as x,y,w,h; useful for headless runs or to skip mouse selection")
    parser.add_argument("--uetrack-config", default=DEFAULT_UETRACK_CONFIG, help="UETrack config name under external/UETrack/experiments/uetrack")
    parser.add_argument("--uetrack-checkpoint", default="", help="UETrack checkpoint path; default follows the upstream folder layout")
    parser.add_argument("--uetrack-device", choices=("auto", "cpu", "cuda"), default="auto", help="device for UETrack inference")
    parser.add_argument("--source-type", choices=SOURCE_CHOICES, default="auto", help="image source type")
    parser.add_argument("--source-url", default="", help="video source URL/index for mjpeg/snapshot/rtsp/local")
    parser.add_argument("--esp-host", default="", help="ESP32 host for yueming_sdk image input")
    parser.add_argument("--esp-port", type=int, default=4211, help="ESP32 yueming_sdk image/user-data UDP port")
    parser.add_argument("--local-port", type=int, default=0, help="local SDK UDP port; 0 lets the OS choose")
    parser.add_argument("--rx-timeout", type=float, default=0.015, help="seconds to wait for each image read")
    parser.add_argument("--control-host", default="", help="UDP control host; empty infers from source URL or uses madflight.local")
    parser.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT, help="UDP MFUDP1 control port")
    parser.add_argument("--control-timeout", type=float, default=0.3, help="UDP socket timeout")
    parser.add_argument("--control-backend", choices=("auto", "upmachine", "local"), default="local", help="local uses the built-in MFUDP sender; auto/upmachine uses renesas-agent yueming_sdk.flight")
    parser.add_argument("--send", action="store_true", help="actually send UDP control packets; without this the script is preview-only")
    parser.add_argument("--i-know-standalone-send-is-dangerous", action="store_true", help="allow standalone vision control to send packets; prefer manual_flight_keyboard.py --auto-track")
    parser.add_argument("--start-immediately", action="store_true", help="send control immediately; default waits until the first valid target detection")
    parser.add_argument("--armed", action="store_true", help="set the MFUDP1 armed flag; use only after a manual safety check")
    parser.add_argument("--flightmode", type=int, default=2, help="flight mode value included in MFUDP1 packets")
    parser.add_argument("--fps", type=float, default=30.0, help="target processing rate")
    parser.add_argument("--frames", type=int, default=0, help="stop after this many processed frames; 0 means run until closed")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="optional wall-clock limit")
    parser.add_argument("--headless", action="store_true", help="disable OpenCV preview window")
    parser.add_argument("--min-area", type=float, default=120.0, help="minimum red contour area")
    parser.add_argument("--min-radius", type=float, default=7.0, help="minimum red ball radius in pixels")
    parser.add_argument("--sat-min", type=int, default=45, help="HSV saturation threshold")
    parser.add_argument("--val-min", type=int, default=25, help="HSV value threshold")
    parser.add_argument("--min-circularity", type=float, default=0.45, help="minimum contour circularity")
    parser.add_argument("--min-red-fill", type=float, default=0.52, help="minimum red-mask fill ratio inside the target bounding box")
    parser.add_argument("--min-red-dominance", type=float, default=22.0, help="minimum red channel advantage over blue/green in target pixels")
    parser.add_argument("--min-confidence", type=float, default=0.50, help="below this confidence the target is treated as lost")
    parser.add_argument("--max-axis", type=float, default=0.55, help="absolute limit for roll/pitch/yaw/vspeed output")
    parser.add_argument("--yaw-gain", type=float, default=0.65, help="horizontal image error to yaw gain")
    parser.add_argument("--roll-gain", type=float, default=1.8, help="ground mode left/right error to roll gain")
    parser.add_argument("--vertical-gain", type=float, default=0.55, help="vertical image error gain")
    parser.add_argument("--pitch-gain", type=float, default=1.8, help="ground mode front/back error to pitch gain")
    parser.add_argument("--deadband", type=float, default=0.04, help="center deadband as normalized image error")
    parser.add_argument("--distance-deadband", type=float, default=0.12, help="radius deadband as normalized distance error")
    parser.add_argument("--target-radius-ratio", type=float, default=0.12, help="desired ball radius divided by min(frame width,height)")
    parser.add_argument("--vertical-axis", choices=("vspeed", "pitch", "none"), default="vspeed", help="axis used for vertical image centering")
    parser.add_argument("--distance-axis", choices=("pitch", "none"), default="pitch", help="axis used to move toward/away from the ball size")
    parser.add_argument("--smoothing", type=float, default=0.45, help="low-pass alpha; 1 disables smoothing")
    parser.add_argument("--calib-width", type=float, default=320.0, help="ground calibration frame width")
    parser.add_argument("--calib-height", type=float, default=240.0, help="ground calibration frame height")
    parser.add_argument("--calib-center-x", type=float, default=160.0, help="ground calibration target center x")
    parser.add_argument("--calib-center-y", type=float, default=135.0, help="ground calibration target center y")
    parser.add_argument("--calib-front-y", type=float, default=54.0, help="ground calibration y value for front")
    parser.add_argument("--calib-back-y", type=float, default=212.4, help="ground calibration y value for back")
    parser.add_argument("--calib-left-x", type=float, default=50.9, help="ground calibration x value for left")
    parser.add_argument("--calib-right-x", type=float, default=270.6, help="ground calibration x value for right")
    parser.add_argument("--log-every", type=float, default=0.25, help="seconds between console status lines")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.send and not args.i_know_standalone_send_is_dangerous:
        raise SystemExit(
            "STANDALONE_SEND_DISABLED: use manual_flight_keyboard.py --auto-track so keyboard control has priority. "
            "Add --i-know-standalone-send-is-dangerous only for bench testing with props removed."
        )
    target_mode = "roi" if str(args.roi).strip() else args.target_mode
    if target_mode == "roi" and args.headless and not str(args.roi).strip():
        raise SystemExit("--target-mode roi requires a preview window for mouse selection or an explicit --roi x,y,w,h")
    source_config = resolve_video_source_config(source_type=args.source_type, source_url=args.source_url)
    control_host = args.control_host or _infer_host_from_source(source_config.url) or args.esp_host or DEFAULT_CONTROL_HOST
    source = build_source(
        source_type=source_config.source_type,
        source_url=source_config.url,
        esp_host=args.esp_host or None,
        esp_port=args.esp_port,
        local_port=args.local_port,
        timeout=args.rx_timeout,
    )
    red_ball_detector = RedBallDetector(
        sat_min=args.sat_min,
        val_min=args.val_min,
        min_area=args.min_area,
        min_radius=args.min_radius,
        min_circularity=args.min_circularity,
        min_red_fill=args.min_red_fill,
        min_red_dominance=args.min_red_dominance,
    )
    tracker = SelectedObjectTracker(
        tracker_type=args.tracker,
        uetrack_root=UE_TRACK_ROOT,
        uetrack_config=args.uetrack_config,
        uetrack_checkpoint=args.uetrack_checkpoint,
        uetrack_device=args.uetrack_device,
    )
    roi = _parse_roi_arg(args.roi)
    if roi is not None:
        tracker.request_selection(roi)
    detector: Any = tracker if target_mode == "roi" else red_ball_detector
    if args.mode == "ground":
        follower = GroundTargetFollower(
            frame_width=args.calib_width,
            frame_height=args.calib_height,
            center_x=args.calib_center_x,
            center_y=args.calib_center_y,
            front_y=args.calib_front_y,
            back_y=args.calib_back_y,
            left_x=args.calib_left_x,
            right_x=args.calib_right_x,
            max_axis=args.max_axis,
            roll_gain=args.roll_gain,
            pitch_gain=args.pitch_gain,
            deadband=args.deadband,
            confidence_min=args.min_confidence,
            smoothing=args.smoothing,
        )
    else:
        follower = RedBallFollower(
            max_axis=args.max_axis,
            yaw_gain=args.yaw_gain,
            vertical_gain=args.vertical_gain,
            pitch_gain=args.pitch_gain,
            deadband=args.deadband,
            distance_deadband=args.distance_deadband,
            target_radius_ratio=args.target_radius_ratio,
            confidence_min=args.min_confidence,
            vertical_axis=args.vertical_axis,
            distance_axis=args.distance_axis,
            smoothing=args.smoothing,
        )
    control = FlightControlAdapter(
        backend=args.control_backend,
        control_host=control_host,
        control_port=args.control_port,
        timeout=args.control_timeout,
    )
    print(
        f"RED_BALL_FOLLOWER source={source_config.source_type}"
        + (f" url={source_config.url}" if source_config.url else "")
        + f" control={control_host}:{args.control_port} transport={control.transport}"
        + f" control_mode={args.mode} target_mode={target_mode} send_mode={'send' if args.send else 'dry-run'}",
        flush=True,
    )
    if target_mode == "roi":
        if str(args.roi).strip():
            print(f"ROI_SELECTION initial={args.roi}", flush=True)
        elif not args.headless:
            print("ROI_SELECTION press_s_to_select  press_c_to_clear", flush=True)

    frame_count = 0
    fps_frames = 0
    fps_started = time.monotonic()
    measured_fps = 0.0
    last_log = 0.0
    last_send_log = 0.0
    last_tick = 0.0
    preview_mode = "none" if args.headless else "opencv"
    tk_preview: TkPreviewWindow | None = None
    tracking_active = bool(args.start_immediately)
    sent_any_control = False
    if args.send and not tracking_active:
        print("CONTROL_GATE waiting_for_target", flush=True)
    deadline = time.monotonic() + args.max_seconds if args.max_seconds > 0 else None
    try:
        while True:
            if args.frames > 0 and frame_count >= args.frames:
                break
            if deadline is not None and time.monotonic() >= deadline:
                break
            ok, frame = source.read()
            now = time.monotonic()
            if not ok:
                if now - last_log >= max(0.1, args.log_every):
                    print("waiting for frame", flush=True)
                    last_log = now
                time.sleep(0.002)
                continue

            fps_frames += 1
            fps_elapsed = max(0.001, time.monotonic() - fps_started)
            if fps_elapsed >= 1.0:
                measured_fps = fps_frames / fps_elapsed
                fps_frames = 0
                fps_started = time.monotonic()
            detection = detector.detect(frame)
            command = follower.control_for(
                frame.shape,
                detection,
                armed=bool(args.armed and args.send),
                flightmode=args.flightmode,
            )
            if args.send and command.target_found and not tracking_active:
                tracking_active = True
                print(f"AUTO_TRACKING_STARTED frame={frame_count}", flush=True)
            if args.send:
                if tracking_active:
                    ack = control.send(command)
                    sent_any_control = True
                    packet = str(ack.get("packet", ""))
                    if now - last_send_log >= 0.25:
                        print(
                            "CONTROL_SENT "
                            f"roll={command.roll:+.3f} pitch={command.pitch:+.3f} "
                            f"yaw={command.yaw:+.3f} vspeed={command.vspeed:+.3f} "
                            f"armed={int(command.armed)} packet={packet}",
                            flush=True,
                        )
                        last_send_log = now
                else:
                    packet = "not_sent_waiting_for_target"
            else:
                packet = control.dry_packet(command, seq=frame_count + 1)

            if now - last_log >= max(0.05, args.log_every):
                print(_status_line(frame_count, detection, command, packet, measured_fps), flush=True)
                last_log = now

            if preview_mode != "none":
                preview = draw_overlay(
                    frame,
                    detection,
                    command,
                    dry_run=not args.send,
                    target_mode=target_mode,
                    tracker_name=tracker.active_tracker_name if target_mode == "roi" else "",
                    tracker_ready=bool(target_mode == "roi" and tracker.has_selection()),
                )
                if preview_mode == "opencv":
                    try:
                        cv2.imshow("red ball follower", preview)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord("q")):
                            break
                        if key == ord("s"):
                            if target_mode != "roi":
                                target_mode = "roi"
                                detector = tracker
                                print("ROI_MODE_ENABLED press_s_to_select  press_c_to_clear", flush=True)
                            selection = _interactive_roi_selection(preview, window_name="red ball follower", prefer="opencv")
                            if selection is not None and tracker.request_selection(selection):
                                print(
                                    f"ROI_SELECTED x={selection[0]} y={selection[1]} w={selection[2]} h={selection[3]}",
                                    flush=True,
                                )
                            else:
                                print("ROI_SELECTION_CANCELLED", flush=True)
                        elif key == ord("c") and target_mode == "roi":
                            tracker.clear()
                            print("ROI_CLEARED", flush=True)
                    except cv2.error as exc:
                        preview_mode = "tk"
                        print(
                            f"PREVIEW_FALLBACK_TK OpenCV window support is unavailable: {_first_line(exc)}",
                            flush=True,
                        )
                if preview_mode == "tk":
                    if tk_preview is None:
                        try:
                            tk_preview = TkPreviewWindow("red ball follower")
                            print("PREVIEW_TK_ENABLED", flush=True)
                        except tk.TclError as exc:
                            preview_mode = "none"
                            print(f"PREVIEW_DISABLED Tk window support is unavailable: {_first_line(exc)}", flush=True)
                    if tk_preview is not None:
                        if not tk_preview.show(preview):
                            break
                        key = tk_preview.consume_key()
                        if key in {"escape", "q"}:
                            break
                        if key == "s":
                            if target_mode != "roi":
                                target_mode = "roi"
                                detector = tracker
                                print("ROI_MODE_ENABLED press_s_to_select  press_c_to_clear", flush=True)
                            selection = _interactive_roi_selection(
                                preview,
                                window_name="red ball follower",
                                prefer="tk",
                                tk_parent=tk_preview.root,
                            )
                            if selection is not None and tracker.request_selection(selection):
                                print(
                                    f"ROI_SELECTED x={selection[0]} y={selection[1]} w={selection[2]} h={selection[3]}",
                                    flush=True,
                                )
                            else:
                                print("ROI_SELECTION_CANCELLED", flush=True)
                        elif key == "c" and target_mode == "roi":
                            tracker.clear()
                            print("ROI_CLEARED", flush=True)

            frame_count += 1
            target_interval = 1.0 / max(1.0, float(args.fps))
            elapsed = time.monotonic() - last_tick
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)
            last_tick = time.monotonic()
    finally:
        if args.send and sent_any_control:
            try:
                control.send(ControlCommand(armed=False, flightmode=args.flightmode, reason="exit_stop"))
                print("CONTROL_STOP_SENT", flush=True)
            except OSError as exc:
                print(f"CONTROL_STOP_FAILED {exc}", flush=True)
        source.close()
        if preview_mode == "opencv":
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        if tk_preview is not None:
            tk_preview.close()
    print(f"RED_BALL_FOLLOWER_DONE frames={frame_count}", flush=True)


class TkPreviewWindow:
    def __init__(self, title: str) -> None:
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg="#111827")
        self.root.protocol("WM_DELETE_WINDOW", self._request_close)
        self.label = tk.Label(self.root, bg="#111827")
        self.label.pack(fill=tk.BOTH, expand=True)
        self.image: tk.PhotoImage | None = None
        self.closed = False
        self.last_key = ""
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.focus_force()

    def show(self, frame_bgr: np.ndarray) -> bool:
        if self.closed:
            return False
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = _fit_preview(rgb, max_width=960, max_height=720)
        height, width = rgb.shape[:2]
        header = f"P6 {width} {height} 255 ".encode("ascii")
        self.image = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")
        self.label.configure(image=self.image)
        self.root.update_idletasks()
        self.root.update()
        return not self.closed

    def consume_key(self) -> str:
        key = self.last_key
        self.last_key = ""
        return key

    def close(self) -> None:
        self.closed = True
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _request_close(self) -> None:
        self.closed = True

    def _on_key_press(self, event: tk.Event) -> None:
        keysym = str(getattr(event, "keysym", "") or "").lower()
        char = str(getattr(event, "char", "") or "").lower()
        self.last_key = char or keysym


class _TkRoiSelector:
    def __init__(self, frame_bgr: np.ndarray, *, parent: tk.Misc | None = None) -> None:
        self.parent = parent
        self.frame_bgr = frame_bgr
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.display_rgb = _fit_preview(rgb, max_width=960, max_height=720)
        self.orig_height, self.orig_width = frame_bgr.shape[:2]
        self.view_height, self.view_width = self.display_rgb.shape[:2]
        self.scale_x = self.orig_width / max(1.0, float(self.view_width))
        self.scale_y = self.orig_height / max(1.0, float(self.view_height))
        master = parent.winfo_toplevel() if parent is not None else getattr(tk, "_default_root", None)
        self.top = tk.Toplevel(master) if master is not None else tk.Tk()
        self.top.title("Select ROI")
        self.top.configure(bg="#111827")
        if master is not None:
            self.top.transient(master)
        self.top.lift()
        self.top.focus_force()
        self.top.grab_set()
        header = f"P6 {self.view_width} {self.view_height} 255 ".encode("ascii")
        self.photo = tk.PhotoImage(master=self.top, data=header + self.display_rgb.tobytes(), format="PPM")
        self.canvas = tk.Canvas(
            self.top,
            width=self.view_width,
            height=self.view_height,
            highlightthickness=0,
            bg="#030712",
            cursor="crosshair",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)
        self.canvas.create_text(
            12,
            12,
            anchor=tk.NW,
            text="Drag to select target. Enter confirms. Esc cancels.",
            fill="#f9fafb",
            font=("Segoe UI", 10, "bold"),
        )
        self.rect_id: int | None = None
        self.start_x = 0
        self.start_y = 0
        self.current_bbox: tuple[int, int, int, int] | None = None
        self.result: tuple[int, int, int, int] | None = None
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.top.bind("<Return>", self._on_confirm)
        self.top.bind("<Escape>", self._on_cancel)
        self.top.protocol("WM_DELETE_WINDOW", self._cancel)

    def select(self) -> tuple[int, int, int, int] | None:
        self.top.wait_window()
        return self.result

    def _on_press(self, event: tk.Event) -> None:
        self.start_x = int(getattr(event, "x", 0))
        self.start_y = int(getattr(event, "y", 0))
        if self.rect_id is not None:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(
            self.start_x,
            self.start_y,
            self.start_x,
            self.start_y,
            outline="#22c55e",
            width=2,
        )

    def _on_drag(self, event: tk.Event) -> None:
        if self.rect_id is None:
            return
        x = int(getattr(event, "x", 0))
        y = int(getattr(event, "y", 0))
        self.canvas.coords(self.rect_id, self.start_x, self.start_y, x, y)

    def _on_release(self, event: tk.Event) -> None:
        x = int(getattr(event, "x", 0))
        y = int(getattr(event, "y", 0))
        left = max(0, min(self.start_x, x))
        top = max(0, min(self.start_y, y))
        right = min(self.view_width, max(self.start_x, x))
        bottom = min(self.view_height, max(self.start_y, y))
        if right - left <= 1 or bottom - top <= 1:
            self.current_bbox = None
            return
        self.current_bbox = (
            int(round(left * self.scale_x)),
            int(round(top * self.scale_y)),
            int(round((right - left) * self.scale_x)),
            int(round((bottom - top) * self.scale_y)),
        )
        self._finish(self.current_bbox)

    def _on_confirm(self, _event: tk.Event) -> None:
        if self.current_bbox is not None:
            self._finish(self.current_bbox)

    def _on_cancel(self, _event: tk.Event) -> None:
        self._cancel()

    def _cancel(self) -> None:
        self._finish(None)

    def _finish(self, result: tuple[int, int, int, int] | None) -> None:
        self.result = result
        try:
            self.top.grab_release()
        except tk.TclError:
            pass
        try:
            self.top.destroy()
        except tk.TclError:
            pass


class _UETrackAdapter:
    def __init__(
        self,
        *,
        root: Path,
        config_name: str,
        checkpoint_path: str,
        device: str = "auto",
    ) -> None:
        self.root = Path(root).resolve()
        self.config_name = str(config_name or DEFAULT_UETRACK_CONFIG).strip() or DEFAULT_UETRACK_CONFIG
        self.checkpoint_path = str(checkpoint_path or "").strip()
        self.requested_device = str(device or "auto").strip().lower() or "auto"
        self.runtime_device = ""
        self._ensure_runtime()
        self.state: list[float] | None = None
        self.frame_id = 0

    def init(self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> None:
        image = _ensure_uetrack_image(frame_bgr)
        info = {"init_bbox": list(map(float, bbox)), "seq_name": "workspace-mapping-live"}
        self.tracker.initialize(image, info)
        self.state = list(map(float, bbox))
        self.frame_id = 0

    def update(self, frame_bgr: np.ndarray) -> tuple[bool, tuple[int, int, int, int]]:
        if self.state is None:
            return False, (0, 0, 0, 0), 0.0
        image = _ensure_uetrack_image(frame_bgr)
        output = self.tracker.track(image)
        bbox = output.get("target_bbox") if isinstance(output, dict) else None
        score = output.get("best_score") if isinstance(output, dict) else None
        if bbox is None:
            return False, (0, 0, 0, 0), 0.0
        self.state = [float(value) for value in bbox]
        self.frame_id += 1
        confidence = _score_to_float(score)
        return True, _round_bbox(tuple(self.state)), confidence

    def _ensure_runtime(self) -> None:
        if not self.root.exists():
            raise RuntimeError(f"UETrack repo not found at {self.root}")
        try:
            import torch
        except Exception as exc:
            raise RuntimeError("UETrack requires torch; install PyTorch first") from exc
        try:
            import timm  # noqa: F401
            import yacs  # noqa: F401
            import clip  # noqa: F401
        except Exception as exc:
            raise RuntimeError("UETrack requires timm, yacs, and CLIP; see README setup notes") from exc
        device = self._resolve_device(torch)
        checkpoint = self._resolve_checkpoint()
        self._ensure_uetrack_paths()
        self._ensure_uetrack_local_file()
        from lib.test.parameter.uetrack import parameters
        from lib.test.tracker.uetrack import UETrack as UETrackRuntime

        params = parameters(self.config_name)
        params.cfg.TEST.MULTI_MODAL_VISION.DEFAULT = False
        params.cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT = False
        params.cfg.TEST.USE_NLP.DEFAULT = False
        params.cfg.TEST.WINDOW = True
        pretrained_path = _default_uetrack_pretrained_path(self.config_name)
        if pretrained_path:
            params.cfg.MODEL.ENCODER.PRETRAIN_TYPE = pretrained_path
        params.checkpoint = checkpoint
        params.debug = 0
        params.device = device
        tracker = UETrackRuntime(params, "uav")
        tracker.save_dir = str((self.root / "workspace_runtime").resolve())
        self.runtime_device = device.type
        self.tracker = tracker

    def _resolve_device(self, torch: Any) -> Any:
        requested = self.requested_device
        if requested == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("UETrack requested cuda but CUDA is not available")
        return torch.device(requested)

    def _resolve_checkpoint(self) -> str:
        if self.checkpoint_path:
            checkpoint = Path(self.checkpoint_path).expanduser().resolve()
            if not checkpoint.exists():
                raise RuntimeError(f"UETrack checkpoint not found: {checkpoint}")
            return str(checkpoint)
        default_checkpoint = DEFAULT_UETRACK_MODEL_DIR / "checkpoints" / f"{self.config_name}.tar"
        if default_checkpoint.exists():
            return str(default_checkpoint)
        expected = self.root / "checkpoints" / "train" / "uetrack" / self.config_name
        yaml_epoch = _uetrack_config_epoch(self.root, self.config_name)
        checkpoint = expected / f"UETrack_ep{yaml_epoch:04d}.pth.tar"
        if checkpoint.exists():
            return str(checkpoint.resolve())
        raise RuntimeError(
            "UETrack checkpoint not found. Pass --uetrack-checkpoint or place the model at "
            f"{checkpoint}"
        )

    def _ensure_uetrack_paths(self) -> None:
        root_text = str(self.root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)

    def _ensure_uetrack_local_file(self) -> None:
        local_py = self.root / "lib" / "test" / "evaluation" / "local.py"
        if local_py.exists():
            return
        content = (
            "from lib.test.evaluation.environment import EnvSettings\n\n"
            "def local_env_settings():\n"
            "    settings = EnvSettings()\n"
            f"    settings.prj_dir = r'{self.root.as_posix()}'\n"
            f"    settings.save_dir = r'{self.root.as_posix()}'\n"
            f"    settings.results_path = r'{(self.root / 'test' / 'tracking_results').as_posix()}'\n"
            f"    settings.segmentation_path = r'{(self.root / 'test' / 'segmentation_results').as_posix()}'\n"
            f"    settings.network_path = r'{(self.root / 'test' / 'networks').as_posix()}'\n"
            f"    settings.result_plot_path = r'{(self.root / 'test' / 'result_plots').as_posix()}'\n"
            "    return settings\n"
        )
        local_py.write_text(content, encoding="utf-8")


class _UETrackPreprocessor:
    def __init__(self, *, device: Any) -> None:
        import torch

        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view((1, 3, 1, 1))
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view((1, 3, 1, 1))
        self.mm_mean = torch.tensor([0.485, 0.456, 0.406, 0.485, 0.456, 0.406], device=device).view((1, 6, 1, 1))
        self.mm_std = torch.tensor([0.229, 0.224, 0.225, 0.229, 0.224, 0.225], device=device).view((1, 6, 1, 1))

    def process(self, img_arr: np.ndarray) -> Any:
        import torch

        if img_arr.shape[-1] == 6:
            mean = self.mm_mean
            std = self.mm_std
        else:
            mean = self.mean
            std = self.std
        img_tensor = torch.tensor(img_arr, device=self.device).float().permute((2, 0, 1)).unsqueeze(dim=0)
        return ((img_tensor / 255.0) - mean) / std


def draw_overlay(
    frame: np.ndarray,
    detection: RedBallDetection,
    command: ControlCommand,
    *,
    dry_run: bool,
    target_mode: str = "red-ball",
    tracker_name: str = "",
    tracker_ready: bool = False,
) -> np.ndarray:
    image = frame.copy()
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    cv2.drawMarker(image, center, (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=24, thickness=1)
    cv2.circle(image, center, max(12, min(width, height) // 14), (90, 90, 90), 1, cv2.LINE_AA)
    if detection.found:
        cx, cy = int(round(detection.center_x)), int(round(detection.center_y))
        radius = int(round(detection.radius))
        x, y, w, h = detection.bbox
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 80), 2)
        cv2.circle(image, (cx, cy), radius, (0, 255, 80), 2, cv2.LINE_AA)
        cv2.drawMarker(image, (cx, cy), (0, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
        cv2.line(image, center, (cx, cy), (0, 220, 255), 1, cv2.LINE_AA)
    mode = "DRY-RUN" if dry_run else "UDP SEND"
    target_text = target_mode.upper()
    if tracker_name:
        target_text += f" {tracker_name.upper()}"
    text = (
        f"{mode} {target_text} {command.reason} "
        f"yaw={command.yaw:+.2f} pitch={command.pitch:+.2f} "
        f"vs={command.vspeed:+.2f} roll={command.roll:+.2f}"
    )
    cv2.rectangle(image, (8, 8), (min(width - 8, 730), 62), (0, 0, 0), -1)
    cv2.putText(image, text, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    if detection.found:
        label = "selected object" if target_mode == "roi" else "red ball"
        cv2.putText(
            image,
            f"{label} x={detection.center_x:.0f} y={detection.center_y:.0f} r={detection.radius:.1f} conf={detection.confidence:.2f}",
            (18, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (205, 255, 205),
            1,
            cv2.LINE_AA,
        )
    else:
        if target_mode == "roi":
            hint = "roi ready" if tracker_ready else "press s to select roi"
            cv2.putText(
                image,
                f"selected object lost | {hint} | c clears",
                (18, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (110, 180, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(image, "red ball lost", (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 180, 255), 1, cv2.LINE_AA)
    return image


def _status_line(
    frame_count: int,
    detection: RedBallDetection,
    command: ControlCommand,
    packet: str,
    measured_fps: float = 0.0,
) -> str:
    if detection.found:
        target = (
            f"target=({detection.center_x:.1f},{detection.center_y:.1f})"
            f" r={detection.radius:.1f} conf={detection.confidence:.2f}"
        )
    else:
        target = "target=lost"
    axes = f"roll={command.roll:+.3f} pitch={command.pitch:+.3f} yaw={command.yaw:+.3f} vspeed={command.vspeed:+.3f}"
    return f"FRAME {frame_count:05d} fps={measured_fps:4.1f} {target} {axes} reason={command.reason} packet={packet}"


def _parse_roi_arg(value: str) -> tuple[int, int, int, int] | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parts = [int(round(float(part.strip()))) for part in raw.split(",")]
    except ValueError as exc:
        raise SystemExit("--roi must be formatted as x,y,w,h, for example 120,80,60,60") from exc
    if len(parts) != 4:
        raise SystemExit("--roi must be formatted as x,y,w,h, for example 120,80,60,60")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise SystemExit("--roi width and height must be positive")
    return x, y, w, h


def _interactive_roi_selection(
    frame: np.ndarray,
    *,
    window_name: str = "red ball follower",
    prefer: str = "opencv",
    tk_parent: tk.Misc | None = None,
) -> tuple[int, int, int, int] | None:
    if prefer == "tk":
        return _interactive_roi_selection_tk(frame, parent=tk_parent)
    return _interactive_roi_selection_tk(frame, parent=tk_parent)


def _interactive_roi_selection_tk(frame: np.ndarray, *, parent: tk.Misc | None = None) -> tuple[int, int, int, int] | None:
    try:
        selector = _TkRoiSelector(frame, parent=parent)
        return selector.select()
    except tk.TclError as exc:
        print(f"ROI_SELECTION_TK_FAILED {_first_line(exc)}", flush=True)
        return None


def _uetrack_config_epoch(root: Path, config_name: str) -> int:
    yaml_path = root / "experiments" / "uetrack" / f"{config_name}.yaml"
    if not yaml_path.exists():
        raise RuntimeError(f"UETrack config not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    try:
        return int(raw.get("TEST", {}).get("EPOCH", 500))
    except Exception as exc:
        raise RuntimeError(f"Cannot read TEST.EPOCH from {yaml_path}") from exc


def _default_uetrack_pretrained_path(config_name: str) -> str:
    mapping = {
        "uetrack_tiny": DEFAULT_UETRACK_MODEL_DIR / "pretrained_models" / "fast_itpn_tiny_1600e_1k.pt",
    }
    path = mapping.get(config_name)
    if path is None:
        return ""
    return str(path)


def _build_opencv_tracker(tracker_type: str) -> tuple[Any, str]:
    normalized = str(tracker_type or "auto").strip().lower()
    specs = (
        ("csrt", "TrackerCSRT_create"),
        ("kcf", "TrackerKCF_create"),
        ("mil", "TrackerMIL_create"),
        ("mosse", "TrackerMOSSE_create"),
    )
    names = [normalized] if normalized != "auto" else [name for name, _factory_name in specs]
    legacy = getattr(cv2, "legacy", None)
    for candidate in names:
        for name, factory_name in specs:
            if name != candidate:
                continue
            factory = getattr(cv2, factory_name, None)
            if callable(factory):
                return factory(), name
            if legacy is not None:
                legacy_factory = getattr(legacy, factory_name, None)
                if callable(legacy_factory):
                    return legacy_factory(), name
    raise RuntimeError(f"No usable OpenCV tracker is available for --tracker {tracker_type}")


def _detection_from_bbox(bbox: tuple[int, int, int, int] | None, *, confidence: float) -> RedBallDetection:
    if bbox is None:
        return RedBallDetection(found=False)
    x, y, w, h = bbox
    center_x = x + w / 2.0
    center_y = y + h / 2.0
    radius = max(w, h) / 2.0
    area = float(max(1, w * h))
    return RedBallDetection(
        found=True,
        center_x=center_x,
        center_y=center_y,
        radius=radius,
        area=area,
        confidence=float(confidence),
        circularity=1.0,
        fill_ratio=1.0,
        bbox=bbox,
    )


def _round_bbox(bbox: tuple[int, int, int, int] | tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    return int(round(float(x))), int(round(float(y))), int(round(float(w))), int(round(float(h)))


def _score_to_float(value: Any) -> float:
    try:
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, (list, tuple)) and value:
            value = value[0]
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _ensure_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise RuntimeError("UETrack expects a BGR frame with 3 channels")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _ensure_uetrack_image(frame_bgr: np.ndarray) -> np.ndarray:
    rgb = _ensure_rgb(frame_bgr)
    return np.concatenate((rgb, rgb), axis=2)


def _infer_host_from_source(url: str) -> str:
    value = str(url or "").strip()
    if not value or "://" not in value:
        return ""
    try:
        from urllib.parse import urlsplit

        return urlsplit(value).hostname or ""
    except Exception:
        return ""


def _normalize_host(host: str) -> str:
    return str(host or DEFAULT_CONTROL_HOST).strip() or DEFAULT_CONTROL_HOST


def _first_line(value: object) -> str:
    return str(value).strip().splitlines()[0] if str(value).strip() else ""


def _fit_preview(image: np.ndarray, *, max_width: int, max_height: int) -> np.ndarray:
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        return image
    scale = min(max_width / width, max_height / height, 1.0)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


if __name__ == "__main__":
    main()
