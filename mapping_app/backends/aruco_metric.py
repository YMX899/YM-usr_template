from __future__ import annotations

import math

import cv2
import numpy as np

from ..config import CameraCalibration
from .base import BackendAvailability, FpsMeter, MappingState, append_trajectory, draw_status_overlay, draw_top_down_map


class ArucoMetricBackend:
    """Metric localization from calibrated camera plus known-size ArUco markers."""

    name = "aruco_metric"
    precision_label = "metric marker-based localization; calibrated camera required"

    def __init__(self, calibration: CameraCalibration, *, map_size: int = 560) -> None:
        self.calibration = calibration
        self.map_size = int(map_size)
        self.dictionary = self._build_dictionary(calibration.dictionary)
        self.parameters = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters)
        self.camera_matrix = (
            np.asarray(calibration.camera_matrix, dtype=np.float64) if calibration.camera_matrix is not None else None
        )
        self.dist_coeffs = np.asarray(calibration.dist_coeffs, dtype=np.float64) if calibration.dist_coeffs is not None else None
        self.state = MappingState(
            backend=self.name,
            mode="metric_marker",
            quality=self.precision_label,
            status="waiting for marker",
            metric_scale=True,
            pose_source="aruco_solvepnp",
        )
        self.fps = FpsMeter()

    def availability(self) -> BackendAvailability:
        if not hasattr(cv2, "aruco"):
            return BackendAvailability(self.name, False, "opencv-contrib aruco module is not available")
        if self.camera_matrix is None or self.dist_coeffs is None:
            return BackendAvailability(self.name, False, "camera calibration is missing")
        return BackendAvailability(self.name, True, "ready")

    def reset(self) -> None:
        self.state = MappingState(
            backend=self.name,
            mode="metric_marker",
            quality=self.precision_label,
            status="reset; waiting for marker",
            metric_scale=True,
            pose_source="aruco_solvepnp",
        )
        self.fps.reset()

    def close(self) -> None:
        return None

    def update(self, frame: np.ndarray, telemetry: object | None = None) -> tuple[np.ndarray, np.ndarray, MappingState]:
        del telemetry
        frame = self._resize_frame(frame)
        debug = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _rejected = self.detector.detectMarkers(gray)
        self.state.frame_index += 1
        self.state.fps = self.fps.tick()

        if ids is None or len(corners) == 0:
            self.state.tracked_points = 0
            self.state.status = "no marker visible; keep scanning slowly"
            draw_status_overlay(
                debug,
                [
                    "Aruco metric localization",
                    "No calibrated marker visible.",
                    f"x={self.state.x:+.3f}m y={self.state.y:+.3f}m fps={self.state.fps:.1f}",
                ],
                warning=True,
            )
            return debug, self.render_map(), self.state

        cv2.aruco.drawDetectedMarkers(debug, corners, ids)
        rvecs, tvecs = self._estimate_marker_poses(corners)
        if len(tvecs) == 0:
            self.state.tracked_points = int(len(corners) * 4)
            self.state.status = "marker visible; pose solve failed"
            draw_status_overlay(
                debug,
                [
                    "Aruco metric localization",
                    self.state.status,
                    f"x={self.state.x:+.3f}m y={self.state.y:+.3f}m fps={self.state.fps:.1f}",
                ],
                warning=True,
            )
            return debug, self.render_map(), self.state
        distances = np.linalg.norm(tvecs.reshape(-1, 3), axis=1)
        best = int(np.argmin(distances))
        rvec = rvecs[best].reshape(3, 1)
        tvec = tvecs[best].reshape(3, 1)
        cv2.drawFrameAxes(debug, self.camera_matrix, self.dist_coeffs, rvec, tvec, self.calibration.marker_length_m * 0.75)

        marker_to_camera = tvec.reshape(3)
        self.state.x = float(marker_to_camera[0])
        self.state.y = float(marker_to_camera[2])
        self.state.z = float(marker_to_camera[1])
        rotation, _ = cv2.Rodrigues(rvec)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        self.state.heading = float(yaw)
        self.state.tracked_points = int(len(corners) * 4)
        self.state.status = f"marker id={int(ids[best][0])} distance={float(distances[best]):.3f}m"
        append_trajectory(self.state, min_step=0.005)

        draw_status_overlay(
            debug,
            [
                "Aruco metric localization",
                self.state.status,
                f"x={self.state.x:+.3f}m y={self.state.y:+.3f}m z={self.state.z:+.3f}m",
                f"fps={self.state.fps:.1f} markers={len(corners)}",
            ],
        )
        return debug, self.render_map(), self.state

    def render_map(self) -> np.ndarray:
        return draw_top_down_map(
            self.state,
            map_size=self.map_size,
            title="Aruco metric map",
            subtitle=self.state.status,
            metric=True,
        )

    def _resize_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            return np.zeros((360, 640, 3), dtype=np.uint8)
        height, width = frame.shape[:2]
        target_width = int(self.calibration.width or 640)
        if width == target_width:
            return frame
        scale = target_width / max(1, width)
        return cv2.resize(frame, (target_width, int(height * scale)), interpolation=cv2.INTER_AREA)

    def _estimate_marker_poses(self, corners: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
        estimator = getattr(cv2.aruco, "estimatePoseSingleMarkers", None)
        if estimator is not None:
            rvecs, tvecs, _obj = estimator(
                corners,
                self.calibration.marker_length_m,
                self.camera_matrix,
                self.dist_coeffs,
            )
            return rvecs, tvecs

        half = float(self.calibration.marker_length_m) / 2.0
        object_points = np.asarray(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float64,
        )
        flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
        rvecs: list[np.ndarray] = []
        tvecs: list[np.ndarray] = []
        for marker_corners in corners:
            image_points = np.asarray(marker_corners, dtype=np.float64).reshape(4, 2)
            ok, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=flag,
            )
            if ok:
                rvecs.append(rvec.reshape(1, 3))
                tvecs.append(tvec.reshape(1, 3))
        if not rvecs:
            return np.empty((0, 1, 3), dtype=np.float64), np.empty((0, 1, 3), dtype=np.float64)
        return np.asarray(rvecs, dtype=np.float64), np.asarray(tvecs, dtype=np.float64)

    @staticmethod
    def _build_dictionary(name: str) -> cv2.aruco.Dictionary:
        dictionary_name = name if name.startswith("DICT_") else f"DICT_{name}"
        dictionary_id = getattr(cv2.aruco, dictionary_name, cv2.aruco.DICT_5X5_100)
        return cv2.aruco.getPredefinedDictionary(dictionary_id)
