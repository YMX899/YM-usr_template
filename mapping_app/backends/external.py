from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Sequence

import cv2
import numpy as np

from ..config import BackendConfig, find_executable
from .base import BackendAvailability, FpsMeter, MappingState, draw_status_overlay, draw_top_down_map


@dataclass(frozen=True)
class ExternalBackendSpec:
    name: str
    precision_label: str
    binary: str
    required_files: tuple[Path, ...] = ()
    command_hint: str = ""
    reason: str = ""


class ExternalSlamBackend:
    """Wrapper for professional SLAM processes.

    The actual high-precision engines are native projects such as ORB-SLAM3,
    RTAB-Map, DROID-SLAM, or DPVO. This wrapper validates installation and keeps
    the UpMachine UI honest: it reports clear diagnostics instead of pretending
    that a lightweight Python fallback is professional SLAM.
    """

    def __init__(self, spec: ExternalBackendSpec, *, map_size: int = 560) -> None:
        self.spec = spec
        self.name = spec.name
        self.precision_label = spec.precision_label
        self.map_size = int(map_size)
        self.state = MappingState(
            backend=spec.name,
            mode="external",
            quality=spec.precision_label,
            status="external SLAM backend not started from this lightweight UI",
            metric_scale=True,
            pose_source=spec.name,
        )
        self.fps = FpsMeter()

    def availability(self) -> BackendAvailability:
        if not self.spec.binary:
            return BackendAvailability(self.name, False, self.spec.reason or "binary is not configured")
        if not Path(self.spec.binary).exists() and find_executable(self.spec.binary) == "":
            return BackendAvailability(self.name, False, f"binary not found: {self.spec.binary}")
        for required in self.spec.required_files:
            if not required.exists():
                return BackendAvailability(self.name, False, f"required file not found: {required}")
        return BackendAvailability(self.name, True, "ready")

    def update(self, frame: np.ndarray, telemetry: object | None = None) -> tuple[np.ndarray, np.ndarray, MappingState]:
        frame = _resize_frame(frame).copy()
        self.state.fps = self.fps.tick()
        self.state.frame_index += 1
        imu_text = ""
        if telemetry is not None and getattr(telemetry, "is_fresh", False):
            imu_text = f" IMU: {telemetry.summary()}"
        self.state.status = "professional backend configured; run native visual-inertial process/export pose stream" + imu_text
        draw_status_overlay(
            frame,
            [
                f"{self.name}: {self.precision_label}",
                "Backend files are configured.",
                "For live precision mapping, run the native visual-inertial SLAM process/export pose stream.",
                imu_text.strip()[:86] if imu_text else "Waiting for inertial telemetry.",
            ],
        )
        return frame, self.render_map(), self.state

    def render_map(self) -> np.ndarray:
        return draw_top_down_map(
            self.state,
            map_size=self.map_size,
            title=f"{self.name} map",
            subtitle="Waiting for native SLAM pose/map output",
            metric=True,
        )

    def reset(self) -> None:
        self.state = MappingState(
            backend=self.name,
            mode="external",
            quality=self.precision_label,
            status="reset",
            metric_scale=True,
            pose_source=self.name,
        )
        self.fps.reset()

    def close(self) -> None:
        return None

    def launch_command(self) -> Sequence[str]:
        if self.spec.command_hint:
            return self.spec.command_hint.split()
        return [self.spec.binary]


def build_orbslam3_spec(config: BackendConfig) -> ExternalBackendSpec:
    binary = find_executable(
        config.orbslam3_bin,
        "mono_inertial.exe",
        "stereo_inertial.exe",
        "mono_euroc.exe",
        "stereo_euroc.exe",
        "rgbd_tum.exe",
        "mono_inertial",
        "stereo_inertial",
        "mono_euroc",
        "stereo_euroc",
        "rgbd_tum",
    )
    required: list[Path] = []
    if config.orbslam3_vocab:
        required.append(Path(config.orbslam3_vocab))
    settings = config.orbslam3_imu_settings or config.orbslam3_settings
    if settings:
        required.append(Path(settings))
    return ExternalBackendSpec(
        name="orbslam3",
        precision_label="GitHub ORB-SLAM3 visual-inertial SLAM with loop closure",
        binary=binary or config.orbslam3_bin,
        required_files=tuple(required),
        command_hint=" ".join(part for part in [binary or config.orbslam3_bin, config.orbslam3_vocab, settings] if part),
        reason="configure ORB-SLAM3 mono/stereo inertial binary plus vocabulary and IMU camera settings",
    )


def build_rtabmap_spec(config: BackendConfig) -> ExternalBackendSpec:
    binary = find_executable(config.rtabmap_bin, "rtabmap.exe", "rtabmap")
    return ExternalBackendSpec(
        name="rtabmap",
        precision_label="professional RGB-D/stereo mapping and loop closure",
        binary=binary or config.rtabmap_bin,
        reason="install RTAB-Map and expose rtabmap executable",
    )


def build_droidslam_spec(config: BackendConfig) -> ExternalBackendSpec:
    entry = config.droidslam_entry
    return ExternalBackendSpec(
        name="droidslam",
        precision_label="deep visual SLAM; GPU recommended",
        binary=entry,
        required_files=(Path(entry),) if entry else (),
        reason="configure --droidslam-entry to a working DROID-SLAM script",
    )


def build_dpvo_spec(config: BackendConfig) -> ExternalBackendSpec:
    entry = config.dpvo_entry
    return ExternalBackendSpec(
        name="dpvo",
        precision_label="deep patch visual odometry / SLAM; GPU recommended",
        binary=entry,
        required_files=(Path(entry),) if entry else (),
        reason="configure --dpvo-entry to a working DPVO script",
    )


def _resize_frame(frame: np.ndarray) -> np.ndarray:
    if frame is None or frame.size == 0:
        return np.zeros((360, 640, 3), dtype=np.uint8)
    height, width = frame.shape[:2]
    target_width = 640
    if width == target_width:
        return frame
    scale = target_width / max(1, width)
    return cv2.resize(frame, (target_width, int(height * scale)), interpolation=cv2.INTER_AREA)
