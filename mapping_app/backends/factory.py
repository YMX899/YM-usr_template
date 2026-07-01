from __future__ import annotations

from dataclasses import dataclass
import json

from ..config import BackendConfig, load_camera_calibration
from ..visual_odometry import OpticalFlowTrajectoryMapper
from .aruco_metric import ArucoMetricBackend
from .base import MappingBackend
from .external import (
    ExternalSlamBackend,
    build_droidslam_spec,
    build_dpvo_spec,
    build_orbslam3_spec,
    build_rtabmap_spec,
)


BACKEND_CHOICES = ("auto", "orbslam3", "rtabmap", "droidslam", "dpvo", "aruco_metric", "optical_flow", "opencv_fallback")


@dataclass(frozen=True)
class BackendSelection:
    backend: MappingBackend
    diagnostics: list[str]


def select_backend(config: BackendConfig) -> BackendSelection:
    requested = (config.backend or "auto").lower()
    if requested not in BACKEND_CHOICES:
        raise RuntimeError(f"Unknown backend: {requested}")

    optical_flow_params = _load_optical_flow_params(config)
    optical_flow = OpticalFlowTrajectoryMapper(**optical_flow_params)
    if requested in {"auto", "optical_flow", "opencv_fallback"}:
        availability = optical_flow.availability()
        diagnostics = [f"optical_flow: available - {availability.reason}"]
        return BackendSelection(backend=optical_flow, diagnostics=diagnostics)

    calibration = load_camera_calibration(config.camera_config)
    candidates: dict[str, MappingBackend] = {
        "orbslam3": ExternalSlamBackend(build_orbslam3_spec(config)),
        "rtabmap": ExternalSlamBackend(build_rtabmap_spec(config)),
        "droidslam": ExternalSlamBackend(build_droidslam_spec(config)),
        "dpvo": ExternalSlamBackend(build_dpvo_spec(config)),
        "aruco_metric": ArucoMetricBackend(calibration),
    }

    diagnostics: list[str] = []
    if requested != "auto":
        backend = candidates[requested]
        availability = backend.availability()
        diagnostics.append(f"{availability.name}: {availability.reason}")
        if not availability.available:
            raise RuntimeError(
                f"Backend '{requested}' is not available: {availability.reason}. "
                "Use --backend auto/optical_flow, or install/configure the requested backend."
            )
        return BackendSelection(backend=backend, diagnostics=diagnostics)

    raise RuntimeError(f"Backend '{requested}' is not available")


def _load_optical_flow_params(config: BackendConfig) -> dict[str, float | int]:
    params: dict[str, float | int] = {
        "target_width": int(config.optical_flow_target_width),
        "max_track_error": float(config.optical_flow_max_track_error),
        "freeze_yaw_rate_dps": float(config.freeze_yaw_rate_dps),
        "attenuate_yaw_rate_dps": float(config.attenuate_yaw_rate_dps),
        "freeze_angular_rate_dps": float(config.freeze_angular_rate_dps),
        "attenuate_angular_rate_dps": float(config.attenuate_angular_rate_dps),
    }
    path = config.trajectory_config
    if path is None:
        return params
    path = path.expanduser()
    if not path.exists():
        raise RuntimeError(f"Trajectory config not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "target_width",
        "max_track_error",
        "freeze_yaw_rate_dps",
        "attenuate_yaw_rate_dps",
        "freeze_angular_rate_dps",
        "attenuate_angular_rate_dps",
    ):
        if key in raw:
            params[key] = raw[key]
    return params
