from __future__ import annotations

from dataclasses import dataclass

from ..config import BackendConfig, load_camera_calibration
from ..visual_odometry import VisualOdometryMapper
from .aruco_metric import ArucoMetricBackend
from .base import MappingBackend
from .external import (
    ExternalSlamBackend,
    build_droidslam_spec,
    build_dpvo_spec,
    build_orbslam3_spec,
    build_rtabmap_spec,
)


BACKEND_CHOICES = ("auto", "orbslam3", "rtabmap", "droidslam", "dpvo", "aruco_metric", "opencv_fallback")


@dataclass(frozen=True)
class BackendSelection:
    backend: MappingBackend
    diagnostics: list[str]


def select_backend(config: BackendConfig) -> BackendSelection:
    requested = (config.backend or "auto").lower()
    if requested not in BACKEND_CHOICES:
        raise RuntimeError(f"Unknown backend: {requested}")

    calibration = load_camera_calibration(config.camera_config)
    candidates: dict[str, MappingBackend] = {
        "orbslam3": ExternalSlamBackend(build_orbslam3_spec(config)),
        "rtabmap": ExternalSlamBackend(build_rtabmap_spec(config)),
        "droidslam": ExternalSlamBackend(build_droidslam_spec(config)),
        "dpvo": ExternalSlamBackend(build_dpvo_spec(config)),
        "aruco_metric": ArucoMetricBackend(calibration),
        "opencv_fallback": VisualOdometryMapper(),
    }

    diagnostics: list[str] = []
    if requested != "auto":
        backend = candidates[requested]
        availability = backend.availability()
        diagnostics.append(f"{availability.name}: {availability.reason}")
        if not availability.available:
            raise RuntimeError(
                f"Backend '{requested}' is not available: {availability.reason}. "
                "Use --backend auto/opencv_fallback, or install/configure the requested backend."
            )
        return BackendSelection(backend=backend, diagnostics=diagnostics)

    for name in ("orbslam3", "rtabmap", "droidslam", "dpvo", "aruco_metric"):
        backend = candidates[name]
        availability = backend.availability()
        diagnostics.append(f"{name}: {'available' if availability.available else 'missing'} - {availability.reason}")
        if availability.available:
            return BackendSelection(backend=backend, diagnostics=diagnostics)

    fallback = candidates["opencv_fallback"]
    availability = fallback.availability()
    diagnostics.append(f"opencv_fallback: available - {availability.reason}")
    return BackendSelection(backend=fallback, diagnostics=diagnostics)
