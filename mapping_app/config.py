from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CameraCalibration:
    width: int = 640
    height: int = 360
    camera_matrix: list[list[float]] | None = None
    dist_coeffs: list[float] | None = None
    marker_length_m: float = 0.08
    charuco_square_length_m: float = 0.04
    charuco_marker_length_m: float = 0.03
    dictionary: str = "DICT_5X5_100"

    @property
    def is_calibrated(self) -> bool:
        return bool(self.camera_matrix and self.dist_coeffs)


@dataclass(frozen=True)
class BackendConfig:
    backend: str = "auto"
    camera_config: Path = ROOT / "config" / "camera.yaml"
    map_dir: Path = ROOT / "output" / "professional_map"
    orbslam3_bin: str = ""
    orbslam3_vocab: str = ""
    orbslam3_settings: str = ""
    orbslam3_imu_settings: str = ""
    rtabmap_bin: str = ""
    droidslam_entry: str = ""
    dpvo_entry: str = ""
    force_external: bool = False
    fallback_ok: bool = True
    trajectory_config: Path | None = None
    optical_flow_target_width: int = 320
    optical_flow_max_track_error: float = 1.2
    freeze_yaw_rate_dps: float = 80.0
    attenuate_yaw_rate_dps: float = 40.0
    freeze_angular_rate_dps: float = 120.0
    attenuate_angular_rate_dps: float = 60.0


def load_camera_calibration(path: str | Path) -> CameraCalibration:
    path = Path(path)
    if not path.exists():
        return CameraCalibration()
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return CameraCalibration(
        width=int(raw.get("width", 640)),
        height=int(raw.get("height", 360)),
        camera_matrix=_matrix_or_none(raw.get("camera_matrix")),
        dist_coeffs=_list_or_none(raw.get("dist_coeffs")),
        marker_length_m=float(raw.get("marker_length_m", 0.08)),
        charuco_square_length_m=float(raw.get("charuco_square_length_m", 0.04)),
        charuco_marker_length_m=float(raw.get("charuco_marker_length_m", 0.03)),
        dictionary=str(raw.get("dictionary", "DICT_5X5_100")),
    )


def find_executable(*candidates: str) -> str:
    for item in candidates:
        if not item:
            continue
        expanded = os.path.expandvars(os.path.expanduser(item))
        if Path(expanded).exists():
            return str(Path(expanded))
        found = shutil.which(expanded)
        if found:
            return found
    return ""


def _matrix_or_none(value: Any) -> list[list[float]] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    rows: list[list[float]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != 3:
            return None
        rows.append([float(v) for v in row])
    return rows


def _list_or_none(value: Any) -> list[float] | None:
    if not isinstance(value, list) or not value:
        return None
    return [float(v) for v in value]
