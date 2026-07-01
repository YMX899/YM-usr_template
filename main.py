from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from mapping_app.backends.factory import BACKEND_CHOICES, select_backend
from mapping_app.config import BackendConfig, ROOT
from mapping_app.sources import SOURCE_CHOICES, build_source, resolve_video_source_config
from mapping_app.telemetry import InertialTelemetryClient
from mapping_app.ui import MappingWindow


def _infer_host_from_source(url: str) -> str:
    value = str(url or "").strip()
    if not value or "://" not in value:
        return ""
    try:
        from urllib.parse import urlsplit

        return urlsplit(value).hostname or ""
    except Exception:
        return ""


def _is_url(value: str) -> bool:
    return "://" in str(value or "")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open a local aircraft trajectory window with optical-flow fallback.")
    parser.add_argument(
        "--backend",
        choices=BACKEND_CHOICES,
        default="auto",
        help="trajectory backend; auto prefers configured precision backends, then optical-flow trajectory",
    )
    parser.add_argument(
        "--source-type",
        choices=SOURCE_CHOICES,
        default="auto",
        help="frame source; auto uses the saved RenesasAgent video source if present, otherwise SDK USER_RX",
    )
    parser.add_argument(
        "--source-url",
        default="",
        help="video source URL/index for mjpeg/snapshot/rtsp/local; auto can read RenesasAgent config",
    )
    parser.add_argument(
        "--esp-host",
        default="",
        help="ESP32 host for yueming_sdk UDP 4211; empty uses SDK default, currently madflight.local",
    )
    parser.add_argument("--esp-port", type=int, default=4211, help="ESP32 yueming_sdk image/user-data UDP port")
    parser.add_argument("--telemetry-host", default="", help="ESP32 host/IP for MFTEL1 inertial UDP telemetry; empty infers from video source")
    parser.add_argument("--telemetry-url", default="", help="full HTTP telemetry overview URL, for example http://10.207.172.44/api/overview")
    parser.add_argument("--telemetry-port", type=int, default=4210, help="ESP32 MFTEL1 UDP telemetry port")
    parser.add_argument("--telemetry-hz", type=float, default=10.0, help="inertial telemetry polling rate")
    parser.add_argument("--telemetry-log", default=str(ROOT / "output" / "inertial_telemetry.csv"), help="CSV log path for inertial telemetry; empty disables logging")
    parser.add_argument("--no-telemetry", action="store_true", help="disable inertial telemetry polling")
    parser.add_argument("--trajectory-config", default="", help="JSON config from tools/optimize_straight_trajectory.py")
    parser.add_argument("--target-width", type=int, default=320, help="internal optical-flow processing width")
    parser.add_argument("--max-track-error", type=float, default=1.2, help="forward/back optical-flow error threshold")
    parser.add_argument("--freeze-yaw-rate", type=float, default=80.0, help="freeze visual translation above this IMU yaw rate in deg/s")
    parser.add_argument("--attenuate-yaw-rate", type=float, default=40.0, help="strongly reduce visual translation above this IMU yaw rate in deg/s")
    parser.add_argument("--freeze-angular-rate", type=float, default=120.0, help="freeze visual translation above this IMU angular-rate magnitude in deg/s")
    parser.add_argument("--attenuate-angular-rate", type=float, default=60.0, help="strongly reduce visual translation above this IMU angular-rate magnitude in deg/s")
    parser.add_argument("--local-port", type=int, default=0, help="local UDP port; 0 lets the OS choose")
    parser.add_argument("--rx-timeout", type=float, default=0.03, help="seconds to wait for SDK image data per UI tick")
    parser.add_argument("--fps", type=float, default=30.0, help="target UI update rate")
    parser.add_argument("--headless", action="store_true", help="run without showing the window; useful for tests")
    parser.add_argument("--frames", type=int, default=45, help="headless frame count")
    parser.add_argument("--max-seconds", type=float, default=0.0, help="headless maximum wait time; 0 uses a generous default")
    parser.add_argument("--save-trajectory", default="", help="optional path to save the final trajectory image")
    parser.add_argument("--save-map", default="", help="deprecated alias for --save-trajectory")
    parser.add_argument("--camera-config", default=str(ROOT / "config" / "camera.yaml"), help="camera calibration YAML")
    parser.add_argument("--map-dir", default=str(ROOT / "output" / "professional_map"), help="directory for backend map output")
    parser.add_argument("--orbslam3-bin", default="", help="ORB-SLAM3 executable path")
    parser.add_argument("--orbslam3-vocab", default="", help="ORB-SLAM3 ORBvoc.txt path")
    parser.add_argument("--orbslam3-settings", default="", help="ORB-SLAM3 camera settings YAML")
    parser.add_argument("--orbslam3-imu-settings", default="", help="ORB-SLAM3 visual-inertial camera+IMU settings YAML")
    parser.add_argument("--rtabmap-bin", default="", help="RTAB-Map executable path")
    parser.add_argument("--droidslam-entry", default="", help="DROID-SLAM entry script path")
    parser.add_argument("--dpvo-entry", default="", help="DPVO entry script path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend_config = BackendConfig(
        backend=args.backend,
        camera_config=Path(args.camera_config),
        map_dir=Path(args.map_dir),
        orbslam3_bin=args.orbslam3_bin,
        orbslam3_vocab=args.orbslam3_vocab,
        orbslam3_settings=args.orbslam3_settings,
        orbslam3_imu_settings=args.orbslam3_imu_settings,
        rtabmap_bin=args.rtabmap_bin,
        droidslam_entry=args.droidslam_entry,
        dpvo_entry=args.dpvo_entry,
        trajectory_config=Path(args.trajectory_config) if args.trajectory_config else None,
        optical_flow_target_width=args.target_width,
        optical_flow_max_track_error=args.max_track_error,
        freeze_yaw_rate_dps=args.freeze_yaw_rate,
        attenuate_yaw_rate_dps=args.attenuate_yaw_rate,
        freeze_angular_rate_dps=args.freeze_angular_rate,
        attenuate_angular_rate_dps=args.attenuate_angular_rate,
    )
    source_config = resolve_video_source_config(source_type=args.source_type, source_url=args.source_url)
    selection = select_backend(backend_config)
    for line in selection.diagnostics:
        print(f"BACKEND_CHECK {line}", flush=True)
    print(f"BACKEND_SELECTED {selection.backend.name}", flush=True)
    if selection.backend.name in {"optical_flow", "opencv_fallback"}:
        print("BACKEND_WARNING Optical-flow trajectory is relative-only and does not build a map.", flush=True)
    print(
        f"SOURCE_SELECTED {source_config.source_type}"
        + (f" {source_config.url}" if source_config.url else ""),
        flush=True,
    )
    telemetry = None
    if not args.no_telemetry:
        telemetry_url = args.telemetry_url.strip()
        telemetry_host_arg = args.telemetry_host.strip()
        telemetry_http_target = telemetry_url or (telemetry_host_arg if _is_url(telemetry_host_arg) else "")
        telemetry_host = (
            _infer_host_from_source(telemetry_url)
            or _infer_host_from_source(telemetry_host_arg)
            or telemetry_host_arg
            or _infer_host_from_source(source_config.url)
            or args.esp_host
            or "madflight.local"
        )
        telemetry = InertialTelemetryClient(
            host=telemetry_host,
            port=args.telemetry_port,
            http_base_url=telemetry_http_target or telemetry_host,
            poll_hz=args.telemetry_hz,
            log_path=args.telemetry_log,
        )
        telemetry.start()
        print(
            f"TELEMETRY_ENABLED host={telemetry_host} port={args.telemetry_port}"
            + (f" url={telemetry_http_target}" if telemetry_http_target else ""),
            flush=True,
        )

    source = build_source(
        source_type=source_config.source_type,
        source_url=source_config.url,
        esp_host=args.esp_host or None,
        esp_port=args.esp_port,
        local_port=args.local_port,
        timeout=args.rx_timeout,
    )
    window = MappingWindow(
        source,
        backend=selection.backend,
        telemetry=telemetry,
        diagnostics=selection.diagnostics,
        target_fps=args.fps,
        headless=args.headless,
    )
    if args.headless:
        window.run_headless(frames=args.frames, max_seconds=args.max_seconds)
        state = window.last_state
        if state is None:
            raise SystemExit("NO_MAPPING_STATE")
        trajectory_output = args.save_trajectory or args.save_map
        if trajectory_output:
            output = Path(trajectory_output)
            output.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output), window.mapper.render_map())
            print(f"SAVED_TRAJECTORY {output}", flush=True)
        print("TRAJECTORY_SMOKE_OK", flush=True)
        print(f"BACKEND {state.backend}", flush=True)
        print(f"QUALITY {state.quality}", flush=True)
        print(f"METRIC_SCALE {state.metric_scale}", flush=True)
        print(f"FRAMES {window.frames_processed}", flush=True)
        print(f"POSITION {state.x:.2f} {state.y:.2f}", flush=True)
        print(f"PATH_POINTS {len(state.trajectory)}", flush=True)
        return
    window.run()


if __name__ == "__main__":
    main()
