from __future__ import annotations

import argparse
import csv
import json
import math
import signal
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mapping_app.sources import SOURCE_CHOICES, build_source, resolve_video_source_config
from mapping_app.telemetry import InertialSample, InertialTelemetryClient


class SampleBuffer:
    def __init__(self, *, max_samples: int = 5000) -> None:
        self.max_samples = int(max(100, max_samples))
        self._samples: list[tuple[int, InertialSample]] = []
        self._lock = threading.Lock()

    def append(self, capture_ns: int, sample: InertialSample) -> bool:
        with self._lock:
            if self._samples and self._samples[-1][0] == capture_ns:
                return False
            if self._samples and self._same_sample(self._samples[-1][1], sample):
                return False
            self._samples.append((capture_ns, sample))
            if len(self._samples) > self.max_samples:
                self._samples = self._samples[-self.max_samples :]
            return True

    def nearest(self, capture_ns: int) -> tuple[int, InertialSample, int] | None:
        with self._lock:
            if not self._samples:
                return None
            best_capture_ns, best_sample = min(self._samples, key=lambda item: abs(item[0] - capture_ns))
        return best_capture_ns, best_sample, capture_ns - best_capture_ns

    @staticmethod
    def _same_sample(a: InertialSample, b: InertialSample) -> bool:
        if abs(a.timestamp - b.timestamp) > 1e-9:
            return False
        return (
            a.source == b.source
            and a.roll_deg == b.roll_deg
            and a.pitch_deg == b.pitch_deg
            and a.yaw_deg == b.yaw_deg
            and a.gx_dps == b.gx_dps
            and a.gy_dps == b.gy_dps
            and a.gz_dps == b.gz_dps
            and a.ax_mps2 == b.ax_mps2
            and a.ay_mps2 == b.ay_mps2
            and a.az_mps2 == b.az_mps2
            and a.altitude_m == b.altitude_m
            and a.vertical_speed_mps == b.vertical_speed_mps
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture camera frames and IMU samples with shared host timestamps.")
    parser.add_argument("--source-type", choices=SOURCE_CHOICES, default="auto")
    parser.add_argument("--source-url", default="", help="video source URL/index for mjpeg/snapshot/rtsp/local")
    parser.add_argument("--esp-host", default="", help="ESP32 host for SDK image source")
    parser.add_argument("--esp-port", type=int, default=4211, help="SDK image/user-data UDP port")
    parser.add_argument("--local-port", type=int, default=0)
    parser.add_argument("--rx-timeout", type=float, default=0.03)
    parser.add_argument("--telemetry-host", default="", help="ESP32 host/IP for UDP MFTEL1 telemetry")
    parser.add_argument("--telemetry-port", type=int, default=4210)
    parser.add_argument("--telemetry-url", default="", help="optional full HTTP /api/overview fallback URL")
    parser.add_argument("--telemetry-hz", type=float, default=80.0, help="IMU polling rate; use high value for synchronization")
    parser.add_argument("--duration", type=float, default=30.0, help="capture duration in seconds; <=0 captures until Ctrl+C")
    parser.add_argument("--frames", type=int, default=0, help="optional frame limit; 0 means no frame limit")
    parser.add_argument("--output-dir", default=str(ROOT / "output" / "synced_capture"), help="root output directory")
    parser.add_argument("--session-name", default="", help="optional session folder name")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--sync-warn-ms", type=float, default=40.0, help="print warning if nearest IMU is older/newer than this")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stop_event = threading.Event()
    signal.signal(signal.SIGINT, lambda _sig, _frame: stop_event.set())

    session_dir = _make_session_dir(Path(args.output_dir), args.session_name)
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    source_config = resolve_video_source_config(source_type=args.source_type, source_url=args.source_url)
    telemetry_host = args.telemetry_host or _infer_host(source_config.url) or args.esp_host or "madflight.local"
    telemetry_url = args.telemetry_url or telemetry_host

    source = build_source(
        source_type=source_config.source_type,
        source_url=source_config.url,
        esp_host=args.esp_host or None,
        esp_port=args.esp_port,
        local_port=args.local_port,
        timeout=args.rx_timeout,
    )
    telemetry = InertialTelemetryClient(
        host=telemetry_host,
        port=args.telemetry_port,
        http_base_url=telemetry_url,
        poll_hz=args.telemetry_hz,
        log_path="",
    )
    telemetry.start()

    imu_buffer = SampleBuffer(max_samples=int(max(5000, args.telemetry_hz * 90)))
    imu_csv = (session_dir / "imu.csv").open("w", newline="", encoding="utf-8")
    sync_csv = (session_dir / "sync.csv").open("w", newline="", encoding="utf-8")
    imu_writer = csv.DictWriter(imu_csv, fieldnames=_imu_fieldnames())
    sync_writer = csv.DictWriter(sync_csv, fieldnames=_sync_fieldnames())
    imu_writer.writeheader()
    sync_writer.writeheader()
    imu_lock = threading.Lock()

    print(f"SESSION_DIR {session_dir.resolve()}", flush=True)
    print(f"SOURCE_SELECTED {source_config.source_type} {source_config.url}".rstrip(), flush=True)
    print(f"TELEMETRY_SELECTED host={telemetry_host} port={args.telemetry_port} hz={args.telemetry_hz}", flush=True)
    print("Hold the aircraft and move it by hand. Press Ctrl+C to stop.", flush=True)

    imu_thread = threading.Thread(
        target=_imu_loop,
        args=(telemetry, imu_buffer, imu_writer, imu_lock, stop_event),
        name="synced-capture-imu",
        daemon=True,
    )
    imu_thread.start()

    frame_count = 0
    start_ns = time.monotonic_ns()
    deadline_ns = start_ns + int(args.duration * 1e9) if args.duration and args.duration > 0 else 0
    try:
        while not stop_event.is_set():
            if args.frames > 0 and frame_count >= args.frames:
                break
            if deadline_ns and time.monotonic_ns() >= deadline_ns:
                break
            ok, frame = source.read()
            capture_ns = time.monotonic_ns()
            if not ok or frame is None or frame.size == 0:
                continue

            frame_name = f"frame_{frame_count:06d}.jpg"
            frame_path = frames_dir / frame_name
            cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpeg_quality)])
            nearest = imu_buffer.nearest(capture_ns)
            row = _sync_row(
                frame_index=frame_count,
                frame_path=f"frames/{frame_name}",
                frame_capture_ns=capture_ns,
                start_ns=start_ns,
                frame_shape=frame.shape,
                nearest=nearest,
            )
            sync_writer.writerow(row)
            sync_csv.flush()

            age_ms = row["imu_dt_ms"]
            warn = " WARN_SYNC" if age_ms == "" or abs(float(age_ms)) > args.sync_warn_ms else ""
            print(
                f"FRAME {frame_count:06d} t={_elapsed_s(start_ns, capture_ns):.3f}s "
                f"imu_dt_ms={age_ms} imu_source={row['imu_source']}{warn}",
                flush=True,
            )
            frame_count += 1
    finally:
        stop_event.set()
        imu_thread.join(timeout=1.0)
        telemetry.close()
        source.close()
        imu_csv.close()
        sync_csv.close()
        _write_metadata(
            session_dir,
            args=args,
            source_name=source.name,
            source_config=asdict(source_config),
            telemetry_host=telemetry_host,
            frame_count=frame_count,
            started_ns=start_ns,
            stopped_ns=time.monotonic_ns(),
        )
    print(f"CAPTURE_DONE frames={frame_count} session={session_dir.resolve()}", flush=True)


def _imu_loop(
    telemetry: InertialTelemetryClient,
    imu_buffer: SampleBuffer,
    writer: csv.DictWriter[str],
    lock: threading.Lock,
    stop_event: threading.Event,
) -> None:
    while not stop_event.is_set():
        sample = telemetry.latest()
        capture_ns = time.monotonic_ns()
        if sample is not None and sample.is_fresh and imu_buffer.append(capture_ns, sample):
            with lock:
                writer.writerow(_imu_row(capture_ns, sample))
        time.sleep(0.001)


def _imu_fieldnames() -> list[str]:
    return [
        "imu_capture_ns",
        "source",
        "roll_deg",
        "pitch_deg",
        "yaw_deg",
        "gx_dps",
        "gy_dps",
        "gz_dps",
        "ax_mps2",
        "ay_mps2",
        "az_mps2",
        "altitude_m",
        "vertical_speed_mps",
        "armed",
        "mode",
    ]


def _sync_fieldnames() -> list[str]:
    return [
        "frame_index",
        "frame_path",
        "frame_capture_ns",
        "frame_elapsed_s",
        "frame_width",
        "frame_height",
        "imu_capture_ns",
        "imu_dt_ms",
        "imu_source",
        "roll_deg",
        "pitch_deg",
        "yaw_deg",
        "gx_dps",
        "gy_dps",
        "gz_dps",
        "ax_mps2",
        "ay_mps2",
        "az_mps2",
        "altitude_m",
        "vertical_speed_mps",
    ]


def _imu_row(capture_ns: int, sample: InertialSample) -> dict[str, Any]:
    return {
        "imu_capture_ns": capture_ns,
        "source": sample.source,
        "roll_deg": _num(sample.roll_deg),
        "pitch_deg": _num(sample.pitch_deg),
        "yaw_deg": _num(sample.yaw_deg),
        "gx_dps": _num(sample.gx_dps),
        "gy_dps": _num(sample.gy_dps),
        "gz_dps": _num(sample.gz_dps),
        "ax_mps2": _num(sample.ax_mps2),
        "ay_mps2": _num(sample.ay_mps2),
        "az_mps2": _num(sample.az_mps2),
        "altitude_m": _num(sample.altitude_m),
        "vertical_speed_mps": _num(sample.vertical_speed_mps),
        "armed": "" if sample.armed is None else int(sample.armed),
        "mode": "" if sample.mode is None else sample.mode,
    }


def _sync_row(
    *,
    frame_index: int,
    frame_path: str,
    frame_capture_ns: int,
    start_ns: int,
    frame_shape: tuple[int, ...],
    nearest: tuple[int, InertialSample, int] | None,
) -> dict[str, Any]:
    height, width = frame_shape[:2]
    row: dict[str, Any] = {
        "frame_index": frame_index,
        "frame_path": frame_path,
        "frame_capture_ns": frame_capture_ns,
        "frame_elapsed_s": f"{_elapsed_s(start_ns, frame_capture_ns):.6f}",
        "frame_width": width,
        "frame_height": height,
        "imu_capture_ns": "",
        "imu_dt_ms": "",
        "imu_source": "",
        "roll_deg": "",
        "pitch_deg": "",
        "yaw_deg": "",
        "gx_dps": "",
        "gy_dps": "",
        "gz_dps": "",
        "ax_mps2": "",
        "ay_mps2": "",
        "az_mps2": "",
        "altitude_m": "",
        "vertical_speed_mps": "",
    }
    if nearest is None:
        return row
    imu_capture_ns, sample, dt_ns = nearest
    row.update(
        {
            "imu_capture_ns": imu_capture_ns,
            "imu_dt_ms": f"{dt_ns / 1e6:.3f}",
            "imu_source": sample.source,
            "roll_deg": _num(sample.roll_deg),
            "pitch_deg": _num(sample.pitch_deg),
            "yaw_deg": _num(sample.yaw_deg),
            "gx_dps": _num(sample.gx_dps),
            "gy_dps": _num(sample.gy_dps),
            "gz_dps": _num(sample.gz_dps),
            "ax_mps2": _num(sample.ax_mps2),
            "ay_mps2": _num(sample.ay_mps2),
            "az_mps2": _num(sample.az_mps2),
            "altitude_m": _num(sample.altitude_m),
            "vertical_speed_mps": _num(sample.vertical_speed_mps),
        }
    )
    return row


def _write_metadata(
    session_dir: Path,
    *,
    args: argparse.Namespace,
    source_name: str,
    source_config: dict[str, Any],
    telemetry_host: str,
    frame_count: int,
    started_ns: int,
    stopped_ns: int,
) -> None:
    metadata = {
        "created_unix_s": time.time(),
        "started_monotonic_ns": started_ns,
        "stopped_monotonic_ns": stopped_ns,
        "duration_s": (stopped_ns - started_ns) / 1e9,
        "frame_count": frame_count,
        "source_name": source_name,
        "source_config": source_config,
        "telemetry_host": telemetry_host,
        "args": vars(args),
        "files": {
            "frames_dir": "frames",
            "imu_csv": "imu.csv",
            "sync_csv": "sync.csv",
        },
        "sync_note": "Software sync via host time.monotonic_ns. imu_dt_ms = frame_capture_ns - nearest_imu_capture_ns.",
    }
    (session_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def _make_session_dir(root: Path, name: str) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    session_name = name.strip() or f"handheld_sync_{stamp}"
    path = root / session_name
    suffix = 1
    while path.exists():
        path = root / f"{session_name}_{suffix:02d}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def _infer_host(url: str) -> str:
    value = str(url or "").strip()
    if "://" not in value:
        return ""
    try:
        from urllib.parse import urlsplit

        return urlsplit(value).hostname or ""
    except Exception:
        return ""


def _elapsed_s(start_ns: int, now_ns: int) -> float:
    return (now_ns - start_ns) / 1e9


def _num(value: float | None) -> str:
    if value is None:
        return ""
    number = float(value)
    return f"{number:.6f}" if math.isfinite(number) else ""


if __name__ == "__main__":
    main()
