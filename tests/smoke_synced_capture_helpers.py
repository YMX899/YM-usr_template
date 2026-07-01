from __future__ import annotations

from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mapping_app.telemetry import InertialSample
from tools.capture_synced_camera_imu import SampleBuffer, _sync_row


def main() -> None:
    buffer = SampleBuffer(max_samples=10)
    sample_a = InertialSample(timestamp=time.monotonic(), source="test", yaw_deg=10.0, gz_dps=1.0)
    sample_b = InertialSample(timestamp=time.monotonic() + 0.01, source="test", yaw_deg=11.0, gz_dps=2.0)
    buffer.append(1_000_000_000, sample_a)
    buffer.append(1_020_000_000, sample_b)
    nearest = buffer.nearest(1_017_000_000)
    if nearest is None or nearest[1].yaw_deg != 11.0:
        raise SystemExit("nearest IMU sample match failed")
    row = _sync_row(
        frame_index=3,
        frame_path="frames/frame_000003.jpg",
        frame_capture_ns=1_017_000_000,
        start_ns=1_000_000_000,
        frame_shape=(240, 320, 3),
        nearest=nearest,
    )
    if row["imu_dt_ms"] != "-3.000":
        raise SystemExit(f"wrong dt: {row['imu_dt_ms']}")
    if row["frame_width"] != 320 or row["frame_height"] != 240:
        raise SystemExit("wrong frame shape fields")
    print("SYNCED_CAPTURE_HELPERS_OK")


if __name__ == "__main__":
    main()
