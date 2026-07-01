from __future__ import annotations

from pathlib import Path
import sys
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mapping_app.telemetry import InertialSample
from mapping_app.visual_odometry import OpticalFlowTrajectoryMapper


def main() -> None:
    mapper = OpticalFlowTrajectoryMapper(target_width=480)
    base = np.full((360, 480, 3), 236, dtype=np.uint8)
    for i in range(120):
        x = 24 + (i * 37) % 430
        y = 24 + (i * 53) % 310
        color = ((40 + i * 3) % 190, (70 + i * 7) % 170, (120 + i * 11) % 120)
        cv2.circle(base, (x, y), 4 + (i % 3), color, -1, cv2.LINE_AA)
        cv2.line(base, (max(0, x - 8), y), (min(479, x + 9), min(359, y + 5)), (35, 45, 90), 1, cv2.LINE_AA)

    state = None
    for index in range(18):
        yaw_deg = index * 2.2
        matrix = cv2.getRotationMatrix2D((240, 180), yaw_deg, 1.0)
        frame = cv2.warpAffine(base, matrix, (480, 360), flags=cv2.INTER_LINEAR, borderValue=(236, 236, 236))
        telemetry = InertialSample(
            timestamp=time.monotonic(),
            source="imu_rotation_test",
            yaw_deg=yaw_deg,
            gz_dps=90.0,
        )
        _debug, _trajectory, state = mapper.update(frame, telemetry=telemetry)

    if state is None:
        raise SystemExit("no state")
    drift = float(np.hypot(state.x, state.y))
    if drift > 20.0:
        raise SystemExit(f"rotation-only sequence drifted too far: {drift:.2f}px")
    if "imu_rotation_test" not in state.status:
        raise SystemExit("IMU sample was not reflected in trajectory state")
    if mapper.last_turn_mode != "freeze":
        raise SystemExit(f"high-yaw rotation did not freeze translation: {mapper.last_turn_mode}")
    print(f"IMU_ROTATION_COMPENSATION_OK drift={drift:.2f}px conf={mapper.last_motion_confidence:.2f}")


if __name__ == "__main__":
    main()
