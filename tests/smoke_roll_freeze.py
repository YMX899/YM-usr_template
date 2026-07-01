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
    mapper = OpticalFlowTrajectoryMapper(target_width=480, freeze_angular_rate_dps=70.0, attenuate_angular_rate_dps=35.0)
    base = np.full((360, 480, 3), 235, dtype=np.uint8)
    for index in range(150):
        x = 24 + (index * 47) % 430
        y = 24 + (index * 61) % 310
        cv2.circle(base, (x, y), 3 + index % 4, ((50 + index * 3) % 170, 110, 180), -1, cv2.LINE_AA)
        cv2.line(base, (max(0, x - 8), y), (min(479, x + 8), min(359, y + 4)), (35, 55, 90), 1, cv2.LINE_AA)

    state = None
    for index in range(18):
        angle_deg = index * 2.8
        matrix = cv2.getRotationMatrix2D((240, 180), angle_deg, 1.0)
        frame = cv2.warpAffine(base, matrix, (480, 360), flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))
        telemetry = InertialSample(
            timestamp=time.monotonic(),
            source="roll_freeze_test",
            roll_deg=angle_deg,
            gx_dps=95.0,
        )
        _debug, _trajectory, state = mapper.update(frame, telemetry=telemetry)

    if state is None:
        raise SystemExit("no state")
    drift = float(np.hypot(state.x, state.y))
    if drift > 8.0:
        raise SystemExit(f"roll-only sequence drifted too far: {drift:.2f}px")
    if mapper.last_turn_mode != "freeze":
        raise SystemExit(f"expected freeze mode, got {mapper.last_turn_mode}")
    print(f"ROLL_FREEZE_OK drift={drift:.2f}px mode={mapper.last_turn_mode}")


if __name__ == "__main__":
    main()
