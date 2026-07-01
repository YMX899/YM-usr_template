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
    base = np.full((360, 480, 3), 232, dtype=np.uint8)
    for i in range(160):
        x = 20 + (i * 43) % 440
        y = 20 + (i * 59) % 320
        cv2.circle(base, (x, y), 3 + i % 4, ((60 + i * 5) % 160, 80, 170), -1, cv2.LINE_AA)

    state = None
    for index in range(20):
        yaw_deg = index * 3.5
        matrix = cv2.getRotationMatrix2D((240, 180), yaw_deg, 1.0)
        frame = cv2.warpAffine(base, matrix, (480, 360), flags=cv2.INTER_LINEAR, borderValue=(232, 232, 232))
        noise = np.zeros_like(frame)
        cv2.randu(noise, 0, 8)
        frame = cv2.add(frame, noise)
        telemetry = InertialSample(
            timestamp=time.monotonic(),
            source="high_turn_test",
            yaw_deg=yaw_deg,
            gz_dps=105.0,
        )
        _debug, _trajectory, state = mapper.update(frame, telemetry=telemetry)

    if state is None:
        raise SystemExit("no state")
    drift = float(np.hypot(state.x, state.y))
    if drift > 30.0:
        raise SystemExit(f"high-turn freeze drifted too far: {drift:.2f}px")
    if mapper.last_turn_mode != "freeze":
        raise SystemExit(f"expected freeze mode, got {mapper.last_turn_mode}")
    print(f"HIGH_TURN_FREEZE_OK drift={drift:.2f}px mode={mapper.last_turn_mode}")


if __name__ == "__main__":
    main()
