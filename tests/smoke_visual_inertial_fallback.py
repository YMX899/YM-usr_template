from __future__ import annotations

from pathlib import Path
import sys
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mapping_app.telemetry import InertialSample
from mapping_app.visual_odometry import VisualOdometryMapper


def main() -> None:
    mapper = VisualOdometryMapper()
    world = np.full((360, 920, 3), 238, dtype=np.uint8)
    for x in range(0, 920, 40):
        cv2.line(world, (x, 0), (x, 360), (198, 208, 220), 1)
    for y in range(0, 360, 40):
        cv2.line(world, (0, y), (920, y), (198, 208, 220), 1)
    for i in range(80):
        cv2.circle(world, (30 + i * 11 % 860, 30 + i * 29 % 300), 5, (50 + i % 150, 80, 170), -1)

    state = None
    for i in range(16):
        frame = world[:, i * 10 : i * 10 + 640].copy()
        telemetry = InertialSample(
            timestamp=time.monotonic(),
            source="test_imu",
            roll_deg=0.2,
            pitch_deg=-0.1,
            yaw_deg=i * 0.8,
            gz_dps=8.0,
            altitude_m=1.0 + i * 0.01,
        )
        _camera, trajectory, state = mapper.update(frame, telemetry=telemetry)
    if state is None:
        raise SystemExit("no state")
    if state.pose_source != "opencv_pyrlk_ransac_trajectory":
        raise SystemExit("wrong pose source")
    if "test_imu" not in state.status:
        raise SystemExit("telemetry was not reflected in trajectory state")
    if trajectory.shape[1] < 320 or trajectory.shape[0] < 320:
        raise SystemExit(f"trajectory output is unexpectedly small: {trajectory.shape}")
    if len(state.trajectory) <= 1:
        raise SystemExit("trajectory did not accumulate points")
    print("VISUAL_INERTIAL_TRAJECTORY_OK")


if __name__ == "__main__":
    main()
