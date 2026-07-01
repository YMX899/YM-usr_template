from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mapping_app.visual_odometry import OpticalFlowTrajectoryMapper


def main() -> None:
    mapper = OpticalFlowTrajectoryMapper(target_width=480)
    low_res = np.full((120, 160, 3), 232, dtype=np.uint8)
    for x in range(0, low_res.shape[1], 16):
        cv2.line(low_res, (x, 0), (x, low_res.shape[0]), (92, 96, 104), 1)
    for y in range(0, low_res.shape[0], 16):
        cv2.line(low_res, (0, y), (low_res.shape[1], y), (92, 96, 104), 1)

    for i in range(24):
        x = 14 + (i * 29) % 132
        y = 12 + (i * 23) % 96
        cv2.circle(low_res, (x, y), 2, (30 + i * 4, 70 + i * 3, 145), -1)
        cv2.line(low_res, (max(0, x - 3), y + 3), (min(low_res.shape[1] - 1, x + 5), y - 2), (40, 55, 90), 1)

    frame = mapper._resize_frame(low_res)
    gray = mapper._preprocess_gray(frame)
    points = mapper._detect_features(gray)
    if points is None or len(points) < 8:
        raise SystemExit("grid suppression removed too many real texture points")

    scale = frame.shape[1] / low_res.shape[1]
    grid_period = 16.0 * scale
    flat = points.reshape(-1, 2)
    near_grid = 0
    for x, y in flat:
        dist_x = min(x % grid_period, grid_period - (x % grid_period))
        dist_y = min(y % grid_period, grid_period - (y % grid_period))
        if dist_x <= 3.2 or dist_y <= 3.2:
            near_grid += 1
    ratio = near_grid / max(1, len(flat))
    if ratio > 0.35:
        raise SystemExit(f"too many keypoints are still on grid lines: {near_grid}/{len(flat)}")
    print(f"GRID_SUPPRESSION_OK points={len(flat)} near_grid_ratio={ratio:.2f}")


if __name__ == "__main__":
    main()
