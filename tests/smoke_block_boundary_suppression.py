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
    rng = np.random.default_rng(7)
    block = 8
    low_h, low_w = 120, 160
    coarse = rng.integers(100, 150, size=(low_h // block, low_w // block, 1), dtype=np.uint8)
    low_res = np.repeat(np.repeat(coarse, block, axis=0), block, axis=1)
    low_res = np.repeat(low_res, 3, axis=2)

    for i in range(30):
        x = 10 + (i * 37) % (low_w - 20)
        y = 10 + (i * 29) % (low_h - 20)
        cv2.circle(low_res, (x, y), 2, (25, 70 + i * 3 % 80, 190), -1, cv2.LINE_AA)
        cv2.line(low_res, (max(0, x - 3), y - 2), (min(low_w - 1, x + 4), y + 3), (20, 35, 120), 1, cv2.LINE_AA)

    frame = mapper._resize_frame(low_res)
    gray = mapper._preprocess_gray(frame)
    points = mapper._detect_features(gray)
    if points is None or len(points) < 8:
        raise SystemExit("block suppression removed too many real texture points")

    scale = frame.shape[1] / low_w
    period = block * scale
    flat = points.reshape(-1, 2)
    near_block = 0
    for x, y in flat:
        dist_x = min(x % period, period - (x % period))
        dist_y = min(y % period, period - (y % period))
        if dist_x <= 3.0 or dist_y <= 3.0:
            near_block += 1
    ratio = near_block / max(1, len(flat))
    if ratio > 0.42:
        raise SystemExit(f"too many keypoints are still on block boundaries: {near_block}/{len(flat)}")
    print(f"BLOCK_SUPPRESSION_OK points={len(flat)} near_block_ratio={ratio:.2f}")


if __name__ == "__main__":
    main()
