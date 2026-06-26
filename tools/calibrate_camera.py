from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate a camera with a ChArUco board.")
    parser.add_argument("--source", choices=("camera", "video", "images"), default="camera")
    parser.add_argument("--source-value", default="0", help="camera index, video path, or image directory")
    parser.add_argument("--output", default="config/camera.yaml", help="output calibration YAML")
    parser.add_argument("--samples", type=int, default=35, help="number of valid board observations")
    parser.add_argument("--squares-x", type=int, default=7)
    parser.add_argument("--squares-y", type=int, default=5)
    parser.add_argument("--square-length", type=float, default=0.04, help="physical square side in meters")
    parser.add_argument("--marker-length", type=float, default=0.03, help="physical marker side in meters")
    parser.add_argument("--dictionary", default="DICT_5X5_100")
    parser.add_argument("--headless", action="store_true", help="do not show preview window")
    parser.add_argument("--min-corners", type=int, default=8, help="minimum ChArUco corners per accepted frame")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dictionary_id = getattr(cv2.aruco, args.dictionary, cv2.aruco.DICT_5X5_100)
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    board = cv2.aruco.CharucoBoard(
        (args.squares_x, args.squares_y),
        args.square_length,
        args.marker_length,
        dictionary,
    )
    detector = cv2.aruco.CharucoDetector(board)

    all_corners: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None

    for frame in iter_frames(args):
        if frame is None or frame.size == 0:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)
        preview = frame.copy()
        if marker_ids is not None:
            cv2.aruco.drawDetectedMarkers(preview, marker_corners, marker_ids)
        valid = charuco_corners is not None and charuco_ids is not None and len(charuco_corners) >= args.min_corners
        if valid:
            cv2.aruco.drawDetectedCornersCharuco(preview, charuco_corners, charuco_ids)
            all_corners.append(charuco_corners)
            all_ids.append(charuco_ids)
            print(f"ACCEPTED_SAMPLE {len(all_corners)}/{args.samples} corners={len(charuco_corners)}")
            time.sleep(0.08)
        else:
            print(f"SKIP_SAMPLE corners={0 if charuco_corners is None else len(charuco_corners)}")

        if not args.headless:
            cv2.putText(
                preview,
                f"samples {len(all_corners)}/{args.samples}",
                (20, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (30, 230, 80) if valid else (40, 180, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("ChArUco calibration", preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

        if len(all_corners) >= args.samples:
            break

    if not args.headless:
        cv2.destroyAllWindows()

    if image_size is None:
        raise SystemExit("NO_FRAMES_READ")
    if len(all_corners) < max(8, min(args.samples, 12)):
        raise SystemExit(f"NOT_ENOUGH_VALID_SAMPLES {len(all_corners)}")

    rms, camera_matrix, dist_coeffs, _rvecs, _tvecs = cv2.aruco.calibrateCameraCharuco(
        all_corners,
        all_ids,
        board,
        image_size,
        None,
        None,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "width": int(image_size[0]),
        "height": int(image_size[1]),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
        "marker_length_m": float(args.marker_length),
        "charuco_square_length_m": float(args.square_length),
        "charuco_marker_length_m": float(args.marker_length),
        "dictionary": args.dictionary,
        "rms_reprojection_error": float(rms),
    }
    with output.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print(f"CAMERA_CALIBRATION_SAVED {output.resolve()}")
    print(f"RMS_REPROJECTION_ERROR {float(rms):.6f}")


def iter_frames(args: argparse.Namespace):
    if args.source == "images":
        root = Path(args.source_value)
        paths = sorted(
            p for p in root.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        for path in paths:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is not None:
                yield frame
        return

    source = int(args.source_value) if args.source == "camera" else args.source_value
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"CANNOT_OPEN_SOURCE {args.source_value}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


if __name__ == "__main__":
    main()
