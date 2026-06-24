from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a printable ArUco marker for metric localization.")
    parser.add_argument("--output", default="output/aruco_marker_0.png", help="output PNG path")
    parser.add_argument("--id", type=int, default=0, help="marker id")
    parser.add_argument("--pixels", type=int, default=900, help="marker image size in pixels")
    parser.add_argument("--dictionary", default="DICT_5X5_100", help="OpenCV predefined dictionary name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dictionary_id = getattr(cv2.aruco, args.dictionary, cv2.aruco.DICT_5X5_100)
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    image = cv2.aruco.generateImageMarker(dictionary, args.id, args.pixels)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), image)
    print(f"ARUCO_MARKER_SAVED {output.resolve()}")
    print("Measure the printed marker side length and set marker_length_m in config/camera.yaml.")


if __name__ == "__main__":
    main()
