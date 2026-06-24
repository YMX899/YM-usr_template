from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a printable ChArUco calibration board.")
    parser.add_argument("--output", default="output/charuco_board.png", help="output PNG path")
    parser.add_argument("--squares-x", type=int, default=7, help="number of chessboard squares on X")
    parser.add_argument("--squares-y", type=int, default=5, help="number of chessboard squares on Y")
    parser.add_argument("--square-length", type=float, default=0.04, help="physical square side in meters")
    parser.add_argument("--marker-length", type=float, default=0.03, help="physical marker side in meters")
    parser.add_argument("--pixels-x", type=int, default=2400, help="output image width")
    parser.add_argument("--pixels-y", type=int, default=1700, help="output image height")
    parser.add_argument("--dictionary", default="DICT_5X5_100", help="OpenCV predefined dictionary name")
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
    image = board.generateImage((args.pixels_x, args.pixels_y), marginSize=64)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), image)
    print(f"CHARUCO_BOARD_SAVED {output.resolve()}")
    print(f"SQUARE_LENGTH_M {args.square_length}")
    print(f"MARKER_LENGTH_M {args.marker_length}")


if __name__ == "__main__":
    main()
