from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import threading

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    frames = _make_frames()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(frames))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    trajectory_path = ROOT / "output" / "mjpeg_trajectory.png"
    try:
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "main.py"),
                "--backend",
                "optical_flow",
                "--source-type",
                "mjpeg",
                "--source-url",
                f"http://127.0.0.1:{server.server_port}/stream",
                "--no-telemetry",
                "--headless",
                "--frames",
                "24",
                "--fps",
                "12",
                "--max-seconds",
                "12",
                "--save-trajectory",
                str(trajectory_path),
            ],
            cwd=str(ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=18,
        )
    finally:
        server.shutdown()
        thread.join(timeout=2.0)
    print(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    for token in ("SOURCE_SELECTED mjpeg", "TRAJECTORY_SMOKE_OK", "PyrLK optical-flow aircraft trajectory"):
        if token not in proc.stdout:
            raise SystemExit(f"missing {token}")
    image = cv2.imread(str(trajectory_path))
    if image is None or image.size == 0:
        raise SystemExit("trajectory output was not generated")
    if image.shape[1] < 320 or image.shape[0] < 320:
        raise SystemExit(f"trajectory output is unexpectedly small: {image.shape}")
    if float(np.std(image)) < 8.0:
        raise SystemExit("trajectory output looks blank")


def _make_frames() -> list[bytes]:
    world = np.full((520, 1280, 3), 238, dtype=np.uint8)
    for x in range(0, world.shape[1], 40):
        cv2.line(world, (x, 0), (x, world.shape[0]), (198, 208, 220), 1)
    for y in range(0, world.shape[0], 40):
        cv2.line(world, (0, y), (world.shape[1], y), (198, 208, 220), 1)
    for i in range(140):
        x = 24 + (i * 97) % (world.shape[1] - 48)
        y = 24 + (i * 61) % (world.shape[0] - 48)
        color = ((45 + i * 7) % 170, (80 + i * 11) % 160, (110 + i * 13) % 120)
        cv2.circle(world, (x, y), 6, color, -1, cv2.LINE_AA)
        cv2.putText(world, str(i % 10), (x + 8, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 50, 65), 1)

    frames: list[bytes] = []
    for i in range(34):
        x0 = 20 + i * 13
        image = world[70:430, x0 : x0 + 640].copy()
        cv2.putText(image, f"mjpeg trajectory frame {i}", (24, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 45, 65), 2)
        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            frames.append(encoded.tobytes())
    return frames


def _make_handler(frames: list[bytes]):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/stream":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                for _ in range(3):
                    for frame in frames:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

        def log_message(self, _format: str, *_args: object) -> None:
            return

    return Handler


if __name__ == "__main__":
    main()
