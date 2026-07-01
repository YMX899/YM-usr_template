from __future__ import annotations

from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mapping_fake_sdk_") as tmp:
        tmp_path = Path(tmp)
        _write_fake_sdk(tmp_path)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
        trajectory_path = ROOT / "output" / "sdk_image_trajectory.png"
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "main.py"),
                "--backend",
                "auto",
                "--source-type",
                "sdk",
                "--no-telemetry",
                "--headless",
                "--frames",
                "24",
                "--fps",
                "15",
                "--save-trajectory",
                str(trajectory_path),
            ],
            cwd=str(ROOT),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=20,
        )
    print(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    required = [
        "FAKE_SDK_CONNECT",
        "FAKE_SDK_CLOSE",
        "TRAJECTORY_SMOKE_OK",
        "BACKEND_SELECTED",
        "BACKEND optical_flow",
        "BACKEND_WARNING",
        "PATH_POINTS",
    ]
    for token in required:
        if token not in proc.stdout:
            raise SystemExit(f"missing {token}")
    if not trajectory_path.exists() or trajectory_path.stat().st_size < 1000:
        raise SystemExit("trajectory output was not generated")
    match = re.search(r"PATH_POINTS\s+(\d+)", proc.stdout)
    if not match or int(match.group(1)) <= 1:
        raise SystemExit("SDK image frames did not produce a trajectory")

    missing = subprocess.run(
        [
            sys.executable,
            str(ROOT / "main.py"),
            "--backend",
            "orbslam3",
            "--source-type",
            "sdk",
            "--no-telemetry",
            "--headless",
            "--frames",
            "2",
        ],
        cwd=str(ROOT),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=20,
    )
    print(missing.stdout)
    if missing.returncode == 0:
        raise SystemExit("explicit missing ORB-SLAM3 backend should fail")
    if "Backend 'orbslam3' is not available" not in missing.stdout:
        raise SystemExit("missing backend diagnostic is unclear")


def _write_fake_sdk(tmp_path: Path) -> None:
    package = tmp_path / "yueming_sdk"
    package.mkdir()
    (package / "__init__.py").write_text(
        textwrap.dedent(
            r'''
            from __future__ import annotations

            import cv2
            import numpy as np

            _chunks = []
            _index = 0


            def connect_board(*, timeout=0.0, local_port=0, esp_host=None, esp_port=4211, discover=False):
                global _chunks, _index
                print(f"FAKE_SDK_CONNECT host={esp_host} port={esp_port} local={local_port}", flush=True)
                frames = []
                world = np.full((520, 1200, 3), 245, dtype=np.uint8)
                for x in range(0, 1200, 40):
                    cv2.line(world, (x, 0), (x, 520), (218, 226, 235), 1)
                for y in range(0, 520, 40):
                    cv2.line(world, (0, y), (1200, y), (218, 226, 235), 1)
                for i in range(90):
                    x = 30 + (i * 113) % 1120
                    y = 30 + (i * 71) % 450
                    cv2.circle(world, (x, y), 5, ((40 + i * 7) % 180, (70 + i * 13) % 180, 170), -1)
                for i in range(18):
                    image = world[60:420, 20 + i * 12:660 + i * 12].copy()
                    cv2.putText(image, f"aircraft frame {i}", (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 45, 60), 2)
                    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    if ok:
                        payload = encoded.tobytes()
                        frame_id = i & 0xFFFF
                        parts = [payload[j:j + 90] for j in range(0, len(payload), 90)]
                        total = len(parts)
                        for chunk_index, part in enumerate(parts):
                            header = (
                                b"RAIMG1"
                                + frame_id.to_bytes(2, "little")
                                + chunk_index.to_bytes(2, "little")
                                + total.to_bytes(2, "little")
                            )
                            frames.append((header + part, {"type": "image", "seq": i, "channel": 1}))
                _chunks = frames
                _index = 0
                return {"running": True, "connected": True, "protocol": "fake-yueming-sdk"}


            def receive_data(timeout=0.01):
                global _index
                if not _chunks:
                    return None, None
                item = _chunks[_index % len(_chunks)]
                _index += 1
                return item


            def link_status():
                return {"running": True, "connected": True, "rx_packets": _index}


            def close_board():
                print("FAKE_SDK_CLOSE", flush=True)
            '''
        ).strip()
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
