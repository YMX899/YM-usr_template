from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import tempfile
import textwrap

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    camera_yaml = ROOT / "output" / "test_camera.yaml"
    trajectory_path = ROOT / "output" / "aruco_metric_trajectory.png"
    camera_yaml.parent.mkdir(parents=True, exist_ok=True)
    with camera_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "width": 640,
                "height": 360,
                "camera_matrix": [[620.0, 0.0, 320.0], [0.0, 620.0, 180.0], [0.0, 0.0, 1.0]],
                "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                "marker_length_m": 0.08,
                "dictionary": "DICT_5X5_100",
            },
            f,
            sort_keys=False,
        )

    with tempfile.TemporaryDirectory(prefix="mapping_fake_sdk_") as tmp:
        tmp_path = Path(tmp)
        _write_fake_sdk(tmp_path)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(tmp_path) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "main.py"),
                "--backend",
                "aruco_metric",
                "--source-type",
                "sdk",
                "--no-telemetry",
                "--camera-config",
                str(camera_yaml),
                "--headless",
                "--frames",
                "8",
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
    for token in ("FAKE_SDK_CONNECT", "FAKE_SDK_CLOSE", "BACKEND aruco_metric", "METRIC_SCALE True"):
        if token not in proc.stdout:
            raise SystemExit(f"missing {token}")
    if not trajectory_path.exists() or trajectory_path.stat().st_size < 1000:
        raise SystemExit("trajectory output was not generated")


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
                print("FAKE_SDK_CONNECT", flush=True)
                dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
                marker = cv2.aruco.generateImageMarker(dictionary, 0, 160)
                gray = np.full((360, 640), 255, dtype=np.uint8)
                gray[100:260, 240:400] = marker
                frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                if not ok:
                    raise RuntimeError("cannot encode marker frame")
                payload = encoded.tobytes()
                parts = [payload[i:i + 90] for i in range(0, len(payload), 90)]
                total = len(parts)
                _chunks = []
                for chunk_index, part in enumerate(parts):
                    header = (
                        b"RAIMG1"
                        + (1).to_bytes(2, "little")
                        + chunk_index.to_bytes(2, "little")
                        + total.to_bytes(2, "little")
                    )
                    _chunks.append((header + part, {"type": "image", "seq": 1, "channel": 1}))
                _index = 0
                return {"running": True, "connected": True}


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
