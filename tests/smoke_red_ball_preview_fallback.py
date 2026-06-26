from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="red_ball_preview_fallback_") as tmp:
        tmp_path = Path(tmp)
        video_path = tmp_path / "red_ball.mp4"
        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            12.0,
            (320, 180),
        )
        if not writer.isOpened():
            raise SystemExit("cannot create temporary video")
        for i in range(8):
            frame = np.full((180, 320, 3), (92, 110, 105), dtype=np.uint8)
            cv2.circle(frame, (120 + i * 12, 82), 18, (28, 28, 210), -1, cv2.LINE_AA)
            writer.write(frame)
        writer.release()

        runner = tmp_path / "runner.py"
        runner.write_text(
            textwrap.dedent(
                f"""
                import sys
                from pathlib import Path
                root = Path({str(ROOT)!r})
                sys.path.insert(0, str(root))
                import cv2
                import red_ball_follower

                def broken_imshow(*_args, **_kwargs):
                    raise cv2.error("cvShowImage is not implemented")

                cv2.imshow = broken_imshow
                cv2.waitKey = lambda *_args, **_kwargs: -1
                sys.argv = [
                    "red_ball_follower.py",
                    "--source-type", "local",
                    "--source-url", {str(video_path)!r},
                    "--frames", "5",
                    "--fps", "20",
                    "--log-every", "0.01",
                ]
                red_ball_follower.main()
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, str(runner)],
            cwd=str(ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=15,
        )
    print(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    for token in ("PREVIEW_FALLBACK_TK", "PREVIEW_TK_ENABLED", "RED_BALL_FOLLOWER_DONE frames=5"):
        if token not in proc.stdout:
            raise SystemExit(f"missing {token}")
    print("RED_BALL_PREVIEW_FALLBACK_SMOKE_OK")


if __name__ == "__main__":
    main()
