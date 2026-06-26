from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from mapping_app.sources import build_source, resolve_video_source_config

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.offline_stitching.pipeline import DEFAULT_SESSION_ROOT, create_session_dir, save_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture frames to disk before any stitching/processing.")
    parser.add_argument("--source-type", default="auto", choices=("auto", "sdk", "mjpeg", "snapshot", "rtsp", "local"))
    parser.add_argument("--source-url", default="", help="URL/index for mjpeg/snapshot/rtsp/local")
    parser.add_argument("--esp-host", default="", help="ESP32 host for SDK capture")
    parser.add_argument("--esp-port", type=int, default=4211)
    parser.add_argument("--local-port", type=int, default=0)
    parser.add_argument("--rx-timeout", type=float, default=0.03)
    parser.add_argument("--frames", type=int, default=120, help="number of frames to save")
    parser.add_argument("--sample-every", type=int, default=1, help="save one frame every N source frames")
    parser.add_argument("--session-root", default=str(DEFAULT_SESSION_ROOT))
    parser.add_argument("--session-name", default="capture")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_config = resolve_video_source_config(source_type=args.source_type, source_url=args.source_url)
    source = build_source(
        source_type=source_config.source_type,
        source_url=source_config.url,
        esp_host=args.esp_host or None,
        esp_port=args.esp_port,
        local_port=args.local_port,
        timeout=args.rx_timeout,
    )
    session_dir = create_session_dir(Path(args.session_root), prefix=args.session_name)
    previous_frame = None
    saved = 0
    seen = 0
    print(f"SESSION_DIR {session_dir.resolve()}", flush=True)
    print(f"SOURCE_SELECTED {source_config.source_type} {source_config.url}".rstrip(), flush=True)
    try:
        deadline = time.monotonic() + max(20.0, args.frames * 1.5)
        while saved < args.frames and time.monotonic() < deadline:
            ok, frame = source.read()
            if not ok:
                continue
            seen += 1
            if seen % max(1, args.sample_every) != 0:
                continue
            item = save_frame(
                frame,
                session_dir=session_dir,
                index=saved,
                previous_frame=previous_frame,
                jpeg_quality=args.jpeg_quality,
            )
            previous_frame = frame
            saved += 1
            print(
                f"SAVED_FRAME index={item.index} blur={item.blur_score:.2f} similarity={item.similarity_to_previous:.4f} path={item.path.name}",
                flush=True,
            )
    finally:
        source.close()
    print(f"CAPTURE_DONE saved={saved} seen={seen}", flush=True)


if __name__ == "__main__":
    main()
