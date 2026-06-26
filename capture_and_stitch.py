from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.offline_stitching.pipeline import create_session_dir, save_frame, stitch_saved_session
from mapping_app.sources import build_source, resolve_video_source_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture the live stream to disk, then stitch it offline automatically.")
    parser.add_argument("--source-type", default="auto", choices=("auto", "sdk", "mjpeg", "snapshot", "rtsp", "local"))
    parser.add_argument("--source-url", default="", help="URL/index for mjpeg/snapshot/rtsp/local")
    parser.add_argument("--esp-host", default="", help="ESP32 host for SDK capture")
    parser.add_argument("--esp-port", type=int, default=4211)
    parser.add_argument("--local-port", type=int, default=0)
    parser.add_argument("--rx-timeout", type=float, default=0.03)
    parser.add_argument("--frames", type=int, default=120, help="number of frames to save")
    parser.add_argument("--sample-every", type=int, default=2, help="save one frame every N source frames")
    parser.add_argument("--session-root", default="output/offline_sessions")
    parser.add_argument("--session-name", default="capture_run")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--max-frames", type=int, default=18, help="max frames used during offline stitching")
    parser.add_argument("--min-blur-score", type=float, default=7.0)
    parser.add_argument("--min-texture-std", type=float, default=30.0)
    parser.add_argument("--max-similarity", type=float, default=0.9895)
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
        while saved < args.frames:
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
    result = stitch_saved_session(
        session_dir,
        method="ecc",
        output_name="panorama_auto_ecc.jpg",
        max_frames=args.max_frames,
        min_blur_score=args.min_blur_score,
        min_texture_std=args.min_texture_std,
        max_similarity=args.max_similarity,
    )
    print(f"STITCH_STATUS {result.status}", flush=True)
    print(f"PANORAMA_SAVED {result.panorama_path.resolve()}", flush=True)
    print(f"SELECTED_FRAMES {len(result.selected_frames)}", flush=True)
    print(f"COMPOSITED_FRAMES {result.composited_count}", flush=True)
    print(f"METHOD {result.method}", flush=True)
    print(f"VARIANT {result.variant}", flush=True)


if __name__ == "__main__":
    main()
