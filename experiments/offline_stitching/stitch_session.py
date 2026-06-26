from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.offline_stitching.pipeline import stitch_saved_session


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline high-quality stitching from a saved frame session.")
    parser.add_argument("--session-dir", required=True, help="session directory produced by capture_session.py")
    parser.add_argument("--method", choices=("scans", "ecc"), default="scans", help="stitching method")
    parser.add_argument("--output-name", default="panorama_scan.jpg")
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--min-blur-score", type=float, default=45.0)
    parser.add_argument("--min-texture-std", type=float, default=0.0)
    parser.add_argument("--max-similarity", type=float, default=0.985)
    parser.add_argument("--registration-resol", type=float, default=0.6)
    parser.add_argument("--seam-resol", type=float, default=0.25)
    parser.add_argument("--pano-confidence", type=float, default=0.3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = stitch_saved_session(
        Path(args.session_dir),
        method=args.method,
        output_name=args.output_name,
        max_frames=args.max_frames,
        min_blur_score=args.min_blur_score,
        min_texture_std=args.min_texture_std,
        max_similarity=args.max_similarity,
        registration_resol=args.registration_resol,
        seam_resol=args.seam_resol,
        pano_confidence=args.pano_confidence,
    )
    print(f"STITCH_STATUS {result.status}", flush=True)
    print(f"PANORAMA_SAVED {result.panorama_path.resolve()}", flush=True)
    print(f"TOTAL_FRAMES {result.total_frames}", flush=True)
    print(f"SELECTED_FRAMES {len(result.selected_frames)}", flush=True)
    print(f"COMPOSITED_FRAMES {result.composited_count}", flush=True)
    print(f"METHOD {result.method}", flush=True)
    print(f"VARIANT {result.variant}", flush=True)


if __name__ == "__main__":
    main()
