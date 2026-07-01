from __future__ import annotations

from pathlib import Path
import tempfile
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.offline_stitching.pipeline import create_session_dir, save_frame, stitch_saved_session
from tests.smoke_mjpeg_trajectory import _make_frames


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="offline_stitch_") as tmp:
        session_dir = create_session_dir(Path(tmp), prefix="smoke")
        previous = None
        for index, payload in enumerate(_make_frames()[:14]):
            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                raise SystemExit("failed to decode synthetic frame")
            save_frame(image, session_dir=session_dir, index=index, previous_frame=previous)
            previous = image

        result = stitch_saved_session(
            session_dir,
            max_frames=10,
            min_blur_score=5.0,
            max_similarity=0.998,
            registration_resol=0.6,
            seam_resol=0.25,
            pano_confidence=0.2,
        )
        print(f"STITCH_STATUS {result.status}")
        print(f"PANORAMA {result.panorama_path}")
        print(f"SELECTED {len(result.selected_frames)}")

        image = cv2.imread(str(result.panorama_path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise SystemExit("offline panorama was not generated")
        if image.shape[1] <= 730:
            raise SystemExit(f"offline panorama did not expand enough: {image.shape}")
        if float(np.std(image)) < 8.0:
            raise SystemExit("offline panorama looks blank")


if __name__ == "__main__":
    main()
