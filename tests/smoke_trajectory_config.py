from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mapping_app.backends.factory import select_backend
from mapping_app.config import BackendConfig


def main() -> None:
    config_path = ROOT / "output" / "trajectory_config_smoke.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(
            {
                "target_width": 320,
                "max_track_error": 1.2,
                "freeze_yaw_rate_dps": 80.0,
                "attenuate_yaw_rate_dps": 40.0,
                "freeze_angular_rate_dps": 120.0,
                "attenuate_angular_rate_dps": 60.0,
            }
        ),
        encoding="utf-8",
    )
    selection = select_backend(BackendConfig(backend="optical_flow", trajectory_config=config_path))
    backend = selection.backend
    if getattr(backend, "target_width", None) != 320:
        raise SystemExit("target_width was not loaded")
    if getattr(backend, "max_track_error", None) != 1.2:
        raise SystemExit("max_track_error was not loaded")
    if getattr(backend, "freeze_yaw_rate_dps", None) != 80.0:
        raise SystemExit("freeze_yaw_rate_dps was not loaded")
    if getattr(backend, "freeze_angular_rate_dps", None) != 120.0:
        raise SystemExit("freeze_angular_rate_dps was not loaded")
    print("TRAJECTORY_CONFIG_OK")


if __name__ == "__main__":
    main()
