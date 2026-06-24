from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mapping_app.telemetry import parse_mftel1, parse_overview


def main() -> None:
    sample = parse_mftel1(
        "MFTEL1,7,42,1,2,2,4210,0.1,0.2,0.3,0.4,"
        "1.5,-2.5,123.0,100,11.0,12.0,13.0,0.1,0.2,9.8,1.23,-0.04,10,11,12,13"
    )
    if sample is None:
        raise SystemExit("MFTEL1 parse failed")
    assert sample.armed is True
    assert sample.mode == 2
    assert sample.roll_deg == 1.5
    assert sample.pitch_deg == -2.5
    assert sample.yaw_deg == 123.0
    assert sample.gz_dps == 13.0
    assert sample.az_mps2 == 9.8
    assert sample.altitude_m == 1.23
    assert sample.vertical_speed_mps == -0.04

    overview = parse_overview(
        {
            "flight": {"armed": False, "mode": 1},
            "imu": {
                "roll": 3.0,
                "pitch": 4.0,
                "yaw": 5.0,
                "gx": 0.1,
                "gy": 0.2,
                "gz": 0.3,
                "ax": 1.0,
                "ay": 2.0,
                "az": 3.0,
            },
            "alt": {"altitude_m": 0.7, "vertical_speed_mps": 0.8},
        }
    )
    if overview is None:
        raise SystemExit("overview parse failed")
    assert overview.armed is False
    assert overview.mode == 1
    assert overview.roll_deg == 3.0
    assert overview.yaw_deg == 5.0
    assert overview.altitude_m == 0.7
    print("TELEMETRY_PARSE_OK")


if __name__ == "__main__":
    main()
