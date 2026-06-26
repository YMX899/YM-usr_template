from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manual_flight_keyboard import AutoTrackSnapshot, AutoVisionTracker, FixedAutoTracker, KEY_AXES, ManualControlState, _parse_stick_pair
from red_ball_follower import ControlCommand, RedBallDetection
from red_ball_follower import MfudpFlightControlClient


def main() -> None:
    required = {
        "w": ("vspeed", 1.0),
        "s": ("vspeed", -1.0),
        "a": ("yaw", -1.0),
        "d": ("yaw", 1.0),
        "up": ("pitch", 1.0),
        "down": ("pitch", -1.0),
        "left": ("roll", -1.0),
        "right": ("roll", 1.0),
    }
    for key, (axis, sign) in required.items():
        axes = KEY_AXES.get(key)
        if axes is None or axes.get(axis) != sign:
            raise SystemExit(f"bad key mapping for {key}: {axes}")

    state = ManualControlState(armed=True, flightmode=2, roll=-0.6, pitch=0.6, yaw=-0.6, vspeed=0.6)
    packet = MfudpFlightControlClient.build_packet(
        armed=state.armed,
        flightmode=state.flightmode,
        roll=state.roll,
        pitch=state.pitch,
        yaw=state.yaw,
        vspeed=state.vspeed,
        client_id=11,
        seq=12,
    )
    expected = "MFUDP1,11,12,1,2,0.6000,-0.6000,0.6000,-0.6000"
    if packet != expected:
        raise SystemExit(f"bad packet: {packet}")
    state.zero_axes()
    if any((state.roll, state.pitch, state.yaw, state.vspeed)):
        raise SystemExit("zero_axes failed")
    snapshot = AutoTrackSnapshot(
        command=ControlCommand(roll=0.25, pitch=-0.2, target_found=True, reason="ground_tracking"),
        detection=RedBallDetection(found=True, center_x=180, center_y=140, confidence=0.9),
        updated_at=1.0,
        target_at=1.0,
        frames=12,
        fps=28.0,
        status="ground_tracking",
    )
    if not snapshot.command.target_found:
        raise SystemExit("auto snapshot target flag failed")
    roll, pitch = _parse_stick_pair("0.25,-0.10")
    if (roll, pitch) != (0.25, -0.10):
        raise SystemExit("stick pair parser failed")
    fixed = FixedAutoTracker(roll=0.25, pitch=-0.10, flightmode=2)
    first = fixed.latest()
    second = fixed.latest()
    if not first.command.target_found or first.command.roll != 0.25 or first.command.pitch != -0.10:
        raise SystemExit("fixed auto tracker command failed")
    if second.target_at <= first.target_at:
        raise SystemExit("fixed auto tracker freshness failed")
    roi_tracker = AutoVisionTracker(
        target_mode="roi",
        tracker_type="mil",
        roi="20,24,40,44",
        source_type="local",
        source_url="0",
        esp_host="",
        esp_port=4211,
        local_port=0,
        rx_timeout=0.01,
        fps=20.0,
        flightmode=2,
        max_axis=0.35,
        roll_gain=0.8,
        pitch_gain=0.8,
        min_confidence=0.5,
    )
    if roi_tracker.roi_tracker is None or not roi_tracker.roi_tracker.has_selection():
        raise SystemExit("roi auto tracker did not keep the initial ROI selection")
    print("MANUAL_FLIGHT_KEYBOARD_SMOKE_OK")


if __name__ == "__main__":
    main()
