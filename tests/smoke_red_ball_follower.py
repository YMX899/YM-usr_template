from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from red_ball_follower import (
    ControlCommand,
    FlightControlAdapter,
    GroundTargetFollower,
    MfudpFlightControlClient,
    RedBallDetector,
    RedBallFollower,
    SelectedObjectTracker,
)


def main() -> None:
    image = np.full((360, 640, 3), (96, 120, 108), dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (639, 359), (105, 124, 112), -1)
    cv2.circle(image, (450, 135), 58, (36, 36, 190), -1, cv2.LINE_AA)
    cv2.circle(image, (432, 116), 15, (95, 95, 230), -1, cv2.LINE_AA)

    detector = RedBallDetector(min_area=100, min_radius=6)
    detection = detector.detect(image)
    if not detection.found:
        raise SystemExit("red ball was not detected")
    if abs(detection.center_x - 450) > 4 or abs(detection.center_y - 135) > 4:
        raise SystemExit(f"unexpected red ball center: {detection}")
    if detection.confidence < 0.55:
        raise SystemExit(f"red ball confidence too low: {detection.confidence}")

    noise = np.full((240, 320, 3), (82, 105, 96), dtype=np.uint8)
    for i in range(36):
        x = 12 + (i * 31) % 296
        y = 12 + (i * 47) % 216
        cv2.circle(noise, (x, y), 2 + (i % 2), (25, 25, 210), -1, cv2.LINE_AA)
    if RedBallDetector().detect(noise).found:
        raise SystemExit("small red noise dots should not be detected as the ball")
    cv2.circle(noise, (224, 96), 26, (30, 30, 205), -1, cv2.LINE_AA)
    cv2.circle(noise, (216, 88), 7, (95, 95, 235), -1, cv2.LINE_AA)
    noise_detection = RedBallDetector().detect(noise)
    if not noise_detection.found:
        raise SystemExit("real red ball among noise was not detected")
    if abs(noise_detection.center_x - 224) > 5 or abs(noise_detection.center_y - 96) > 5:
        raise SystemExit(f"detector selected noise instead of real ball: {noise_detection}")

    follower = RedBallFollower(
        max_axis=0.35,
        yaw_gain=0.65,
        vertical_gain=0.55,
        pitch_gain=0.45,
        smoothing=1.0,
        confidence_min=0.45,
    )
    command = follower.control_for(image.shape, detection, armed=False, flightmode=2)
    if command.yaw <= 0.05:
        raise SystemExit(f"ball is right of center; yaw should be positive: {command}")
    if command.vspeed <= 0.05:
        raise SystemExit(f"ball is above center; vspeed should be positive: {command}")
    if command.pitch >= 0:
        raise SystemExit(f"large nearby ball should reduce forward pitch: {command}")

    ground = GroundTargetFollower(
        frame_width=320,
        frame_height=240,
        center_x=160,
        center_y=135,
        front_y=54,
        back_y=212.4,
        left_x=50.9,
        right_x=270.6,
        max_axis=0.35,
        smoothing=1.0,
        confidence_min=0.45,
    )
    left = detection.__class__(found=True, center_x=50.9, center_y=135, radius=30, confidence=0.9)
    right = detection.__class__(found=True, center_x=270.6, center_y=135, radius=30, confidence=0.9)
    front = detection.__class__(found=True, center_x=160, center_y=54, radius=30, confidence=0.9)
    back = detection.__class__(found=True, center_x=160, center_y=212.4, radius=30, confidence=0.9)
    if ground.control_for((240, 320, 3), left, armed=False, flightmode=2).roll >= -0.30:
        raise SystemExit("ground left target should command negative roll")
    if ground.control_for((240, 320, 3), right, armed=False, flightmode=2).roll <= 0.30:
        raise SystemExit("ground right target should command positive roll")
    if ground.control_for((240, 320, 3), front, armed=False, flightmode=2).pitch <= 0.30:
        raise SystemExit("ground front target should command positive pitch")
    if ground.control_for((240, 320, 3), back, armed=False, flightmode=2).pitch >= -0.30:
        raise SystemExit("ground back target should command negative pitch")

    packet = MfudpFlightControlClient.build_packet(
        armed=False,
        flightmode=2,
        roll=command.roll,
        pitch=command.pitch,
        yaw=command.yaw,
        vspeed=command.vspeed,
        client_id=7,
        seq=9,
    )
    fields = packet.split(",")
    if fields[:5] != ["MFUDP1", "7", "9", "0", "2"]:
        raise SystemExit(f"unexpected MFUDP1 header: {packet}")
    if len(fields) != 9:
        raise SystemExit(f"unexpected MFUDP1 field count: {packet}")

    adapter = FlightControlAdapter(
        backend="local",
        control_host="192.0.2.1",
        control_port=4210,
        timeout=0.01,
    )
    if adapter.transport != "local-mfudp":
        raise SystemExit(f"expected local MFUDP transport, got {adapter.transport}")
    dry = adapter.dry_packet(ControlCommand(flightmode=2, roll=-0.2, pitch=0.1), seq=3)
    if "MFUDP1" not in dry or ",-0.2000,0.1000," not in dry:
        raise SystemExit(f"unexpected dry packet through adapter: {dry}")

    tracker = SelectedObjectTracker(tracker_type="mil")
    roi_frame = np.full((180, 280, 3), (88, 101, 96), dtype=np.uint8)
    cv2.rectangle(roi_frame, (110, 52), (170, 118), (220, 210, 60), -1)
    if not tracker.request_selection((110, 52, 60, 66)):
        raise SystemExit("roi tracker rejected a valid selection")
    first_roi = tracker.detect(roi_frame)
    if not first_roi.found:
        raise SystemExit("roi tracker failed to initialize from a valid selection")
    shifted = np.full((180, 280, 3), (88, 101, 96), dtype=np.uint8)
    cv2.rectangle(shifted, (130, 64), (190, 130), (220, 210, 60), -1)
    tracked = tracker.detect(shifted)
    if not tracked.found:
        raise SystemExit("roi tracker lost the selected object")
    if abs(tracked.center_x - 160) > 24 or abs(tracked.center_y - 97) > 24:
        raise SystemExit(f"roi tracker drifted too far: {tracked}")
    distractor = np.full((180, 280, 3), (88, 101, 96), dtype=np.uint8)
    cv2.rectangle(distractor, (10, 8), (72, 78), (220, 210, 60), -1)
    lost = tracker.detect(distractor)
    if lost.found:
        raise SystemExit(f"roi tracker should drop a far distractor instead of relocking: {lost}")
    reappeared = np.full((180, 280, 3), (88, 101, 96), dtype=np.uint8)
    cv2.rectangle(reappeared, (142, 68), (202, 134), (220, 210, 60), -1)
    reacquired = tracker.detect(reappeared)
    if not reacquired.found:
        raise SystemExit("roi tracker should reacquire the original object when it reappears nearby")
    if abs(reacquired.center_x - 172) > 26 or abs(reacquired.center_y - 101) > 26:
        raise SystemExit(f"roi tracker reacquired the wrong place: {reacquired}")

    with tempfile.TemporaryDirectory(prefix="red_ball_follower_") as tmp:
        path = Path(tmp) / "red_ball.mp4"
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            12.0,
            (640, 360),
        )
        if not writer.isOpened():
            raise SystemExit("cannot create temporary video")
        for i in range(14):
            frame = np.full((360, 640, 3), (95, 116, 108), dtype=np.uint8)
            cv2.circle(frame, (210 + i * 14, 175), 24, (28, 28, 205), -1, cv2.LINE_AA)
            writer.write(frame)
        writer.release()

        roi_path = Path(tmp) / "roi_target.mp4"
        writer = cv2.VideoWriter(
            str(roi_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            12.0,
            (320, 180),
        )
        if not writer.isOpened():
            raise SystemExit("cannot create temporary roi video")
        for i in range(12):
            frame = np.full((180, 320, 3), (88, 104, 98), dtype=np.uint8)
            cv2.rectangle(frame, (70 + i * 8, 60), (116 + i * 8, 112), (225, 215, 50), -1)
            writer.write(frame)
        writer.release()

        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "red_ball_follower.py"),
                "--source-type",
                "local",
                "--source-url",
                str(path),
                "--headless",
                "--frames",
                "8",
                "--fps",
                "20",
                "--log-every",
                "0.01",
                "--mode",
                "ground",
            ],
            cwd=str(ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=15,
        )
        roi_proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "red_ball_follower.py"),
                "--source-type",
                "local",
                "--source-url",
                str(roi_path),
                "--headless",
                "--frames",
                "8",
                "--fps",
                "20",
                "--log-every",
                "0.01",
                "--mode",
                "ground",
                "--target-mode",
                "roi",
                "--tracker",
                "mil",
                "--roi",
                "70,60,46,52",
            ],
            cwd=str(ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=15,
        )
    print(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    for token in ("RED_BALL_FOLLOWER", "target=", "packet=MFUDP1", "RED_BALL_FOLLOWER_DONE frames=8"):
        if token not in proc.stdout:
            raise SystemExit(f"missing {token}")
    print(roi_proc.stdout)
    if roi_proc.returncode != 0:
        raise SystemExit(roi_proc.returncode)
    for token in ("target_mode=roi", "ROI_SELECTION initial=70,60,46,52", "reason=ground_tracking", "RED_BALL_FOLLOWER_DONE frames=8"):
        if token not in roi_proc.stdout:
            raise SystemExit(f"missing ROI token {token}")
    print("RED_BALL_FOLLOWER_SMOKE_OK")


if __name__ == "__main__":
    main()
