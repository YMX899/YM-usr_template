from __future__ import annotations

import argparse
from dataclasses import dataclass
import threading
import time
import tkinter as tk
from typing import Any

import cv2
import numpy as np

from red_ball_follower import (
    DEFAULT_CONTROL_HOST,
    DEFAULT_CONTROL_PORT,
    ControlCommand,
    GroundTargetFollower,
    MfudpFlightControlClient,
    RedBallDetection,
    RedBallDetector,
    SelectedObjectTracker,
    TARGET_MODE_CHOICES,
    TRACKER_CHOICES,
    _infer_host_from_source,
    _interactive_roi_selection,
    _parse_roi_arg,
    draw_overlay,
)
from mapping_app.sources import SOURCE_CHOICES, build_source, resolve_video_source_config


@dataclass
class ManualControlState:
    armed: bool = False
    flightmode: int = 2
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    vspeed: float = 0.0

    def command(self) -> ControlCommand:
        return ControlCommand(
            armed=self.armed,
            flightmode=self.flightmode,
            roll=self.roll,
            pitch=self.pitch,
            yaw=self.yaw,
            vspeed=self.vspeed,
            reason="manual_keyboard",
        )

    def zero_axes(self) -> None:
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.vspeed = 0.0


@dataclass(frozen=True)
class AutoTrackSnapshot:
    command: ControlCommand = ControlCommand(reason="auto_idle")
    detection: RedBallDetection = RedBallDetection(found=False)
    updated_at: float = 0.0
    target_at: float = 0.0
    frames: int = 0
    fps: float = 0.0
    status: str = "idle"
    preview_bgr: np.ndarray | None = None


class AutoVisionTracker:
    def __init__(
        self,
        *,
        target_mode: str,
        tracker_type: str,
        roi: str,
        uetrack_config: str = "uetrack_tiny",
        uetrack_checkpoint: str = "",
        uetrack_device: str = "auto",
        uetrack_skip_frames: int = 1,
        source_type: str,
        source_url: str,
        esp_host: str,
        esp_port: int,
        local_port: int,
        rx_timeout: float,
        fps: float,
        flightmode: int,
        max_axis: float,
        roll_gain: float,
        pitch_gain: float,
        min_confidence: float,
    ) -> None:
        self.source_type = source_type
        self.source_url = source_url
        self.esp_host = esp_host
        self.esp_port = int(esp_port)
        self.local_port = int(local_port)
        self.rx_timeout = float(rx_timeout)
        self.fps = max(1.0, float(fps))
        self.flightmode = int(flightmode)
        self.target_mode = target_mode
        self.tracker_type = tracker_type
        self.roi = roi
        self.uetrack_skip_frames = max(0, int(uetrack_skip_frames))
        self.red_ball_detector = RedBallDetector()
        self.roi_tracker = SelectedObjectTracker(
            tracker_type=tracker_type,
            uetrack_config=uetrack_config,
            uetrack_checkpoint=uetrack_checkpoint,
            uetrack_device=uetrack_device,
        )
        initial_roi = _parse_roi_arg(roi)
        if initial_roi is not None:
            self.roi_tracker.request_selection(initial_roi)
            self.target_mode = "roi"
        self.detector = self.roi_tracker if self.target_mode == "roi" else self.red_ball_detector
        self.follower = GroundTargetFollower(
            max_axis=max_axis,
            roll_gain=roll_gain,
            pitch_gain=pitch_gain,
            confidence_min=min_confidence,
            smoothing=0.55,
        )
        self._snapshot = AutoTrackSnapshot()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._roi_parent: tk.Misc | None = None
        self._last_detection = RedBallDetection(found=False)
        self._last_detection_at = 0.0
        self._processed_frames = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="AutoVisionTracker", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.2)

    def latest(self) -> AutoTrackSnapshot:
        with self._lock:
            return self._snapshot

    def set_roi_parent(self, parent: tk.Misc | None) -> None:
        self._roi_parent = parent

    def request_roi_selection(self) -> bool:
        snapshot = self.latest()
        if snapshot.preview_bgr is None:
            with self._lock:
                self._snapshot = AutoTrackSnapshot(
                    command=snapshot.command,
                    detection=snapshot.detection,
                    updated_at=snapshot.updated_at,
                    target_at=snapshot.target_at,
                    frames=snapshot.frames,
                    fps=snapshot.fps,
                    status="roi_waiting_for_preview_frame",
                    preview_bgr=snapshot.preview_bgr,
                )
            return False
        selection = _interactive_roi_selection(snapshot.preview_bgr, prefer="tk", tk_parent=self._roi_parent)
        if selection is None:
            return False
        accepted = self.roi_tracker.request_selection(selection)
        if accepted:
            self.target_mode = "roi"
            self.detector = self.roi_tracker
        return accepted

    def clear_roi(self) -> None:
        self.roi_tracker.clear()
        self.target_mode = "roi"
        self.detector = self.roi_tracker

    def _set_snapshot(self, snapshot: AutoTrackSnapshot) -> None:
        with self._lock:
            self._snapshot = snapshot

    def _run(self) -> None:
        source = None
        try:
            config = resolve_video_source_config(source_type=self.source_type, source_url=self.source_url)
            source = build_source(
                source_type=config.source_type,
                source_url=config.url,
                esp_host=self.esp_host or None,
                esp_port=self.esp_port,
                local_port=self.local_port,
                timeout=self.rx_timeout,
            )
            self._set_snapshot(AutoTrackSnapshot(status=f"source:{config.source_type}"))
            frames = 0
            fps_frames = 0
            fps_started = time.monotonic()
            measured_fps = 0.0
            interval = 1.0 / self.fps
            while not self._stop.is_set():
                started = time.monotonic()
                ok, frame = source.read()
                now = time.monotonic()
                if not ok:
                    current = self.latest()
                    last_error = str(getattr(source, "last_error", "") or "").strip()
                    active_url = str(getattr(source, "active_url", "") or "").strip()
                    status = "waiting_frame"
                    if active_url:
                        status += f" {active_url}"
                    if last_error:
                        status += f" err={last_error}"
                    self._set_snapshot(
                        AutoTrackSnapshot(
                            command=ControlCommand(reason="auto_waiting_frame"),
                            updated_at=now,
                            target_at=current.target_at,
                            frames=frames,
                            fps=measured_fps,
                            status=status,
                            preview_bgr=current.preview_bgr,
                        )
                    )
                    time.sleep(0.005)
                    continue
                frames += 1
                fps_frames += 1
                self._processed_frames += 1
                elapsed = max(0.001, time.monotonic() - fps_started)
                if elapsed >= 1.0:
                    measured_fps = fps_frames / elapsed
                    fps_frames = 0
                    fps_started = time.monotonic()
                detection = self._detect_target(frame, now)
                command = self.follower.control_for(
                    frame.shape,
                    detection,
                    armed=False,
                    flightmode=self.flightmode,
                )
                preview = draw_overlay(
                    frame,
                    detection,
                    command,
                    dry_run=True,
                    target_mode=self.target_mode,
                    tracker_name=self.roi_tracker.active_tracker_name if self.target_mode == "roi" else "",
                    tracker_ready=bool(self.target_mode == "roi" and self.roi_tracker.has_selection()),
                )
                target_at = now if command.target_found else self.latest().target_at
                status = command.reason
                if self.target_mode == "roi":
                    if detection.found:
                        status = f"roi_tracking:{self.roi_tracker.active_tracker_name or self.tracker_type}"
                    elif self.roi_tracker.has_selection():
                        status = "roi_selected_waiting_reacquire"
                    else:
                        status = "roi_needs_selection"
                self._set_snapshot(
                    AutoTrackSnapshot(
                        command=command,
                        detection=detection,
                        updated_at=now,
                        target_at=target_at,
                        frames=frames,
                        fps=measured_fps,
                        status=status,
                        preview_bgr=preview,
                    )
                )
                spent = time.monotonic() - started
                if spent < interval:
                    time.sleep(interval - spent)
        except Exception as exc:
            self._set_snapshot(AutoTrackSnapshot(status=f"error:{exc}", updated_at=time.monotonic()))
        finally:
            if source is not None:
                source.close()

    def _detect_target(self, frame: np.ndarray, now: float) -> RedBallDetection:
        if self.target_mode != "roi":
            detection = self.red_ball_detector.detect(frame)
            self._last_detection = detection
            self._last_detection_at = now if detection.found else 0.0
            return detection
        if not self.roi_tracker.has_selection():
            self._last_detection = RedBallDetection(found=False)
            self._last_detection_at = 0.0
            return self._last_detection
        using_uetrack = self.roi_tracker.active_tracker_name.startswith("uetrack") or self.tracker_type in {
            "uetrack",
            "uetrack-auto",
        }
        if (
            using_uetrack
            and self.uetrack_skip_frames > 0
            and self._last_detection.found
            and (self._processed_frames % (self.uetrack_skip_frames + 1)) != 0
            and now - self._last_detection_at <= 0.25
        ):
            return self._last_detection
        detection = self.detector.detect(frame)
        self._last_detection = detection
        self._last_detection_at = now if detection.found else 0.0
        return detection


class FixedAutoTracker:
    """Inject a fresh fixed auto command to test the manual-flight control path."""

    def __init__(self, *, roll: float, pitch: float, flightmode: int) -> None:
        self.roll = _clamp(roll, -1.0, 1.0)
        self.pitch = _clamp(pitch, -1.0, 1.0)
        self.flightmode = int(flightmode)
        self.preview_bgr = self._make_preview()
        self._last_snapshot_at = 0.0

    def start(self) -> None:
        return

    def close(self) -> None:
        return

    def latest(self) -> AutoTrackSnapshot:
        now = time.monotonic()
        if now <= self._last_snapshot_at:
            now = self._last_snapshot_at + 1e-6
        self._last_snapshot_at = now
        command = ControlCommand(
            armed=False,
            flightmode=self.flightmode,
            roll=self.roll,
            pitch=self.pitch,
            yaw=0.0,
            vspeed=0.0,
            target_found=True,
            reason="auto_test_stick",
        )
        detection = RedBallDetection(found=True, center_x=160.0, center_y=135.0, confidence=1.0)
        return AutoTrackSnapshot(
            command=command,
            detection=detection,
            updated_at=now,
            target_at=now,
            fps=0.0,
            status="auto_test_stick",
            preview_bgr=self.preview_bgr,
        )

    def _make_preview(self) -> np.ndarray:
        image = np.full((240, 320, 3), (17, 24, 39), dtype=np.uint8)
        cv2.line(image, (160, 0), (160, 239), (75, 85, 99), 1)
        cv2.line(image, (0, 135), (319, 135), (75, 85, 99), 1)
        x = int(160 + self.roll * 110)
        y = int(135 - self.pitch * 80)
        cv2.circle(image, (x, y), 14, (0, 0, 255), -1)
        cv2.putText(image, "AUTO TEST STICK", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (229, 231, 235), 2)
        cv2.putText(
            image,
            f"roll {self.roll:+.2f}  pitch {self.pitch:+.2f}",
            (12, 218),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (134, 239, 172),
            1,
        )
        return image


class ManualFlightKeyboard:
    def __init__(
        self,
        *,
        control_host: str,
        control_port: int,
        timeout: float,
        axis_value: float,
        heartbeat_ms: int,
        dry_run: bool,
        flightmode: int,
        auto_tracker: Any | None = None,
        target_stale_ms: int = 250,
        manual_override_ms: int = 700,
    ) -> None:
        self.client = MfudpFlightControlClient(control_host, port=control_port, timeout=timeout)
        self.axis_value = abs(float(axis_value))
        self.heartbeat_ms = max(20, int(heartbeat_ms))
        self.dry_run = bool(dry_run)
        self.state = ManualControlState(flightmode=int(flightmode))
        self.auto_tracker = auto_tracker
        self.target_stale_seconds = max(0.05, float(target_stale_ms) / 1000.0)
        self.manual_override_seconds = max(0.05, float(manual_override_ms) / 1000.0)
        self.pressed: set[str] = set()
        self.last_keyboard_at = 0.0
        self.control_source = "idle"
        self.auto_status = "off" if auto_tracker is None else "starting"
        self.preview_image: tk.PhotoImage | None = None
        self.last_packet = ""
        self.last_sent_at = 0.0

        self.root = tk.Tk()
        self.root.title("Manual Flight Keyboard")
        self.root.geometry("760x720")
        self.root.minsize(560, 480)
        self.root.configure(bg="#111827")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._build_ui(control_host, control_port)
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease>", self._on_key_release)
        self.root.focus_force()
        if self.auto_tracker is not None:
            if hasattr(self.auto_tracker, "set_roi_parent"):
                self.auto_tracker.set_roi_parent(self.root)
            self.auto_tracker.start()

    def run(self) -> None:
        self._tick()
        self.root.mainloop()

    def close(self) -> None:
        if self.auto_tracker is not None:
            self.auto_tracker.close()
        self.pressed.clear()
        self.state.armed = False
        self.state.zero_axes()
        self._send_once(force=True)
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _build_ui(self, host: str, port: int) -> None:
        self.title_label = tk.Label(
            self.root,
            text="Manual Flight Keyboard",
            bg="#111827",
            fg="#f9fafb",
            font=("Segoe UI", 18, "bold"),
        )
        self.title_label.pack(pady=(18, 6))
        self.status_label = tk.Label(
            self.root,
            text="",
            bg="#111827",
            fg="#e5e7eb",
            font=("Consolas", 12),
            justify=tk.LEFT,
        )
        self.status_label.pack(fill=tk.X, padx=18, pady=8)
        self.help_label = tk.Label(
            self.root,
            text=(
                "W/S: up/down    A/D: yaw left/right\n"
                "Arrow keys: pitch/roll    Space: lock/unlock\n"
                "T: select auto-track target    C: clear selected target\n"
                "Release keys to zero axes. Close window to stop."
            ),
            bg="#111827",
            fg="#9ca3af",
            font=("Segoe UI", 11),
            justify=tk.LEFT,
        )
        self.help_label.pack(fill=tk.X, padx=18, pady=8)
        self.endpoint_label = tk.Label(
            self.root,
            text=f"endpoint {host}:{port}   mode {'dry-run' if self.dry_run else 'send'}",
            bg="#111827",
            fg="#60a5fa" if self.dry_run else "#f87171",
            font=("Segoe UI", 10),
        )
        self.endpoint_label.pack(fill=tk.X, padx=18, pady=(6, 0))
        self.preview_label = tk.Label(
            self.root,
            text="auto-track preview is off" if self.auto_tracker is None else "waiting for video frame",
            bg="#030712",
            fg="#9ca3af",
            font=("Segoe UI", 11),
            compound=tk.CENTER,
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True, padx=18, pady=12)

    def _on_key_press(self, event: tk.Event) -> None:
        key = _normalize_key(event)
        if key == "space":
            if "space" not in self.pressed:
                self.last_keyboard_at = time.monotonic()
                self.state.armed = not self.state.armed
                self.state.zero_axes()
                self._send_once(force=True)
            self.pressed.add("space")
            self._refresh_ui()
            return
        if key == "t":
            if self.auto_tracker is not None and hasattr(self.auto_tracker, "request_roi_selection"):
                self.last_keyboard_at = time.monotonic()
                if self.auto_tracker.request_roi_selection():
                    self.auto_status = "roi_selected"
                else:
                    self.auto_status = "roi_select_cancelled"
                self._refresh_ui()
            return
        if key == "c":
            if self.auto_tracker is not None and hasattr(self.auto_tracker, "clear_roi"):
                self.last_keyboard_at = time.monotonic()
                self.auto_tracker.clear_roi()
                self.auto_status = "roi_cleared"
                self._refresh_ui()
            return
        if key in KEY_AXES:
            self.last_keyboard_at = time.monotonic()
            self.pressed.add(key)
            self._apply_control_sources()
            self._send_once(force=True)
            self._refresh_ui()

    def _on_key_release(self, event: tk.Event) -> None:
        key = _normalize_key(event)
        if key in self.pressed:
            self.pressed.discard(key)
        if key in KEY_AXES:
            self.last_keyboard_at = time.monotonic()
            self._apply_control_sources()
            self._send_once(force=True)
            self._refresh_ui()

    def _apply_pressed_axes(self) -> bool:
        self.state.zero_axes()
        applied = False
        for key in self.pressed:
            axes = KEY_AXES.get(key)
            if not axes:
                continue
            applied = True
            for name, sign in axes.items():
                setattr(self.state, name, _clamp(getattr(self.state, name) + sign * self.axis_value, -1.0, 1.0))
        return applied

    def _apply_control_sources(self) -> None:
        now = time.monotonic()
        if self._apply_pressed_axes():
            self.control_source = "keyboard"
            return
        self.state.zero_axes()
        if now - self.last_keyboard_at < self.manual_override_seconds:
            self.control_source = "keyboard_holdoff"
            return
        snapshot = self.auto_tracker.latest() if self.auto_tracker is not None else None
        if snapshot is None:
            self.control_source = "idle"
            self.auto_status = "off"
            return
        target_age = max(0.0, now - snapshot.target_at) if snapshot.target_at else 999.0
        self.auto_status = f"{snapshot.status} age={target_age:.2f}s fps={snapshot.fps:.1f}"
        if not self.state.armed:
            self.control_source = "auto_blocked_locked"
            return
        if not snapshot.command.target_found or target_age > self.target_stale_seconds:
            self.control_source = "auto_stale"
            return
        self.state.roll = snapshot.command.roll
        self.state.pitch = snapshot.command.pitch
        self.state.yaw = 0.0
        self.state.vspeed = 0.0
        self.control_source = "auto_track"

    def _tick(self) -> None:
        self._apply_control_sources()
        self._send_once(force=False)
        self._refresh_ui()
        self._refresh_preview()
        self.root.after(self.heartbeat_ms, self._tick)

    def _send_once(self, *, force: bool) -> None:
        command = self.state.command()
        if self.dry_run:
            self.client.seq += 1
            self.last_packet = MfudpFlightControlClient.build_packet(
                armed=command.armed,
                flightmode=command.flightmode,
                roll=command.roll,
                pitch=command.pitch,
                yaw=command.yaw,
                vspeed=command.vspeed,
                client_id=self.client.client_id,
                seq=self.client.seq,
            )
            self.last_sent_at = time.monotonic()
            return
        if not force and not self.state.armed and not any((command.roll, command.pitch, command.yaw, command.vspeed)):
            return
        ack = self.client.send(command)
        self.last_packet = str(ack.get("packet", ""))
        self.last_sent_at = time.monotonic()

    def _refresh_ui(self) -> None:
        armed_text = "UNLOCKED / ARMED" if self.state.armed else "LOCKED / DISARMED"
        auto_line = ""
        if self.auto_tracker is not None:
            snapshot = self.auto_tracker.latest()
            auto_line = (
                f"\nauto_cmd roll {snapshot.command.roll:+.2f} "
                f"pitch {snapshot.command.pitch:+.2f} "
                f"found {int(snapshot.command.target_found)} "
                f"conf {snapshot.detection.confidence:.2f}"
            )
        self.status_label.configure(
            text=(
                f"{armed_text}\n"
                f"roll   {self.state.roll:+.2f}    pitch  {self.state.pitch:+.2f}\n"
                f"yaw    {self.state.yaw:+.2f}    vspeed {self.state.vspeed:+.2f}\n"
                f"source {self.control_source}    auto {self.auto_status}"
                f"{auto_line}\n"
                f"packet {self.last_packet}"
            ),
            fg="#86efac" if self.state.armed else "#e5e7eb",
        )

    def _refresh_preview(self) -> None:
        if self.auto_tracker is None:
            return
        snapshot = self.auto_tracker.latest()
        if snapshot.preview_bgr is None:
            self.preview_label.configure(text=f"waiting for video frame\n{snapshot.status}", image="")
            return
        rgb = cv2.cvtColor(snapshot.preview_bgr, cv2.COLOR_BGR2RGB)
        rgb = _fit_rgb(rgb, max_width=720, max_height=430)
        height, width = rgb.shape[:2]
        header = f"P6 {width} {height} 255 ".encode("ascii")
        self.preview_image = tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")
        self.preview_label.configure(image=self.preview_image, text="")


KEY_AXES: dict[str, dict[str, float]] = {
    "w": {"vspeed": 1.0},
    "s": {"vspeed": -1.0},
    "a": {"yaw": -1.0},
    "d": {"yaw": 1.0},
    "up": {"pitch": 1.0},
    "down": {"pitch": -1.0},
    "left": {"roll": -1.0},
    "right": {"roll": 1.0},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manual RA-rensen MFUDP1 flight keyboard.")
    parser.add_argument("--control-host", default="", help="flight-control UDP host; empty infers from saved video source or uses madflight.local")
    parser.add_argument("--control-port", type=int, default=DEFAULT_CONTROL_PORT, help="flight-control UDP port")
    parser.add_argument("--control-timeout", type=float, default=0.3, help="UDP socket timeout")
    parser.add_argument("--axis", type=float, default=0.6, help="axis value used by WASD/arrow keys")
    parser.add_argument("--heartbeat-ms", type=int, default=50, help="send interval while armed or keys are active")
    parser.add_argument("--flightmode", type=int, default=2, help="MFUDP1 flightmode field")
    parser.add_argument("--dry-run", action="store_true", help="show packets without sending UDP")
    parser.add_argument("--auto-track", action="store_true", help="enable vision auto assist inside this keyboard controller; default stays idle until you select a target")
    parser.add_argument("--target-mode", choices=TARGET_MODE_CHOICES, default="roi", help="roi starts idle until you select a target; red-ball uses color detection")
    parser.add_argument("--tracker", choices=TRACKER_CHOICES, default="auto", help="ROI tracker backend; use uetrack or uetrack-auto for the stronger model")
    parser.add_argument("--roi", default="", help="initial ROI as x,y,w,h for --target-mode roi")
    parser.add_argument("--uetrack-config", default="uetrack_tiny", help="UETrack config name under external/UETrack/experiments/uetrack")
    parser.add_argument("--uetrack-checkpoint", default="", help="UETrack checkpoint path; default follows the upstream folder layout")
    parser.add_argument("--uetrack-device", choices=("auto", "cpu", "cuda"), default="auto", help="device for UETrack inference")
    parser.add_argument("--uetrack-skip-frames", type=int, default=2, help="for UETrack on CPU, reuse the last result for this many frames between full inferences")
    parser.add_argument("--source-type", choices=SOURCE_CHOICES, default="auto", help="auto-track image source type")
    parser.add_argument("--source-url", default="", help="auto-track video source URL/index")
    parser.add_argument("--esp-host", default="", help="ESP32 host for SDK image input")
    parser.add_argument("--esp-port", type=int, default=4211, help="ESP32 SDK image/user-data UDP port")
    parser.add_argument("--local-port", type=int, default=0, help="local SDK UDP port")
    parser.add_argument("--rx-timeout", type=float, default=0.015, help="auto-track image read timeout")
    parser.add_argument("--vision-fps", type=float, default=12.0, help="auto-track processing rate")
    parser.add_argument("--target-stale-ms", type=int, default=250, help="auto target freshness window")
    parser.add_argument("--manual-override-ms", type=int, default=700, help="keyboard priority holdoff after key activity")
    parser.add_argument("--auto-max-axis", type=float, default=0.45, help="auto assist roll/pitch limit")
    parser.add_argument("--auto-gain", type=float, default=0.5, help="auto assist P gain for both roll and pitch")
    parser.add_argument("--auto-roll-gain", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--auto-pitch-gain", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--auto-min-confidence", type=float, default=0.50, help="auto assist minimum target confidence")
    parser.add_argument(
        "--auto-test-stick",
        default="",
        metavar="ROLL,PITCH",
        help="inject a fixed fresh auto roll,pitch command for control-path testing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = resolve_video_source_config(source_type=args.source_type, source_url=args.source_url)
    control_host = args.control_host or _infer_host_from_source(source.url) or DEFAULT_CONTROL_HOST
    auto_tracker = None
    if args.auto_test_stick:
        test_roll, test_pitch = _parse_stick_pair(args.auto_test_stick)
        auto_tracker = FixedAutoTracker(roll=test_roll, pitch=test_pitch, flightmode=args.flightmode)
    elif args.auto_track:
        auto_roll_gain = args.auto_roll_gain if args.auto_roll_gain is not None else args.auto_gain
        auto_pitch_gain = args.auto_pitch_gain if args.auto_pitch_gain is not None else args.auto_gain
        auto_tracker = AutoVisionTracker(
            target_mode=args.target_mode,
            tracker_type=args.tracker,
            roi=args.roi,
            uetrack_config=args.uetrack_config,
            uetrack_checkpoint=args.uetrack_checkpoint,
            uetrack_device=args.uetrack_device,
            uetrack_skip_frames=args.uetrack_skip_frames,
            source_type=args.source_type,
            source_url=args.source_url,
            esp_host=args.esp_host,
            esp_port=args.esp_port,
            local_port=args.local_port,
            rx_timeout=args.rx_timeout,
            fps=args.vision_fps,
            flightmode=args.flightmode,
            max_axis=args.auto_max_axis,
            roll_gain=auto_roll_gain,
            pitch_gain=auto_pitch_gain,
            min_confidence=args.auto_min_confidence,
        )
    app = ManualFlightKeyboard(
        control_host=control_host,
        control_port=args.control_port,
        timeout=args.control_timeout,
        axis_value=args.axis,
        heartbeat_ms=args.heartbeat_ms,
        dry_run=args.dry_run,
        flightmode=args.flightmode,
        auto_tracker=auto_tracker,
        target_stale_ms=args.target_stale_ms,
        manual_override_ms=args.manual_override_ms,
    )
    print(
        f"MANUAL_FLIGHT_KEYBOARD endpoint={control_host}:{args.control_port} "
        f"mode={'dry-run' if args.dry_run else 'send'} auto_track={int(auto_tracker is not None)}",
        flush=True,
    )
    app.run()


def _parse_stick_pair(value: str) -> tuple[float, float]:
    try:
        roll_text, pitch_text = [part.strip() for part in value.split(",", 1)]
        roll = _clamp(float(roll_text), -1.0, 1.0)
        pitch = _clamp(float(pitch_text), -1.0, 1.0)
    except ValueError as exc:
        raise SystemExit("--auto-test-stick must be formatted as ROLL,PITCH, for example 0.25,0") from exc
    return roll, pitch


def _normalize_key(event: tk.Event) -> str:
    keysym = str(getattr(event, "keysym", "") or "").lower()
    char = str(getattr(event, "char", "") or "").lower()
    if keysym in {"space", "up", "down", "left", "right"}:
        return keysym
    if char in {"w", "s", "a", "d"}:
        return char
    return keysym


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _fit_rgb(image: np.ndarray, *, max_width: int, max_height: int) -> np.ndarray:
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        return image
    scale = min(max_width / width, max_height / height, 1.0)
    if scale >= 1.0:
        return image
    return cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    main()
