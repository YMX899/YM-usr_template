from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from .backends.base import MappingBackend
from .sources import FrameSource
from .telemetry import InertialTelemetryClient


class MappingWindow:
    def __init__(
        self,
        source: FrameSource,
        *,
        backend: MappingBackend,
        telemetry: InertialTelemetryClient | None = None,
        diagnostics: list[str] | None = None,
        target_fps: float = 15.0,
        headless: bool = False,
    ) -> None:
        self.source = source
        self.telemetry = telemetry
        self.target_fps = max(1.0, float(target_fps))
        self.mapper = backend
        self.diagnostics = list(diagnostics or [])
        self.headless = bool(headless)
        self.running = False
        self.last_camera_image: tk.PhotoImage | None = None
        self.last_trajectory_image: tk.PhotoImage | None = None
        self.last_state = None
        self.frames_processed = 0
        self._cached_trajectory_photo: tk.PhotoImage | None = None
        self._last_trajectory_refresh = 0.0
        self._last_trajectory_box: tuple[int, int] = (0, 0)
        self.trajectory_refresh_hz = min(12.0, self.target_fps)
        self.camera_preview_size = (640, 480)
        self.trajectory_preview_size = (560, 560)

        self.root = tk.Tk()
        self.root.title("UpMachine Aircraft Trajectory")
        self.root.geometry("1380x780")
        self.root.minsize(1040, 620)
        self.root.configure(bg="#eef2f6")
        self._build_ui()
        if self.headless:
            self.root.withdraw()

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Header.TLabel", background="#eef2f6", foreground="#1f2937", font=("Segoe UI", 16, "bold"))
        style.configure("Meta.TLabel", background="#eef2f6", foreground="#4b5563", font=("Segoe UI", 10))
        style.configure("Panel.TFrame", background="#f8fafc")
        style.configure("Control.TButton", padding=(12, 7), font=("Segoe UI", 10))

        header = ttk.Frame(self.root, style="Panel.TFrame")
        header.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(14, 8))
        ttk.Label(header, text="Aircraft Trajectory", style="Header.TLabel").pack(side=tk.LEFT, padx=12, pady=10)
        self.status_label = ttk.Label(
            header,
            text=f"backend: {self.mapper.name} | source: {self.source.name}",
            style="Meta.TLabel",
        )
        self.status_label.pack(side=tk.LEFT, padx=12)
        ttk.Button(header, text="Start", style="Control.TButton", command=self.start).pack(side=tk.RIGHT, padx=(6, 12))
        ttk.Button(header, text="Reset", style="Control.TButton", command=self.reset).pack(side=tk.RIGHT, padx=6)
        ttk.Button(header, text="Stop", style="Control.TButton", command=self.stop).pack(side=tk.RIGHT, padx=6)

        content = ttk.Frame(self.root, style="Panel.TFrame")
        content.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=14, pady=(0, 14))
        camera_frame = tk.Frame(content, bg="#0f172a")
        camera_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 6), pady=12)
        self.camera_label = tk.Label(camera_frame, bg="#0f172a", fg="#e5e7eb", text="camera frame", compound=tk.CENTER)
        self.camera_label.pack(fill=tk.BOTH, expand=True)
        trajectory_frame = tk.Frame(content, bg="#f8fafc")
        trajectory_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 12), pady=12)
        self.trajectory_label = tk.Label(
            trajectory_frame,
            bg="#f8fafc",
            fg="#1f2937",
            text="trajectory",
            compound=tk.CENTER,
        )
        self.trajectory_label.pack(fill=tk.BOTH, expand=True)

        footer = ttk.Frame(self.root, style="Panel.TFrame")
        footer.pack(side=tk.BOTTOM, fill=tk.X, padx=14, pady=(0, 14))
        self.metrics_label = ttk.Label(
            footer,
            text=self._initial_footer_text(),
            style="Meta.TLabel",
        )
        self.metrics_label.pack(side=tk.LEFT, padx=12, pady=8)

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self._tick()

    def stop(self) -> None:
        self.running = False

    def reset(self) -> None:
        self.mapper.reset()
        self.frames_processed = 0
        self.last_state = None
        self._cached_trajectory_photo = None
        self._last_trajectory_refresh = 0.0
        self._last_trajectory_box = (0, 0)

    def run(self) -> None:
        self.start()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.mainloop()

    def run_headless(self, *, frames: int = 45, max_seconds: float | None = None) -> None:
        self.start()
        wait_seconds = float(max_seconds) if max_seconds and max_seconds > 0 else max(8.0, frames / self.target_fps + 8.0)
        deadline = time.monotonic() + wait_seconds
        while self.frames_processed < frames and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.001)
        self.close()

    def close(self) -> None:
        self.running = False
        self.source.close()
        if self.telemetry is not None:
            self.telemetry.close()
        self.mapper.close()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _tick(self) -> None:
        if not self.running:
            return
        started = time.perf_counter()
        ok, frame = self.source.read()
        if ok:
            telemetry = self.telemetry.latest() if self.telemetry is not None else None
            camera, trajectory_image, state = self.mapper.update(frame, telemetry=telemetry)
            self.last_state = state
            self.frames_processed += 1
            telemetry_text = f" | {telemetry.summary()}" if telemetry is not None and telemetry.is_fresh else ""
            self._show_images(camera, trajectory_image)
            self.metrics_label.configure(
                text=(
                    f"{state.backend} | {state.quality} | fps={state.fps:4.1f} | "
                    f"features={state.tracked_points} | x={state.x:+.3f} y={state.y:+.3f} | "
                    f"path={len(state.trajectory)} | {state.status}{telemetry_text}"
                )
            )
        else:
            self.status_label.configure(text=f"waiting for frame: {self.source.name}")
        interval_s = 1.0 / self.target_fps
        elapsed = time.perf_counter() - started
        delay_ms = max(1, int(max(0.0, interval_s - elapsed) * 1000.0))
        self.root.after(delay_ms, self._tick)

    def _show_images(self, camera: np.ndarray, trajectory_image: np.ndarray) -> None:
        camera_rgb = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
        camera_box = self._label_box(self.camera_label, self.camera_preview_size)
        camera_rgb = self._fit_to_box(camera_rgb, *camera_box)
        self.last_camera_image = self._rgb_to_photo(camera_rgb)

        now = time.perf_counter()
        trajectory_box = self._label_box(self.trajectory_label, self.trajectory_preview_size)
        refresh_trajectory = (
            self._cached_trajectory_photo is None
            or trajectory_box != self._last_trajectory_box
            or (now - self._last_trajectory_refresh) >= (1.0 / self.trajectory_refresh_hz)
        )
        if refresh_trajectory:
            trajectory_rgb = cv2.cvtColor(trajectory_image, cv2.COLOR_BGR2RGB)
            trajectory_rgb = self._fit_to_box(trajectory_rgb, *trajectory_box)
            self._cached_trajectory_photo = self._rgb_to_photo(trajectory_rgb)
            self._last_trajectory_refresh = now
            self._last_trajectory_box = trajectory_box
        self.last_trajectory_image = self._cached_trajectory_photo

        if not self.headless:
            self.camera_label.configure(image=self.last_camera_image, text="")
            if self.last_trajectory_image is not None:
                self.trajectory_label.configure(image=self.last_trajectory_image, text="")

    @staticmethod
    def _fit_to_box(image: np.ndarray, width: int, height: int) -> np.ndarray:
        h, w = image.shape[:2]
        width = max(64, int(width))
        height = max(64, int(height))
        scale = min(width / max(1, w), height / max(1, h))
        target = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        if (w, h) == target:
            return image
        interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        return cv2.resize(image, target, interpolation=interpolation)

    @staticmethod
    def _label_box(label: tk.Label, fallback: tuple[int, int]) -> tuple[int, int]:
        width = int(label.winfo_width())
        height = int(label.winfo_height())
        if width <= 8 or height <= 8:
            return fallback
        return width, height

    @staticmethod
    def _rgb_to_photo(image: np.ndarray) -> tk.PhotoImage:
        height, width = image.shape[:2]
        header = f"P6 {width} {height} 255 ".encode("ascii")
        return tk.PhotoImage(data=header + image.tobytes(), format="PPM")

    def _initial_footer_text(self) -> str:
        if self.diagnostics:
            return " | ".join(self.diagnostics[:3])
        return "Move the camera slowly. The red dot is the estimated current aircraft position."
