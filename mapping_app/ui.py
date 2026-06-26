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
        self.last_map_image: tk.PhotoImage | None = None
        self.last_state = None
        self.frames_processed = 0
        self._cached_map_photo: tk.PhotoImage | None = None
        self._last_map_refresh = 0.0
        self.map_refresh_hz = min(12.0, self.target_fps)
        self.camera_preview_width = 260
        self.map_preview_width = 260

        self.root = tk.Tk()
        self.root.title("UpMachine Professional Mapping")
        self.root.geometry("1050x640")
        self.root.minsize(960, 540)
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
        ttk.Label(header, text="Precision Mapping", style="Header.TLabel").pack(side=tk.LEFT, padx=12, pady=10)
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
        camera_frame = tk.Frame(content, width=self.camera_preview_width, height=260, bg="#0f172a")
        camera_frame.pack(side=tk.LEFT, expand=False, padx=(12, 6), pady=12, anchor=tk.N)
        camera_frame.pack_propagate(False)
        self.camera_label = tk.Label(camera_frame, bg="#0f172a", fg="#e5e7eb", text="camera frame", compound=tk.CENTER)
        self.camera_label.pack(fill=tk.BOTH, expand=True)
        map_frame = tk.Frame(content, width=self.map_preview_width, height=self.map_preview_width, bg="#f8fafc")
        map_frame.pack(side=tk.LEFT, expand=False, padx=(6, 12), pady=12, anchor=tk.N)
        map_frame.pack_propagate(False)
        self.map_label = tk.Label(map_frame, bg="#f8fafc", fg="#1f2937", text="map", compound=tk.CENTER)
        self.map_label.pack(fill=tk.BOTH, expand=True)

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
        self._cached_map_photo = None
        self._last_map_refresh = 0.0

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
            camera, map_image, state = self.mapper.update(frame, telemetry=telemetry)
            self.last_state = state
            self.frames_processed += 1
            telemetry_text = f" | {telemetry.summary()}" if telemetry is not None and telemetry.is_fresh else ""
            self._show_images(camera, map_image)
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

    def _show_images(self, camera: np.ndarray, map_image: np.ndarray) -> None:
        camera_rgb = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
        camera_rgb = self._fit_to_width(camera_rgb, self.camera_preview_width)
        self.last_camera_image = self._rgb_to_photo(camera_rgb)

        now = time.perf_counter()
        refresh_map = (
            self._cached_map_photo is None
            or (now - self._last_map_refresh) >= (1.0 / self.map_refresh_hz)
        )
        if refresh_map:
            map_rgb = cv2.cvtColor(map_image, cv2.COLOR_BGR2RGB)
            map_rgb = self._fit_to_width(map_rgb, self.map_preview_width)
            self._cached_map_photo = self._rgb_to_photo(map_rgb)
            self._last_map_refresh = now
        self.last_map_image = self._cached_map_photo

        if not self.headless:
            self.camera_label.configure(image=self.last_camera_image, text="")
            if self.last_map_image is not None:
                self.map_label.configure(image=self.last_map_image, text="")

    @staticmethod
    def _fit_to_width(image: np.ndarray, width: int) -> np.ndarray:
        h, w = image.shape[:2]
        if w == width:
            return image
        scale = width / max(1, w)
        return cv2.resize(image, (width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _rgb_to_photo(image: np.ndarray) -> tk.PhotoImage:
        height, width = image.shape[:2]
        header = f"P6 {width} {height} 255 ".encode("ascii")
        return tk.PhotoImage(data=header + image.tobytes(), format="PPM")

    def _initial_footer_text(self) -> str:
        if self.diagnostics:
            return " | ".join(self.diagnostics[:3])
        return "Move the camera slowly. The red dot is the estimated current position."
