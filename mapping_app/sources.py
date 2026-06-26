from __future__ import annotations

from dataclasses import dataclass
import json
import os
import queue
import sys
import time
import threading
from pathlib import Path
from typing import Any, Protocol
import importlib.util
import urllib.request
from urllib import parse

import cv2
import numpy as np


if importlib.util.find_spec("yueming_sdk") is None:
    for _candidate in (
        os.environ.get("UPMACHINE_SRC", ""),
        r"D:\renesas_agent\upmachine_demo_pre\src",
        str(Path(__file__).resolve().parents[2] / "upmachine_demo_pre" / "src"),
    ):
        if _candidate:
            _path = Path(_candidate)
            if _path.exists() and str(_path) not in sys.path:
                sys.path.insert(0, str(_path))


class FrameSource(Protocol):
    name: str

    def read(self) -> tuple[bool, np.ndarray]:
        ...

    def close(self) -> None:
        ...


SOURCE_CHOICES = ("auto", "sdk", "mjpeg", "snapshot", "rtsp", "local")
FALLBACK_SOURCE_HOSTS = ("192.168.10.20", "192.168.4.1")
DISCOVERY_SOURCE_HOSTS = {"madflight.local", "madflight"}


@dataclass(frozen=True)
class VideoSourceConfig:
    source_type: str = "sdk"
    url: str = ""


@dataclass
class _ChunkFrame:
    frame_id: int
    total: int
    chunks: dict[int, bytes]
    started_at: float


class YuemingSdkImageSource:
    """Receive aircraft image frames from yueming_sdk UDP user data.

    Supported payload forms:
    - complete JPEG/PNG/WebP bytes in one or more raw chunks;
    - optional RAIMG1 chunk header:
      b"RAIMG1" + frame_id:u16 + chunk_index:u16 + total_chunks:u16 + payload.
    """

    def __init__(
        self,
        *,
        esp_host: str | None = None,
        esp_port: int = 4211,
        local_port: int = 0,
        timeout: float = 0.03,
        stale_seconds: float = 1.2,
    ) -> None:
        from yueming_sdk import close_board, connect_board, link_status, receive_data

        self.name = "yueming_sdk:image"
        self.timeout = float(timeout)
        self.stale_seconds = float(stale_seconds)
        self._receive_data = receive_data
        self._close_board = close_board
        self._link_status = link_status
        self._raw_buffer = bytearray()
        self._chunk_frames: dict[int, _ChunkFrame] = {}
        self.last_meta: dict[str, Any] | None = None
        self.status = connect_board(local_port=local_port, esp_host=esp_host, esp_port=esp_port)

    def read(self) -> tuple[bool, np.ndarray]:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() <= deadline:
            data, meta = self._receive_data(timeout=0.005)
            if data is None:
                continue
            self.last_meta = meta or {}
            frame = self._decode_payload(bytes(data))
            if frame is not None:
                return True, frame
        self._drop_stale_chunks()
        return False, np.zeros((1, 1, 3), dtype=np.uint8)

    def close(self) -> None:
        self._close_board()

    def _decode_payload(self, payload: bytes) -> np.ndarray | None:
        if not payload:
            return None
        chunked = self._decode_raimg1_chunk(payload)
        if chunked is not None:
            return chunked
        direct = _try_decode_image(payload)
        if direct is not None:
            self._raw_buffer.clear()
            return direct
        self._raw_buffer.extend(payload)
        if len(self._raw_buffer) > 1_500_000:
            self._raw_buffer = self._raw_buffer[-300_000:]
        frame = _try_decode_image(bytes(self._raw_buffer))
        if frame is not None:
            self._raw_buffer.clear()
        return frame

    def _decode_raimg1_chunk(self, payload: bytes) -> np.ndarray | None:
        if not payload.startswith(b"RAIMG1") or len(payload) < 12:
            return None
        frame_id = int.from_bytes(payload[6:8], "little")
        chunk_index = int.from_bytes(payload[8:10], "little")
        total = int.from_bytes(payload[10:12], "little")
        if total <= 0 or chunk_index >= total:
            return None
        entry = self._chunk_frames.get(frame_id)
        if entry is None or entry.total != total:
            entry = _ChunkFrame(frame_id=frame_id, total=total, chunks={}, started_at=time.monotonic())
            self._chunk_frames[frame_id] = entry
        entry.chunks[chunk_index] = payload[12:]
        if len(entry.chunks) != total:
            return None
        joined = b"".join(entry.chunks[i] for i in range(total))
        self._chunk_frames.pop(frame_id, None)
        return _try_decode_image(joined)

    def _drop_stale_chunks(self) -> None:
        now = time.monotonic()
        stale = [frame_id for frame_id, entry in self._chunk_frames.items() if now - entry.started_at > self.stale_seconds]
        for frame_id in stale:
            self._chunk_frames.pop(frame_id, None)


class _ThreadedFrameSource:
    def __init__(self, *, name: str, timeout: float = 0.03) -> None:
        self.name = name
        self.timeout = float(timeout)
        self._frames: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error = ""

    def read(self) -> tuple[bool, np.ndarray]:
        try:
            frame = self._frames.get(timeout=max(0.001, self.timeout))
        except queue.Empty:
            return False, np.zeros((1, 1, 3), dtype=np.uint8)
        return True, frame

    def close(self) -> None:
        self._stop.set()
        self._close_transport()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.2)

    def _start_thread(self, target: Any) -> None:
        self._thread = threading.Thread(target=target, name=self.name, daemon=True)
        self._thread.start()

    def _publish(self, frame: np.ndarray | None) -> None:
        if frame is None or frame.size == 0:
            return
        while True:
            try:
                self._frames.put_nowait(frame)
                return
            except queue.Full:
                try:
                    self._frames.get_nowait()
                except queue.Empty:
                    return

    def _sleep_until_retry(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.05, seconds)
        while not self._stop.is_set() and time.monotonic() < deadline:
            time.sleep(0.05)

    def _close_transport(self) -> None:
        return None


class MjpegHttpSource(_ThreadedFrameSource):
    def __init__(self, url: str, *, timeout: float = 0.03, reconnect_seconds: float = 0.20) -> None:
        self.url = url
        self.reconnect_seconds = float(reconnect_seconds)
        self._response: Any = None
        self.active_url = url
        self.snapshot_url = _derive_snapshot_url(url)
        self.snapshot_interval_seconds = 0.30
        self.snapshot_timeout = 0.6
        self._last_snapshot_attempt = 0.0
        super().__init__(name=f"mjpeg:{url}", timeout=timeout)
        self._start_thread(self._run)

    def _run(self) -> None:
        while not self._stop.is_set():
            recovered = False
            for candidate_url in _candidate_stream_urls(self.url):
                try:
                    request = urllib.request.Request(candidate_url, headers={"User-Agent": "workspace-mapping/1.0"})
                    with urllib.request.urlopen(request, timeout=5.0) as response:
                        self._response = response
                        self.active_url = candidate_url
                        self.last_error = ""
                        buffer = bytearray()
                        while not self._stop.is_set():
                            chunk = response.read(4096)
                            if not chunk:
                                raise OSError("MJPEG stream ended")
                            buffer.extend(chunk)
                            self._extract_frames(buffer)
                            if len(buffer) > 2_000_000:
                                del buffer[:-1024]
                except Exception as exc:
                    self.last_error = f"{candidate_url} | {exc}"
                    continue
                finally:
                    self._response = None
            if self._publish_snapshot_fallback():
                recovered = True
            if not recovered:
                self._sleep_until_retry(self.reconnect_seconds)

    def _extract_frames(self, buffer: bytearray) -> None:
        while True:
            start = buffer.find(b"\xff\xd8")
            end = buffer.find(b"\xff\xd9", start + 2 if start >= 0 else 0)
            if start < 0 or end < 0:
                if start > 0:
                    del buffer[:start]
                return
            jpg = bytes(buffer[start:end + 2])
            del buffer[:end + 2]
            self._publish(_try_decode_image(jpg))

    def _close_transport(self) -> None:
        response = self._response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def _publish_snapshot_fallback(self) -> bool:
        if not self.snapshot_url:
            return False
        now = time.monotonic()
        if now - self._last_snapshot_attempt < self.snapshot_interval_seconds:
            return False
        self._last_snapshot_attempt = now
        for candidate_url in _candidate_stream_urls(self.snapshot_url):
            try:
                request = urllib.request.Request(candidate_url, headers={"User-Agent": "workspace-mapping/1.0"})
                with urllib.request.urlopen(request, timeout=self.snapshot_timeout) as response:
                    frame = _try_decode_image(response.read())
                    if frame is None:
                        self.last_error = f"{candidate_url} | snapshot decode failed"
                        continue
                    self.active_url = candidate_url
                    self.last_error = ""
                    self._publish(frame)
                    return True
            except Exception as exc:
                self.last_error = f"{candidate_url} | {exc}"
                continue
        return False


class SnapshotHttpSource(_ThreadedFrameSource):
    def __init__(self, url: str, *, timeout: float = 0.03, interval_seconds: float = 0.25) -> None:
        self.url = url
        self.interval_seconds = float(interval_seconds)
        self.active_url = url
        super().__init__(name=f"snapshot:{url}", timeout=timeout)
        self._start_thread(self._run)

    def _run(self) -> None:
        while not self._stop.is_set():
            delivered = False
            for candidate_url in _candidate_stream_urls(self.url):
                try:
                    request = urllib.request.Request(candidate_url, headers={"User-Agent": "workspace-mapping/1.0"})
                    with urllib.request.urlopen(request, timeout=5.0) as response:
                        frame = _try_decode_image(response.read())
                        if frame is not None:
                            self.active_url = candidate_url
                            self.last_error = ""
                            self._publish(frame)
                            delivered = True
                            break
                except Exception as exc:
                    self.last_error = f"{candidate_url} | {exc}"
                    continue
            self._sleep_until_retry(self.interval_seconds)


class CvCaptureSource(_ThreadedFrameSource):
    def __init__(self, source: str, *, source_type: str, timeout: float = 0.03, reconnect_seconds: float = 1.0) -> None:
        self.source = source
        self.source_type = source_type
        self.reconnect_seconds = float(reconnect_seconds)
        self._capture: cv2.VideoCapture | None = None
        super().__init__(name=f"{source_type}:{source}", timeout=timeout)
        self._start_thread(self._run)

    def _run(self) -> None:
        capture_source: int | str = int(self.source) if self.source_type == "local" and self.source.isdigit() else self.source
        while not self._stop.is_set():
            capture = cv2.VideoCapture(capture_source)
            self._capture = capture
            if not capture.isOpened():
                self.last_error = f"cannot open video source: {self.source}"
                capture.release()
                self._capture = None
                self._sleep_until_retry(self.reconnect_seconds)
                continue
            self.last_error = ""
            misses = 0
            while not self._stop.is_set():
                ok, frame = capture.read()
                if ok and frame is not None and frame.size:
                    misses = 0
                    self._publish(frame)
                    continue
                misses += 1
                if misses >= 30:
                    break
                time.sleep(0.03)
            capture.release()
            self._capture = None
            self._sleep_until_retry(self.reconnect_seconds)

    def _close_transport(self) -> None:
        capture = self._capture
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass


def build_source(
    *,
    source_type: str = "auto",
    source_url: str = "",
    esp_host: str | None = None,
    esp_port: int = 4211,
    local_port: int = 0,
    timeout: float = 0.03,
) -> FrameSource:
    config = resolve_video_source_config(source_type=source_type, source_url=source_url)
    if config.source_type == "sdk":
        return YuemingSdkImageSource(
            esp_host=esp_host,
            esp_port=esp_port,
            local_port=local_port,
            timeout=timeout,
        )
    if config.source_type == "mjpeg":
        return MjpegHttpSource(config.url, timeout=timeout)
    if config.source_type == "snapshot":
        return SnapshotHttpSource(config.url, timeout=timeout)
    if config.source_type in {"rtsp", "local"}:
        return CvCaptureSource(config.url, source_type=config.source_type, timeout=timeout)
    raise RuntimeError(f"Unsupported source type: {config.source_type}")


def resolve_video_source_config(*, source_type: str = "auto", source_url: str = "") -> VideoSourceConfig:
    requested = (source_type or "auto").strip().lower()
    if requested == "yueming_sdk":
        requested = "sdk"
    if requested not in SOURCE_CHOICES:
        raise RuntimeError(f"Unknown source type: {requested}")

    source_url = str(source_url or "").strip()
    saved = _load_saved_video_source_config()
    if requested == "auto":
        if source_url:
            return VideoSourceConfig(source_type=_infer_source_type(source_url), url=source_url)
        if saved.url:
            return saved
        return VideoSourceConfig(source_type="sdk", url="")

    if requested == "sdk":
        return VideoSourceConfig(source_type="sdk", url="")

    url = source_url
    if not url and saved.source_type == requested:
        url = saved.url
    if not url:
        raise RuntimeError(f"--source-url is required for --source-type {requested}")
    return VideoSourceConfig(source_type=requested, url=url)


def _load_saved_video_source_config() -> VideoSourceConfig:
    env_url = os.environ.get("UPMACHINE_VIDEO_SOURCE_URL") or os.environ.get("UPMACHINE_VIDEO_URL") or ""
    env_type = os.environ.get("UPMACHINE_VIDEO_SOURCE_TYPE") or ""
    if env_url:
        source_type = env_type.strip().lower() if env_type else _infer_source_type(env_url)
        if source_type in SOURCE_CHOICES and source_type != "auto":
            return VideoSourceConfig(source_type=source_type, url=env_url.strip())

    for path in _renesas_agent_config_paths():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        url = str(raw.get("video_source_url") or "").strip()
        if not url:
            continue
        source_type = str(raw.get("video_source_type") or "").strip().lower()
        if source_type not in SOURCE_CHOICES or source_type in {"auto", "sdk"}:
            source_type = _infer_source_type(url)
        return VideoSourceConfig(source_type=source_type, url=url)
    return VideoSourceConfig(source_type="sdk", url="")


def _renesas_agent_config_paths() -> tuple[Path, ...]:
    home = Path.home()
    documents = home / "Documents"
    candidates = [
        documents / "RenesasAgent" / "config.json",
        home / "RenesasAgent" / "config.json",
    ]
    return tuple(candidates)


def _infer_source_type(url: str) -> str:
    value = str(url or "").strip()
    lower = value.lower()
    if lower.startswith(("rtsp://", "rtsps://")):
        return "rtsp"
    if lower.isdigit():
        return "local"
    if "/snapshot" in lower or lower.endswith(("snapshot", "jpg", "jpeg", "png")):
        return "snapshot"
    return "mjpeg"


def _candidate_stream_urls(url: str) -> tuple[str, ...]:
    primary = str(url or "").strip()
    if not primary:
        return ("",)
    parsed = parse.urlsplit(primary)
    host = (parsed.hostname or "").lower().rstrip(".")
    if host not in DISCOVERY_SOURCE_HOSTS:
        return (primary,)
    candidates = [primary]
    for fallback in FALLBACK_SOURCE_HOSTS:
        candidate = parsed._replace(netloc=_replace_netloc_host(parsed, fallback)).geturl()
        if candidate not in candidates:
            candidates.append(candidate)
    return tuple(candidates)


def _replace_netloc_host(parsed: parse.SplitResult, host: str) -> str:
    port = f":{parsed.port}" if parsed.port else ""
    return f"{host}{port}"


def _derive_snapshot_url(url: str) -> str:
    primary = str(url or "").strip()
    if not primary:
        return ""
    parsed = parse.urlsplit(primary)
    path = parsed.path or ""
    lower_path = path.lower()
    if lower_path.endswith("/stream"):
        path = path[:-7] + "/snapshot"
    elif lower_path.endswith("stream"):
        path = path[:-6] + "snapshot"
    elif "stream" in lower_path:
        idx = lower_path.rfind("stream")
        path = path[:idx] + "snapshot" + path[idx + 6 :]
    else:
        return ""
    return parsed._replace(path=path).geturl()


def _try_decode_image(data: bytes) -> np.ndarray | None:
    if not _looks_like_image(data):
        return None
    array = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return None
    return frame


def _looks_like_image(data: bytes) -> bool:
    if len(data) < 8:
        return False
    return (
        data.startswith(b"\xff\xd8")
        or data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    )
