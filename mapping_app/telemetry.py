from __future__ import annotations

from dataclasses import dataclass
import json
import math
import queue
import socket
import threading
import time
from pathlib import Path
from typing import Any
from urllib import error, parse, request


DEFAULT_TELEMETRY_HOST = "madflight.local"
DEFAULT_TELEMETRY_PORT = 4210
FALLBACK_HOSTS = ("192.168.10.20", "192.168.4.1")


@dataclass(frozen=True)
class InertialSample:
    timestamp: float
    source: str = ""
    armed: bool | None = None
    mode: int | None = None
    roll_deg: float | None = None
    pitch_deg: float | None = None
    yaw_deg: float | None = None
    gx_dps: float | None = None
    gy_dps: float | None = None
    gz_dps: float | None = None
    ax_mps2: float | None = None
    ay_mps2: float | None = None
    az_mps2: float | None = None
    altitude_m: float | None = None
    vertical_speed_mps: float | None = None

    @property
    def yaw_rad(self) -> float | None:
        return None if self.yaw_deg is None else math.radians(self.yaw_deg)

    @property
    def age_s(self) -> float:
        return max(0.0, time.monotonic() - self.timestamp)

    @property
    def is_fresh(self) -> bool:
        return self.age_s < 1.0

    def summary(self) -> str:
        parts = [self.source or "imu"]
        if self.roll_deg is not None and self.pitch_deg is not None and self.yaw_deg is not None:
            parts.append(f"rpy={self.roll_deg:+.1f}/{self.pitch_deg:+.1f}/{self.yaw_deg:+.1f}deg")
        if self.altitude_m is not None:
            parts.append(f"alt={self.altitude_m:+.2f}m")
        if self.gz_dps is not None:
            parts.append(f"gz={self.gz_dps:+.1f}dps")
        parts.append(f"age={self.age_s:.1f}s")
        return " ".join(parts)


class InertialTelemetryClient:
    def __init__(
        self,
        *,
        host: str = DEFAULT_TELEMETRY_HOST,
        port: int = DEFAULT_TELEMETRY_PORT,
        http_base_url: str = "",
        poll_hz: float = 10.0,
        timeout: float = 0.18,
        log_path: str | Path = "",
    ) -> None:
        self.host = str(host or DEFAULT_TELEMETRY_HOST).strip() or DEFAULT_TELEMETRY_HOST
        self.port = int(port)
        self.http_overview_url = _normalize_overview_url(http_base_url or self.host)
        self.http_base_url = _overview_to_base_url(self.http_overview_url)
        self.poll_hz = max(1.0, float(poll_hz))
        self.timeout = float(timeout)
        self.last_sample: InertialSample | None = None
        self.last_error = ""
        self.log_path = Path(log_path) if log_path else None
        self._log_header_written = False
        self._log_lock = threading.Lock()
        self._queue: queue.Queue[InertialSample] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0
        self._client_id = int(time.time() * 1000) & 0xFFFFFFFF

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="inertial-telemetry", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def latest(self) -> InertialSample | None:
        while True:
            try:
                self.last_sample = self._queue.get_nowait()
            except queue.Empty:
                break
        return self.last_sample

    def _run(self) -> None:
        interval = 1.0 / self.poll_hz
        while not self._stop.is_set():
            started = time.monotonic()
            sample = self._poll_udp() or self._poll_http()
            if sample is not None:
                self._publish(sample)
                self.last_error = ""
            elapsed = time.monotonic() - started
            self._stop.wait(max(0.02, interval - elapsed))

    def _poll_udp(self) -> InertialSample | None:
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        packet = f"MFTEL1,{self._client_id},{self._seq}".encode("ascii")
        last_error: OSError | None = None
        for host in _candidate_hosts(self.host):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    sock.settimeout(self.timeout)
                    sock.sendto(packet, (host, self.port))
                    data, _addr = sock.recvfrom(2048)
            except OSError as exc:
                last_error = exc
                continue
            sample = parse_mftel1(data.decode("ascii", errors="replace"))
            if sample is not None:
                self.host = host
                return sample
        if last_error is not None:
            self.last_error = str(last_error)
        return None

    def _poll_http(self) -> InertialSample | None:
        for overview_url in _candidate_overview_urls(self.http_overview_url):
            req = request.Request(overview_url, headers={"Accept": "application/json"})
            try:
                with request.urlopen(req, timeout=max(0.5, self.timeout * 4.0)) as resp:
                    payload = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
            except (OSError, json.JSONDecodeError, error.HTTPError) as exc:
                self.last_error = str(exc)
                continue
            if isinstance(payload, dict):
                self.http_overview_url = overview_url
                self.http_base_url = _overview_to_base_url(overview_url)
                return parse_overview(payload)
        return None

    def _publish(self, sample: InertialSample) -> None:
        self.last_sample = sample
        self._append_log(sample)
        while True:
            try:
                self._queue.put_nowait(sample)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    return

    def _append_log(self, sample: InertialSample) -> None:
        if self.log_path is None:
            return
        with self._log_lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            needs_header = not self._log_header_written and not self.log_path.exists()
            with self.log_path.open("a", encoding="utf-8") as f:
                if needs_header:
                    f.write(
                        "monotonic_s,source,roll_deg,pitch_deg,yaw_deg,gx_dps,gy_dps,gz_dps,"
                        "ax_mps2,ay_mps2,az_mps2,altitude_m,vertical_speed_mps,armed,mode\n"
                    )
                f.write(
                    ",".join(
                        [
                            f"{sample.timestamp:.6f}",
                            sample.source,
                            _csv_number(sample.roll_deg),
                            _csv_number(sample.pitch_deg),
                            _csv_number(sample.yaw_deg),
                            _csv_number(sample.gx_dps),
                            _csv_number(sample.gy_dps),
                            _csv_number(sample.gz_dps),
                            _csv_number(sample.ax_mps2),
                            _csv_number(sample.ay_mps2),
                            _csv_number(sample.az_mps2),
                            _csv_number(sample.altitude_m),
                            _csv_number(sample.vertical_speed_mps),
                            "" if sample.armed is None else ("1" if sample.armed else "0"),
                            "" if sample.mode is None else str(sample.mode),
                        ]
                    )
                    + "\n"
                )
                self._log_header_written = True


def parse_mftel1(text: str) -> InertialSample | None:
    parts = [item.strip() for item in str(text or "").strip().split(",")]
    if len(parts) < 27 or parts[0] != "MFTEL1":
        return None
    return InertialSample(
        timestamp=time.monotonic(),
        source="udp_mftel1",
        armed=_bool_or_none(parts[3]),
        mode=_int_or_none(parts[5]),
        roll_deg=_float_or_none(parts[11]),
        pitch_deg=_float_or_none(parts[12]),
        yaw_deg=_float_or_none(parts[13]),
        gx_dps=_float_or_none(parts[15]),
        gy_dps=_float_or_none(parts[16]),
        gz_dps=_float_or_none(parts[17]),
        ax_mps2=_float_or_none(parts[18]),
        ay_mps2=_float_or_none(parts[19]),
        az_mps2=_float_or_none(parts[20]),
        altitude_m=_float_or_none(parts[21]),
        vertical_speed_mps=_float_or_none(parts[22]),
    )


def parse_overview(payload: dict[str, Any]) -> InertialSample | None:
    imu = _dict_at(payload, "imu") or _dict_at(payload, "ahr") or _dict_at(payload, "attitude") or {}
    alt = _dict_at(payload, "alt") or _dict_at(payload, "bar") or _dict_at(payload, "altitude") or {}
    flight = _dict_at(payload, "flight") or {}
    sample = InertialSample(
        timestamp=time.monotonic(),
        source="http_overview",
        armed=_bool_or_none(_pick(flight, "armed")),
        mode=_int_or_none(_pick(flight, "mode", "flightmode")),
        roll_deg=_float_or_none(_pick(imu, "roll", "roll_deg", "ra_roll")),
        pitch_deg=_float_or_none(_pick(imu, "pitch", "pitch_deg", "ra_pitch")),
        yaw_deg=_float_or_none(_pick(imu, "yaw", "yaw_deg", "ra_yaw")),
        gx_dps=_float_or_none(_pick(imu, "gx", "gyro_x", "gyro_x_dps")),
        gy_dps=_float_or_none(_pick(imu, "gy", "gyro_y", "gyro_y_dps")),
        gz_dps=_float_or_none(_pick(imu, "gz", "gyro_z", "gyro_z_dps")),
        ax_mps2=_float_or_none(_pick(imu, "ax", "accel_x", "accel_x_mps2")),
        ay_mps2=_float_or_none(_pick(imu, "ay", "accel_y", "accel_y_mps2")),
        az_mps2=_float_or_none(_pick(imu, "az", "accel_z", "accel_z_mps2")),
        altitude_m=_float_or_none(_pick(alt, "altitude_m", "altitude", "height_m")),
        vertical_speed_mps=_float_or_none(_pick(alt, "vertical_speed_mps", "vertical_speed", "vz")),
    )
    return sample if any(
        value is not None
        for value in (
            sample.roll_deg,
            sample.pitch_deg,
            sample.yaw_deg,
            sample.gx_dps,
            sample.ax_mps2,
            sample.altitude_m,
        )
    ) else None


def _dict_at(payload: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = payload.get(key)
    return value if isinstance(value, dict) else None


def _pick(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload:
            return payload[key]
    return None


def _float_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int_or_none(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _bool_or_none(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"1", "true", "on", "yes", "armed"}:
        return True
    if text in {"0", "false", "off", "no", "disarmed"}:
        return False
    return None


def _csv_number(value: float | None) -> str:
    return "" if value is None else f"{float(value):.6f}"


def _normalize_base_url(value: str) -> str:
    text = str(value or DEFAULT_TELEMETRY_HOST).strip()
    if not text.startswith(("http://", "https://")):
        text = "http://" + text
    parsed = parse.urlsplit(text)
    host = parsed.hostname or DEFAULT_TELEMETRY_HOST
    return f"{parsed.scheme}://{host}{(':' + str(parsed.port)) if parsed.port else ''}".rstrip("/")


def _normalize_overview_url(value: str) -> str:
    text = str(value or DEFAULT_TELEMETRY_HOST).strip()
    if not text.startswith(("http://", "https://")):
        text = "http://" + text
    parsed = parse.urlsplit(text)
    host = parsed.hostname or DEFAULT_TELEMETRY_HOST
    netloc = f"{host}{(':' + str(parsed.port)) if parsed.port else ''}"
    path = parsed.path.rstrip("/") or "/api/overview"
    if path == "/api":
        path = "/api/overview"
    elif not path.endswith("/api/overview"):
        path = path + "/api/overview" if path != "/" else "/api/overview"
    return parse.urlunsplit((parsed.scheme, netloc, path, "", ""))


def _overview_to_base_url(overview_url: str) -> str:
    parsed = parse.urlsplit(_normalize_overview_url(overview_url))
    netloc = f"{parsed.hostname or DEFAULT_TELEMETRY_HOST}{(':' + str(parsed.port)) if parsed.port else ''}"
    return parse.urlunsplit((parsed.scheme, netloc, "", "", "")).rstrip("/")


def _candidate_hosts(host: str) -> tuple[str, ...]:
    primary = str(host or DEFAULT_TELEMETRY_HOST).strip() or DEFAULT_TELEMETRY_HOST
    names = {DEFAULT_TELEMETRY_HOST, "madflight"}
    if primary.lower().rstrip(".") not in names:
        return (primary,)
    candidates = [primary]
    for fallback in FALLBACK_HOSTS:
        if fallback not in candidates:
            candidates.append(fallback)
    return tuple(candidates)


def _candidate_base_urls(base_url: str) -> tuple[str, ...]:
    primary = _normalize_base_url(base_url)
    host = (parse.urlsplit(primary).hostname or "").lower().rstrip(".")
    names = {DEFAULT_TELEMETRY_HOST, "madflight"}
    if host not in names:
        return (primary,)
    candidates = [primary]
    for fallback in FALLBACK_HOSTS:
        candidate = _normalize_base_url(fallback)
        if candidate not in candidates:
            candidates.append(candidate)
    return tuple(candidates)


def _candidate_overview_urls(overview_url: str) -> tuple[str, ...]:
    primary = _normalize_overview_url(overview_url)
    host = (parse.urlsplit(primary).hostname or "").lower().rstrip(".")
    names = {DEFAULT_TELEMETRY_HOST, "madflight"}
    if host not in names:
        return (primary,)
    candidates = [primary]
    for fallback in FALLBACK_HOSTS:
        candidate = _normalize_overview_url(fallback)
        if candidate not in candidates:
            candidates.append(candidate)
    return tuple(candidates)
