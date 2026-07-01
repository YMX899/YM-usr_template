from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mapping_app.telemetry import InertialSample
from mapping_app.visual_odometry import OpticalFlowTrajectoryMapper


@dataclass(frozen=True)
class Candidate:
    name: str
    target_width: int
    max_track_error: float
    freeze_yaw_rate_dps: float
    attenuate_yaw_rate_dps: float
    freeze_angular_rate_dps: float
    attenuate_angular_rate_dps: float


@dataclass(frozen=True)
class FrameRecord:
    row: dict[str, str]
    image: np.ndarray


@dataclass
class ReplayResult:
    candidate: Candidate
    points: np.ndarray
    times: np.ndarray
    angular_rates: np.ndarray
    yaw_rates: np.ndarray
    frame_count: int
    score: float
    closure_ratio: float
    rotation_drift_ratio: float
    rotation_step_ratio: float
    return_overlap_ratio: float
    jitter_ratio: float
    extent: float
    path_length: float
    endpoint_distance: float
    frozen_fraction: float
    attenuated_fraction: float
    tracked_fraction: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize optical-flow settings from a handheld loop capture.")
    parser.add_argument("--session-dir", default=str(ROOT / "output" / "synced_capture" / "handheld_test"))
    parser.add_argument("--max-frames", type=int, default=0, help="0 uses all frames")
    parser.add_argument("--coarse-step", type=int, default=8, help="use every Nth frame for coarse search")
    parser.add_argument("--refine-top", type=int, default=4, help="full replay count after coarse search")
    parser.add_argument("--output-name", default="loop_optimization")
    parser.add_argument("--rotation-threshold", type=float, default=35.0, help="IMU angular-rate threshold for rotation-only scoring")
    parser.add_argument("--min-extent", type=float, default=80.0, help="penalize candidates with less loop travel than this many relative pixels")
    parser.add_argument("--wide-search", action="store_true", help="search a wider grid; slower but useful for a new scene")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    session_dir = Path(args.session_dir)
    sync_rows = _load_sync(session_dir / "sync.csv")
    if args.max_frames > 0:
        sync_rows = sync_rows[: args.max_frames]
    if not sync_rows:
        raise SystemExit("NO_SYNC_ROWS")
    frame_records = _load_frame_records(session_dir, sync_rows)
    if not frame_records:
        raise SystemExit("NO_FRAMES")

    candidates = _candidate_grid(wide=bool(args.wide_search))
    coarse_records = frame_records[:: max(1, int(args.coarse_step))]
    coarse_results: list[ReplayResult] = []
    for candidate in candidates:
        result = _replay_candidate(coarse_records, candidate, args)
        coarse_results.append(result)
        _print_result("COARSE", result)

    refine_candidates = [
        result.candidate for result in sorted(coarse_results, key=lambda item: item.score)[: max(1, args.refine_top)]
    ]
    results: list[ReplayResult] = []
    for candidate in refine_candidates:
        result = _replay_candidate(frame_records, candidate, args)
        results.append(result)
        _print_result("REFINE", result)

    best = min(results, key=lambda item: item.score)
    output_dir = session_dir / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_results(output_dir, results, best)
    _write_plot(output_dir / "trajectory_compare.png", results)
    _write_timeline(output_dir / "trajectory_timeline.png", best)
    print(f"BEST {best.candidate.name} score={best.score:.4f}", flush=True)
    print(f"BEST_CONFIG {output_dir / 'best_config.json'}", flush=True)
    print(f"PLOT {output_dir / 'trajectory_compare.png'}", flush=True)
    print(f"TIMELINE {output_dir / 'trajectory_timeline.png'}", flush=True)


def _candidate_grid(*, wide: bool) -> list[Candidate]:
    candidates: list[Candidate] = []
    target_widths = (320, 480) if wide else (480,)
    max_track_errors = (1.0, 1.2, 1.6) if wide else (1.0, 1.6)
    freeze_yaws = (45.0, 80.0, 120.0) if wide else (45.0, 80.0)
    freeze_angulars = (70.0, 95.0, 120.0, 150.0) if wide else (70.0, 95.0, 120.0)
    for target_width in target_widths:
        for max_track_error in max_track_errors:
            for freeze_yaw in freeze_yaws:
                for freeze_angular in freeze_angulars:
                    attenuate_yaw = max(18.0, freeze_yaw * 0.5)
                    attenuate_angular = max(28.0, freeze_angular * 0.5)
                    name = (
                        f"w{target_width}_err{max_track_error:.1f}"
                        f"_fy{freeze_yaw:.0f}_fa{freeze_angular:.0f}"
                    )
                    candidates.append(
                        Candidate(
                            name=name,
                            target_width=target_width,
                            max_track_error=max_track_error,
                            freeze_yaw_rate_dps=freeze_yaw,
                            attenuate_yaw_rate_dps=attenuate_yaw,
                            freeze_angular_rate_dps=freeze_angular,
                            attenuate_angular_rate_dps=attenuate_angular,
                        )
                    )
    return candidates


def _replay_candidate(records: list[FrameRecord], candidate: Candidate, args: argparse.Namespace) -> ReplayResult:
    mapper = OpticalFlowTrajectoryMapper(
        target_width=candidate.target_width,
        max_track_error=candidate.max_track_error,
        freeze_yaw_rate_dps=candidate.freeze_yaw_rate_dps,
        attenuate_yaw_rate_dps=candidate.attenuate_yaw_rate_dps,
        freeze_angular_rate_dps=candidate.freeze_angular_rate_dps,
        attenuate_angular_rate_dps=candidate.attenuate_angular_rate_dps,
    )
    points: list[tuple[float, float]] = []
    times: list[float] = []
    angular_rates: list[float] = []
    yaw_rates: list[float] = []
    mode_counts = {"freeze": 0, "attenuate": 0, "track": 0, "other": 0}
    state = None
    for record in records:
        row = record.row
        image = record.image
        telemetry = _sample_from_row(row)
        _debug, _trajectory, state = mapper.update(image, telemetry=telemetry)
        points.append((float(state.x), float(state.y)))
        times.append(_float_or_zero(row.get("frame_elapsed_s")))
        angular_rates.append(_angular_rate(row))
        yaw_rates.append(abs(_float_or_zero(row.get("gz_dps"))))
        mode = mapper.last_turn_mode
        if mode in mode_counts:
            mode_counts[mode] += 1
        else:
            mode_counts["other"] += 1
    if state is None or len(points) < 3:
        raise RuntimeError(f"no replay state for {candidate.name}")

    point_array = np.asarray(points, dtype=np.float64)
    metrics = _loop_metrics(
        point_array,
        np.asarray(angular_rates, dtype=np.float64),
        rotation_threshold=float(args.rotation_threshold),
        min_extent=float(args.min_extent),
    )
    frame_count = len(points)
    return ReplayResult(
        candidate=candidate,
        points=point_array,
        times=np.asarray(times, dtype=np.float64),
        angular_rates=np.asarray(angular_rates, dtype=np.float64),
        yaw_rates=np.asarray(yaw_rates, dtype=np.float64),
        frame_count=frame_count,
        frozen_fraction=mode_counts["freeze"] / max(1, frame_count),
        attenuated_fraction=mode_counts["attenuate"] / max(1, frame_count),
        tracked_fraction=mode_counts["track"] / max(1, frame_count),
        **metrics,
    )


def _loop_metrics(
    points: np.ndarray,
    angular_rates: np.ndarray,
    *,
    rotation_threshold: float,
    min_extent: float,
) -> dict[str, float]:
    if len(points) < 3:
        return {
            "score": 999.0,
            "closure_ratio": 999.0,
            "rotation_drift_ratio": 999.0,
            "rotation_step_ratio": 999.0,
            "return_overlap_ratio": 999.0,
            "jitter_ratio": 999.0,
            "extent": 0.0,
            "path_length": 0.0,
            "endpoint_distance": 0.0,
        }

    start = points[0]
    centered = points - start
    endpoint_distance = float(np.linalg.norm(points[-1] - start))
    radial = np.linalg.norm(centered, axis=1)
    span = np.ptp(points, axis=0)
    extent = float(max(np.max(radial), np.linalg.norm(span)))
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    path_length = float(np.sum(steps))
    closure_ratio = endpoint_distance / max(1.0, extent)

    rotation_mask = angular_rates >= rotation_threshold
    rotation_step_ratio = _rotation_step_ratio(steps, rotation_mask)
    rotation_drift_ratio = _rotation_segment_drift(points, rotation_mask) / max(1.0, extent)
    return_overlap_ratio = _return_overlap_ratio(points, extent)
    jitter_ratio = _jitter_ratio(steps, extent)
    extent_penalty = max(0.0, (min_extent - extent) / max(1.0, min_extent))
    path_penalty = max(0.0, (min_extent * 1.35 - path_length) / max(1.0, min_extent * 1.35))

    score = (
        closure_ratio * 1.8
        + rotation_drift_ratio * 1.7
        + rotation_step_ratio * 1.3
        + return_overlap_ratio * 1.15
        + jitter_ratio * 0.65
        + extent_penalty * 2.2
        + path_penalty * 0.9
    )
    return {
        "score": float(score),
        "closure_ratio": float(closure_ratio),
        "rotation_drift_ratio": float(rotation_drift_ratio),
        "rotation_step_ratio": float(rotation_step_ratio),
        "return_overlap_ratio": float(return_overlap_ratio),
        "jitter_ratio": float(jitter_ratio),
        "extent": float(extent),
        "path_length": path_length,
        "endpoint_distance": endpoint_distance,
    }


def _rotation_step_ratio(steps: np.ndarray, rotation_mask: np.ndarray) -> float:
    if len(steps) == 0:
        return 1.0
    step_mask = rotation_mask[1:] | rotation_mask[:-1]
    if not np.any(step_mask):
        return 0.0
    return float(np.sum(steps[step_mask]) / max(1.0, np.sum(steps)))


def _rotation_segment_drift(points: np.ndarray, rotation_mask: np.ndarray) -> float:
    total = 0.0
    count = 0
    start: int | None = None
    for index, high in enumerate(rotation_mask):
        if high and start is None:
            start = index
        at_end = index == len(rotation_mask) - 1
        if start is not None and (not high or at_end):
            end = index if high and at_end else index - 1
            if end - start >= 1:
                total += float(np.linalg.norm(points[end] - points[start]))
                count += 1
            start = None
    if count == 0:
        return 0.0
    return total / count


def _return_overlap_ratio(points: np.ndarray, extent: float) -> float:
    if len(points) < 12:
        return 1.0
    split = max(4, int(len(points) * 0.62))
    early = points[:split]
    late = points[split:]
    if len(early) < 4 or len(late) < 4:
        return 1.0
    sample_step = max(1, len(late) // 180)
    late_sample = late[::sample_step]
    distances = []
    for point in late_sample:
        nearest = float(np.min(np.linalg.norm(early - point, axis=1)))
        distances.append(nearest)
    if not distances:
        return 1.0
    return float(np.median(distances) / max(1.0, extent))


def _jitter_ratio(steps: np.ndarray, extent: float) -> float:
    if len(steps) < 5:
        return 0.0
    p50 = float(np.percentile(steps, 50))
    p95 = float(np.percentile(steps, 95))
    spike = max(0.0, p95 - p50 * 3.2)
    return spike / max(1.0, extent)


def _load_sync(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_frame_records(session_dir: Path, rows: list[dict[str, str]]) -> list[FrameRecord]:
    records: list[FrameRecord] = []
    for row in rows:
        image = cv2.imread(str(session_dir / row["frame_path"]), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            continue
        records.append(FrameRecord(row=row, image=image))
    return records


def _sample_from_row(row: dict[str, str]) -> InertialSample | None:
    if not row.get("imu_capture_ns"):
        return None
    return InertialSample(
        timestamp=time.monotonic(),
        source=row.get("imu_source", "replay_imu") or "replay_imu",
        roll_deg=_float_or_none(row.get("roll_deg")),
        pitch_deg=_float_or_none(row.get("pitch_deg")),
        yaw_deg=_float_or_none(row.get("yaw_deg")),
        gx_dps=_float_or_none(row.get("gx_dps")),
        gy_dps=_float_or_none(row.get("gy_dps")),
        gz_dps=_float_or_none(row.get("gz_dps")),
        ax_mps2=_float_or_none(row.get("ax_mps2")),
        ay_mps2=_float_or_none(row.get("ay_mps2")),
        az_mps2=_float_or_none(row.get("az_mps2")),
        altitude_m=_float_or_none(row.get("altitude_m")),
        vertical_speed_mps=_float_or_none(row.get("vertical_speed_mps")),
    )


def _write_results(output_dir: Path, results: list[ReplayResult], best: ReplayResult) -> None:
    csv_path = output_dir / "candidate_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "name",
            "score",
            "closure_ratio",
            "rotation_drift_ratio",
            "rotation_step_ratio",
            "return_overlap_ratio",
            "jitter_ratio",
            "extent",
            "path_length",
            "endpoint_distance",
            "frozen_fraction",
            "attenuated_fraction",
            "tracked_fraction",
            "target_width",
            "max_track_error",
            "freeze_yaw_rate_dps",
            "attenuate_yaw_rate_dps",
            "freeze_angular_rate_dps",
            "attenuate_angular_rate_dps",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in sorted(results, key=lambda item: item.score):
            writer.writerow(_result_row(result))
    best_payload = _result_row(best)
    best_payload["note"] = "Optimized for handheld loop: roll/yaw in place, translation out/left, and return near origin."
    (output_dir / "best_config.json").write_text(json.dumps(best_payload, indent=2), encoding="utf-8")


def _result_row(result: ReplayResult) -> dict[str, Any]:
    candidate = result.candidate
    return {
        "name": candidate.name,
        "score": result.score,
        "closure_ratio": result.closure_ratio,
        "rotation_drift_ratio": result.rotation_drift_ratio,
        "rotation_step_ratio": result.rotation_step_ratio,
        "return_overlap_ratio": result.return_overlap_ratio,
        "jitter_ratio": result.jitter_ratio,
        "extent": result.extent,
        "path_length": result.path_length,
        "endpoint_distance": result.endpoint_distance,
        "frozen_fraction": result.frozen_fraction,
        "attenuated_fraction": result.attenuated_fraction,
        "tracked_fraction": result.tracked_fraction,
        "target_width": candidate.target_width,
        "max_track_error": candidate.max_track_error,
        "freeze_yaw_rate_dps": candidate.freeze_yaw_rate_dps,
        "attenuate_yaw_rate_dps": candidate.attenuate_yaw_rate_dps,
        "freeze_angular_rate_dps": candidate.freeze_angular_rate_dps,
        "attenuate_angular_rate_dps": candidate.attenuate_angular_rate_dps,
    }


def _write_plot(path: Path, results: list[ReplayResult]) -> None:
    selected = sorted(results, key=lambda item: item.score)[:6]
    canvas = np.full((760, 980, 3), 248, dtype=np.uint8)
    colors = [(30, 80, 220), (38, 145, 80), (190, 80, 40), (145, 75, 180), (55, 135, 180), (120, 120, 45)]
    valid = [result.points - result.points[0] for result in selected if len(result.points) > 0]
    extent = max(1.0, float(np.max(np.abs(np.vstack(valid))))) if valid else 1.0
    scale = 320.0 / extent
    center = np.asarray([500.0, 395.0])
    for index, result in enumerate(selected):
        pts = result.points - result.points[0]
        if len(pts) < 2:
            continue
        image_pts = np.column_stack([center[0] + pts[:, 0] * scale, center[1] - pts[:, 1] * scale]).astype(np.int32)
        color = colors[index % len(colors)]
        cv2.polylines(canvas, [image_pts], False, color, 2 if index else 3, cv2.LINE_AA)
        cv2.circle(canvas, tuple(image_pts[0]), 5, (70, 150, 75), -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(image_pts[-1]), 6, color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{index + 1}. {result.candidate.name} score={result.score:.3f} close={result.closure_ratio:.2f}",
            (22, 34 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    cv2.line(canvas, (80, int(center[1])), (920, int(center[1])), (212, 220, 230), 1, cv2.LINE_AA)
    cv2.line(canvas, (int(center[0]), 90), (int(center[0]), 700), (212, 220, 230), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


def _write_timeline(path: Path, result: ReplayResult) -> None:
    canvas = np.full((620, 980, 3), 248, dtype=np.uint8)
    if len(result.points) < 2:
        cv2.imwrite(str(path), canvas)
        return
    t = result.times
    if float(np.ptp(t)) <= 1e-6:
        t = np.arange(len(result.points), dtype=np.float64)
    x0, x1 = 70, 940
    y_top = 64
    panel_h = 150
    _draw_series(canvas, t, result.points[:, 0] - result.points[0, 0], x0, x1, y_top, panel_h, (35, 95, 210), "x relative px")
    _draw_series(canvas, t, result.points[:, 1] - result.points[0, 1], x0, x1, y_top + panel_h + 28, panel_h, (40, 145, 80), "y relative px")
    _draw_series(canvas, t, result.angular_rates, x0, x1, y_top + (panel_h + 28) * 2, panel_h, (190, 80, 45), "angular rate dps")
    cv2.putText(
        canvas,
        f"Best {result.candidate.name} score={result.score:.3f} endpoint={result.endpoint_distance:.1f}px extent={result.extent:.1f}px",
        (22, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (35, 47, 63),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), canvas)


def _draw_series(
    canvas: np.ndarray,
    times: np.ndarray,
    values: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    height: int,
    color: tuple[int, int, int],
    label: str,
) -> None:
    if len(times) == 0:
        return
    tmin = float(np.min(times))
    tspan = max(1e-6, float(np.max(times) - tmin))
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    vrange = max(1.0, vmax - vmin)
    cv2.rectangle(canvas, (x0, y0), (x1, y0 + height), (224, 231, 239), 1, cv2.LINE_AA)
    cv2.putText(canvas, label, (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (70, 82, 98), 1, cv2.LINE_AA)
    pts = []
    for t, value in zip(times, values):
        x = int(x0 + (float(t) - tmin) / tspan * (x1 - x0))
        y = int(y0 + height - (float(value) - vmin) / vrange * height)
        pts.append((x, y))
    if len(pts) >= 2:
        cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, color, 2, cv2.LINE_AA)


def _print_result(prefix: str, result: ReplayResult) -> None:
    print(
        f"{prefix} {result.candidate.name} score={result.score:.4f} "
        f"close={result.closure_ratio:.3f} rot={result.rotation_drift_ratio:.3f} "
        f"overlap={result.return_overlap_ratio:.3f} extent={result.extent:.1f} "
        f"end={result.endpoint_distance:.1f} frozen={result.frozen_fraction:.2f}",
        flush=True,
    )


def _angular_rate(row: dict[str, str]) -> float:
    values = [_float_or_none(row.get(key)) for key in ("gx_dps", "gy_dps", "gz_dps")]
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return math.sqrt(sum(value * value for value in finite)) if finite else 0.0


def _float_or_zero(value: str | None) -> float:
    number = _float_or_none(value)
    return 0.0 if number is None else number


def _float_or_none(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


if __name__ == "__main__":
    main()
