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
    target_width: int = 480
    max_track_error: float = 1.8
    freeze_yaw_rate_dps: float = 35.0
    attenuate_yaw_rate_dps: float = 18.0
    forward_axis: str = "auto"


@dataclass
class ReplayResult:
    candidate: Candidate
    points: np.ndarray
    frame_count: int
    score: float
    straightness_error: float
    lateral_rms: float
    lateral_span: float
    backtrack_ratio: float
    forward_extent: float
    endpoint_distance: float
    dominant_axis: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize optical-flow trajectory settings from a straight handheld capture.")
    parser.add_argument("--session-dir", default=str(ROOT / "output" / "synced_capture" / "handheld_test"))
    parser.add_argument("--max-frames", type=int, default=0, help="0 uses all frames")
    parser.add_argument("--coarse-step", type=int, default=3, help="use every Nth frame for coarse search")
    parser.add_argument("--refine-top", type=int, default=5, help="full replay count after coarse search")
    parser.add_argument("--output-name", default="straight_optimization")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    session_dir = Path(args.session_dir)
    sync_rows = _load_sync(session_dir / "sync.csv")
    if args.max_frames > 0:
        sync_rows = sync_rows[: args.max_frames]
    if not sync_rows:
        raise SystemExit("NO_SYNC_ROWS")

    candidates = _candidate_grid()
    coarse_rows = sync_rows[:: max(1, int(args.coarse_step))]
    coarse_results: list[ReplayResult] = []
    for candidate in candidates:
        result = _replay_candidate(session_dir, coarse_rows, candidate)
        coarse_results.append(result)
        print(
            f"COARSE {candidate.name} score={result.score:.4f} "
            f"straight={result.straightness_error:.4f} lateral_rms={result.lateral_rms:.2f} "
            f"backtrack={result.backtrack_ratio:.3f} forward={result.forward_extent:.1f}",
            flush=True,
        )

    refine_candidates = [result.candidate for result in sorted(coarse_results, key=lambda item: item.score)[: max(1, args.refine_top)]]
    results: list[ReplayResult] = []
    for candidate in refine_candidates:
        result = _replay_candidate(session_dir, sync_rows, candidate)
        results.append(result)
        print(
            f"REFINE {candidate.name} score={result.score:.4f} "
            f"straight={result.straightness_error:.4f} lateral_rms={result.lateral_rms:.2f} "
            f"backtrack={result.backtrack_ratio:.3f} forward={result.forward_extent:.1f}",
            flush=True,
        )

    best = min(results, key=lambda item: item.score)
    output_dir = session_dir / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_results(output_dir, results, best)
    _write_plot(output_dir / "trajectory_compare.png", results)
    print(f"BEST {best.candidate.name} score={best.score:.4f}", flush=True)
    print(f"BEST_CONFIG {output_dir / 'best_config.json'}", flush=True)
    print(f"PLOT {output_dir / 'trajectory_compare.png'}", flush=True)


def _candidate_grid() -> list[Candidate]:
    candidates: list[Candidate] = []
    for target_width in (320, 480):
        for max_track_error in (1.2, 1.8):
            for freeze in (12.0, 35.0, 80.0):
                attenuate = max(6.0, freeze * 0.5)
                name = f"w{target_width}_err{max_track_error:.1f}_fz{freeze:.0f}"
                candidates.append(
                    Candidate(
                        name=name,
                        target_width=target_width,
                        max_track_error=max_track_error,
                        freeze_yaw_rate_dps=freeze,
                        attenuate_yaw_rate_dps=attenuate,
                    )
                )
    return candidates


def _replay_candidate(session_dir: Path, rows: list[dict[str, str]], candidate: Candidate) -> ReplayResult:
    mapper = OpticalFlowTrajectoryMapper(
        target_width=candidate.target_width,
        max_track_error=candidate.max_track_error,
        freeze_yaw_rate_dps=candidate.freeze_yaw_rate_dps,
        attenuate_yaw_rate_dps=candidate.attenuate_yaw_rate_dps,
    )
    state = None
    for row in rows:
        image = cv2.imread(str(session_dir / row["frame_path"]), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            continue
        telemetry = _sample_from_row(row)
        _debug, _trajectory, state = mapper.update(image, telemetry=telemetry)
    if state is None:
        raise RuntimeError(f"no replay state for {candidate.name}")
    points = np.asarray(state.trajectory, dtype=np.float64)
    metrics = _straight_metrics(points)
    return ReplayResult(candidate=candidate, points=points, frame_count=len(rows), **metrics)


def _straight_metrics(points: np.ndarray) -> dict[str, Any]:
    if len(points) < 3:
        axis = np.asarray([1.0, 0.0], dtype=np.float64)
        return {
            "score": 999.0,
            "straightness_error": 999.0,
            "lateral_rms": 999.0,
            "lateral_span": 999.0,
            "backtrack_ratio": 1.0,
            "forward_extent": 0.0,
            "endpoint_distance": 0.0,
            "dominant_axis": axis,
        }
    centered = points - points[0]
    endpoint = centered[-1]
    endpoint_distance = float(np.linalg.norm(endpoint))
    if endpoint_distance > 8.0:
        axis = endpoint / endpoint_distance
    else:
        cov = np.cov(centered.T)
        values, vectors = np.linalg.eigh(cov)
        axis = vectors[:, int(np.argmax(values))]
    if float(np.dot(endpoint, axis)) < 0.0:
        axis = -axis
    lateral_axis = np.asarray([-axis[1], axis[0]], dtype=np.float64)
    forward = centered @ axis
    lateral = centered @ lateral_axis
    forward_extent = float(np.max(forward) - np.min(forward))
    lateral_rms = float(np.sqrt(np.mean(np.square(lateral))))
    lateral_span = float(np.max(lateral) - np.min(lateral))
    straightness_error = lateral_rms / max(1.0, forward_extent)
    diffs = np.diff(forward)
    backtrack = float(np.sum(np.abs(diffs[diffs < 0.0])) / max(1.0, np.sum(np.abs(diffs))))
    endpoint_ratio = endpoint_distance / max(1.0, forward_extent)
    score = straightness_error * 2.2 + backtrack * 1.4 + max(0.0, 0.35 - endpoint_ratio) * 0.8
    return {
        "score": float(score),
        "straightness_error": float(straightness_error),
        "lateral_rms": lateral_rms,
        "lateral_span": lateral_span,
        "backtrack_ratio": backtrack,
        "forward_extent": forward_extent,
        "endpoint_distance": endpoint_distance,
        "dominant_axis": axis,
    }


def _load_sync(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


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
            "straightness_error",
            "lateral_rms",
            "lateral_span",
            "backtrack_ratio",
            "forward_extent",
            "endpoint_distance",
            "target_width",
            "max_track_error",
            "freeze_yaw_rate_dps",
            "attenuate_yaw_rate_dps",
            "axis_x",
            "axis_y",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in sorted(results, key=lambda item: item.score):
            writer.writerow(_result_row(result))
    best_payload = _result_row(best)
    best_payload["note"] = "Use this as initial live optical-flow configuration for straight nose-forward runs."
    (output_dir / "best_config.json").write_text(json.dumps(best_payload, indent=2), encoding="utf-8")


def _result_row(result: ReplayResult) -> dict[str, Any]:
    candidate = result.candidate
    return {
        "name": candidate.name,
        "score": result.score,
        "straightness_error": result.straightness_error,
        "lateral_rms": result.lateral_rms,
        "lateral_span": result.lateral_span,
        "backtrack_ratio": result.backtrack_ratio,
        "forward_extent": result.forward_extent,
        "endpoint_distance": result.endpoint_distance,
        "target_width": candidate.target_width,
        "max_track_error": candidate.max_track_error,
        "freeze_yaw_rate_dps": candidate.freeze_yaw_rate_dps,
        "attenuate_yaw_rate_dps": candidate.attenuate_yaw_rate_dps,
        "axis_x": float(result.dominant_axis[0]),
        "axis_y": float(result.dominant_axis[1]),
    }


def _write_plot(path: Path, results: list[ReplayResult]) -> None:
    selected = sorted(results, key=lambda item: item.score)[:5]
    canvas = np.full((720, 960, 3), 248, dtype=np.uint8)
    colors = [(30, 80, 220), (40, 150, 80), (190, 80, 40), (145, 75, 180), (60, 140, 180)]
    all_points = np.vstack([result.points - result.points[0] for result in selected if len(result.points) > 0])
    extent = max(1.0, float(np.max(np.abs(all_points)))) if len(all_points) else 1.0
    scale = 310.0 / extent
    center = np.asarray([480.0, 360.0])
    for index, result in enumerate(selected):
        pts = result.points - result.points[0]
        if len(pts) < 2:
            continue
        image_pts = np.column_stack([center[0] + pts[:, 0] * scale, center[1] - pts[:, 1] * scale]).astype(np.int32)
        cv2.polylines(canvas, [image_pts], False, colors[index % len(colors)], 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(image_pts[-1]), 5, colors[index % len(colors)], -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{index + 1}. {result.candidate.name} score={result.score:.3f}",
            (24, 34 + index * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            colors[index % len(colors)],
            1,
            cv2.LINE_AA,
        )
    cv2.line(canvas, (80, 360), (880, 360), (210, 218, 228), 1, cv2.LINE_AA)
    cv2.line(canvas, (480, 80), (480, 640), (210, 218, 228), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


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
