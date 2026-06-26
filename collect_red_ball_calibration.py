from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2
import numpy as np

from mapping_app.config import ROOT
from mapping_app.sources import SOURCE_CHOICES, build_source, resolve_video_source_config
from red_ball_follower import (
    ControlCommand,
    RedBallDetection,
    RedBallDetector,
    RedBallFollower,
    TkPreviewWindow,
    draw_overlay,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect red-ball samples for front/back/left/right calibration.")
    parser.add_argument("--source-type", choices=SOURCE_CHOICES, default="auto", help="image source type")
    parser.add_argument("--source-url", default="", help="video source URL/index for mjpeg/snapshot/rtsp/local")
    parser.add_argument("--esp-host", default="", help="ESP32 host for yueming_sdk image input")
    parser.add_argument("--esp-port", type=int, default=4211, help="ESP32 yueming_sdk image/user-data UDP port")
    parser.add_argument("--local-port", type=int, default=0, help="local SDK UDP port; 0 lets the OS choose")
    parser.add_argument("--rx-timeout", type=float, default=0.03, help="seconds to wait for each image read")
    parser.add_argument("--fps", type=float, default=12.0, help="collection frame rate")
    parser.add_argument("--prepare-seconds", type=float, default=4.0, help="seconds to prepare each label")
    parser.add_argument("--sample-seconds", type=float, default=5.0, help="seconds to collect each label")
    parser.add_argument("--labels", nargs="+", default=["front", "back", "left", "right"], help="labels to collect")
    parser.add_argument("--output-dir", default="", help="directory for CSV/images/summary; default creates output/red_ball_calibration/<timestamp>")
    parser.add_argument("--headless", action="store_true", help="collect without the Tk preview window")
    parser.add_argument("--min-area", type=float, default=120.0, help="minimum red contour area")
    parser.add_argument("--min-radius", type=float, default=5.0, help="minimum red ball radius in pixels")
    parser.add_argument("--sat-min", type=int, default=80, help="HSV saturation threshold")
    parser.add_argument("--val-min", type=int, default=45, help="HSV value threshold")
    parser.add_argument("--min-confidence", type=float, default=0.45, help="minimum confidence used by command mapping")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_config = resolve_video_source_config(source_type=args.source_type, source_url=args.source_url)
    output_dir = _resolve_output_dir(args.output_dir)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    source = build_source(
        source_type=source_config.source_type,
        source_url=source_config.url,
        esp_host=args.esp_host or None,
        esp_port=args.esp_port,
        local_port=args.local_port,
        timeout=args.rx_timeout,
    )
    detector = RedBallDetector(
        sat_min=args.sat_min,
        val_min=args.val_min,
        min_area=args.min_area,
        min_radius=args.min_radius,
    )
    follower = RedBallFollower(smoothing=1.0, confidence_min=args.min_confidence)

    preview: TkPreviewWindow | None = None
    if not args.headless:
        try:
            preview = TkPreviewWindow("red ball calibration collector")
            print("CALIBRATION_PREVIEW_TK_ENABLED", flush=True)
        except Exception as exc:
            print(f"CALIBRATION_PREVIEW_DISABLED {_first_line(exc)}", flush=True)

    csv_path = output_dir / "samples.csv"
    rows: list[dict[str, object]] = []
    best_frames: dict[str, tuple[float, np.ndarray, RedBallDetection, ControlCommand]] = {}
    started_at = time.time()
    print(
        f"CALIBRATION_START source={source_config.source_type}"
        + (f" url={source_config.url}" if source_config.url else "")
        + f" output={output_dir}",
        flush=True,
    )
    try:
        for label in args.labels:
            if not _run_phase(
                source=source,
                detector=detector,
                follower=follower,
                preview=preview,
                label=label,
                phase="prepare",
                seconds=args.prepare_seconds,
                fps=args.fps,
                collect=False,
                rows=rows,
                best_frames=best_frames,
            ):
                break
            if not _run_phase(
                source=source,
                detector=detector,
                follower=follower,
                preview=preview,
                label=label,
                phase="sample",
                seconds=args.sample_seconds,
                fps=args.fps,
                collect=True,
                rows=rows,
                best_frames=best_frames,
            ):
                break
    finally:
        source.close()
        if preview is not None:
            preview.close()

    _write_csv(csv_path, rows)
    frame_paths = _write_best_frames(frames_dir, best_frames)
    summary = _summarize(rows, frame_paths)
    summary.update(
        {
            "source_type": source_config.source_type,
            "source_url": source_config.url,
            "output_dir": str(output_dir),
            "csv": str(csv_path),
            "started_at": started_at,
            "finished_at": time.time(),
        }
    )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CALIBRATION_CSV {csv_path}", flush=True)
    print(f"CALIBRATION_SUMMARY {summary_path}", flush=True)
    for item in summary["labels"]:
        print(
            "CALIBRATION_LABEL "
            f"{item['label']} samples={item['samples']} found_rate={item['found_rate']:.2f} "
            f"mean_x={item['mean_center_x']:.1f} mean_y={item['mean_center_y']:.1f} "
            f"mean_r={item['mean_radius']:.1f} mean_conf={item['mean_confidence']:.2f}",
            flush=True,
        )
    print("CALIBRATION_DONE", flush=True)


def _run_phase(
    *,
    source,
    detector: RedBallDetector,
    follower: RedBallFollower,
    preview: TkPreviewWindow | None,
    label: str,
    phase: str,
    seconds: float,
    fps: float,
    collect: bool,
    rows: list[dict[str, object]],
    best_frames: dict[str, tuple[float, np.ndarray, RedBallDetection, ControlCommand]],
) -> bool:
    print(f"CALIBRATION_PHASE label={label} phase={phase} seconds={seconds:.1f}", flush=True)
    start = time.monotonic()
    deadline = start + max(0.1, seconds)
    frame_index = 0
    interval = 1.0 / max(1.0, fps)
    while time.monotonic() < deadline:
        ok, frame = source.read()
        now = time.monotonic()
        if not ok:
            time.sleep(0.01)
            continue
        detection = detector.detect(frame)
        command = follower.control_for(frame.shape, detection, armed=False, flightmode=2)
        remaining = max(0.0, deadline - now)
        overlay = _annotate_phase(draw_overlay(frame, detection, command, dry_run=True), label, phase, remaining)
        if preview is not None and not preview.show(overlay):
            return False
        if collect:
            rows.append(_row(label, frame_index, frame.shape, detection, command))
            if detection.found:
                best = best_frames.get(label)
                if best is None or detection.confidence > best[0]:
                    best_frames[label] = (detection.confidence, overlay.copy(), detection, command)
        frame_index += 1
        elapsed = time.monotonic() - now
        if elapsed < interval:
            time.sleep(interval - elapsed)
    return True


def _annotate_phase(image: np.ndarray, label: str, phase: str, remaining: float) -> np.ndarray:
    text = f"{phase.upper()} {label.upper()}  {remaining:04.1f}s"
    height, width = image.shape[:2]
    cv2.rectangle(image, (8, height - 56), (min(width - 8, 560), height - 8), (0, 0, 0), -1)
    cv2.putText(image, text, (20, height - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def _row(
    label: str,
    frame_index: int,
    frame_shape: tuple[int, ...],
    detection: RedBallDetection,
    command: ControlCommand,
) -> dict[str, object]:
    height, width = frame_shape[:2]
    half_w = max(1.0, width / 2.0)
    half_h = max(1.0, height / 2.0)
    error_x = (detection.center_x - half_w) / half_w if detection.found else 0.0
    error_y = (half_h - detection.center_y) / half_h if detection.found else 0.0
    radius_ratio = detection.radius / max(1.0, min(width, height)) if detection.found else 0.0
    return {
        "timestamp": time.time(),
        "label": label,
        "frame_index": frame_index,
        "frame_width": width,
        "frame_height": height,
        "found": int(detection.found),
        "center_x": detection.center_x,
        "center_y": detection.center_y,
        "radius": detection.radius,
        "area": detection.area,
        "confidence": detection.confidence,
        "circularity": detection.circularity,
        "fill_ratio": detection.fill_ratio,
        "error_x": error_x,
        "error_y": error_y,
        "radius_ratio": radius_ratio,
        "roll": command.roll,
        "pitch": command.pitch,
        "yaw": command.yaw,
        "vspeed": command.vspeed,
        "reason": command.reason,
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "timestamp",
        "label",
        "frame_index",
        "frame_width",
        "frame_height",
        "found",
        "center_x",
        "center_y",
        "radius",
        "area",
        "confidence",
        "circularity",
        "fill_ratio",
        "error_x",
        "error_y",
        "radius_ratio",
        "roll",
        "pitch",
        "yaw",
        "vspeed",
        "reason",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_best_frames(
    frames_dir: Path,
    best_frames: dict[str, tuple[float, np.ndarray, RedBallDetection, ControlCommand]],
) -> dict[str, str]:
    frame_paths: dict[str, str] = {}
    for label, (_confidence, image, _detection, _command) in best_frames.items():
        path = frames_dir / f"{label}_best.jpg"
        cv2.imwrite(str(path), image)
        frame_paths[label] = str(path)
    return frame_paths


def _summarize(rows: list[dict[str, object]], frame_paths: dict[str, str]) -> dict[str, object]:
    labels = sorted({str(row["label"]) for row in rows})
    summaries: list[dict[str, object]] = []
    for label in labels:
        label_rows = [row for row in rows if row["label"] == label]
        found_rows = [row for row in label_rows if int(row["found"]) == 1]
        summaries.append(
            {
                "label": label,
                "samples": len(label_rows),
                "found_samples": len(found_rows),
                "found_rate": len(found_rows) / max(1, len(label_rows)),
                "mean_center_x": _mean(found_rows, "center_x"),
                "mean_center_y": _mean(found_rows, "center_y"),
                "mean_radius": _mean(found_rows, "radius"),
                "mean_confidence": _mean(found_rows, "confidence"),
                "mean_error_x": _mean(found_rows, "error_x"),
                "mean_error_y": _mean(found_rows, "error_y"),
                "mean_radius_ratio": _mean(found_rows, "radius_ratio"),
                "mean_yaw": _mean(found_rows, "yaw"),
                "mean_pitch": _mean(found_rows, "pitch"),
                "mean_vspeed": _mean(found_rows, "vspeed"),
                "best_frame": frame_paths.get(label, ""),
            }
        )
    return {"labels": summaries, "total_samples": len(rows)}


def _mean(rows: list[dict[str, object]], field: str) -> float:
    values = [float(row[field]) for row in rows if row.get(field) not in ("", None)]
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _resolve_output_dir(value: str) -> Path:
    if value:
        path = Path(value)
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = ROOT / "output" / "red_ball_calibration" / stamp
    path.mkdir(parents=True, exist_ok=True)
    return path


def _first_line(value: object) -> str:
    return str(value).strip().splitlines()[0] if str(value).strip() else ""


if __name__ == "__main__":
    main()
