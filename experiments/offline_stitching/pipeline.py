from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np


DEFAULT_SESSION_ROOT = Path("output") / "offline_sessions"


@dataclass(frozen=True)
class SavedFrame:
    index: int
    path: Path
    timestamp: float
    width: int
    height: int
    blur_score: float
    similarity_to_previous: float


@dataclass(frozen=True)
class StitchResult:
    status: int
    panorama_path: Path
    selected_frames: list[Path]
    total_frames: int
    method: str = "scans"
    segment_count: int = 1
    composited_count: int = 0
    variant: str = "default"


def create_session_dir(root: Path | str = DEFAULT_SESSION_ROOT, *, prefix: str = "session") -> Path:
    base = Path(root)
    base.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    session = base / f"{prefix}_{stamp}"
    session.mkdir(parents=True, exist_ok=False)
    (session / "frames").mkdir(parents=True, exist_ok=True)
    return session


def save_frame(
    frame: np.ndarray,
    *,
    session_dir: Path,
    index: int,
    previous_frame: np.ndarray | None = None,
    jpeg_quality: int = 95,
) -> SavedFrame:
    session_dir = Path(session_dir)
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    h, w = frame.shape[:2]
    blur_score = laplacian_blur_score(frame)
    similarity = frame_similarity(previous_frame, frame) if previous_frame is not None else 0.0
    frame_path = frames_dir / f"frame_{index:05d}.jpg"
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError(f"cannot encode frame {index}")
    frame_path.write_bytes(encoded.tobytes())

    item = SavedFrame(
        index=index,
        path=frame_path,
        timestamp=time.time(),
        width=int(w),
        height=int(h),
        blur_score=float(blur_score),
        similarity_to_previous=float(similarity),
    )
    append_manifest_item(session_dir, item)
    return item


def append_manifest_item(session_dir: Path, item: SavedFrame) -> None:
    manifest_path = Path(session_dir) / "manifest.jsonl"
    row = {
        "index": item.index,
        "path": str(item.path.resolve()),
        "timestamp": item.timestamp,
        "width": item.width,
        "height": item.height,
        "blur_score": item.blur_score,
        "similarity_to_previous": item.similarity_to_previous,
    }
    with manifest_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_session_frames(session_dir: Path | str) -> list[Path]:
    frames_dir = Path(session_dir) / "frames"
    return sorted(frames_dir.glob("*.jpg"))


def read_frames(paths: list[Path], *, max_images: int = 0) -> list[np.ndarray]:
    selected = paths if max_images <= 0 else paths[:max_images]
    images: list[np.ndarray] = []
    for path in selected:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None and image.size > 0:
            images.append(image)
    return images


def select_keyframes(
    frame_paths: list[Path],
    *,
    max_frames: int = 30,
    min_blur_score: float = 45.0,
    max_similarity: float = 0.985,
    min_texture_std: float = 0.0,
    downscale_width: int = 320,
) -> list[Path]:
    selected: list[Path] = []
    previous_small: np.ndarray | None = None
    for path in frame_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            continue
        if laplacian_blur_score(image) < min_blur_score:
            continue
        if float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).std()) < min_texture_std:
            continue
        small = resize_to_width(image, downscale_width)
        similarity = frame_similarity(previous_small, small) if previous_small is not None else 0.0
        if similarity > max_similarity:
            continue
        selected.append(path)
        previous_small = small
        if len(selected) >= max_frames:
            break
    if len(selected) >= 2:
        return selected
    return frame_paths[: min(len(frame_paths), max_frames)]


def stitch_saved_session(
    session_dir: Path | str,
    *,
    method: str = "scans",
    output_name: str = "panorama_scan.jpg",
    max_frames: int = 30,
    min_blur_score: float = 45.0,
    max_similarity: float = 0.985,
    min_texture_std: float = 0.0,
    registration_resol: float = 0.6,
    seam_resol: float = 0.25,
    pano_confidence: float = 0.3,
) -> StitchResult:
    session_path = Path(session_dir)
    frame_paths = load_session_frames(session_path)
    if len(frame_paths) < 2:
        raise RuntimeError("need at least two saved frames")

    selected_paths = select_keyframes(
        frame_paths,
        max_frames=max_frames,
        min_blur_score=min_blur_score,
        max_similarity=max_similarity,
        min_texture_std=min_texture_std,
    )
    images = read_frames(selected_paths)
    if len(images) < 2:
        raise RuntimeError("not enough usable frames after filtering")

    method_name = str(method or "scans").strip().lower()
    segment_count = 1
    composited_count = len(selected_paths)
    variant_name = "default"
    if method_name == "ecc":
        status, panorama, segment_count, composite_indices, variant_name = _stitch_with_ecc(images)
        composited_count = len(composite_indices)
    else:
        stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
        stitcher.setPanoConfidenceThresh(float(pano_confidence))
        stitcher.setRegistrationResol(float(registration_resol))
        stitcher.setSeamEstimationResol(float(seam_resol))
        stitcher.setCompositingResol(-1)
        stitcher.setWaveCorrection(False)
        stitcher.setInterpolationFlags(cv2.INTER_LINEAR)
        status, panorama = stitcher.stitch(images)
    if status != cv2.Stitcher_OK or panorama is None or panorama.size == 0:
        raise RuntimeError(f"stitching failed with status={status}")

    panorama = auto_crop_panorama(panorama)
    out_path = session_path / output_name
    ok, encoded = cv2.imencode(".jpg", panorama, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
    if not ok:
        raise RuntimeError("cannot encode panorama")
    out_path.write_bytes(encoded.tobytes())

    summary_path = session_path / "stitch_summary.json"
    summary = {
        "status": int(status),
        "panorama_path": str(out_path.resolve()),
        "selected_frames": [str(path.resolve()) for path in selected_paths],
        "total_frames": len(frame_paths),
        "selected_count": len(selected_paths),
        "composited_count": composited_count,
        "method": method_name,
        "variant": variant_name,
        "segment_count": segment_count,
        "registration_resol": registration_resol,
        "seam_resol": seam_resol,
        "pano_confidence": pano_confidence,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    return StitchResult(
        status=int(status),
        panorama_path=out_path,
        selected_frames=selected_paths,
        total_frames=len(frame_paths),
        method=method_name,
        segment_count=segment_count,
        composited_count=composited_count,
        variant=variant_name,
    )


def _stitch_with_ecc(images: list[np.ndarray]) -> tuple[int, np.ndarray | None, int, list[int], str]:
    if len(images) < 2:
        return 1, None, 0, [], "none"

    alignment_images = [_enhance_for_alignment(image) for image in images]
    transforms: list[np.ndarray] = [np.eye(3, dtype=np.float32)]
    segment_breaks = 0

    prev_gray = cv2.cvtColor(alignment_images[0], cv2.COLOR_BGR2GRAY)
    for image in alignment_images[1:]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        transform = _invert_transform(_estimate_ecc_transform(prev_gray, gray))
        motion = float(np.hypot(transform[0, 2], transform[1, 2]))
        if motion > 28.0:
            segment_breaks += 1
            transform = np.eye(3, dtype=np.float32)
        transforms.append(transforms[-1] @ transform)
        prev_gray = gray

    candidates = _build_ecc_candidates(images, transforms)
    if not candidates:
        return 1, None, segment_breaks + 1, [], "none"
    best = _select_best_ecc_candidate(candidates, images)
    return (
        cv2.Stitcher_OK,
        best["panorama"],
        segment_breaks + 1,
        best["indices"],
        str(best["variant"]),
    )


def _select_best_ecc_candidate(candidates: list[dict[str, object]], images: list[np.ndarray]) -> dict[str, object]:
    if not candidates:
        raise RuntimeError("no ECC candidates")
    gray_frames = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images[: min(6, len(images))]]
    texture = float(np.median([gray.std() for gray in gray_frames])) if gray_frames else 0.0
    preferred_order = {
        "strip_hard_clean": 0,
        "strip_graphcut_hard": 1,
        "strip_stable": 2,
        "strip_adaptive": 3,
        "strip_basic": 4,
        "dense_gray": 5,
    }
    if texture >= 24.0:
        hard_clean = [candidate for candidate in candidates if candidate.get("variant") == "strip_hard_clean"]
        if hard_clean:
            return hard_clean[0]
        safe = [candidate for candidate in candidates if str(candidate.get("variant", "")).startswith("strip")]
        if safe:
            return max(
                safe,
                key=lambda item: (
                    float(item.get("score_low_ghost", item.get("score_anti_ghost", item["score"]))),
                    -preferred_order.get(str(item.get("variant")), 99),
                ),
            )
    return max(candidates, key=lambda item: item.get("score_low_ghost", item.get("score_anti_ghost", item["score"])))


def _estimate_ecc_transform(prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5)
    try:
        shift, response = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(gray))
        warp[0, 2] = float(shift[0])
        warp[1, 2] = float(shift[1])
        if response < 0.01:
            warp[:] = np.eye(2, 3, dtype=np.float32)
        else:
            cv2.findTransformECC(prev_gray, gray, warp, cv2.MOTION_TRANSLATION, criteria, None, 3)
    except cv2.error:
        pass
    transform = np.eye(3, dtype=np.float32)
    transform[:2, :] = warp
    return transform


def _project_corners(shape: tuple[int, int], transform: np.ndarray) -> np.ndarray:
    h, w = shape
    corners = np.asarray([[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]], dtype=np.float32)
    homogeneous = np.column_stack([corners, np.ones(len(corners), dtype=np.float32)])
    projected = (transform @ homogeneous.T).T
    denom = np.maximum(1e-6, projected[:, 2:3])
    return projected[:, :2] / denom


def _invert_transform(transform: np.ndarray) -> np.ndarray:
    affine = transform[:2, :]
    inverted = cv2.invertAffineTransform(affine)
    result = np.eye(3, dtype=np.float32)
    result[:2, :] = inverted
    return result


def _feather_weight(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    wy = np.hanning(h) if h > 2 else np.ones(h, dtype=np.float32)
    wx = np.hanning(w) if w > 2 else np.ones(w, dtype=np.float32)
    weight = np.outer(wy, wx).astype(np.float32)
    max_value = float(weight.max())
    if max_value <= 1e-6:
        weight.fill(1.0)
    else:
        weight /= max_value
    return 0.05 + weight * 0.95


def _enhance_for_alignment(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
    enhanced = cv2.fastNlMeansDenoising(enhanced, None, h=5, templateWindowSize=7, searchWindowSize=21)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def _warped_centers(images: list[np.ndarray], transforms: list[np.ndarray], offset: np.ndarray) -> np.ndarray:
    centers: list[np.ndarray] = []
    for image, transform in zip(images, transforms):
        h, w = image.shape[:2]
        center = np.asarray([w * 0.5, h * 0.5, 1.0], dtype=np.float32)
        warped = offset @ transform @ center
        centers.append(warped[:2] / max(1e-6, float(warped[2])))
    return np.asarray(centers, dtype=np.float32)


def _straighten_transforms(
    transforms: list[np.ndarray],
    images: list[np.ndarray],
    scan_axis: np.ndarray,
) -> list[np.ndarray]:
    if len(transforms) < 2 or len(images) != len(transforms):
        return transforms
    orth_axis = np.asarray([-float(scan_axis[1]), float(scan_axis[0])], dtype=np.float32)
    centers = _warped_centers(images, transforms, np.eye(3, dtype=np.float32))
    cross_values = centers @ orth_axis
    target_cross = float(np.median(cross_values))
    straightened: list[np.ndarray] = []
    for transform, cross_value in zip(transforms, cross_values):
        delta = (target_cross - float(cross_value)) * orth_axis
        updated = transform.copy()
        updated[0, 2] += float(delta[0])
        updated[1, 2] += float(delta[1])
        straightened.append(updated)
    return straightened


def _dominant_scan_axis(centers: np.ndarray) -> np.ndarray:
    if centers.ndim != 2 or len(centers) < 2:
        return np.asarray([1.0, 0.0], dtype=np.float32)
    overall = centers[-1] - centers[0]
    overall_norm = float(np.linalg.norm(overall))
    centered = centers - centers.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, int(np.argmax(values))].astype(np.float32)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1e-6:
        if overall_norm <= 1e-6:
            return np.asarray([1.0, 0.0], dtype=np.float32)
        return overall.astype(np.float32) / overall_norm
    axis /= axis_norm
    if overall_norm > 1e-6 and float(np.dot(axis, overall)) < 0.0:
        axis = -axis
    return axis.astype(np.float32)


def _strip_boundaries(centers: np.ndarray, axis: np.ndarray) -> list[tuple[float, float]]:
    projections = centers @ axis
    bounds: list[tuple[float, float]] = []
    for index, value in enumerate(projections):
        left = -1e9 if index == 0 else float((projections[index - 1] + value) * 0.5)
        right = 1e9 if index == len(projections) - 1 else float((value + projections[index + 1]) * 0.5)
        bounds.append((left, right))
    return bounds


def _projection_grid(shape: tuple[int, int], axis: np.ndarray) -> np.ndarray:
    h, w = shape
    ys, xs = np.indices((h, w), dtype=np.float32)
    return xs * float(axis[0]) + ys * float(axis[1])


def _adaptive_strip_boundaries(
    images: list[np.ndarray],
    transforms: list[np.ndarray],
    offset: np.ndarray,
    centers: np.ndarray,
    axis: np.ndarray,
    projection_grid: np.ndarray,
) -> list[tuple[float, float]]:
    bounds = _strip_boundaries(centers, axis)
    if len(images) < 2:
        return bounds
    warped_grays = [
        cv2.cvtColor(
            cv2.warpAffine(
                image,
                (offset @ transform)[:2, :],
                (projection_grid.shape[1], projection_grid.shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            ),
            cv2.COLOR_BGR2GRAY,
        )
        for image, transform in zip(images, transforms)
    ]
    warped_masks = [gray > 6 for gray in warped_grays]
    refined = list(bounds)
    for index in range(len(images) - 1):
        left_bound = refined[index][0]
        right_bound = refined[index + 1][1]
        midpoint = float((centers[index] @ axis + centers[index + 1] @ axis) * 0.5)
        overlap = warped_masks[index] & warped_masks[index + 1]
        if not np.any(overlap):
            refined[index] = (left_bound, midpoint)
            refined[index + 1] = (midpoint, right_bound)
            continue
        diff = np.abs(warped_grays[index].astype(np.float32) - warped_grays[index + 1].astype(np.float32))
        candidate_mask = overlap & (np.abs(projection_grid - midpoint) <= 24.0)
        if not np.any(candidate_mask):
            seam = midpoint
        else:
            candidate_values = projection_grid[candidate_mask]
            candidate_diffs = diff[candidate_mask]
            order = np.argsort(candidate_values)
            sorted_values = candidate_values[order]
            sorted_diffs = candidate_diffs[order]
            bins = np.floor(sorted_values).astype(np.int32)
            unique_bins, inverse = np.unique(bins, return_inverse=True)
            sums = np.zeros(len(unique_bins), dtype=np.float32)
            counts = np.zeros(len(unique_bins), dtype=np.float32)
            np.add.at(sums, inverse, sorted_diffs)
            np.add.at(counts, inverse, 1.0)
            energy = sums / np.maximum(counts, 1.0)
            seam = float(unique_bins[int(np.argmin(energy))])
        refined[index] = (left_bound, seam)
        refined[index + 1] = (seam, right_bound)
    return refined


def _build_ecc_candidates(
    images: list[np.ndarray],
    transforms: list[np.ndarray],
    *,
    include_heavy_candidates: bool = True,
    only_variants: set[str] | None = None,
) -> list[dict[str, object]]:
    centers_all = _warped_centers(images, transforms, np.eye(3, dtype=np.float32))
    scan_axis_all = _dominant_scan_axis(centers_all)
    straightened_transforms = _straighten_transforms(transforms, images, scan_axis_all)
    candidates: list[dict[str, object]] = []

    base_indices = list(range(len(images)))
    sparse_indices = _select_composite_indices(
        _warped_centers(images, straightened_transforms, np.eye(3, dtype=np.float32)),
        scan_axis_all,
        images[0].shape[:2],
    )
    stable_indices = _select_stable_composite_indices(images, straightened_transforms, scan_axis_all)

    specs = [
        ("strip_hard_clean", straightened_transforms, stable_indices, "adaptive_hard", "color"),
        ("strip_stable", straightened_transforms, stable_indices, "adaptive", "color"),
        ("strip_adaptive", straightened_transforms, sparse_indices, "adaptive", "color"),
        ("strip_basic", straightened_transforms, sparse_indices, "basic", "color"),
        ("dense_gray", transforms, base_indices, "none", "gray"),
    ]
    if include_heavy_candidates:
        specs.insert(0, ("strip_graphcut", straightened_transforms, stable_indices, "graphcut", "color"))
        specs.insert(0, ("strip_graphcut_hard", straightened_transforms, stable_indices, "graphcut_hard", "color"))
    if only_variants is not None:
        specs = [spec for spec in specs if spec[0] in only_variants]

    for variant, use_transforms, indices, strip_mode, postprocess_mode in specs:
        panorama = _compose_candidate(images, use_transforms, indices, strip_mode=strip_mode, postprocess_mode=postprocess_mode)
        if panorama is None or panorama.size == 0:
            continue
        score = _score_panorama_readability(panorama)
        ghost_penalty = _ghosting_penalty(panorama)
        duplicate_penalty = _duplicate_structure_penalty(panorama)
        candidates.append(
            {
                "variant": variant,
                "panorama": panorama,
                "score": score,
                "score_anti_ghost": score - ghost_penalty * 1.4,
                "score_low_ghost": score - ghost_penalty * 1.0 - duplicate_penalty * 1.7,
                "duplicate_penalty": duplicate_penalty,
                "indices": indices,
            }
        )
    return candidates


def _compose_candidate(
    images: list[np.ndarray],
    transforms: list[np.ndarray],
    indices: list[int],
    *,
    strip_mode: str,
    postprocess_mode: str,
) -> np.ndarray | None:
    if not indices:
        return None
    composite_images = [images[index] for index in indices]
    if strip_mode != "none":
        composite_images = _normalize_exposure(composite_images)
    composite_transforms = [transforms[index] for index in indices]
    corners_all: list[np.ndarray] = []
    for image, transform in zip(composite_images, composite_transforms):
        corners_all.append(_project_corners(image.shape[:2], transform))
    stacked = np.concatenate(corners_all, axis=0)
    min_xy = np.floor(stacked.min(axis=0)).astype(np.int32)
    max_xy = np.ceil(stacked.max(axis=0)).astype(np.int32)
    width = int(max_xy[0] - min_xy[0] + 8)
    height = int(max_xy[1] - min_xy[1] + 8)
    if width <= 0 or height <= 0:
        return None

    offset = np.asarray(
        [[1.0, 0.0, -float(min_xy[0]) + 4.0], [0.0, 1.0, -float(min_xy[1]) + 4.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    if strip_mode == "graphcut_hard":
        panorama = _compose_graphcut_hard_candidate(composite_images, composite_transforms, offset, (width, height))
        if panorama is None:
            return None
        if postprocess_mode == "gray":
            return _postprocess_panorama_gray(panorama)
        return _postprocess_panorama(panorama)

    if strip_mode == "graphcut":
        panorama = _compose_graphcut_candidate(composite_images, composite_transforms, offset, (width, height))
        if panorama is None:
            return None
        if postprocess_mode == "gray":
            return _postprocess_panorama_gray(panorama)
        return _postprocess_panorama(panorama)

    avg_acc = np.zeros((height, width, 3), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    best_weight = np.zeros((height, width), dtype=np.float32)
    best_pixels = np.zeros((height, width, 3), dtype=np.float32)
    second_weight = np.zeros((height, width), dtype=np.float32)
    second_pixels = np.zeros((height, width, 3), dtype=np.float32)
    centers = _warped_centers(composite_images, composite_transforms, offset)
    scan_axis = _dominant_scan_axis(centers)
    projection_grid = _projection_grid((height, width), scan_axis)
    blend_width = _strip_blend_width(centers, scan_axis)
    if strip_mode in {"adaptive", "adaptive_hard"}:
        strip_bounds = _adaptive_strip_boundaries(
            composite_images,
            composite_transforms,
            offset,
            centers,
            scan_axis,
            projection_grid,
        )
    elif strip_mode == "basic":
        strip_bounds = _strip_boundaries(centers, scan_axis)
    else:
        strip_bounds = [(-1e9, 1e9)] * len(composite_images)

    for frame_index, (image, transform) in enumerate(zip(composite_images, composite_transforms)):
        warp = offset @ transform
        affine = warp[:2, :]
        warped = cv2.warpAffine(
            image,
            affine,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        weight = _feather_weight(image.shape[:2])
        warped_weight = cv2.warpAffine(
            weight,
            affine,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        active = warped_weight > 1e-4
        if not np.any(active):
            continue
        if strip_mode != "none":
            strip_weight = _strip_membership(
                projection_grid,
                left=strip_bounds[frame_index][0],
                right=strip_bounds[frame_index][1],
                blend_width=blend_width,
            )
            combined_weight = warped_weight * strip_weight
        else:
            combined_weight = warped_weight
        active = combined_weight > 1e-4
        if not np.any(active):
            continue
        warped_float = warped.astype(np.float32)
        if strip_mode == "none":
            avg_acc[active] += warped_float[active] * combined_weight[active, None]
            weight_sum[active] += combined_weight[active]
            continue
        strong = combined_weight > best_weight
        if np.any(strong):
            second_pixels[strong] = best_pixels[strong]
            second_weight[strong] = best_weight[strong]
            best_pixels[strong] = warped_float[strong]
            best_weight[strong] = combined_weight[strong]
        runner_up = active & (~strong) & (combined_weight > second_weight)
        if np.any(runner_up):
            second_pixels[runner_up] = warped_float[runner_up]
            second_weight[runner_up] = combined_weight[runner_up]

    if strip_mode != "none":
        valid = best_weight > 1e-4
        if not np.any(valid):
            return None
        panorama_float = best_pixels.copy()
        seam = valid & (second_weight > 1e-4)
        if np.any(seam) and strip_mode != "adaptive_hard":
            ratio = np.zeros_like(best_weight, dtype=np.float32)
            ratio[seam] = second_weight[seam] / np.maximum(best_weight[seam], 1e-6)
            mix = np.clip((ratio - 0.86) / 0.14, 0.0, 1.0) * 0.25
            mix = cv2.GaussianBlur(mix, (0, 0), sigmaX=0.65)
            panorama_float[valid] = (
                best_pixels[valid] * (1.0 - mix[valid, None]) + second_pixels[valid] * mix[valid, None]
            )
        panorama = np.zeros_like(best_pixels, dtype=np.uint8)
        panorama[valid] = np.clip(panorama_float[valid], 0.0, 255.0).astype(np.uint8)
        if strip_mode == "adaptive_hard":
            panorama = _soften_hard_seams(panorama, valid)
        panorama = _smooth_narrow_gaps(panorama, valid)
        panorama = _smooth_low_frequency_luma(panorama, valid)
        if postprocess_mode == "gray":
            panorama = _postprocess_panorama_gray(panorama)
        else:
            panorama = _postprocess_panorama(panorama)
        return panorama

    valid = weight_sum > 1e-4
    if not np.any(valid):
        return None
    averaged = np.zeros_like(avg_acc, dtype=np.float32)
    averaged[valid] = avg_acc[valid] / weight_sum[valid, None]
    panorama = np.clip(averaged, 0.0, 255.0).astype(np.uint8)
    if postprocess_mode == "gray":
        panorama = _postprocess_panorama_gray(panorama)
    else:
        panorama = _postprocess_panorama(panorama)
    return panorama


def _score_panorama_readability(image: np.ndarray) -> float:
    cropped = auto_crop_panorama(image)
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    area = float(gray.shape[0] * gray.shape[1])
    if area <= 0:
        return -1e9
    valid_ratio = float(np.mean(gray > 6))
    blur = laplacian_blur_score(cropped)
    contrast = float(gray.std())
    border_penalty = _black_border_penalty(gray)
    return valid_ratio * 40.0 + contrast * 0.9 + blur * 0.08 - border_penalty * 18.0


def _compose_graphcut_candidate(
    images: list[np.ndarray],
    transforms: list[np.ndarray],
    offset: np.ndarray,
    size: tuple[int, int],
) -> np.ndarray | None:
    if len(images) < 2:
        return images[0].copy() if images else None
    width, height = size
    warped_images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    corners: list[tuple[int, int]] = []
    for image, transform in zip(images, transforms):
        affine = (offset @ transform)[:2, :]
        warped = cv2.warpAffine(
            image,
            affine,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        mask = cv2.warpAffine(
            np.full(image.shape[:2], 255, dtype=np.uint8),
            affine,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        warped_images.append(warped)
        masks.append(mask)
        corners.append((0, 0))
    try:
        seam_finder = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
        seam_finder.find([image.astype(np.float32) for image in warped_images], corners, masks)
    except cv2.error:
        try:
            seam_finder = cv2.detail_DpSeamFinder("COLOR")
            seam_finder.find(warped_images, corners, masks)
        except cv2.error:
            return None

    try:
        blender = cv2.detail_FeatherBlender()
        blender.setSharpness(0.04)
        blender.prepare((0, 0, width, height))
        for image, mask in zip(warped_images, masks):
            blender.feed(image.astype(np.int16), mask, (0, 0))
        result, result_mask = blender.blend(None, None)
        if result is None or result_mask is None:
            return None
        panorama = np.clip(result, 0, 255).astype(np.uint8)
        panorama[result_mask <= 0] = 0
        return panorama
    except cv2.error:
        return None


def _compose_graphcut_hard_candidate(
    images: list[np.ndarray],
    transforms: list[np.ndarray],
    offset: np.ndarray,
    size: tuple[int, int],
    seam_scale: float = 0.5,
) -> np.ndarray | None:
    if len(images) < 2:
        return images[0].copy() if images else None
    width, height = size
    scale = float(np.clip(seam_scale, 0.25, 1.0))
    seam_width = max(1, int(round(width * scale)))
    seam_height = max(1, int(round(height * scale)))
    warped_images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    seam_images: list[np.ndarray] = []
    seam_masks: list[np.ndarray] = []
    corners: list[tuple[int, int]] = []
    for image, transform in zip(images, transforms):
        affine = (offset @ transform)[:2, :]
        warped = cv2.warpAffine(
            image,
            affine,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        mask = cv2.warpAffine(
            np.full(image.shape[:2], 255, dtype=np.uint8),
            affine,
            (width, height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        warped_images.append(warped)
        masks.append(mask)
        if scale < 0.999:
            seam_images.append(cv2.resize(warped, (seam_width, seam_height), interpolation=cv2.INTER_AREA))
            seam_masks.append(cv2.resize(mask, (seam_width, seam_height), interpolation=cv2.INTER_NEAREST))
        else:
            seam_images.append(warped)
            seam_masks.append(mask)
        corners.append((0, 0))
    try:
        seam_finder = cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
        seam_finder.find([image.astype(np.float32) for image in seam_images], corners, seam_masks)
    except cv2.error:
        try:
            seam_finder = cv2.detail_DpSeamFinder("COLOR")
            seam_finder.find(seam_images, corners, seam_masks)
        except cv2.error:
            return None

    if scale < 0.999:
        masks = [cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) for mask in seam_masks]
        kernel = np.ones((3, 3), dtype=np.uint8)
        masks = [cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) for mask in masks]
    else:
        masks = seam_masks

    panorama = np.zeros((height, width, 3), dtype=np.uint8)
    ownership = np.zeros((height, width), dtype=np.uint8)
    for image, mask in zip(warped_images, masks):
        active = mask > 0
        update = active & (ownership == 0)
        if np.any(update):
            panorama[update] = image[update]
            ownership[update] = 1
    valid = ownership > 0
    if not np.any(valid):
        return None
    panorama = _smooth_narrow_gaps(panorama, valid)
    panorama = _smooth_low_frequency_luma(panorama, valid)
    return panorama


def _ghosting_penalty(image: np.ndarray) -> float:
    cropped = auto_crop_panorama(image)
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return 0.0
    edges = cv2.Canny(gray, 40, 120)
    line_kernel_v = np.ones((15, 1), dtype=np.uint8)
    line_kernel_h = np.ones((1, 15), dtype=np.uint8)
    vertical = cv2.morphologyEx(edges, cv2.MORPH_OPEN, line_kernel_v)
    horizontal = cv2.morphologyEx(edges, cv2.MORPH_OPEN, line_kernel_h)
    long_edges = cv2.bitwise_or(vertical, horizontal)
    edge_ratio = float(np.count_nonzero(long_edges)) / max(1.0, float(gray.size))
    block = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    blockiness = float(np.mean(np.abs(block))) / 255.0
    return edge_ratio * 650.0 + blockiness * 18.0


def _duplicate_structure_penalty(image: np.ndarray) -> float:
    cropped = auto_crop_panorama(image)
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return 0.0
    mask = gray > 8
    if float(np.mean(mask)) < 0.2:
        return 18.0
    edges = cv2.Canny(gray, 45, 130)
    edges[~mask] = 0
    edge_float = (edges > 0).astype(np.float32)
    if float(edge_float.mean()) < 0.01:
        return 0.0
    penalties: list[float] = []
    h, w = edge_float.shape[:2]
    for shift in range(18, min(90, max(19, w // 2)), 4):
        left = edge_float[:, :-shift]
        right = edge_float[:, shift:]
        overlap = float(np.mean(left * right))
        density = max(1e-4, float(np.mean(left) * np.mean(right)) ** 0.5)
        penalties.append(overlap / density)
    for shift in range(18, min(90, max(19, h // 2)), 4):
        top = edge_float[:-shift, :]
        bottom = edge_float[shift:, :]
        overlap = float(np.mean(top * bottom))
        density = max(1e-4, float(np.mean(top) * np.mean(bottom)) ** 0.5)
        penalties.append(overlap / density)
    if not penalties:
        return 0.0
    repeated = float(np.percentile(penalties, 92.0))
    return max(0.0, repeated - 0.42) * 24.0


def _normalize_exposure(images: list[np.ndarray]) -> list[np.ndarray]:
    if len(images) < 2:
        return [image.copy() for image in images]
    stats: list[tuple[float, float]] = []
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        valid = gray > 8
        if not np.any(valid):
            stats.append((float(gray.mean()), max(1.0, float(gray.std()))))
        else:
            values = gray[valid].astype(np.float32)
            stats.append((float(np.median(values)), max(1.0, float(values.std()))))
    target_mean = float(np.median([mean for mean, _ in stats]))
    target_std = float(np.median([std for _, std in stats]))
    normalized: list[np.ndarray] = []
    for image, (mean, std) in zip(images, stats):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_float = l_channel.astype(np.float32)
        adjusted = (l_float - mean) * (target_std / max(std, 1.0)) + target_mean
        # Keep most of the original exposure so local shadows do not look artificial.
        adjusted = l_float * 0.35 + adjusted * 0.65
        adjusted = np.clip(adjusted, 0.0, 255.0).astype(np.uint8)
        normalized.append(cv2.cvtColor(cv2.merge([adjusted, a_channel, b_channel]), cv2.COLOR_LAB2BGR))
    return normalized


def _smooth_narrow_gaps(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        return image
    missing = ~valid
    if not np.any(missing):
        return image
    mask = missing.astype(np.uint8) * 255
    small_missing = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    if np.count_nonzero(small_missing) == 0:
        return image
    return cv2.inpaint(image, small_missing, 2.0, cv2.INPAINT_TELEA)


def _smooth_low_frequency_luma(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0 or not np.any(valid):
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_float = l_channel.astype(np.float32)
    valid_float = valid.astype(np.float32)
    # Estimate only the large-scale lighting field so object edges stay owned by one frame.
    numerator = cv2.GaussianBlur(l_float * valid_float, (0, 0), sigmaX=18.0, sigmaY=18.0)
    denominator = cv2.GaussianBlur(valid_float, (0, 0), sigmaX=18.0, sigmaY=18.0)
    illumination = numerator / np.maximum(denominator, 1e-3)
    target = float(np.median(l_float[valid]))
    correction = np.clip(target - illumination, -18.0, 18.0)
    adjusted = l_float.copy()
    adjusted[valid] = l_float[valid] + correction[valid] * 0.42
    adjusted = np.clip(adjusted, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([adjusted, a_channel, b_channel]), cv2.COLOR_LAB2BGR)


def _soften_hard_seams(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0 or not np.any(valid):
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    seam_strength = np.maximum(np.abs(grad_x), np.abs(grad_y))
    seam_mask = (seam_strength > 42.0) & valid
    if int(np.count_nonzero(seam_mask)) < 20:
        return image
    seam_mask_u8 = cv2.dilate(seam_mask.astype(np.uint8) * 255, np.ones((5, 5), dtype=np.uint8), iterations=1)
    seam_mask_u8 = cv2.GaussianBlur(seam_mask_u8, (0, 0), sigmaX=1.2)
    alpha = (seam_mask_u8.astype(np.float32) / 255.0) * 0.35
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    low = cv2.GaussianBlur(l_channel, (0, 0), sigmaX=1.4)
    l_float = l_channel.astype(np.float32)
    l_float[valid] = l_float[valid] * (1.0 - alpha[valid]) + low[valid].astype(np.float32) * alpha[valid]
    l_out = np.clip(l_float, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(cv2.merge([l_out, a_channel, b_channel]), cv2.COLOR_LAB2BGR)


def _black_border_penalty(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 1.0
    top = float(np.mean(gray[0, :] <= 6))
    bottom = float(np.mean(gray[-1, :] <= 6))
    left = float(np.mean(gray[:, 0] <= 6))
    right = float(np.mean(gray[:, -1] <= 6))
    return max(top, bottom, left, right)


def _strip_blend_width(centers: np.ndarray, axis: np.ndarray) -> float:
    if len(centers) < 2:
        return 8.0
    projections = np.sort(centers @ axis)
    diffs = np.diff(projections)
    diffs = diffs[diffs > 1e-3]
    if len(diffs) == 0:
        return 8.0
    return float(np.clip(np.median(diffs) * 0.35, 6.0, 18.0))


def _select_composite_indices(centers: np.ndarray, axis: np.ndarray, image_shape: tuple[int, int]) -> list[int]:
    count = len(centers)
    if count <= 3:
        return list(range(count))
    projections = centers @ axis
    total_span = float(np.max(projections) - np.min(projections))
    h, w = image_shape
    min_step = float(np.clip(max(h, w) * 0.06, 14.0, 26.0))
    if total_span <= min_step * 2.0:
        return list(range(count))

    max_index_fraction = 0.75 if count >= 8 else 1.0
    last_allowed = max(1, int(np.floor((count - 1) * max_index_fraction)))
    selected = [0]
    last_projection = float(projections[0])
    for index in range(1, min(count - 1, last_allowed + 1)):
        current = float(projections[index])
        if abs(current - last_projection) >= min_step:
            selected.append(index)
            last_projection = current
    if selected[-1] != last_allowed:
        selected.append(last_allowed)
    return selected


def _select_stable_composite_indices(images: list[np.ndarray], transforms: list[np.ndarray], axis: np.ndarray) -> list[int]:
    count = len(images)
    if count <= 4:
        return list(range(count))
    centers = _warped_centers(images, transforms, np.eye(3, dtype=np.float32))
    projections = centers @ axis
    scores: list[float] = []
    for index, image in enumerate(images):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        texture = float(gray.std())
        h, w = gray.shape[:2]
        lower_right = gray[int(h * 0.55) :, int(w * 0.55) :]
        dark_intrusion = float(np.mean(lower_right < 55)) if lower_right.size else 0.0
        if 0 < index < count - 1:
            local_speed = abs(float(projections[index + 1] - projections[index - 1])) * 0.5
        elif index > 0:
            local_speed = abs(float(projections[index] - projections[index - 1]))
        else:
            local_speed = abs(float(projections[1] - projections[0]))
        scores.append(texture - dark_intrusion * 22.0 - max(0.0, local_speed - 28.0) * 0.6)

    window = min(count, max(5, int(round(count * 0.65))))
    best_start = 0
    best_score = -1e9
    for start in range(0, count - window + 1):
        end = start + window
        score = float(np.mean(scores[start:end]))
        if score > best_score:
            best_score = score
            best_start = start
    window_indices = list(range(best_start, best_start + window))
    window_centers = centers[window_indices]
    local_indices = _select_composite_indices(window_centers, axis, images[0].shape[:2])
    selected = [window_indices[index] for index in local_indices]
    target_count = min(3, len(window_indices))
    if len(selected) < target_count:
        missing = [index for index in window_indices if index not in selected]
        missing.sort(key=lambda index: scores[index], reverse=True)
        for index in missing:
            selected.append(index)
            selected.sort(key=lambda item: float(projections[item]))
            if len(selected) >= target_count:
                break
    return selected


def _strip_membership(projection_grid: np.ndarray, *, left: float, right: float, blend_width: float) -> np.ndarray:
    weight = np.ones_like(projection_grid, dtype=np.float32)
    if left > -1e8:
        weight = np.minimum(weight, np.clip((projection_grid - left) / max(blend_width, 1e-3), 0.0, 1.0))
    if right < 1e8:
        weight = np.minimum(weight, np.clip((right - projection_grid) / max(blend_width, 1e-3), 0.0, 1.0))
    return weight


def _postprocess_panorama(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        return image
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    enhanced = cv2.cvtColor(cv2.merge([l_channel, a_channel, b_channel]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=0.8)
    return cv2.addWeighted(enhanced, 1.12, blur, -0.12, 0)


def _postprocess_panorama_gray(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    gray = cv2.fastNlMeansDenoising(gray, None, h=4, templateWindowSize=7, searchWindowSize=21)
    sharp = cv2.addWeighted(gray, 1.15, cv2.GaussianBlur(gray, (0, 0), sigmaX=0.8), -0.15, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def auto_crop_panorama(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = gray > 6
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return image
    x0 = int(xs.min())
    y0 = int(ys.min())
    x1 = int(xs.max()) + 1
    y1 = int(ys.max()) + 1
    return image[y0:y1, x0:x1].copy()


def resize_to_width(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= width:
        return image.copy()
    scale = width / max(1, w)
    return cv2.resize(image, (width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def laplacian_blur_score(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def frame_similarity(image_a: np.ndarray | None, image_b: np.ndarray | None) -> float:
    if image_a is None or image_b is None:
        return 0.0
    a = resize_to_width(image_a, 320)
    b = resize_to_width(image_b, 320)
    if a.shape != b.shape:
        h = min(a.shape[0], b.shape[0])
        w = min(a.shape[1], b.shape[1])
        a = a[:h, :w]
        b = b[:h, :w]
    gray_a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray_a, gray_b)
    mean_diff = float(np.mean(diff)) / 255.0
    return max(0.0, min(1.0, 1.0 - mean_diff))
