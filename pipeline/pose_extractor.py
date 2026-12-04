"""Pose Extraction and Normalization using MediaPipe.

Extracts 33 3D body keypoints per frame, normalized relative to mid-hip and torso scale.
Includes upright orientation snapping for rotated/screen-recorded videos and hierarchical caching.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline.config import (
    AUGMENTED_DIR,
    KEYPOINTS_DIR,
    LINEAGE_MANIFEST_CSV,
    MANIFEST_CSV_PATH,
    POSE_MANIFEST_CSV,
    POSE_MODEL_FULL_PATH,
    POSE_MODEL_LITE_PATH,
    POSE_MODEL_PATH,
    VIDEO_EXTS,
)

# MediaPipe landmark indices
NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
LEFT_HEEL, RIGHT_HEEL = 29, 30
LEFT_FOOT, RIGHT_FOOT = 31, 32


def get_pose_estimator():
    """Create Pose landmarker (Full model preferred, Lite or Solutions API fallback)."""
    import mediapipe as mp

    model_path = (
        POSE_MODEL_FULL_PATH
        if POSE_MODEL_FULL_PATH.exists()
        else (POSE_MODEL_LITE_PATH if POSE_MODEL_LITE_PATH.exists() else POSE_MODEL_PATH)
    )

    if model_path.exists():
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.4,
                min_pose_presence_confidence=0.4,
                min_tracking_confidence=0.4,
            )
            return vision.PoseLandmarker.create_from_options(options), "tasks"
        except (RuntimeError, ValueError, OSError, AttributeError) as err:
            print(f"Tasks API unavailable ({err}), falling back to Solutions Pose API.")

    # Solutions API fallback
    solutions = getattr(mp, "solutions")
    pose = solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return pose, "solutions"


def normalize_keypoints(frame_kps: np.ndarray) -> np.ndarray:
    """Center on mid-hip and scale by torso length (mid-shoulder to mid-hip).

    frame_kps: (33, 4) [x, y, z, visibility]
    """
    out = frame_kps.copy()
    xy = out[:, :3]
    mid_hip = (xy[LEFT_HIP] + xy[RIGHT_HIP]) / 2.0
    mid_sh = (xy[LEFT_SHOULDER] + xy[RIGHT_SHOULDER]) / 2.0
    torso = float(np.linalg.norm(mid_sh - mid_hip))
    if torso < 1e-5:
        torso = 1.0
    xy = (xy - mid_hip) / torso
    out[:, :3] = xy
    return out


def normalize_sequence_upright(seq: np.ndarray) -> tuple[np.ndarray, int]:
    """Detect and snap-rotate 90/-90/180-degree sideways screen-recorded sequences upright.

    Uses full-body axis (mid-shoulder minus mid-ankle) so true forward stoop in upright
    side-view walking is preserved while rotated landscape-in-portrait captures are aligned.
    Returns (aligned_seq, snapped_degrees).
    """
    if seq.ndim != 3 or seq.shape[0] < 3:
        return seq, 0

    vis = seq[:, :, 3] if seq.shape[2] >= 4 else np.ones((seq.shape[0], 33), dtype=np.float32)
    valid_mask = np.nanmean(vis, axis=1) > 0.15
    if not np.any(valid_mask):
        return seq, 0

    sub = seq[valid_mask]
    mid_sh = 0.5 * (sub[:, LEFT_SHOULDER, :2] + sub[:, RIGHT_SHOULDER, :2])
    mid_ank = 0.5 * (sub[:, LEFT_ANKLE, :2] + sub[:, RIGHT_ANKLE, :2])
    body_vec = mid_sh - mid_ank
    mx = float(np.nanmedian(body_vec[:, 0]))
    my = float(np.nanmedian(body_vec[:, 1]))

    out = seq.copy()
    # In upright coordinates, head/shoulders are above ankles -> my < 0 and |my| >= |mx|
    if abs(mx) > abs(my) * 1.15:
        x_old = out[:, :, 0].copy()
        y_old = out[:, :, 1].copy()
        if mx > 0:
            # Head points +X -> rotate 90 deg CCW: (x', y') = (y, -x)
            out[:, :, 0] = y_old
            out[:, :, 1] = -x_old
            return out, -90
        else:
            # Head points -X -> rotate 90 deg CW: (x', y') = (-y, x)
            out[:, :, 0] = -y_old
            out[:, :, 1] = x_old
            return out, 90
    elif my > 0.15:
        # Upside down -> rotate 180 deg
        out[:, :, 0] = -out[:, :, 0]
        out[:, :, 1] = -out[:, :, 1]
        return out, 180

    return out, 0


def extract_video_pose_sequence(
    video_path: str | Path,
    landmarker: Any,
    mode: str,
    target_fps: float = 24.0,
) -> tuple[np.ndarray, float, int]:
    """Extract (T, 33, 4) normalized keypoints from a video."""
    import mediapipe as mp

    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 30.0
    stride = max(round(src_fps / target_fps), 1) if target_fps else 1
    actual_fps = src_fps / stride

    frames_kps = []
    frame_idx = 0
    t_ms = 0.0
    dt_ms = 1000.0 / src_fps if src_fps > 0 else 33.3

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if frame_idx % stride == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_arr = np.zeros((33, 4), dtype=np.float32)

            if mode == "tasks":
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect_for_video(mp_image, int(t_ms))
                if res.pose_landmarks and len(res.pose_landmarks) > 0:
                    lms = res.pose_landmarks[0]
                    for idx, lm in enumerate(lms):
                        frame_arr[idx] = [
                            lm.x,
                            lm.y,
                            lm.z,
                            getattr(lm, "visibility", getattr(lm, "presence", 1.0)),
                        ]
                    frame_arr = normalize_keypoints(frame_arr)
            else:
                res = landmarker.process(rgb)
                if res.pose_landmarks:
                    for idx, lm in enumerate(res.pose_landmarks.landmark):
                        frame_arr[idx] = [lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)]
                    frame_arr = normalize_keypoints(frame_arr)

            frames_kps.append(frame_arr)

        frame_idx += 1
        t_ms += dt_ms

    cap.release()

    if not frames_kps:
        seq = np.zeros((0, 33, 4), dtype=np.float32)
    else:
        seq = np.stack(frames_kps, axis=0).astype(np.float32)

    return seq, actual_fps, frame_idx


def _extract_worker(item: tuple[Path, str, str, str, str]) -> dict[str, Any]:
    """Worker to extract pose for a single video."""
    path, cls, state, vid, orig_id = item

    # Check both hierarchical path and flat legacy path
    hier_out_dir = KEYPOINTS_DIR / cls / state
    hier_out_dir.mkdir(parents=True, exist_ok=True)
    npy_hier = hier_out_dir / f"{vid}.npy"
    npy_flat = KEYPOINTS_DIR / cls / f"{vid}.npy"

    if npy_hier.exists():
        return {
            "video_id": vid,
            "original_video_id": orig_id,
            "class": cls,
            "gait_state": state,
            "keypoint_path": str(npy_hier.resolve()),
            "n_frames": 0,
            "fps": 0.0,
            "status": "cached",
        }
    elif npy_flat.exists():
        npy_flat.rename(npy_hier)
        return {
            "video_id": vid,
            "original_video_id": orig_id,
            "class": cls,
            "gait_state": state,
            "keypoint_path": str(npy_hier.resolve()),
            "n_frames": 0,
            "fps": 0.0,
            "status": "cached",
        }

    try:
        landmarker, mode = get_pose_estimator()
        seq, fps, nframes = extract_video_pose_sequence(path, landmarker, mode)
        if hasattr(landmarker, "close"):
            landmarker.close()
        np.save(npy_hier, seq)
        return {
            "video_id": vid,
            "original_video_id": orig_id,
            "class": cls,
            "gait_state": state,
            "keypoint_path": str(npy_hier.resolve()),
            "n_frames": nframes,
            "fps": round(fps, 2),
            "status": "ok",
        }
    except (RuntimeError, ValueError, OSError, cv2.error) as e:
        return {
            "video_id": vid,
            "original_video_id": orig_id,
            "class": cls,
            "gait_state": state,
            "keypoint_path": "",
            "n_frames": 0,
            "fps": 0.0,
            "status": f"error: {e}",
        }


def run_pose_extraction_all(num_workers: int = 4) -> list[dict[str, Any]]:
    """Extract poses incrementally for all augmented videos."""
    KEYPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    videos_to_process = []
    if LINEAGE_MANIFEST_CSV.exists():
        with open(LINEAGE_MANIFEST_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = Path(row["path"])
                if p.exists():
                    videos_to_process.append((
                        p,
                        row["root_class"],
                        row["specific_gait_state"],
                        row["video_id"],
                        row["parent_video_id"],
                    ))
    elif MANIFEST_CSV_PATH.exists():
        with open(MANIFEST_CSV_PATH, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = Path(row["path"])
                if p.exists():
                    state = row.get("subcat", "normal")
                    videos_to_process.append((
                        p,
                        row["class"],
                        state,
                        row["video_id"],
                        row["original_video_id"],
                    ))
    else:
        for p in sorted(AUGMENTED_DIR.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and "keypoints" not in p.parts:
                parts = list(p.parts)
                cls = parts[-3] if len(parts) >= 3 else (parts[-2] if len(parts) >= 2 else "normal")
                state = parts[-2] if len(parts) >= 3 else "normal"
                vid = p.stem
                orig_id = vid.split("_aug")[0]
                videos_to_process.append((p, cls, state, vid, orig_id))

    total = len(videos_to_process)
    print(f"Incremental Pose Extraction: checking {total} videos using {num_workers} parallel workers...")

    manifest_rows = []
    new_extracted = 0
    cached = 0

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_extract_worker, item): item for item in videos_to_process}
        for count, future in enumerate(as_completed(futures), start=1):
            res = future.result()
            manifest_rows.append(res)
            if res.get("status") == "cached":
                cached += 1
            elif res.get("status") == "ok":
                new_extracted += 1
            if count % 100 == 0 or count == total:
                print(f"  Pose extraction progress: [{count}/{total}] (cached: {cached}, new: {new_extracted})...", flush=True)

    fieldnames = ["video_id", "original_video_id", "class", "gait_state", "keypoint_path", "n_frames", "fps", "status"]
    with open(POSE_MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(manifest_rows)

    print(f"\nPose extraction complete: {cached} cached, {new_extracted} newly extracted.")
    print(f"Pose extraction manifest saved to {POSE_MANIFEST_CSV}")
    return manifest_rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract MediaPipe 3D pose keypoints")
    parser.add_argument("--workers", type=int, default=6, help="Parallel pose extraction workers")
    args = parser.parse_args()
    run_pose_extraction_all(num_workers=args.workers)
