"""Automated Incremental Augmentation & Provenance Lineage Engine for GaitScreen AI.

Features:
- Incremental sync: Only augments newly added raw videos in `gait dataset/`
- Explicit detection and handling of `just_abnormal` / `jaust abnormal` videos
- Hierarchical storage: `augmented_videos/<class>/<gait_substate>/<original_video_id>_aug<idx>.mp4`
- Exact 50:50 dynamic class balance calculation
- Provenance lineage tracking in `data/dataset_lineage.json` and `data/augmented_lineage_manifest.csv`
- Biomechanically consistent transforms: speed warping, bilateral flip, perspective tilt, zoom/crop, photometric jitter
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from pipeline.config import (
    ALL_GAIT_STATES,
    AUGMENTED_DIR,
    CLASS_ABNORMAL,
    CLASS_NORMAL,
    DATA_DIR,
    KEYPOINTS_DIR,
    LINEAGE_JSON_PATH,
    LINEAGE_MANIFEST_CSV,
    MANIFEST_CSV_PATH,
    RAW_DATA_DIR,
    ROOT_DIR,
    STATE_ATAXIC,
    STATE_DIPLEGIC,
    STATE_DISPLAY_NAMES,
    STATE_DRAG_FRONT,
    STATE_DRAG_SIDE,
    STATE_HEMIPLEGIC,
    STATE_JUST_ABNORMAL,
    STATE_LEFT_LIMP_FRONT,
    STATE_LEFT_LIMP_SIDE,
    STATE_MYOPATHIC,
    STATE_NEUROPATHIC,
    STATE_NORMAL_FRONT,
    STATE_NORMAL_SIDE,
    STATE_PARKINSONIAN,
    STATE_RIGHT_LIMP_FRONT,
    STATE_RIGHT_LIMP_SIDE,
    VIDEO_EXTS,
)


def classify_gait_state_and_camera(path: Path) -> tuple[str, str, str]:
    """Classify video into (root_class, specific_gait_state, camera_angle)."""
    p_str = path.as_posix().lower()

    if "/abnormal_walking_data/" in p_str or p_str.startswith("abnormal_walking_data/"):
        cls = CLASS_ABNORMAL
        if "just_abnormal" in p_str or "jaust" in p_str:
            state = STATE_JUST_ABNORMAL
            view = "side" if "side" in p_str else ("front" if "front" in p_str else "coronal")
        elif "drag" in p_str:
            if "side" in p_str:
                state, view = STATE_DRAG_SIDE, "side"
            else:
                state, view = STATE_DRAG_FRONT, "front"
        elif "left_limp" in p_str or "/ll" in p_str:
            if "side" in p_str:
                state, view = STATE_LEFT_LIMP_SIDE, "side"
            else:
                state, view = STATE_LEFT_LIMP_FRONT, "front"
        elif "right_limp" in p_str or "/rl" in p_str:
            if "side" in p_str:
                state, view = STATE_RIGHT_LIMP_SIDE, "side"
            else:
                state, view = STATE_RIGHT_LIMP_FRONT, "front"
        elif "ataxic" in p_str:
            state, view = STATE_ATAXIC, "coronal"
        elif "diplegic" in p_str:
            state, view = STATE_DIPLEGIC, "coronal"
        elif "hemiplegic" in p_str:
            state, view = STATE_HEMIPLEGIC, "coronal"
        elif "myopathic" in p_str or "waddling" in p_str:
            state, view = STATE_MYOPATHIC, "coronal"
        elif "neuropathic" in p_str or "steppage" in p_str:
            state, view = STATE_NEUROPATHIC, "sagittal"
        elif "parkinsonian" in p_str:
            state, view = STATE_PARKINSONIAN, "sagittal"
        else:
            state, view = "abnormal_other", "unknown"
    else:
        cls = CLASS_NORMAL
        if "front" in p_str:
            state, view = STATE_NORMAL_FRONT, "front"
        else:
            state, view = STATE_NORMAL_SIDE, "side"

    return cls, state, view


def scan_raw_dataset() -> list[dict[str, Any]]:
    """Scan RAW_DATA_DIR and return metadata for all raw videos."""
    videos = []
    for path in sorted(RAW_DATA_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            cls, state, view = classify_gait_state_and_camera(path)
            videos.append(
                {
                    "video_id": path.stem,
                    "path": path,
                    "class": cls,
                    "gait_state": state,
                    "camera_angle": view,
                    "state_label": STATE_DISPLAY_NAMES.get(state, state),
                }
            )
    return videos


def compute_standard_size(width: int, height: int, max_dim: int = 640) -> tuple[int, int]:
    """Compute scaled dimensions maintaining aspect ratio with max dimension."""
    if width <= max_dim and height <= max_dim:
        return (width - (width % 2), height - (height % 2))
    scale = max_dim / max(width, height)
    new_w = round(width * scale)
    new_h = round(height * scale)
    new_w = new_w - (new_w % 2)
    new_h = new_h - (new_h % 2)
    return max(new_w, 2), max(new_h, 2)


def apply_perspective_tilt(frame: np.ndarray, tilt_deg: float) -> np.ndarray:
    """Apply slight perspective camera angle variation (pitch/yaw)."""
    if abs(tilt_deg) < 0.2:
        return frame
    h, w = frame.shape[:2]
    # Perspective shift
    dx = round(w * 0.04 * (tilt_deg / 5.0))
    dy = round(h * 0.02 * (tilt_deg / 5.0))
    src_pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    dst_pts = np.array([[dx, dy], [w - dx, -dy], [w + dx, h - dy], [-dx, h + dy]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(frame, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def apply_photometric_jitter(
    frame: np.ndarray,
    contrast: float,
    brightness: float,
    gamma: float,
) -> np.ndarray:
    """Adjust contrast, brightness, and gamma for lighting variation."""
    out = cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)
    if abs(gamma - 1.0) > 0.02:
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        out = cv2.LUT(out, table)
    return out


def write_video_h264(
    frames: list[np.ndarray],
    out_path: Path,
    fps: float,
    target_size: tuple[int, int],
    crf: int = 25,
) -> bool:
    """Write frames as compact H.264 MP4 via imageio-ffmpeg, with OpenCV fallback."""
    if not frames:
        return False
    w, h = target_size
    tmp_out = out_path.with_suffix(".tmp.mp4")
    try:
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ff,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "bgr24",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            str(tmp_out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        for f in frames:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=120) == 0 and tmp_out.exists() and tmp_out.stat().st_size > 1024:
            if out_path.exists():
                out_path.unlink()
            tmp_out.rename(out_path)
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    if tmp_out.exists():
        tmp_out.unlink(missing_ok=True)

    # Fallback to OpenCV mp4v
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, target_size)
    for f in frames:
        writer.write(f)
    writer.release()
    return out_path.exists() and out_path.stat().st_size > 1024


def generate_single_augmented_video(args: tuple[dict[str, Any], int, Path]) -> dict[str, Any]:
    """Worker function to generate one augmented video and return lineage record."""
    video_info, aug_idx, out_dir = args
    src_path: Path = video_info["path"]
    cls: str = video_info["class"]
    src_id: str = video_info["video_id"]
    state: str = video_info["gait_state"]
    cam_angle: str = video_info["camera_angle"]

    # Unique deterministic seed per video and augmentation index
    seed = (hash(src_id) + aug_idx * 104729) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)

    aug_id = f"{src_id}_aug{aug_idx:02d}"
    # Hierarchical output path: augmented_videos/<class>/<gait_substate>/<aug_id>.mp4
    state_out_dir = out_dir / cls / state
    state_out_dir.mkdir(parents=True, exist_ok=True)
    out_path = state_out_dir / f"{aug_id}.mp4"

    # Kinematic Augmentation Parameters
    # 1. Temporal speed warp: [0.82, 1.18]
    speed = float(rng.uniform(0.82, 1.18)) if aug_idx > 0 else 1.0
    # 2. Horizontal flip: 50% for coronal/symmetric gaits, 0% for unilateral limp (to preserve side)
    can_flip = state not in [STATE_LEFT_LIMP_FRONT, STATE_LEFT_LIMP_SIDE, STATE_RIGHT_LIMP_FRONT, STATE_RIGHT_LIMP_SIDE]
    flip_h = bool(rng.choice([True, False])) if (aug_idx > 0 and can_flip) else False
    # 3. Subtle rotation / camera tilt: [-4.0, 4.0] degrees
    rot_deg = float(rng.uniform(-4.0, 4.0)) if aug_idx > 0 else 0.0
    # 4. Zoom / scale crop: [0.92, 1.08]
    scale_zoom = float(rng.uniform(0.92, 1.08)) if aug_idx > 0 else 1.0
    # 5. Perspective tilt: [-3.5, 3.5]
    persp_tilt = float(rng.uniform(-3.5, 3.5)) if aug_idx > 0 else 0.0
    # 6. Photometric jitter
    contrast = float(rng.uniform(0.88, 1.14)) if aug_idx > 0 else 1.0
    brightness = float(rng.uniform(-16, 16)) if aug_idx > 0 else 0.0
    gamma = float(rng.uniform(0.90, 1.12)) if aug_idx > 0 else 1.0
    # 7. Mild optical blur (simulates smartphone/webcam focus variance)
    apply_blur = bool(aug_idx > 0 and rng.random() < 0.20)

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        return {
            "status": "error",
            "message": f"Could not open {src_path}",
            "aug_id": aug_id,
        }

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 30.0
    target_size = compute_standard_size(src_w, src_h, max_dim=640)

    frames_small = []
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        f_small = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        frames_small.append(f_small)
    cap.release()

    total_frames = len(frames_small)
    if total_frames < 10:
        return {
            "status": "error",
            "message": f"Too few frames ({total_frames}) in {src_path}",
            "aug_id": aug_id,
        }

    # Temporal phase sub-window crop for diversity on longer clips
    start_f = 0
    end_f = total_frames
    if aug_idx > 0 and total_frames >= 80:
        crop_ratio = float(rng.uniform(0.78, 0.96))
        win_len = max(int(total_frames * crop_ratio), 45)
        max_start = total_frames - win_len
        if max_start > 0:
            start_f = int(rng.integers(0, max_start + 1))
            end_f = start_f + win_len

    window_frames = frames_small[start_f:end_f]
    win_len_actual = len(window_frames)

    # Temporal resample
    new_frame_count = max(round(win_len_actual / speed), 10)
    indices = np.clip(
        np.round(np.linspace(0, win_len_actual - 1, new_frame_count)).astype(int),
        0,
        win_len_actual - 1,
    )

    out_frames: list[np.ndarray] = []
    for idx in indices:
        f = window_frames[idx].copy()
        if flip_h:
            f = cv2.flip(f, 1)

        if abs(rot_deg) > 0.1 or abs(scale_zoom - 1.0) > 0.01:
            center = (target_size[0] / 2.0, target_size[1] / 2.0)
            matrix = cv2.getRotationMatrix2D(center, rot_deg, scale_zoom)
            f = cv2.warpAffine(f, matrix, target_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        if abs(persp_tilt) > 0.2:
            f = apply_perspective_tilt(f, persp_tilt)

        if apply_blur:
            f = cv2.GaussianBlur(f, (3, 3), 0.6)

        f_final = apply_photometric_jitter(f, contrast, brightness, gamma)
        out_frames.append(f_final)

    if not write_video_h264(out_frames, out_path, src_fps, target_size, crf=25):
        return {
            "status": "error",
            "message": f"Failed writing {out_path}",
            "aug_id": aug_id,
        }

    # Corresponding keypoint path
    kpt_path = KEYPOINTS_DIR / cls / state / f"{aug_id}.npy"

    aug_params = {
        "speed_warp": round(speed, 3),
        "horizontal_flip": flip_h,
        "rotation_degrees": round(rot_deg, 2),
        "scale_zoom": round(scale_zoom, 3),
        "perspective_tilt": round(persp_tilt, 2),
        "contrast_alpha": round(contrast, 3),
        "brightness_beta": round(brightness, 1),
        "gamma": round(gamma, 3),
        "blur": apply_blur,
    }

    return {
        "status": "ok",
        "video_id": aug_id,
        "parent_video_id": src_id,
        "root_class": cls,
        "specific_gait_state": state,
        "camera_angle": cam_angle,
        "augmentation_parameters": json.dumps(aug_params),
        "keypoint_path": str(kpt_path.relative_to(ROOT_DIR) if kpt_path.is_relative_to(ROOT_DIR) else kpt_path),
        "n_frames": new_frame_count,
        "fps": round(src_fps, 2),
        "width": target_size[0],
        "height": target_size[1],
        "path": str(out_path.resolve()),
        "relative_path": str(out_path.relative_to(ROOT_DIR)),
    }


def migrate_existing_videos_to_hierarchy() -> None:
    """Migrate existing flat augmented_videos/<class>/*.mp4 into hierarchical subdirectories."""
    if not MANIFEST_CSV_PATH.exists():
        return

    print("Checking if existing augmented videos need migration to hierarchical state folders...")
    rows = []
    with open(MANIFEST_CSV_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    raw_videos = {v["video_id"]: v for v in scan_raw_dataset()}
    migrated_count = 0

    for r in rows:
        vid = r["video_id"]
        orig_id = r.get("original_video_id", vid.split("_aug")[0])
        cls = r["class"]
        raw_info = raw_videos.get(orig_id)
        if raw_info:
            state = raw_info["gait_state"]
        else:
            state = r.get("subcat", "normal") if cls == "abnormal" else f"normal_{r.get('view', 'front')}_view"

        # Check where the file currently is
        hier_dir = AUGMENTED_DIR / cls / state
        hier_dir.mkdir(parents=True, exist_ok=True)
        hier_path = hier_dir / f"{vid}.mp4"

        # Old flat path
        old_flat_path = AUGMENTED_DIR / cls / f"{vid}.mp4"

        if old_flat_path.exists() and not hier_path.exists():
            shutil.move(str(old_flat_path), str(hier_path))
            migrated_count += 1

        # Check keypoint file migration as well
        old_kpt = KEYPOINTS_DIR / cls / f"{vid}.npy"
        hier_kpt_dir = KEYPOINTS_DIR / cls / state
        hier_kpt_dir.mkdir(parents=True, exist_ok=True)
        hier_kpt_path = hier_kpt_dir / f"{vid}.npy"
        if old_kpt.exists() and not hier_kpt_path.exists():
            shutil.move(str(old_kpt), str(hier_kpt_path))

    if migrated_count > 0:
        print(f"Successfully organized {migrated_count} augmented videos into hierarchical state folders.")


def load_existing_lineage() -> dict[str, Any]:
    """Load existing dataset lineage if present."""
    if LINEAGE_JSON_PATH.exists():
        try:
            with open(LINEAGE_JSON_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"Warning loading lineage: {e}")
    return {"raw_videos": {}, "augmented_videos": {}}


def save_master_lineage(
    records: list[dict[str, Any]],
    all_raw: list[dict[str, Any]],
) -> None:
    """Save augmented lineage manifest CSV and master lineage JSON."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Save data/augmented_lineage_manifest.csv
    fieldnames = [
        "video_id",
        "parent_video_id",
        "root_class",
        "specific_gait_state",
        "camera_angle",
        "augmentation_parameters",
        "keypoint_path",
        "n_frames",
        "fps",
        "path",
    ]
    with open(LINEAGE_MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved master lineage manifest to {LINEAGE_MANIFEST_CSV}")

    # Also save backwards-compatible augmented_video_manifest.csv with corrected gait_3v paths
    compat_fieldnames = [
        "video_id",
        "original_video_id",
        "class",
        "subcat",
        "view",
        "speed",
        "flip_h",
        "rotation_deg",
        "scale_zoom",
        "contrast",
        "brightness",
        "gamma",
        "n_frames",
        "fps",
        "width",
        "height",
        "path",
    ]
    compat_rows = []
    for r in records:
        params = {}
        try:
            params = json.loads(r.get("augmentation_parameters", "{}"))
        except (json.JSONDecodeError, TypeError):
            params = {}
        compat_rows.append({
            "video_id": r["video_id"],
            "original_video_id": r["parent_video_id"],
            "class": r["root_class"],
            "subcat": r["specific_gait_state"],
            "view": r["camera_angle"],
            "speed": params.get("speed_warp", params.get("speed", 1.0)),
            "flip_h": params.get("horizontal_flip", params.get("flip_h", False)),
            "rotation_deg": params.get("rotation_degrees", params.get("rotation_deg", 0.0)),
            "scale_zoom": params.get("scale_zoom", 1.0),
            "contrast": params.get("contrast_alpha", 1.0),
            "brightness": params.get("brightness_beta", 0.0),
            "gamma": params.get("gamma", 1.0),
            "n_frames": r.get("n_frames", 100),
            "fps": r.get("fps", 30.0),
            "width": r.get("width", 640),
            "height": r.get("height", 360),
            "path": r["path"],
        })

    with open(MANIFEST_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=compat_fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(compat_rows)
    print(f"Updated backwards-compatible manifest to {MANIFEST_CSV_PATH}")

    # 2. Save data/dataset_lineage.json
    lineage_data = {
        "version": "3.0",
        "total_raw_videos": len(all_raw),
        "total_augmented_videos": len(records),
        "classes": {
            CLASS_NORMAL: sum(1 for r in records if r["root_class"] == CLASS_NORMAL),
            CLASS_ABNORMAL: sum(1 for r in records if r["root_class"] == CLASS_ABNORMAL),
        },
        "gait_states": {},
        "raw_parents": {},
        "lineage_records": records,
    }

    # Group by gait state
    for s in ALL_GAIT_STATES:
        matching = [r for r in records if r["specific_gait_state"] == s]
        lineage_data["gait_states"][s] = {
            "display_name": STATE_DISPLAY_NAMES.get(s, s),
            "count": len(matching),
            "video_ids": [r["video_id"] for r in matching],
        }

    # Group by raw parent
    for raw in all_raw:
        pid = raw["video_id"]
        children = [r for r in records if r["parent_video_id"] == pid]
        lineage_data["raw_parents"][pid] = {
            "root_class": raw["class"],
            "gait_state": raw["gait_state"],
            "camera_angle": raw["camera_angle"],
            "raw_path": str(raw["path"].resolve()),
            "augmented_children_count": len(children),
            "augmented_children_ids": [c["video_id"] for c in children],
        }

    with open(LINEAGE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(lineage_data, f, indent=2)
    print(f"Saved comprehensive lineage JSON to {LINEAGE_JSON_PATH}")


def _parse_aug_idx(video_id: str) -> int:
    m = re.search(r"_aug(\d+)$", str(video_id))
    return int(m.group(1)) if m else -1


def allocate_class_augmentations(
    raw_videos: list[dict[str, Any]],
    needed_count: int,
    max_aug_idx_by_parent: dict[str, int],
    existing_count_by_parent: dict[str, int],
) -> list[tuple[dict[str, Any], int, Path]]:
    """Allocate `needed_count` augmentation tasks balanced across sub-states and raw clips."""
    if needed_count <= 0 or not raw_videos:
        return []

    # Count raw videos per gait_state so rare neurological sub-states get boosted representation
    state_counts: dict[str, int] = {}
    for v in raw_videos:
        st = v["gait_state"]
        state_counts[st] = state_counts.get(st, 0) + 1

    # Step 1: Give every un-augmented raw video at least 1 base clip (aug00) first
    tasks: list[tuple[dict[str, Any], int, Path]] = []
    assigned_per_parent: dict[str, int] = {v["video_id"]: 0 for v in raw_videos}

    unprocessed = [v for v in raw_videos if existing_count_by_parent.get(v["video_id"], 0) == 0]
    for v in unprocessed:
        if len(tasks) >= needed_count:
            break
        pid = v["video_id"]
        next_idx = max_aug_idx_by_parent.get(pid, -1) + 1
        tasks.append((v, next_idx, AUGMENTED_DIR))
        max_aug_idx_by_parent[pid] = next_idx
        assigned_per_parent[pid] += 1

    remaining = needed_count - len(tasks)
    if remaining <= 0:
        return tasks

    # Step 2: Weighted round-robin by inverse sqrt(substate_size) and current total per parent
    weights = np.array([1.0 / (state_counts[v["gait_state"]] ** 0.55) for v in raw_videos], dtype=np.float64)
    weights /= np.sum(weights)

    # Ideal total additional shares per video
    raw_targets = weights * remaining
    base_alloc = np.floor(raw_targets).astype(int)
    leftover = remaining - int(np.sum(base_alloc))
    if leftover > 0:
        frac_order = np.argsort(-(raw_targets - base_alloc))
        for idx in frac_order[:leftover]:
            base_alloc[idx] += 1

    for v, n_add in zip(raw_videos, base_alloc):
        pid = v["video_id"]
        for _ in range(int(n_add)):
            next_idx = max_aug_idx_by_parent.get(pid, -1) + 1
            tasks.append((v, next_idx, AUGMENTED_DIR))
            max_aug_idx_by_parent[pid] = next_idx

    return tasks


def run_incremental_augmentation_sync(
    num_workers: int = 8,
    target_total: int | None = None,
    target_normal: int | None = None,
    target_abnormal: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Scan raw videos, ingest new ones, and scale to target balanced video count."""
    print("=" * 65)
    print("  GaitScreen AI: Incremental Augmentation & Lineage Sync")
    print("=" * 65)

    # 1. Migrate any existing flat videos to hierarchical structure first
    migrate_existing_videos_to_hierarchy()

    # 2. Discover all raw videos
    all_raw = scan_raw_dataset()
    raw_by_id = {v["video_id"]: v for v in all_raw}

    raw_norm = [v for v in all_raw if v["class"] == CLASS_NORMAL]
    raw_abn = [v for v in all_raw if v["class"] == CLASS_ABNORMAL]
    print(f"Discovered {len(all_raw)} total raw videos:")
    print(f"  - Normal:   {len(raw_norm)} videos")
    print(f"  - Abnormal: {len(raw_abn)} videos (including 'just_abnormal': {len([v for v in raw_abn if v['gait_state'] == STATE_JUST_ABNORMAL])})")

    # 3. Load existing manifests/lineage and verify files still exist on disk
    existing_records: list[dict[str, Any]] = []
    if LINEAGE_MANIFEST_CSV.exists():
        with open(LINEAGE_MANIFEST_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = Path(row.get("path", ""))
                if p.exists():
                    existing_records.append(row)
    elif MANIFEST_CSV_PATH.exists():
        with open(MANIFEST_CSV_PATH, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                orig_id = row.get("original_video_id") or row.get("parent_video_id") or row["video_id"].split("_aug")[0]
                raw_info = raw_by_id.get(orig_id, {})
                state = raw_info.get("gait_state", row.get("subcat", "normal"))
                cam_angle = raw_info.get("camera_angle", row.get("view", "front"))
                cls = row["class"]
                vid = row["video_id"]
                out_path = AUGMENTED_DIR / cls / state / f"{vid}.mp4"
                if not out_path.exists():
                    out_path = AUGMENTED_DIR / cls / f"{vid}.mp4"
                if not out_path.exists():
                    continue
                kpt_path = KEYPOINTS_DIR / cls / state / f"{vid}.npy"
                if not kpt_path.exists():
                    kpt_path = KEYPOINTS_DIR / cls / f"{vid}.npy"
                existing_records.append({
                    "video_id": vid,
                    "parent_video_id": orig_id,
                    "root_class": cls,
                    "specific_gait_state": state,
                    "camera_angle": cam_angle,
                    "augmentation_parameters": json.dumps({
                        "speed": float(row.get("speed", 1.0)),
                        "flip_h": row.get("flip_h") == "True",
                        "rotation_deg": float(row.get("rotation_deg", 0.0)),
                        "scale_zoom": float(row.get("scale_zoom", 1.0)),
                    }),
                    "keypoint_path": str(kpt_path.relative_to(ROOT_DIR) if kpt_path.exists() and kpt_path.is_relative_to(ROOT_DIR) else kpt_path),
                    "n_frames": int(row.get("n_frames", 100)),
                    "fps": float(row.get("fps", 30.0)),
                    "width": int(row.get("width", 640)),
                    "height": int(row.get("height", 360)),
                    "path": str(out_path.resolve()),
                    "relative_path": str(out_path.relative_to(ROOT_DIR) if out_path.is_relative_to(ROOT_DIR) else out_path),
                })

    max_aug_idx_by_parent: dict[str, int] = {}
    existing_count_by_parent: dict[str, int] = {}
    for r in existing_records:
        pid = r["parent_video_id"]
        existing_count_by_parent[pid] = existing_count_by_parent.get(pid, 0) + 1
        idx = _parse_aug_idx(r["video_id"])
        if idx > max_aug_idx_by_parent.get(pid, -1):
            max_aug_idx_by_parent[pid] = idx

    n_existing_norm = sum(1 for r in existing_records if r["root_class"] == CLASS_NORMAL)
    n_existing_abn = sum(1 for r in existing_records if r["root_class"] == CLASS_ABNORMAL)

    new_norm = [v for v in raw_norm if existing_count_by_parent.get(v["video_id"], 0) == 0]
    new_abn = [v for v in raw_abn if existing_count_by_parent.get(v["video_id"], 0) == 0]

    print("\nIncremental Sync Analysis:")
    print(f"  - Existing augmented videos:    {len(existing_records)} (Normal: {n_existing_norm}, Abnormal: {n_existing_abn})")
    print(f"  - Newly detected Normal raw:    {len(new_norm)}")
    print(f"  - Newly detected Abnormal raw:  {len(new_abn)}")

    # 4. Determine exact per-class target totals
    if target_normal is not None and target_abnormal is not None:
        goal_norm = int(target_normal)
        goal_abn = int(target_abnormal)
    elif target_total is not None:
        goal_norm = int(target_total) // 2
        goal_abn = int(target_total) - goal_norm
    else:
        if not new_norm and not new_abn:
            print("\nAll raw videos are already augmented and up to date! Nothing to add.")
            save_master_lineage(existing_records, all_raw)
            return {
                "status": "up_to_date",
                "total_augmented": len(existing_records),
                "new_generated": 0,
            }
        # Default incremental 50:50 batch sizing
        add_each = max(len(new_norm), len(new_abn), 110)
        goal_norm = max(n_existing_norm, n_existing_abn) + add_each
        goal_abn = goal_norm

    need_norm = max(0, goal_norm - n_existing_norm)
    need_abn = max(0, goal_abn - n_existing_abn)

    if need_norm == 0 and need_abn == 0:
        print(f"\nDataset already meets target ({n_existing_norm} Normal, {n_existing_abn} Abnormal).")
        save_master_lineage(existing_records, all_raw)
        return {
            "status": "up_to_date",
            "total_augmented": len(existing_records),
            "new_generated": 0,
        }

    print("\nDynamic 50:50 Balancing Target:")
    print(f"  - Target Normal:   {goal_norm} (existing {n_existing_norm} + new {need_norm})")
    print(f"  - Target Abnormal: {goal_abn} (existing {n_existing_abn} + new {need_abn})")

    tasks_norm = allocate_class_augmentations(raw_norm, need_norm, max_aug_idx_by_parent, existing_count_by_parent)
    tasks_abn = allocate_class_augmentations(raw_abn, need_abn, max_aug_idx_by_parent, existing_count_by_parent)
    tasks = tasks_norm + tasks_abn

    print(f"\nPrepared {len(tasks)} augmentation tasks ({len(tasks_norm)} N + {len(tasks_abn)} A). Executing with {num_workers} workers...")

    new_results: list[dict[str, Any]] = []
    errors = 0
    min_free_bytes = int(1.0 * 1024**3)  # Keep at least 1.0 GB free on drive

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(generate_single_augmented_video, t): t for t in tasks}
        for count, future in enumerate(as_completed(futures), start=1):
            res = future.result()
            if res.get("status") == "ok":
                new_results.append(res)
            else:
                errors += 1
                if errors <= 20:
                    print(f"  Warning: {res.get('message')}")

            if count % 250 == 0 or count == len(tasks):
                print(f"  Augmentation progress: [{count}/{len(tasks)}] generated ({errors} errors)...", flush=True)
            if count % 1000 == 0:
                save_master_lineage(list(existing_records) + new_results, all_raw)
                free_bytes = shutil.disk_usage(AUGMENTED_DIR).free
                if free_bytes < min_free_bytes:
                    print(f"  Disk safety guard triggered ({free_bytes / 1e9:.2f} GB free). Stopping early and saving checkpoint.")
                    for pending_fut in futures:
                        pending_fut.cancel()
                    break

    combined_records = list(existing_records) + new_results
    final_norm = sum(1 for r in combined_records if r["root_class"] == CLASS_NORMAL)
    final_abn = sum(1 for r in combined_records if r["root_class"] == CLASS_ABNORMAL)

    print("\nIncremental Sync Completed:")
    print(f"  - Newly generated: {len(new_results)} videos ({len([r for r in new_results if r['root_class'] == CLASS_NORMAL])} N + {len([r for r in new_results if r['root_class'] == CLASS_ABNORMAL])} A)")
    print(f"  - Total Dataset:   {len(combined_records)} videos (Normal: {final_norm}, Abnormal: {final_abn})")

    save_master_lineage(combined_records, all_raw)
    return {
        "status": "success",
        "total_augmented": len(combined_records),
        "new_generated": len(new_results),
        "normal_count": final_norm,
        "abnormal_count": final_abn,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Scale and balance GaitScreen AI video dataset")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker threads")
    parser.add_argument("--target-total", type=int, default=None, help="Target total augmented videos (50:50 split)")
    parser.add_argument("--target-normal", type=int, default=None, help="Target normal augmented videos")
    parser.add_argument("--target-abnormal", type=int, default=None, help="Target abnormal augmented videos")
    args = parser.parse_args()
    run_incremental_augmentation_sync(
        num_workers=args.workers,
        target_total=args.target_total,
        target_normal=args.target_normal,
        target_abnormal=args.target_abnormal,
    )
