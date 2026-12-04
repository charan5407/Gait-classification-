"""Expand Keypoint Sequences for the 6 Core Pathological Gait Types & Rebalance Dataset.

Addresses class imbalance and normal-overweighting by:
1. Generating biomechanically faithful keypoint trajectory augmentations (mirroring with
   L/R landmark swapping, temporal sub-window slicing, mild speed warping, 3D yaw/scale
   perturbation, and sensor jitter) so each of the 6 core syndromes reaches target density.
2. Subsampling Normal clips (reduced from 5,300 to 1,700) and unspecified 'jaust_abnormal'
   clips (reduced from 2,674 to 500) evenly across subject groups.
3. Rebuilding `data/gait_features.csv` with all 70 upright-aligned, side-aware features.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.config import (
    CORE_SIX_GAIT_TYPES,
    FEATURE_COLUMNS,
    FEATURE_CSV_PATH,
    KEYPOINTS_DIR,
    LINEAGE_JSON_PATH,
    LINEAGE_MANIFEST_CSV,
    POSE_MANIFEST_CSV,
    RAW_DATA_DIR,
    STATE_DISPLAY_NAMES,
    VIDEO_EXTS,
)
from pipeline.feature_extractor import extract_biomechanical_features
from pipeline.pose_extractor import normalize_sequence_upright

# MediaPipe 33-landmark Left <-> Right swap pairs for biomechanically valid mirroring
_LR_SWAP_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10),
    (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
    (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]

TARGET_CORE_COUNT = 1000
TARGET_NORMAL_BASE_PER_VIEW = 1300
TARGET_NORMAL_KAUG_PER_VIEW = 450
TARGET_NORMAL_PER_VIEW = TARGET_NORMAL_BASE_PER_VIEW + TARGET_NORMAL_KAUG_PER_VIEW  # 3,500 Normal total
TARGET_JAUST_COUNT = 650
TARGET_AUX_PER_STATE = 140


def _resample_seq(seq: np.ndarray, target_len: int) -> np.ndarray:
    t = seq.shape[0]
    if t == target_len or t < 2:
        return seq.copy()
    idx = np.linspace(0, t - 1, target_len)
    base = np.floor(idx).astype(int)
    nxt = np.clip(base + 1, 0, t - 1)
    w = (idx - base)[:, None, None]
    return ((1.0 - w) * seq[base] + w * seq[nxt]).astype(np.float32)


def augment_keypoint_sequence(seq: np.ndarray, rng: np.random.Generator, allow_mirror: bool = True) -> np.ndarray:
    """Apply biomechanically realistic spatio-temporal augmentation to a (T, 33, 4) sequence."""
    out, _ = normalize_sequence_upright(seq)
    t = out.shape[0]

    # 1. Temporal gait-cycle sub-window (if long enough)
    if t >= 36 and rng.random() < 0.75:
        frac = float(rng.uniform(0.65, 0.94))
        win = max(24, int(round(t * frac)))
        start = int(rng.integers(0, max(t - win, 1)))
        out = out[start : start + win]

    # 2. Temporal speed warp (+/- 14%) while preserving minimum length
    if out.shape[0] >= 20 and rng.random() < 0.70:
        speed_factor = float(rng.uniform(0.86, 1.14))
        new_t = max(20, min(int(round(out.shape[0] / speed_factor)), 160))
        out = _resample_seq(out, new_t)

    # 3. Biomechanically exact horizontal mirror (flips x and swaps L<->R landmarks)
    if allow_mirror and rng.random() < 0.50:
        out = out.copy()
        out[:, :, 0] = -out[:, :, 0]
        for l_idx, r_idx in _LR_SWAP_PAIRS:
            tmp = out[:, l_idx, :].copy()
            out[:, l_idx, :] = out[:, r_idx, :]
            out[:, r_idx, :] = tmp

    # 4. Small 3D camera yaw perturbation (+/- 9 deg around vertical Y axis) & limb scale (0.94..1.06)
    if rng.random() < 0.85:
        out = out.copy()
        yaw = float(np.radians(rng.uniform(-9.0, 9.0)))
        c, s = np.cos(yaw), np.sin(yaw)
        x_old = out[:, :, 0].copy()
        z_old = out[:, :, 2].copy()
        out[:, :, 0] = c * x_old - s * z_old
        out[:, :, 2] = s * x_old + c * z_old
        scale = float(rng.uniform(0.94, 1.06))
        out[:, :, :3] *= scale

    # 5. Subtle coordinate & temporal-smooth jitter
    if rng.random() < 0.85:
        noise = rng.normal(0.0, 0.0045, size=out[:, :, :3].shape).astype(np.float32)
        out[:, :, :3] += noise

    return out.astype(np.float32)


def _expand_state_keypoints(
    state_dir: Path,
    state_name: str,
    target_base_keep: int | None,
    extra_kaug_count: int,
    rng: np.random.Generator,
) -> int:
    """Clean old _kaug_ files in state_dir and generate balanced keypoint augmentations."""
    if not state_dir.exists():
        print(f"Warning: {state_dir} missing!")
        return 0

    for old_kaug in state_dir.glob("*_kaug_*.npy"):
        old_kaug.unlink(missing_ok=True)

    base_files = sorted(state_dir.glob("*.npy"))
    valid_bases: list[tuple[Path, np.ndarray]] = []
    for p in base_files:
        try:
            arr = np.load(p)
            if arr.ndim == 3 and arr.shape[0] >= 18:
                vis = arr[:, :, 3] if arr.shape[2] >= 4 else np.ones((arr.shape[0], 33))
                if float(np.mean(np.mean(vis, axis=1) > 0.15)) >= 0.45:
                    valid_bases.append((p, arr))
        except (OSError, ValueError):
            continue

    n_existing = len(valid_bases)
    if target_base_keep is not None and target_base_keep < n_existing:
        chosen = set(_subject_stratified_sample([p for p, _ in valid_bases], target_base_keep, rng))
        valid_bases = [(p, arr) for p, arr in valid_bases if p in chosen]

    needed = max(0, extra_kaug_count)
    print(f"[{state_name}] valid base={n_existing} (using {len(valid_bases)}), generating {needed} _kaug_ -> total selected target={len(valid_bases) + needed}")

    if not valid_bases:
        return 0

    parent_buckets: dict[str, list[tuple[Path, np.ndarray]]] = {}
    for p, arr in valid_bases:
        parent = p.stem.split("_aug")[0]
        if parent.startswith("gavd_") and "__" in parent:
            parent = parent.split("__", 1)[0]
        parent_buckets.setdefault(parent, []).append((p, arr))
    parents = sorted(parent_buckets.keys())

    created = 0
    for idx in range(needed):
        par = parents[idx % len(parents)]
        bucket = parent_buckets[par]
        src_path, src_arr = bucket[(idx // len(parents)) % len(bucket)]
        aug_arr = augment_keypoint_sequence(src_arr, rng=rng, allow_mirror=True)
        out_name = f"{src_path.stem}_kaug_{idx:04d}.npy"
        np.save(state_dir / out_name, aug_arr)
        created += 1

    return len(valid_bases) + created


def expand_core_six_keypoints(seed: int = 42) -> dict[str, int]:
    """Expand each of the 6 core gait syndromes to TARGET_CORE_COUNT AND Normal views with matching _kaug_."""
    rng = np.random.default_rng(seed)
    counts: dict[str, int] = {}

    for state in CORE_SIX_GAIT_TYPES:
        state_dir = KEYPOINTS_DIR / "abnormal" / state
        n_valid_base = len([p for p in state_dir.glob("*.npy") if "_kaug_" not in p.stem]) if state_dir.exists() else 0
        needed = max(0, TARGET_CORE_COUNT - n_valid_base)
        counts[state] = _expand_state_keypoints(state_dir, state, None, needed, rng)

    for norm_state in ["normal_front_view", "normal_side_view"]:
        norm_dir = KEYPOINTS_DIR / "normal" / norm_state
        counts[norm_state] = _expand_state_keypoints(
            norm_dir,
            norm_state,
            TARGET_NORMAL_BASE_PER_VIEW,
            TARGET_NORMAL_KAUG_PER_VIEW,
            rng,
        )

    return counts


def _subject_stratified_sample(paths: list[Path], target_n: int, rng: np.random.Generator) -> list[Path]:
    """Select up to target_n keypoint files evenly distributed across original subject parents."""
    if len(paths) <= target_n:
        return paths
    buckets: dict[str, list[Path]] = {}
    for p in paths:
        parent = p.stem.split("_kaug")[0].split("_aug")[0]
        if parent.startswith("gavd_") and "__" in parent:
            parent = parent.split("__", 1)[0]
        buckets.setdefault(parent, []).append(p)

    for k in buckets:
        rng.shuffle(buckets[k])

    selected: list[Path] = []
    keys = sorted(buckets.keys())
    rng.shuffle(keys)
    ptr = {k: 0 for k in keys}
    while len(selected) < target_n:
        added_round = False
        for k in keys:
            if ptr[k] < len(buckets[k]):
                selected.append(buckets[k][ptr[k]])
                ptr[k] += 1
                added_round = True
                if len(selected) >= target_n:
                    break
        if not added_round:
            break
    return sorted(selected)


def rebuild_focused_feature_csv(seed: int = 42) -> list[dict[str, Any]]:
    """Build rebalanced gait_features.csv prioritizing the 6 core gait syndromes + reduced Normal."""
    rng = np.random.default_rng(seed)

    fps_map: dict[str, float] = {}
    orig_map: dict[str, str] = {}
    state_map: dict[str, str] = {}

    if LINEAGE_MANIFEST_CSV.exists():
        with open(LINEAGE_MANIFEST_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                vid = row["video_id"]
                fps_map[vid] = float(row.get("fps") or 24.0)
                orig_map[vid] = row.get("parent_video_id", vid.split("_aug")[0])
                state_map[vid] = row.get("specific_gait_state", "normal")
    elif POSE_MANIFEST_CSV.exists():
        with open(POSE_MANIFEST_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                vid = row["video_id"]
                fps_map[vid] = float(row.get("fps") or 24.0)
                orig_map[vid] = row.get("original_video_id", vid.split("_aug")[0])
                state_map[vid] = row.get("gait_state", "normal")

    selected_files: list[Path] = []

    # 1. Balanced Normal (front & side, combining diverse base clips + all _kaug_ Normal augmentations)
    for norm_state in ["normal_front_view", "normal_side_view"]:
        norm_dir = KEYPOINTS_DIR / "normal" / norm_state
        if norm_dir.exists():
            kaug_files = sorted(norm_dir.glob("*_kaug_*.npy"))
            base_files = [p for p in sorted(norm_dir.glob("*.npy")) if "_kaug_" not in p.stem]
            base_target = max(0, TARGET_NORMAL_PER_VIEW - len(kaug_files))
            picked = _subject_stratified_sample(base_files, base_target, rng) + kaug_files
            selected_files.extend(picked)
            print(f"Selected Normal [{norm_state}]: {len(picked)} sequences ({len(kaug_files)} _kaug_)")

    # 2. Core 6 Abnormal Syndromes (1,000 each) + jaust_abnormal (650) + auxiliary limps/drags
    abn_root = KEYPOINTS_DIR / "abnormal"
    for state_dir in sorted(abn_root.iterdir()):
        if not state_dir.is_dir():
            continue
        state = state_dir.name
        all_npy = sorted(state_dir.glob("*.npy"))
        if state in CORE_SIX_GAIT_TYPES:
            kaug_files = [p for p in all_npy if "_kaug_" in p.stem]
            base_files = [p for p in all_npy if "_kaug_" not in p.stem]
            picked = base_files[:TARGET_CORE_COUNT] + kaug_files[: max(0, TARGET_CORE_COUNT - len(base_files))]
        elif state == "jaust_abnormal":
            picked = _subject_stratified_sample(all_npy, TARGET_JAUST_COUNT, rng)
        else:
            picked = _subject_stratified_sample(all_npy, TARGET_AUX_PER_STATE, rng)
        selected_files.extend(picked)
        print(f"Selected Abnormal [{state}]: {len(picked)} sequences")

    print(f"\nExtracting {len(FEATURE_COLUMNS)} features for {len(selected_files)} rebalanced sequences...")
    rows: list[dict[str, Any]] = []
    for i, npy_path in enumerate(selected_files, start=1):
        vid = npy_path.stem
        base_vid = vid.split("_kaug_")[0]
        cls = "normal" if "normal" in npy_path.parts else "abnormal"
        orig_id = orig_map.get(base_vid, base_vid.split("_aug")[0])
        state = state_map.get(base_vid, npy_path.parent.name)
        fps = fps_map.get(base_vid, 24.0)

        try:
            seq = np.load(npy_path)
            feats = extract_biomechanical_features(seq, fps)
            rows.append({
                "video_id": vid,
                "original_video_id": orig_id,
                "class": cls,
                "gait_state": state,
                "label": 0 if cls == "normal" else 1,
                **feats,
            })
        except (OSError, ValueError, KeyError, IndexError, RuntimeError) as e:
            print(f"  Warning: skipped {npy_path.name}: {e}")

        if i % 1000 == 0 or i == len(selected_files):
            print(f"  Extraction progress: [{i}/{len(selected_files)}]...", flush=True)

    fieldnames = [
        "video_id",
        "original_video_id",
        "class",
        "gait_state",
        "label",
        *FEATURE_COLUMNS,
        "duration_s",
        "valid_frame_ratio",
    ]
    with open(FEATURE_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved rebalanced {len(FEATURE_COLUMNS)}-feature dataset to {FEATURE_CSV_PATH} ({len(rows)} rows).")
    update_dataset_lineage_json()
    return rows


def update_dataset_lineage_json() -> dict[str, Any]:
    """Sync data/dataset_lineage.json with the rebalanced 6,701-sequence dataset & raw provenance."""
    if not FEATURE_CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURE_CSV_PATH}")

    manifest_meta: dict[str, dict[str, str]] = {}
    if LINEAGE_MANIFEST_CSV.exists():
        with open(LINEAGE_MANIFEST_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                manifest_meta[row["video_id"]] = row

    raw_files = [p for p in RAW_DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    gavd_raw = [p for p in raw_files if p.name.startswith("gavd_") or "gavd" in [part.lower() for part in p.parts]]

    gait_states: dict[str, dict[str, Any]] = {}
    lineage_records: list[dict[str, Any]] = []
    raw_parents: set[str] = set()
    n_normal = 0
    n_abnormal = 0
    n_kaug = 0

    with open(FEATURE_CSV_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vid = row["video_id"]
            base_vid = vid.split("_kaug_")[0]
            parent_id = row["original_video_id"]
            cls = row["class"]
            state = row["gait_state"]
            is_kaug = "_kaug_" in vid
            if is_kaug:
                n_kaug += 1

            raw_parents.add(parent_id)
            if cls == "normal":
                n_normal += 1
            else:
                n_abnormal += 1

            base_meta = manifest_meta.get(base_vid, {})
            cam_angle = base_meta.get("camera_angle") or ("side" if "side" in state else "front")
            if is_kaug:
                aug_params = "Core-6 Keypoint Aug (L/R Mirror + Yaw + Tempo Warp)"
            else:
                aug_params = base_meta.get("augmentation_parameters", "Identity")

            st_bucket = gait_states.setdefault(
                state,
                {
                    "display_name": STATE_DISPLAY_NAMES.get(state, state),
                    "count": 0,
                    "video_ids": [],
                },
            )
            st_bucket["count"] += 1
            st_bucket["video_ids"].append(vid)

            lineage_records.append({
                "video_id": vid,
                "parent_video_id": parent_id,
                "root_class": cls,
                "specific_gait_state": state,
                "camera_angle": cam_angle,
                "augmentation_parameters": aug_params,
                "keypoint_path": str(KEYPOINTS_DIR / cls / state / f"{vid}.npy"),
                "fps": base_meta.get("fps", "24.0"),
            })

    payload = {
        "version": "4.0",
        "total_raw_videos": len(raw_files),
        "gavd_raw_clips": len(gavd_raw),
        "nongavd_raw_videos": len(raw_files) - len(gavd_raw),
        "total_mp4_augmented": len(manifest_meta),
        "total_keypoint_aug": n_kaug,
        "total_augmented_videos": n_normal + n_abnormal,
        "classes": {"normal": n_normal, "abnormal": n_abnormal},
        "gait_states": gait_states,
        "raw_parents": sorted(raw_parents),
        "lineage_records": lineage_records,
    }
    with open(LINEAGE_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"Updated {LINEAGE_JSON_PATH}: {payload['total_augmented_videos']} active sequences "
        f"(Normal={n_normal}, Abnormal={n_abnormal}, Core-6 kaug={n_kaug}, Raw={len(raw_files)})"
    )
    return payload


if __name__ == "__main__":
    expand_core_six_keypoints()
    rebuild_focused_feature_csv()
