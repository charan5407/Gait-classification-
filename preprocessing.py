"""
Preprocessing utilities for sequence-based gait classification.
"""

from __future__ import annotations

import os
import pickle
import random
import warnings
from contextlib import redirect_stderr
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import mediapipe as mp
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

from feature_engineering import LOWER_BODY_INDICES, build_frame_features, normalize_lower_body

warnings.filterwarnings(
    "ignore",
    message="SymbolDatabase.GetPrototype\\(\\) is deprecated",
    category=UserWarning,
)

CANONICAL_CLASSES = ["normal", "limp_left", "limp_right", "drag"]
CLASS_ALIASES: Dict[str, str] = {
    "normal": "normal",
    "limp_left": "limp_left",
    "left_limp": "limp_left",
    "limp_right": "limp_right",
    "right_limp": "limp_right",
    "drag": "drag",
    "dragging": "drag",
}


@dataclass
class PreprocessConfig:
    sequence_length: int = 40
    frame_skip: int = 2
    min_valid_frames: int = 12
    use_legs_only: bool = True
    test_size: float = 0.2
    random_state: int = 42
    augment_noise_std: float = 0.01
    augment_flip_probability: float = 0.3


def get_mediapipe_pose_module():
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
        return mp.solutions.pose
    version = getattr(mp, "__version__", "unknown")
    raise RuntimeError(
        "MediaPipe Pose Solutions API is unavailable. "
        f"Installed version: {version}. Use mediapipe build with solutions.pose."
    )


def _resolve_class_folders(dataset_dir: str) -> Dict[str, str]:
    found: Dict[str, str] = {}
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    for entry in os.listdir(dataset_dir):
        full = os.path.join(dataset_dir, entry)
        if not os.path.isdir(full):
            continue
        key = entry.strip().lower()
        if key in CLASS_ALIASES:
            canonical = CLASS_ALIASES[key]
            if canonical in CANONICAL_CLASSES and canonical not in found:
                found[canonical] = full
    return found


def _extract_frame_features_from_video(video_path: str, frame_skip: int = 2) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    features: List[np.ndarray] = []
    prev_points: np.ndarray | None = None
    mp_pose = get_mediapipe_pose_module()
    with open(os.devnull, "w", encoding="utf-8") as null_stderr:
        with redirect_stderr(null_stderr):
            with mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ) as pose:
                frame_id = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    skip = max(1, frame_skip)
                    if frame_id % skip != 0:
                        frame_id += 1
                        continue
                    frame_id += 1

                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    res = pose.process(rgb)
                    if not res.pose_landmarks:
                        continue
                    lm = res.pose_landmarks.landmark
                    pts = np.array([[lm[i].x, lm[i].y, lm[i].z] for i in LOWER_BODY_INDICES], dtype=np.float32)
                    pts_norm = normalize_lower_body(pts)
                    feats = build_frame_features(pts_norm, prev_points)
                    prev_points = pts_norm
                    features.append(feats)

    cap.release()
    return features


def pad_or_truncate_sequence(sequence: np.ndarray, sequence_length: int) -> np.ndarray:
    length, num_features = sequence.shape
    if length == sequence_length:
        return sequence
    if length > sequence_length:
        idx = np.linspace(0, length - 1, sequence_length).astype(np.int32)
        return sequence[idx]
    padded = np.zeros((sequence_length, num_features), dtype=np.float32)
    padded[:length] = sequence
    return padded


def extract_pose_sequence_from_video(
    video_path: str,
    sequence_length: int = 40,
    frame_skip: int = 2,
    use_legs_only: bool = True,
    min_valid_frames: int = 12,
) -> Optional[np.ndarray]:
    del use_legs_only  # lower-body features are always used in this upgraded pipeline.
    frames = _extract_frame_features_from_video(video_path=video_path, frame_skip=frame_skip)
    if len(frames) < min_valid_frames:
        return None
    return pad_or_truncate_sequence(np.array(frames, dtype=np.float32), sequence_length)


def extract_sequence_windows_from_video(
    video_path: str,
    sequence_length: int = 40,
    frame_skip: int = 2,
    min_valid_frames: int = 12,
    window_stride: int = 6,
) -> Optional[np.ndarray]:
    frames = _extract_frame_features_from_video(video_path=video_path, frame_skip=frame_skip)
    if len(frames) < min_valid_frames:
        return None

    arr = np.array(frames, dtype=np.float32)
    if len(arr) <= sequence_length:
        return np.expand_dims(pad_or_truncate_sequence(arr, sequence_length), axis=0)

    windows = []
    stride = max(1, window_stride)
    for start in range(0, len(arr) - sequence_length + 1, stride):
        windows.append(arr[start : start + sequence_length])
    if not windows:
        windows.append(pad_or_truncate_sequence(arr, sequence_length))
    return np.array(windows, dtype=np.float32)


def _legacy_normalize_landmarks(frame_landmarks: np.ndarray) -> np.ndarray:
    points = frame_landmarks.copy()
    if points.shape[0] >= 25:
        left_hip = points[23]
        right_hip = points[24]
        center = (left_hip + right_hip) / 2.0
    else:
        center = np.mean(points, axis=0)
    points -= center
    scale = np.linalg.norm(points, axis=1).mean()
    if scale < 1e-6:
        scale = 1.0
    points /= scale
    return points


def extract_legacy_sequence_from_video(
    video_path: str,
    sequence_length: int = 30,
    frame_skip: int = 2,
    min_valid_frames: int = 8,
) -> Optional[np.ndarray]:
    """
    Compatibility extractor for older models expecting 99 features
    (33 landmarks * xyz).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    sequence: List[np.ndarray] = []
    mp_pose = get_mediapipe_pose_module()
    with open(os.devnull, "w", encoding="utf-8") as null_stderr:
        with redirect_stderr(null_stderr):
            with mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            ) as pose:
                frame_id = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame_id % max(1, frame_skip) != 0:
                        frame_id += 1
                        continue
                    frame_id += 1
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = pose.process(rgb)
                    if not results.pose_landmarks:
                        continue
                    lm = results.pose_landmarks.landmark
                    pts = np.array([[lm[i].x, lm[i].y, lm[i].z] for i in range(33)], dtype=np.float32)
                    pts = _legacy_normalize_landmarks(pts)
                    sequence.append(pts.flatten())

    cap.release()
    if len(sequence) < min_valid_frames:
        return None
    return pad_or_truncate_sequence(np.array(sequence, dtype=np.float32), sequence_length)


def _augment_sequence(sequence: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    aug = sequence.copy()
    if config.augment_noise_std > 0:
        aug += np.random.normal(0.0, config.augment_noise_std, size=aug.shape).astype(np.float32)
    if random.random() < config.augment_flip_probability:
        # Flip x-like dimensions in the raw coordinates block (every 3rd value in first 18 dims)
        for i in range(0, 18, 3):
            aug[:, i] = -aug[:, i]
    return aug.astype(np.float32)


def build_dataset(dataset_dir: str, config: PreprocessConfig) -> Tuple[np.ndarray, np.ndarray, LabelEncoder]:
    class_folders = _resolve_class_folders(dataset_dir)
    if not class_folders:
        raise ValueError("No valid class folders found in dataset directory.")

    X: List[np.ndarray] = []
    y: List[str] = []
    for class_name, folder in class_folders.items():
        for file_name in os.listdir(folder):
            if not file_name.lower().endswith(".mp4"):
                continue
            video_path = os.path.join(folder, file_name)
            seq = extract_pose_sequence_from_video(
                video_path=video_path,
                sequence_length=config.sequence_length,
                frame_skip=config.frame_skip + random.choice([0, 1]),
                use_legs_only=config.use_legs_only,
                min_valid_frames=config.min_valid_frames,
            )
            if seq is None:
                continue
            X.append(seq)
            y.append(class_name)
            X.append(_augment_sequence(seq, config))
            y.append(class_name)

    if not X:
        raise ValueError("No usable training samples were extracted from dataset videos.")

    X_arr = np.stack(X).astype(np.float32)
    y_arr = np.array(y)

    encoder = LabelEncoder()
    y_int = encoder.fit_transform(y_arr)
    y_onehot = to_categorical(y_int, num_classes=len(encoder.classes_))
    return X_arr, y_onehot, encoder


def split_dataset(
    X: np.ndarray, y_onehot: np.ndarray, config: PreprocessConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y_idx = np.argmax(y_onehot, axis=1)
    return train_test_split(
        X,
        y_onehot,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y_idx,
    )


def save_label_encoder(encoder: LabelEncoder, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(encoder, f)


def load_label_encoder(path: str) -> LabelEncoder:
    with open(path, "rb") as f:
        return pickle.load(f)


def compute_class_weights(y_onehot: np.ndarray) -> Dict[int, float]:
    y_idx = np.argmax(y_onehot, axis=1)
    classes, counts = np.unique(y_idx, return_counts=True)
    total = counts.sum()
    num_classes = len(classes)
    return {int(c): float(total / (num_classes * count)) for c, count in zip(classes, counts)}

