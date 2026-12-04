"""Secondary High-Class Vision Architecture: Keypoint R-CNN (ResNet50-FPN).

Provides an independent convolutional object + 17-keypoint COCO pose architecture
to cross-verify MediaPipe PoseLandmarker on sampled walking keyframes, measure
independent bilateral leg/arm/trunk kinematics, compute pose agreement, and contribute
to dual-architecture abnormality & subtype verification.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torchvision

# COCO 17-keypoint indices
COCO_LEFT_SHOULDER, COCO_RIGHT_SHOULDER = 5, 6
COCO_LEFT_ELBOW, COCO_RIGHT_ELBOW = 7, 8
COCO_LEFT_WRIST, COCO_RIGHT_WRIST = 9, 10
COCO_LEFT_HIP, COCO_RIGHT_HIP = 11, 12
COCO_LEFT_KNEE, COCO_RIGHT_KNEE = 13, 14
COCO_LEFT_ANKLE, COCO_RIGHT_ANKLE = 15, 16

_RCNN_LOCK = threading.Lock()
_RCNN_MODEL: Any = None


def get_keypoint_rcnn():
    """Load singleton Keypoint R-CNN (ResNet50-FPN) model on CPU/GPU."""
    global _RCNN_MODEL
    if _RCNN_MODEL is not None:
        return _RCNN_MODEL
    with _RCNN_LOCK:
        if _RCNN_MODEL is None:
            weights = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
            model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=weights)
            model.eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            _RCNN_MODEL = model
    return _RCNN_MODEL


def _angle_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denom = max(float(np.linalg.norm(ba) * np.linalg.norm(bc)), 1e-6)
    cos = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def _rotate_frame(frame: np.ndarray, snapped_deg: int) -> np.ndarray:
    if snapped_deg == -90:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if snapped_deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if snapped_deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    return frame


def analyze_with_keypoint_rcnn(
    video_path: Path | str,
    mp_features: dict[str, float] | None = None,
    snapped_deg: int = 0,
    num_keyframes: int = 10,
) -> dict[str, Any]:
    """Run Keypoint R-CNN ResNet50-FPN on sampled keyframes and compare with MediaPipe."""
    try:
        model = get_keypoint_rcnn()
    except Exception as err:
        return {
            "available": False,
            "architecture": "Keypoint R-CNN (ResNet50-FPN)",
            "error": str(err),
        }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"available": False, "architecture": "Keypoint R-CNN (ResNet50-FPN)", "error": "Cannot open video"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames < 6:
        # Read sequentially if frame count metadata missing
        all_frames = []
        while True:
            ret, f = cap.read()
            if not ret or f is None:
                break
            all_frames.append(f)
        cap.release()
        if len(all_frames) < 4:
            return {"available": False, "architecture": "Keypoint R-CNN (ResNet50-FPN)", "error": "Too few frames"}
        idxs = np.linspace(0, len(all_frames) - 1, min(num_keyframes, len(all_frames)), dtype=int)
        sampled_frames = [all_frames[i] for i in idxs]
    else:
        idxs = np.linspace(0, max(total_frames - 1, 0), min(num_keyframes, total_frames), dtype=int)
        sampled_frames = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ret, f = cap.read()
            if ret and f is not None:
                sampled_frames.append(f)
        cap.release()

    if not sampled_frames:
        return {"available": False, "architecture": "Keypoint R-CNN (ResNet50-FPN)", "error": "No frames decoded"}

    device = next(model.parameters()).device
    tensors = []
    for f in sampled_frames:
        f_rot = _rotate_frame(f, snapped_deg)
        h, w = f_rot.shape[:2]
        max_dim = 384.0
        if max(h, w) > max_dim:
            sc = max_dim / max(h, w)
            f_rot = cv2.resize(f_rot, (max(int(w * sc), 64), max(int(h * sc), 64)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(f_rot, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(device)
        tensors.append(t)

    outputs = []
    try:
        with torch.no_grad():
            for t in tensors:
                outputs.extend(model([t]))
    except (RuntimeError, MemoryError) as err:
        return {
            "available": False,
            "architecture": "Keypoint R-CNN (ResNet50-FPN)",
            "error": str(err),
        }

    l_knees, r_knees, leans = [], [], []
    l_ank_x, r_ank_x, l_wrist_xy, r_wrist_xy = [], [], [], []
    det_scores = []

    for out in outputs:
        scores = out.get("scores", torch.empty(0)).cpu().numpy()
        boxes = out.get("boxes", torch.empty(0)).cpu().numpy()
        kpts = out.get("keypoints", torch.empty(0)).cpu().numpy()  # (N, 17, 3)

        valid_idx = [i for i, s in enumerate(scores) if s >= 0.55]
        if not valid_idx:
            continue

        # Select primary walking subject (largest box * score)
        best_i = max(
            valid_idx,
            key=lambda i: float(scores[i]) * max(float((boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])), 1.0),
        )
        det_scores.append(float(scores[best_i]))
        kp = kpts[best_i]  # (17, 3) -> x, y, conf

        l_sh, r_sh = kp[COCO_LEFT_SHOULDER, :2], kp[COCO_RIGHT_SHOULDER, :2]
        l_hp, r_hp = kp[COCO_LEFT_HIP, :2], kp[COCO_RIGHT_HIP, :2]
        l_kn, r_kn = kp[COCO_LEFT_KNEE, :2], kp[COCO_RIGHT_KNEE, :2]
        l_ak, r_ak = kp[COCO_LEFT_ANKLE, :2], kp[COCO_RIGHT_ANKLE, :2]
        l_wr, r_wr = kp[COCO_LEFT_WRIST, :2], kp[COCO_RIGHT_WRIST, :2]

        mid_sh = 0.5 * (l_sh + r_sh)
        mid_hp = 0.5 * (l_hp + r_hp)
        torso = float(np.linalg.norm(mid_sh - mid_hp))
        if torso < 12.0:
            continue

        l_knees.append(_angle_2d(l_hp, l_kn, l_ak))
        r_knees.append(_angle_2d(r_hp, r_kn, r_ak))

        tv = mid_sh - mid_hp
        lean_deg = float(np.degrees(np.arctan2(abs(tv[0]), max(-tv[1], 1e-3))))
        leans.append(lean_deg)

        l_ank_x.append(float((l_ak[0] - mid_hp[0]) / torso))
        r_ank_x.append(float((r_ak[0] - mid_hp[0]) / torso))
        l_wrist_xy.append((l_wr - mid_hp) / torso)
        r_wrist_xy.append((r_wr - mid_hp) / torso)

    if len(det_scores) < 2 or not l_knees:
        return {
            "available": False,
            "architecture": "Keypoint R-CNN (ResNet50-FPN)",
            "error": "Insufficient person detections across keyframes",
        }

    rcnn_l_knee_rom = float(np.ptp(l_knees))
    rcnn_r_knee_rom = float(np.ptp(r_knees))
    rcnn_knee_rom = 0.5 * (rcnn_l_knee_rom + rcnn_r_knee_rom)
    rcnn_lean_mean = float(np.mean(leans))
    rcnn_lean_std = float(np.std(leans))

    l_w_arr = np.asarray(l_wrist_xy)
    r_w_arr = np.asarray(r_wrist_xy)
    rcnn_l_arm = float(np.linalg.norm(np.ptp(l_w_arr, axis=0))) if len(l_w_arr) >= 2 else 0.3
    rcnn_r_arm = float(np.linalg.norm(np.ptp(r_w_arr, axis=0))) if len(r_w_arr) >= 2 else 0.3
    rcnn_arm_mean = 0.5 * (rcnn_l_arm + rcnn_r_arm)

    knee_asym = abs(rcnn_l_knee_rom - rcnn_r_knee_rom) / max(rcnn_knee_rom, 15.0) * 100.0
    arm_asym = abs(rcnn_l_arm - rcnn_r_arm) / max(rcnn_arm_mean, 0.1) * 100.0

    # Pose agreement vs MediaPipe
    agreement = 85.0
    if mp_features:
        diffs = []
        mp_lean = mp_features.get("trunk_lean_mean", rcnn_lean_mean)
        diffs.append(min(abs(mp_lean - rcnn_lean_mean) / 35.0, 1.0))
        mp_k = mp_features.get("knee_angle_range", rcnn_knee_rom)
        diffs.append(min(abs(mp_k - rcnn_knee_rom) / 70.0, 1.0))
        agreement = float(np.clip((1.0 - 0.5 * float(np.mean(diffs))) * 100.0, 45.0, 99.0))

    # Independent Keypoint R-CNN abnormality score
    abn_score = 0.16
    if rcnn_lean_mean > 18.0:
        abn_score += min((rcnn_lean_mean - 18.0) / 35.0, 0.35)
    if rcnn_lean_std > 6.5:
        abn_score += min((rcnn_lean_std - 6.5) / 15.0, 0.22)
    if knee_asym > 35.0 and abs(rcnn_l_knee_rom - rcnn_r_knee_rom) >= 14.0:
        abn_score += min((knee_asym - 35.0) / 45.0, 0.28)
    if rcnn_arm_mean < 0.22:
        abn_score += 0.22
    if arm_asym > 35.0:
        abn_score += 0.16
    rcnn_prob_abn = float(np.clip(abn_score, 0.10, 0.96))

    return {
        "available": True,
        "architecture": "Keypoint R-CNN (ResNet50-FPN)",
        "keyframes_evaluated": len(sampled_frames),
        "keyframes_detected": len(det_scores),
        "pose_confidence": round(float(np.mean(det_scores)) * 100.0, 1),
        "pose_agreement_pct": round(agreement, 1),
        "left_knee_rom": round(rcnn_l_knee_rom, 1),
        "right_knee_rom": round(rcnn_r_knee_rom, 1),
        "trunk_lean_mean": round(rcnn_lean_mean, 1),
        "trunk_sway_std": round(rcnn_lean_std, 1),
        "arm_swing_mean": round(rcnn_arm_mean, 3),
        "knee_asymmetry_pct": round(knee_asym, 1),
        "prob_abnormal": round(rcnn_prob_abn * 100.0, 1),
        "prob_normal": round((1.0 - rcnn_prob_abn) * 100.0, 1),
    }
