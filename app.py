"""FastAPI GaitScreen AI - Gait Analysis Platform.

Features:
- Dual Comparative Video Theater (Synchronized Raw Video & MediaPipe 3D Skeleton tracking with slow-mo)
- Real-Time Live Camera Streaming WebSocket (/ws/live-gait) for desktop webcams and smartphones
- Multi-Model Ensemble Classification (CatBoost, LightGBM, XGBoost, Random Forest, Deep BiLSTM-TCN)
- 33 Biometric Markers with Medical Reference Ranges & Anomaly Flags
- Incremental Auto-Sync & Provenance Lineage Explorer (/api/lineage & /api/sync-dataset)
- Support for newly added 'just_abnormal' (jaust_abnormal) and all clinical sub-types
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import joblib
import numpy as np
import uvicorn
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from pipeline.config import (
    DATA_DIR,
    DEEP_MODEL_PATH,
    FEATURE_COLUMNS,
    LINEAGE_JSON_PATH,
    METRIC_REFERENCE_RANGES,
    MODEL_BUNDLE_PATH,
    PRIMARY_METRIC_KEYS,
    ROOT_DIR,
    STATIC_DIR,
    TEMP_DIR,
    classify_metric_severity,
)
from pipeline.feature_extractor import (
    compute_angle_2d,
    compute_angle_3d,
    extract_windowed_biomechanical_features,
)
from pipeline.live_stream import LiveGaitSession
from pipeline.pose_extractor import (
    LEFT_ANKLE,
    LEFT_FOOT,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_FOOT,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    get_pose_estimator,
    normalize_keypoints,
    normalize_sequence_upright,
)
from pipeline.cv_visual_model import analyze_video_cv_visual
from pipeline.secondary_vision_model import analyze_with_keypoint_rcnn
from pipeline.subtype_classifier import build_clinical_explanation, classify_abnormal_gait
from pipeline.train_classifier import ClinicalEnsembleClassifier

sys.modules.setdefault("__main__", sys.modules[__name__])
setattr(sys.modules["__main__"], "ClinicalEnsembleClassifier", ClinicalEnsembleClassifier)

# Pose skeleton connections for video overlay rendering
POSE_CONNECTIONS = [
    (11, 12),  # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24),  # torso
    (23, 24),  # pelvis / hips
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),  # left leg & foot
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),  # right leg & foot
]

# Preloaded Clinical Benchmark Samples
SAMPLE_VIDEOS = {
    "jaust_abnormal": {
        "id": "jaust_abnormal",
        "title": "Unclassified Pathological Gait",
        "category": "Abnormal",
        "gait_state": "jaust_abnormal",
        "badge_color": "purple",
        "description": "Clinical abnormal walking pattern with notable stride asymmetry and dynamic stability deviations.",
        "path": "gait dataset/abnormal_walking_data/camera_recording/just_abnormal/ab.mp4",
    },
    "normal_front": {
        "id": "normal_front",
        "title": "Healthy Gait (Front Coronal)",
        "category": "Normal",
        "gait_state": "normal_front_view",
        "badge_color": "emerald",
        "description": "Standard symmetrical human walking showing balanced arm swing and equal stride intervals.",
        "path": "gait dataset/normal_walking_data/front_view_n/nw1.mp4",
    },
    "normal_side": {
        "id": "normal_side",
        "title": "Healthy Gait (Side Sagittal)",
        "category": "Normal",
        "gait_state": "normal_side_view",
        "badge_color": "emerald",
        "description": "Natural sagittal walking showcasing normal forward trunk inclination, knee flexion, and push-off.",
        "path": "gait dataset/normal_walking_data/side_view_n/nw11.mp4",
    },
    "foot_drag": {
        "id": "foot_drag",
        "title": "Foot Drag Pathology",
        "category": "Abnormal",
        "gait_state": "drag_front",
        "badge_color": "amber",
        "description": "Dragging foot pathology with reduced ground clearance caused by distal limb weakness.",
        "path": "gait dataset/abnormal_walking_data/camera_recording/drag/drag_front/d10.mp4",
    },
    "left_limp": {
        "id": "left_limp",
        "title": "Left Antalgic Limp",
        "category": "Abnormal",
        "gait_state": "left_limp_front",
        "badge_color": "rose",
        "description": "Asymmetric load-bearing avoidance on the left limb with shortened stance phase.",
        "path": "gait dataset/abnormal_walking_data/camera_recording/left_limp/front_view_ll/ll1.mp4",
    },
    "right_limp": {
        "id": "right_limp",
        "title": "Right Antalgic Limp",
        "category": "Abnormal",
        "gait_state": "right_limp_side",
        "badge_color": "rose",
        "description": "Unilateral antalgic gait with abrupt load release and compensatory trunk lean to the right.",
        "path": "gait dataset/abnormal_walking_data/camera_recording/right_limp/side_view_rl/rl1.mp4",
    },
    "diplegic": {
        "id": "diplegic",
        "title": "Cerebral Diplegic Gait",
        "category": "Abnormal",
        "gait_state": "diplegic_gait",
        "badge_color": "indigo",
        "description": "Bilateral spasticity with excessive knee flexion, adductor tight scissoring, and toe-walking.",
        "path": "gait dataset/abnormal_walking_data/youtube_screen_recoded/Diplegic Gait/Male/Men/Diplegic Gait-1.mp4",
    },
    "ataxic": {
        "id": "ataxic",
        "title": "Cerebellar Ataxic Gait",
        "category": "Abnormal",
        "gait_state": "ataxic_gait",
        "badge_color": "cyan",
        "description": "Wide-based, unsteady, irregular stride interval dispersion (high Poincaré SD1/SD2 ratio).",
        "path": "gait dataset/abnormal_walking_data/youtube_screen_recoded/Ataxic Gait/Male/Men/VID_20260927_202206.mp4",
    },
    "parkinsonian": {
        "id": "parkinsonian",
        "title": "Parkinsonian Shuffling",
        "category": "Abnormal",
        "gait_state": "parkinsonian_shuffling",
        "badge_color": "orange",
        "description": "Stooped trunk posture, marked reduction in arm swing, and short shuffling steps.",
        "path": "gait dataset/abnormal_walking_data/youtube_screen_recoded/Parkinsonian Gait/Male/Men/Parkinsonian Gait-1.mp4",
    },
    "hemiplegic": {
        "id": "hemiplegic",
        "title": "Hemiplegic Circumduction",
        "category": "Abnormal",
        "gait_state": "hemiplegic_gait",
        "badge_color": "red",
        "description": "Unilateral extensor tone forcing the affected leg into a lateral semicircular circumduction swing.",
        "path": "gait dataset/abnormal_walking_data/youtube_screen_recoded/Hemiplegic Gait/Male/Men/Hemiplegic Gait-1.mp4",
    },
    "neuropathic": {
        "id": "neuropathic",
        "title": "Neuropathic Steppage Gait",
        "category": "Abnormal",
        "gait_state": "neuropathic_steppage",
        "badge_color": "teal",
        "description": "Exaggerated hip and knee flexion to lift dropped foot clear of ground during swing phase.",
        "path": "gait dataset/abnormal_walking_data/youtube_screen_recoded/Neuropathic Gait/Male/Men/Neuropathic Gait-1.mp4",
    },
    "myopathic": {
        "id": "myopathic",
        "title": "Myopathic Waddling Gait",
        "category": "Abnormal",
        "gait_state": "myopathic_waddling",
        "badge_color": "fuchsia",
        "description": "Bilateral gluteus medius weakness causing severe pelvic drop and compensatory lateral trunk swaying.",
        "path": "gait dataset/abnormal_walking_data/youtube_screen_recoded/Myopathic Gait/Male/Men/Myopathic Gait-1.mp4",
    },
}

app = FastAPI(
    title="GaitScreen AI",
    description="Gait Analysis & Biometric Telemetry Platform.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets, data, and temp directories
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")
app.mount("/temp", StaticFiles(directory=str(TEMP_DIR)), name="temp")

# Global model state
BUNDLE: dict[str, Any] | None = None
MODEL: Any = None
SCALER: Any = None
FEATURE_COLS: list[str] = []
DEEP_MODEL: Any = None


def transcode_to_web_h264(input_path: Path, output_path: Path | None = None) -> Path:
    """Ensure video is encoded in browser-native H.264 (avc1/yuv420p) with faststart."""
    if output_path is None:
        output_path = TEMP_DIR / f"web_{input_path.stem}_{uuid.uuid4().hex[:6]}.mp4"

    if output_path.exists() and output_path.stat().st_size > 1000:
        return output_path

    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", str(input_path),
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "24",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(output_path),
        ]
        res = subprocess.run(cmd, capture_output=True, check=False, timeout=45)
        if res.returncode == 0 and output_path.exists() and output_path.stat().st_size > 500:
            return output_path
    except (OSError, subprocess.SubprocessError) as e:
        print(f"H.264 transcode note: {e}")

    if not output_path.exists():
        try:
            shutil.copy2(input_path, output_path)
        # pyrefly: ignore[unreachable-except-clause]
        except (OSError, shutil.Error):
            return input_path
    return output_path


def load_model_bundle_into_memory() -> bool:
    """Load or reload trained model bundle and deep temporal model."""
    global BUNDLE, MODEL, SCALER, FEATURE_COLS, DEEP_MODEL
    loaded_tab = False
    if MODEL_BUNDLE_PATH.exists():
        try:
            loaded_b = joblib.load(MODEL_BUNDLE_PATH)
            if isinstance(loaded_b, dict):
                BUNDLE = loaded_b
                MODEL = loaded_b.get("model")
                SCALER = loaded_b.get("scaler")
                FEATURE_COLS = list(loaded_b.get("feature_columns", []))
                print(f"Loaded Gait Classifier bundle ({len(FEATURE_COLS)} features) successfully.")
                loaded_tab = True
        except (OSError, KeyError, ValueError) as e:
            print(f"Error loading model bundle: {e}")

    if DEEP_MODEL_PATH.exists():
        try:
            import torch

            from pipeline.deep_temporal_model import DeepGaitTemporalNet
            device = "cuda" if torch.cuda.is_available() else "cpu"
            net = DeepGaitTemporalNet().to(device)
            net.load_state_dict(torch.load(DEEP_MODEL_PATH, map_location=device, weights_only=True))
            net.eval()
            DEEP_MODEL = net
            print("Loaded Deep Temporal BiLSTM-TCN model successfully.")
        except (OSError, RuntimeError, ValueError) as e:
            print(f"Error loading deep temporal model: {e}")

    return loaded_tab


load_model_bundle_into_memory()


def render_skeleton_overlay(
    video_path: Path,
    output_overlay_path: Path,
    landmarker: Any,
    mode: str,
) -> tuple[np.ndarray, float, list[Any], list[dict[str, float]]]:
    """Process video, extract 3D landmarks timeline, joint angles, and render synchronized overlay."""
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    # Standard scale (640 max dim)
    scale = 640.0 / max(src_w, src_h)
    w_round = round(src_w * scale)
    h_round = round(src_h * scale)
    out_w = w_round - (w_round % 2)
    out_h = h_round - (h_round % 2)

    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_overlay_path), fourcc, src_fps, (out_w, out_h))

    frames_kps = []
    landmarks_timeline = []
    angles_timeline = []
    left_ankle_trail = []
    right_ankle_trail = []
    frame_idx = 0
    t_ms = 0.0
    dt_ms = 1000.0 / src_fps if src_fps > 0 else 33.3

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        frame_arr = np.zeros((33, 4), dtype=np.float32)
        raw_landmarks = None

        if mode == "tasks":
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_image, int(t_ms))
            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                raw_landmarks = res.pose_landmarks[0]
                for idx, lm in enumerate(raw_landmarks):
                    frame_arr[idx] = [
                        lm.x,
                        lm.y,
                        lm.z,
                        getattr(lm, "visibility", getattr(lm, "presence", 1.0)),
                    ]
        else:
            res = landmarker.process(rgb)
            if res.pose_landmarks:
                raw_landmarks = res.pose_landmarks.landmark
                for idx, lm in enumerate(raw_landmarks):
                    frame_arr[idx] = [lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)]

        if raw_landmarks is not None:
            norm_kps = normalize_keypoints(frame_arr)
            frames_kps.append(norm_kps)

            landmarks_timeline.append([
                [
                    round(float(lm.x), 4),
                    round(float(lm.y), 4),
                    round(float(lm.z), 4),
                    round(float(getattr(lm, "visibility", 1.0)), 2),
                ]
                for lm in raw_landmarks
            ])

            kps_xyz = frame_arr[:, :3]
            l_knee_deg = float(
                0.65 * compute_angle_2d(
                    kps_xyz[LEFT_HIP:LEFT_HIP + 1],
                    kps_xyz[LEFT_KNEE:LEFT_KNEE + 1],
                    kps_xyz[LEFT_ANKLE:LEFT_ANKLE + 1],
                )[0]
                + 0.35 * compute_angle_3d(
                    kps_xyz[LEFT_HIP:LEFT_HIP + 1],
                    kps_xyz[LEFT_KNEE:LEFT_KNEE + 1],
                    kps_xyz[LEFT_ANKLE:LEFT_ANKLE + 1],
                )[0]
            )
            r_knee_deg = float(
                0.65 * compute_angle_2d(
                    kps_xyz[RIGHT_HIP:RIGHT_HIP + 1],
                    kps_xyz[RIGHT_KNEE:RIGHT_KNEE + 1],
                    kps_xyz[RIGHT_ANKLE:RIGHT_ANKLE + 1],
                )[0]
                + 0.35 * compute_angle_3d(
                    kps_xyz[RIGHT_HIP:RIGHT_HIP + 1],
                    kps_xyz[RIGHT_KNEE:RIGHT_KNEE + 1],
                    kps_xyz[RIGHT_ANKLE:RIGHT_ANKLE + 1],
                )[0]
            )

            mid_hip = (kps_xyz[LEFT_HIP] + kps_xyz[RIGHT_HIP]) / 2.0
            mid_sh = (kps_xyz[LEFT_SHOULDER] + kps_xyz[RIGHT_SHOULDER]) / 2.0
            torso_vec = mid_sh - mid_hip
            t_lean_deg = float(
                np.degrees(
                    np.arctan2(
                        np.hypot(torso_vec[0], 0.30 * torso_vec[2]),
                        max(float(-torso_vec[1]), 1e-4),
                    )
                )
            )

            angles_timeline.append({
                "left_knee": round(l_knee_deg, 1),
                "right_knee": round(r_knee_deg, 1),
                "trunk_lean": round(t_lean_deg, 1),
            })
        else:
            frames_kps.append(frame_arr)
            landmarks_timeline.append(None)
            angles_timeline.append({
                "left_knee": 0.0,
                "right_knee": 0.0,
                "trunk_lean": 0.0,
            })

        # Draw industry-grade holographic Computer Vision skeleton + reticles + ankle trails
        overlay = frame_resized.copy()
        if raw_landmarks is not None:
            pts_px = [
                (
                    int(np.clip(lm.x * out_w, 0, out_w - 1)),
                    int(np.clip(lm.y * out_h, 0, out_h - 1)),
                )
                for lm in raw_landmarks
            ]
            vis_xs = [pts_px[i][0] for i, lm in enumerate(raw_landmarks) if getattr(lm, "visibility", 1.0) > 0.2]
            vis_ys = [pts_px[i][1] for i, lm in enumerate(raw_landmarks) if getattr(lm, "visibility", 1.0) > 0.2]
            if len(vis_xs) >= 4:
                bx1 = max(4, min(vis_xs) - 16)
                by1 = max(4, min(vis_ys) - 16)
                bx2 = min(out_w - 5, max(vis_xs) + 16)
                by2 = min(out_h - 5, max(vis_ys) + 14)
                cl = max(10, int(min(bx2 - bx1, by2 - by1) * 0.16))
                rc = (255, 220, 40)
                for (cx, cy, dx, dy) in [
                    (bx1, by1, 1, 1),
                    (bx2, by1, -1, 1),
                    (bx1, by2, 1, -1),
                    (bx2, by2, -1, -1),
                ]:
                    cv2.line(overlay, (cx, cy), (cx + dx * cl, cy), rc, 2, cv2.LINE_AA)
                    cv2.line(overlay, (cx, cy), (cx, cy + dy * cl), rc, 2, cv2.LINE_AA)

            # Update & render 14-frame ankle trajectory comet trails
            left_ankle_trail.append(pts_px[LEFT_ANKLE])
            right_ankle_trail.append(pts_px[RIGHT_ANKLE])
            if len(left_ankle_trail) > 14:
                left_ankle_trail.pop(0)
            if len(right_ankle_trail) > 14:
                right_ankle_trail.pop(0)
            for idx_t in range(1, len(left_ankle_trail)):
                alpha = idx_t / len(left_ankle_trail)
                cv2.line(overlay, left_ankle_trail[idx_t - 1], left_ankle_trail[idx_t], (int(240 * alpha), int(210 * alpha), 40), max(1, int(2 * alpha)), cv2.LINE_AA)
            for idx_t in range(1, len(right_ankle_trail)):
                alpha = idx_t / len(right_ankle_trail)
                cv2.line(overlay, right_ankle_trail[idx_t - 1], right_ankle_trail[idx_t], (40, int(155 * alpha), int(255 * alpha)), max(1, int(2 * alpha)), cv2.LINE_AA)

            left_side = {11, 13, 15, 23, 25, 27, 29, 31}
            right_side = {12, 14, 16, 24, 26, 28, 30, 32}
            for a, b in POSE_CONNECTIONS:
                pt_a = pts_px[a]
                pt_b = pts_px[b]
                if a in left_side and b in left_side:
                    glow_c, core_c = (130, 95, 10), (255, 220, 45)
                elif a in right_side and b in right_side:
                    glow_c, core_c = (15, 70, 140), (65, 175, 255)
                else:
                    glow_c, core_c = (80, 110, 25), (210, 245, 95)
                cv2.line(overlay, pt_a, pt_b, glow_c, 5, cv2.LINE_AA)
                cv2.line(overlay, pt_a, pt_b, core_c, 2, cv2.LINE_AA)

            # Draw joints with pulsing rings on key kinematic landmarks
            for idx, pt in enumerate(pts_px):
                if idx in [LEFT_ANKLE, RIGHT_ANKLE, LEFT_FOOT, RIGHT_FOOT]:
                    cv2.circle(overlay, pt, 5, (60, 170, 255) if idx in right_side else (255, 220, 45), -1, cv2.LINE_AA)
                    cv2.circle(overlay, pt, 9, (180, 240, 255), 1, cv2.LINE_AA)
                elif idx in [LEFT_KNEE, RIGHT_KNEE]:
                    cv2.circle(overlay, pt, 5, (255, 210, 40), -1, cv2.LINE_AA)
                    cv2.circle(overlay, pt, 8, (255, 235, 140), 1, cv2.LINE_AA)
                elif idx in [LEFT_HIP, RIGHT_HIP]:
                    cv2.circle(overlay, pt, 5, (220, 110, 255), -1, cv2.LINE_AA)
                elif idx in [LEFT_SHOULDER, RIGHT_SHOULDER, 0]:
                    cv2.circle(overlay, pt, 4, (200, 245, 255), -1, cv2.LINE_AA)

            k_ang = angles_timeline[-1]["left_knee"]
            r_ang = angles_timeline[-1]["right_knee"]
            t_ang = angles_timeline[-1]["trunk_lean"]
            cv2.putText(
                overlay,
                f"L:{k_ang:.0f}",
                (pts_px[LEFT_KNEE][0] + 10, pts_px[LEFT_KNEE][1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 230, 80),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                overlay,
                f"R:{r_ang:.0f}",
                (pts_px[RIGHT_KNEE][0] + 10, pts_px[RIGHT_KNEE][1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (90, 185, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(overlay, (8, 8), (245, 34), (16, 12, 8), -1)
            cv2.rectangle(overlay, (8, 8), (245, 34), (255, 200, 50), 1)
            cv2.putText(
                overlay,
                f"CV TRACKING | L:{k_ang:.0f} R:{r_ang:.0f} T:{t_ang:.0f}",
                (14, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (240, 248, 255),
                1,
                cv2.LINE_AA,
            )

        writer.write(overlay)
        frame_idx += 1
        t_ms += dt_ms

    cap.release()
    writer.release()

    temp_raw = output_overlay_path.with_suffix(".raw.mp4")
    try:
        if output_overlay_path.exists():
            shutil.move(output_overlay_path, temp_raw)
            transcode_to_web_h264(temp_raw, output_overlay_path)
            if temp_raw.exists():
                temp_raw.unlink(missing_ok=True)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"Overlay web transcode note: {e}")

    seq = np.stack(frames_kps, axis=0) if frames_kps else np.zeros((0, 33, 4), dtype=np.float32)
    return seq, src_fps, landmarks_timeline, angles_timeline


def compute_radar_chart_payload(feats: dict[str, float]) -> dict[str, Any]:
    """Compute 0-100 normalized indices for the Radar comparison chart against normal baseline."""
    targets = {
        "Cadence Rhythm": max(0.0, 100.0 - abs(feats.get("cadence_spm", 100.0) - 105.0) * 1.1),
        "Knee Excursion": min(100.0, (feats.get("knee_angle_range", 60.0) / 70.0) * 90.0),
        "Bilateral Symmetry": max(0.0, 100.0 - feats.get("symmetry_index", 5.0) * 3.5),
        "Trunk Stability": max(0.0, 100.0 - feats.get("trunk_lateral_sway", 3.0) * 9.0),
        "Arm Swing": min(100.0, feats.get("arm_swing_mean", 0.5) * 135.0),
        "Stride Regularity": max(0.0, 100.0 - feats.get("stride_time_cv", 6.0) * 3.2),
    }

    labels = list(targets.keys())
    patient_vals = [round(float(np.clip(targets[label], 10.0, 100.0)), 1) for label in labels]
    normal_baseline = [88, 85, 92, 90, 82, 90]

    return {
        "labels": labels,
        "patient": patient_vals,
        "healthy_baseline": normal_baseline,
    }


def analyze_video_file(video_path: Path) -> dict[str, Any]:
    """Execute dual-architecture clinical pipeline: MediaPipe + GBDT + Deep Transformer + Keypoint R-CNN."""
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found")

    overlay_id = f"overlay_{uuid.uuid4().hex[:8]}.mp4"
    overlay_path = TEMP_DIR / overlay_id

    landmarker, mode = get_pose_estimator()
    try:
        seq, fps, landmarks_timeline, angles_timeline = render_skeleton_overlay(
            video_path, overlay_path, landmarker, mode
        )
    finally:
        if hasattr(landmarker, "close"):
            try:
                landmarker.close()
            except (AttributeError, RuntimeError):
                pass

    if seq.shape[0] < 10:
        raise HTTPException(
            status_code=400,
            detail=f"Subject could not be tracked consistently ({seq.shape[0]} valid frames). Please ensure the full body is visible in the frame.",
        )

    seq_aligned, snapped_deg = normalize_sequence_upright(seq)
    if snapped_deg != 0 and len(angles_timeline) == seq_aligned.shape[0]:
        for idx, ang_row in enumerate(angles_timeline):
            if idx < len(landmarks_timeline) and landmarks_timeline[idx] is not None:
                mid_hip = (seq_aligned[idx, LEFT_HIP, :3] + seq_aligned[idx, RIGHT_HIP, :3]) / 2.0
                mid_sh = (seq_aligned[idx, LEFT_SHOULDER, :3] + seq_aligned[idx, RIGHT_SHOULDER, :3]) / 2.0
                torso_vec = mid_sh - mid_hip
                t_lean_upright = float(
                    np.degrees(
                        np.arctan2(
                            np.hypot(torso_vec[0], 0.30 * torso_vec[2]),
                            max(float(-torso_vec[1]), 1e-4),
                        )
                    )
                )
                ang_row["trunk_lean"] = round(t_lean_upright, 1)

    feats, window_feats_list, temporal_meta = extract_windowed_biomechanical_features(seq_aligned, fps)
    total_dur_s = float(seq.shape[0] / max(float(fps), 1.0))

    if MODEL is None or SCALER is None:
        load_model_bundle_into_memory()

    rcnn_info = analyze_with_keypoint_rcnn(video_path, feats, snapped_deg=snapped_deg)
    cv_info = analyze_video_cv_visual(video_path, snapped_deg=snapped_deg, duration_s=total_dur_s)
    deep_subtype_probs: dict[str, float] | None = None

    if MODEL is not None and SCALER is not None:
        cols = FEATURE_COLS if FEATURE_COLS else FEATURE_COLUMNS
        vec = np.array([[feats.get(c, 0.0) for c in cols]], dtype=np.float32)
        scaled = SCALER.transform(vec)
        prob_tab = MODEL.predict_proba(scaled)[0]

        if len(window_feats_list) > 1:
            win_vecs = np.array([[wf.get(c, 0.0) for c in cols] for wf in window_feats_list], dtype=np.float32)
            win_probs = MODEL.predict_proba(SCALER.transform(win_vecs))
            prob_tab_win = np.mean(win_probs, axis=0)
            prob_tab = 0.55 * prob_tab + 0.45 * prob_tab_win
            prob_tab = prob_tab / max(float(np.sum(prob_tab)), 1e-8)

        p_deep = prob_tab
        if DEEP_MODEL is not None and seq.shape[0] >= 10:
            from pipeline.deep_temporal_model import predict_sequence_windowed

            try:
                active_bounds = (
                    int(temporal_meta.get("active_start_frame", 0)),
                    int(temporal_meta.get("active_end_frame", seq.shape[0])),
                )
                _, _, p_deep, deep_subtype_probs, _ = predict_sequence_windowed(
                    DEEP_MODEL, seq, fps=fps, active_bounds=active_bounds
                )
            except (RuntimeError, ValueError):
                p_deep = prob_tab

        if rcnn_info.get("available"):
            p_rcnn = np.array([rcnn_info["prob_normal"] / 100.0, rcnn_info["prob_abnormal"] / 100.0])
            prob_arch2 = 0.78 * p_deep + 0.22 * p_rcnn
        else:
            prob_arch2 = p_deep

        if cv_info.get("available"):
            p_cv = np.array([cv_info["prob_normal"] / 100.0, cv_info["prob_abnormal"] / 100.0])
            prob = 0.46 * prob_tab + 0.44 * prob_arch2 + 0.10 * p_cv
        else:
            prob = 0.50 * prob_tab + 0.50 * prob_arch2

        # Clinical Diagnostic Anomaly Flags calibrated for upright-aligned side-aware features
        flags = []
        if feats.get("symmetry_index", 0.0) > 16.0:
            flags.append({
                "level": "danger" if feats["symmetry_index"] > 24.0 else "warning",
                "title": "Left-Right Leg Swing Asymmetry",
                "desc": f"{feats['symmetry_index']:.1f}% Symmetry Index (normal <16.0%). Indicates unilateral limp, foot drag, or hemiparesis.",
            })
        if feats.get("stride_time_cv", 0.0) > 30.0:
            flags.append({
                "level": "danger" if feats["stride_time_cv"] > 40.0 else "warning",
                "title": "Irregular / Ataxic Stride Timing",
                "desc": f"{feats['stride_time_cv']:.1f}% stride timing CV (normal <30.0%). Indicates inconsistent step rhythm or balance instability.",
            })
        if feats.get("trunk_forward_lean", 0.0) > 18.0:
            flags.append({
                "level": "danger" if feats["trunk_forward_lean"] > 26.0 else "warning",
                "title": "Forward Trunk Stoop",
                "desc": f"{feats['trunk_forward_lean']:.1f}° forward trunk inclination (normal <18°). Characteristic of stooped parkinsonian or diplegic posture.",
            })
        if feats.get("trunk_lateral_sway", 0.0) > 8.5:
            flags.append({
                "level": "danger" if feats["trunk_lateral_sway"] > 13.0 else "warning",
                "title": "Excessive Lateral Trunk Sway",
                "desc": f"±{feats['trunk_lateral_sway']:.1f}° lateral trunk oscillation (normal <8.5°). Suggests waddling compensation or ataxic balance drift.",
            })
        if feats.get("arm_swing_mean", 1.0) < 0.35:
            flags.append({
                "level": "danger" if feats["arm_swing_mean"] < 0.25 else "warning",
                "title": "Reduced Bilateral Arm Swing (Hypokinesia)",
                "desc": f"{feats['arm_swing_mean']:.2f} norm arm swing (normal 0.35–1.30). Key hallmark of parkinsonian bradykinesia and axial rigidity.",
            })
        if feats.get("arm_swing_asymmetry", 0.0) > 28.0:
            flags.append({
                "level": "warning",
                "title": "Asymmetric Arm Swing",
                "desc": f"{feats['arm_swing_asymmetry']:.1f}% L/R arm swing difference (normal <28%). Seen in unilateral hemiparesis or early parkinsonism.",
            })
        if feats.get("foot_clearance_mean", 1.0) < 0.22:
            flags.append({
                "level": "danger" if feats["foot_clearance_mean"] < 0.14 else "warning",
                "title": "Low Foot Ground Clearance (Shuffling / Drag)",
                "desc": f"{feats['foot_clearance_mean']:.2f} norm vertical clearance (normal ≥0.22). Indicates shuffling steps or toe drag.",
            })
        if feats.get("knee_angle_range", 60.0) < 24.0:
            flags.append({
                "level": "warning",
                "title": "Restricted Knee Flexion Range",
                "desc": f"{feats['knee_angle_range']:.1f}° excursion (normal 24–85°). Characteristic of stiff-legged, shuffling, or spastic gait.",
            })
        if feats.get("ankle_angle_range", 40.0) < 22.0:
            flags.append({
                "level": "warning",
                "title": "Restricted Ankle Excursion",
                "desc": f"{feats['ankle_angle_range']:.1f}° ankle ROM (normal 22–75°). Indicates foot drop or reduced push-off.",
            })
        if feats.get("stride_length", 0.5) < 0.32:
            flags.append({
                "level": "warning",
                "title": "Shortened Stride Excursion",
                "desc": f"{feats['stride_length']:.2f} norm stride length (normal 0.32–1.00). Characteristic of shuffling steps.",
            })

        pred_idx = int(np.argmax(prob))
        pred_label = "NORMAL" if pred_idx == 0 else "ABNORMAL"
        confidence = float(prob[pred_idx])
        p_norm = float(prob[0])
        p_abn = float(prob[1])

        n_danger = sum(1 for f in flags if f.get("level") == "danger")
        n_total = len(flags)
        if p_abn >= 0.38 and (n_danger >= 1 or n_total >= 3):
            pred_label = "ABNORMAL"
            p_abn = max(p_abn, 0.80 + min(n_danger * 0.04 + n_total * 0.015, 0.16))
            p_norm = 1.0 - p_abn
            confidence = p_abn
    else:
        flags = []
        pred_label = "EVALUATING"
        confidence = 0.85
        p_norm = 0.5
        p_abn = 0.5
        prob_tab = np.array([0.5, 0.5])
        prob_arch2 = np.array([0.5, 0.5])

    # Multi-class Gait Defect Sub-type Classification (matches trained types OR declares unspecified non-cataloged abnormality)
    if pred_label == "ABNORMAL":
        defect_info = classify_abnormal_gait(
            feats,
            deep_subtype_probs=deep_subtype_probs,
            rcnn_info=rcnn_info,
            cv_info=cv_info,
        )
    else:
        defect_info = {
            "defect_key": "normal",
            "defect_name": "Healthy Normal",
            "defect_title": "Healthy Physiological Gait",
            "defect_description": "Normal symmetrical walking pattern showing balanced arm swing, stable trunk posture, and equal stride intervals.",
            "pathophysiology": "Intact neuromuscular motor control with balanced reciprocal coordination, symmetrical ground reaction forces, and upright posture.",
            "kinematic_hallmarks": "Symmetry index <14%, stride rhythm CV <12%, balanced arm swing, and normal knee flexion ROM (42–115°).",
            "clinical_assessment": "Physiological gait parameters within normative limits. No acute signs of neuromuscular deficit.",
            "rehabilitation_guidance": "Continue routine physical activity and ergonomic biomechanical maintenance.",
            "is_specific": True,
            "confidence": round(confidence * 100, 1),
            "confidence_tier": "High Confidence Match",
            "has_dual_similarity": False,
            "similar_subtypes": [],
            "subtype_probabilities": {},
            "top_subtypes": [],
        }

    # Side-specific laterality, normal-vs-patient differences, and abnormality justification
    explanation = build_clinical_explanation(
        feats,
        defect_info,
        is_abnormal=(pred_label == "ABNORMAL"),
        rcnn_info=rcnn_info,
    )

    # Model Comparison Payload (Tri-Modal: MediaPipe+GBDT, DeepNet+R-CNN, CV OpticalFlow+ResNet18)
    arch1_abn = float(prob_tab[1]) >= 0.5
    arch2_abn = float(prob_arch2[1]) >= 0.5
    arch3_abn = (cv_info.get("prob_abnormal", 50.0) >= 50.0) if cv_info.get("available") else arch1_abn
    model_comparison = {
        "arch1": {
            "name": "MediaPipe Pose Full + GBDT Ensemble",
            "detail": "33 3D Landmarks -> CatBoost, LightGBM, XGBoost & RF",
            "prediction": "ABNORMAL" if arch1_abn else "NORMAL",
            "prob_normal": round(float(prob_tab[0]) * 100, 1),
            "prob_abnormal": round(float(prob_tab[1]) * 100, 1),
            "top_subtype": defect_info.get("arch1_subtype"),
        },
        "arch2": {
            "name": "Deep Spatio-Temporal Transformer + Keypoint R-CNN",
            "detail": "TCN-BiLSTM-Transformer + ResNet50-FPN Keyframe Pose Cross-Check",
            "prediction": "ABNORMAL" if arch2_abn else "NORMAL",
            "prob_normal": round(float(prob_arch2[0]) * 100, 1),
            "prob_abnormal": round(float(prob_arch2[1]) * 100, 1),
            "top_subtype": defect_info.get("arch2_subtype"),
            "rcnn_verification": rcnn_info,
        },
        "arch3": {
            "name": "Computer Vision Optical Flow + GEI + ResNet-18",
            "detail": "Direct Pixel Motion, Silhouette Gait Energy & ResNet-18 Appearance",
            "available": bool(cv_info.get("available")),
            "prediction": cv_info.get("prediction", "UNAVAILABLE"),
            "prob_normal": cv_info.get("prob_normal", 0.0),
            "prob_abnormal": cv_info.get("prob_abnormal", 0.0),
            "top_subtype": defect_info.get("arch3_subtype"),
            "visual_metrics": cv_info.get("visual_metrics", {}),
            "composite_preview_b64": cv_info.get("composite_preview_b64"),
        },
        "fused": {
            "name": "Combined Tri-Modal Verdict",
            "prediction": pred_label,
            "confidence": round(confidence * 100, 1),
            "prob_normal": round(p_norm * 100, 1),
            "prob_abnormal": round(p_abn * 100, 1),
            "agreement": (arch1_abn == arch2_abn) and (arch1_abn == arch3_abn),
        },
    }

    # Prepare focused primary metrics + full technical metrics
    metrics_list = []
    primary_metrics = []
    for k, ref in METRIC_REFERENCE_RANGES.items():
        if k not in feats:
            continue
        v = feats[k]
        severity = classify_metric_severity(v, ref["min"], ref["max"])
        deviation = 0.0
        if v < ref["min"]:
            deviation = round(v - ref["min"], 2)
        elif v > ref["max"]:
            deviation = round(v - ref["max"], 2)

        item = {
            "key": k,
            "label": ref["label"],
            "value": v,
            "unit": ref["unit"],
            "ref_min": ref["min"],
            "ref_max": ref["max"],
            "status": severity,
            "deviation": deviation,
            "primary": bool(ref.get("primary", False)),
        }
        metrics_list.append(item)
        if k in PRIMARY_METRIC_KEYS:
            primary_metrics.append(item)

    radar_payload = compute_radar_chart_payload(feats)

    return {
        "status": "success",
        "prediction": pred_label,
        "confidence": round(confidence * 100, 1),
        "prob_normal": round(p_norm * 100, 1),
        "prob_abnormal": round(p_abn * 100, 1),
        "defect_info": defect_info,
        "model_comparison": model_comparison,
        "laterality_analysis": explanation["laterality_analysis"],
        "normal_vs_patient_diff": explanation["normal_vs_patient_diff"],
        "abnormality_justification": explanation["abnormality_justification"],
        "duration_s": round(total_dur_s, 2),
        "temporal_coverage": temporal_meta,
        "total_frames": int(seq.shape[0]),
        "fps": round(fps, 2),
        "anomaly_flags": flags,
        "primary_metrics": primary_metrics,
        "metrics": metrics_list,
        "raw_features": feats,
        "radar_data": radar_payload,
        "landmarks_timeline": landmarks_timeline,
        "angles_timeline": angles_timeline,
        "overlay_url": f"/api/media/{overlay_id}",
    }


# ==================== Web & API Endpoints ====================

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>UI file not found in static/index.html</h1>", status_code=404)
    return HTMLResponse(
        content=index_file.read_text(encoding="utf-8"),
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.post("/api/stage-video")
def stage_uploaded_video(file: UploadFile = File(...)):
    """Stage an uploaded patient video, ensuring web-compatible H.264 encoding for instant browser playback."""
    ext = Path(file.filename or "video.mp4").suffix.lower()
    upload_id = f"staged_{uuid.uuid4().hex[:8]}{ext}"
    dest_path = TEMP_DIR / upload_id

    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    size_mb = dest_path.stat().st_size / (1024 * 1024)
    web_file = transcode_to_web_h264(dest_path)

    return {
        "status": "success",
        "filename": file.filename,
        "size_mb": round(size_mb, 2),
        "raw_video_url": f"/temp/{upload_id}",
        "web_video_url": f"/temp/{web_file.name}",
        "staged_url": f"/temp/{web_file.name}",
    }


@app.get("/api/sample-videos")
def get_sample_videos():
    """Return catalog of preloaded clinical demonstration samples."""
    return list(SAMPLE_VIDEOS.values())


@app.get("/api/raw-sample/{sample_id}")
def stream_raw_sample(sample_id: str):
    """Stream raw sample video, ensuring web-playable H.264 format."""
    sample = SAMPLE_VIDEOS.get(sample_id)
    if not sample:
        raise HTTPException(status_code=404, detail="Sample ID not found")
    vpath = ROOT_DIR / sample["path"]
    if not vpath.exists():
        raise HTTPException(status_code=404, detail="Video file not found")
    web_file = transcode_to_web_h264(vpath)
    return FileResponse(path=str(web_file), media_type="video/mp4")


@app.post("/api/analyze-sample")
def analyze_sample(sample_id: str = Form(...)):
    """Analyze a selected preloaded clinical sample."""
    sample = SAMPLE_VIDEOS.get(sample_id)
    if not sample:
        raise HTTPException(status_code=404, detail="Sample ID not found")
    vpath = ROOT_DIR / sample["path"]
    web_file = transcode_to_web_h264(vpath)
    res = analyze_video_file(vpath)
    res["sample_info"] = sample
    res["raw_video_url"] = f"/temp/{web_file.name}"
    res["web_video_url"] = f"/temp/{web_file.name}"
    return res


@app.post("/api/analyze-video")
def analyze_uploaded_video(file: UploadFile = File(...)):
    """Analyze a patient walking video uploaded by the evaluator."""
    ext = Path(file.filename or "video.mp4").suffix.lower()
    upload_id = f"upload_{uuid.uuid4().hex[:8]}{ext}"
    dest_path = TEMP_DIR / upload_id

    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    web_file = transcode_to_web_h264(dest_path)
    res = analyze_video_file(dest_path)
    res["uploaded_filename"] = file.filename
    res["raw_video_url"] = f"/temp/{web_file.name}"
    res["web_video_url"] = f"/temp/{web_file.name}"
    return res


@app.get("/api/media/{filename}")
def get_media_file(filename: str):
    """Serve processed skeleton video overlays or uploaded clips."""
    file_path = TEMP_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Media file not found")
    return FileResponse(path=str(file_path), media_type="video/mp4")


@app.get("/api/lineage")
def get_lineage_data():
    """Return comprehensive provenance lineage and dataset statistics."""
    if not LINEAGE_JSON_PATH.exists():
        from pipeline.video_augmenter import run_incremental_augmentation_sync
        run_incremental_augmentation_sync()

    if LINEAGE_JSON_PATH.exists():
        with open(LINEAGE_JSON_PATH, encoding="utf-8") as f:
            return json.load(f)

    raise HTTPException(status_code=404, detail="Lineage dataset not found")


@app.post("/api/sync-dataset")
def trigger_dataset_sync():
    """Trigger incremental auto-sync scanner to detect and balance new videos."""
    from pipeline.video_augmenter import run_incremental_augmentation_sync
    res = run_incremental_augmentation_sync()
    load_model_bundle_into_memory()
    return res


@app.get("/api/plots/{plot_name}")
async def get_plot(plot_name: str):
    """Serve generated evaluation and distribution plots."""
    allowed = {
        "confusion_matrix.png",
        "roc_curves.png",
        "feature_importance.png",
        "cgan_pca_distribution.png",
        "classification_report.txt",
    }
    if plot_name not in allowed:
        raise HTTPException(status_code=403, detail="Plot access not allowed")
    plot_path = DATA_DIR / plot_name
    if not plot_path.exists():
        raise HTTPException(status_code=404, detail="Plot file not found")
    if plot_name.endswith(".txt"):
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse(plot_path.read_text(encoding="utf-8"))
    return FileResponse(path=str(plot_path), media_type="image/png")


@app.get("/api/model-info")
async def get_model_info():
    """Return model metadata, cross-validation scores, and classification report."""
    if BUNDLE is None:
        load_model_bundle_into_memory()

    report_file = DATA_DIR / "classification_report.txt"
    report_text = report_file.read_text(encoding="utf-8") if report_file.exists() else ""

    summary = BUNDLE.get("metrics_summary", {}) if BUNDLE else {}
    cols = BUNDLE.get("feature_columns", FEATURE_COLUMNS) if BUNDLE else FEATURE_COLUMNS

    return {
        "metrics_summary": summary,
        "feature_columns": cols,
        "optimal_weights": BUNDLE.get("optimal_weights", [0.2, 0.25, 0.25, 0.3]) if BUNDLE else [],
        "report_text": report_text,
    }


# ==================== Real-Time Live Camera WebSocket ====================

@app.websocket("/ws/live-gait")
async def websocket_live_gait(websocket: WebSocket):
    """WebSocket endpoint for real-time live camera frame streaming and sliding-window inference."""
    await websocket.accept()
    session = LiveGaitSession(buffer_size=75, model_bundle=BUNDLE)
    print("Client connected to /ws/live-gait streaming session.")

    try:
        while True:
            # Receive frame data (JSON with base64 image or raw bytes)
            message = await websocket.receive()
            if "text" in message:
                data = json.loads(message["text"])
                if "frame" in data:
                    # Strip base64 header if present
                    b64_str = data["frame"]
                    if "," in b64_str:
                        b64_str = b64_str.split(",", 1)[1]
                    frame_bytes = base64.b64decode(b64_str)
                    fps_est = float(data.get("fps", 24.0))
                    res = session.process_frame(frame_bytes, fps_estimate=fps_est)
                    await websocket.send_json(res)
            elif "bytes" in message:
                res = session.process_frame(message["bytes"])
                await websocket.send_json(res)
    except WebSocketDisconnect:
        print("Live streaming client disconnected.")
    except (RuntimeError, ValueError, OSError) as e:
        print(f"WebSocket streaming error: {e}")
    finally:
        session.close()


def start_server(port: int = 8000):
    """Launch the FastAPI server."""
    print("=" * 60)
    print("  GaitScreen AI - Gait Analysis Platform")
    print(f"  Open in browser: http://localhost:{port}")
    print("=" * 60)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    start_server()
