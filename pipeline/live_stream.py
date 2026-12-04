"""Real-Time Live Streaming Gait Analysis Engine.

Handles WebSocket frame streaming from webcams and smartphone cameras,
maintains a rolling temporal circular buffer (T=75 frames ~3s), runs MediaPipe Pose,
and evaluates the multi-model ensemble classifier continuously.
"""

from __future__ import annotations

import collections
from typing import Any

import cv2
import numpy as np

from pipeline.config import FEATURE_COLUMNS
from pipeline.feature_extractor import compute_angle_2d, extract_biomechanical_features
from pipeline.pose_extractor import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    get_pose_estimator,
    normalize_keypoints,
)

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]


class LiveGaitSession:
    """Session maintaining temporal buffer and state for a streaming client."""

    def __init__(
        self,
        buffer_size: int = 75,
        model_bundle: dict[str, Any] | None = None,
    ):
        self.buffer_size = buffer_size
        self.buffer = collections.deque(maxlen=buffer_size)
        self.landmarker, self.mode = get_pose_estimator()
        self.frame_count = 0
        self.model_bundle = model_bundle
        self.prob_history = collections.deque(maxlen=5)

    def close(self):
        """Clean up MediaPipe resources."""
        if hasattr(self.landmarker, "close"):
            try:
                self.landmarker.close()
            except (AttributeError, RuntimeError):
                pass

    def process_frame(
        self,
        frame_bytes_or_bgr: bytes | np.ndarray,
        fps_estimate: float = 24.0,
    ) -> dict[str, Any]:
        """Process incoming video frame and return live analysis metrics."""
        import mediapipe as mp

        if isinstance(frame_bytes_or_bgr, bytes):
            nparr = np.frombuffer(frame_bytes_or_bgr, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None:
                return {"status": "error", "message": "Failed to decode frame bytes"}
        else:
            frame = frame_bytes_or_bgr

        h, w = frame.shape[:2]
        if max(h, w) > 640:
            scale = 640.0 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        raw_landmarks = None
        frame_arr = np.zeros((33, 4), dtype=np.float32)

        try:
            if self.mode == "tasks":
                t_ms = int(self.frame_count * (1000.0 / max(fps_estimate, 1.0)))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                res = self.landmarker.detect_for_video(mp_image, t_ms)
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
                res = self.landmarker.process(rgb)
                if res.pose_landmarks:
                    raw_landmarks = res.pose_landmarks.landmark
                    for idx, lm in enumerate(raw_landmarks):
                        frame_arr[idx] = [lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)]
        except (RuntimeError, ValueError, AttributeError) as e:
            return {"status": "error", "message": f"MediaPipe error: {e}"}

        self.frame_count += 1

        if raw_landmarks is None:
            return {
                "status": "tracking",
                "detected": False,
                "frame_count": self.frame_count,
                "buffer_len": len(self.buffer),
                "buffer_count": len(self.buffer),
                "buffer_fill_pct": round((len(self.buffer) / self.buffer_size) * 100, 1),
                "message": "Searching for walking subject... Ensure full body is visible.",
                "angles": {"left_knee": 0, "right_knee": 0, "trunk_lean": 0},
                "joint_angles": {"left_knee": 0, "right_knee": 0, "trunk_lean": 0},
            }

        norm_kps = normalize_keypoints(frame_arr)
        self.buffer.append(norm_kps)

        kps_3d = frame_arr[:, :3]
        l_knee_angle = float(compute_angle_2d(kps_3d[LEFT_HIP:LEFT_HIP + 1], kps_3d[LEFT_KNEE:LEFT_KNEE + 1], kps_3d[LEFT_ANKLE:LEFT_ANKLE + 1])[0])
        r_knee_angle = float(compute_angle_2d(kps_3d[RIGHT_HIP:RIGHT_HIP + 1], kps_3d[RIGHT_KNEE:RIGHT_KNEE + 1], kps_3d[RIGHT_ANKLE:RIGHT_ANKLE + 1])[0])

        mid_hip = (kps_3d[LEFT_HIP] + kps_3d[RIGHT_HIP]) / 2.0
        mid_sh = (kps_3d[LEFT_SHOULDER] + kps_3d[RIGHT_SHOULDER]) / 2.0
        tv = mid_sh - mid_hip
        instant_lean = float(
            np.degrees(np.arctan2(np.hypot(tv[0], 0.30 * tv[2]), max(float(-tv[1]), 1e-4)))
        )

        keypoints_2d = [
            [round(float(lm.x), 4), round(float(lm.y), 4), round(float(getattr(lm, "visibility", 1.0)), 3)]
            for lm in raw_landmarks
        ]

        prediction = "CALIBRATING"
        confidence = 50.0
        prob_norm = 50.0
        prob_abn = 50.0
        flags = []
        metrics_dict = {}

        if len(self.buffer) >= 25:
            seq = np.stack(list(self.buffer), axis=0)
            feats = extract_biomechanical_features(seq, fps=fps_estimate)
            metrics_dict = feats

            if feats.get("symmetry_index", 0.0) > 16.0:
                flags.append({"level": "danger", "title": "Left-Right Leg Asymmetry", "value": f"{feats['symmetry_index']:.1f}% SI"})
            if feats.get("stride_time_cv", 0.0) > 30.0:
                flags.append({"level": "danger" if feats["stride_time_cv"] > 40.0 else "warning", "title": "Irregular Stride Rhythm", "value": f"{feats['stride_time_cv']:.1f}% CV"})
            if feats.get("trunk_forward_lean", 0.0) > 18.0:
                flags.append({"level": "danger" if feats["trunk_forward_lean"] > 26.0 else "warning", "title": "Stooped Trunk Posture", "value": f"{feats['trunk_forward_lean']:.1f}°"})
            if feats.get("arm_swing_mean", 1.0) < 0.35:
                flags.append({"level": "warning", "title": "Reduced Arm Swing", "value": f"{feats['arm_swing_mean']:.2f}"})
            if feats.get("foot_clearance_mean", 1.0) < 0.22:
                flags.append({"level": "warning", "title": "Low Foot Clearance", "value": f"{feats['foot_clearance_mean']:.2f}"})
            if feats.get("knee_angle_range", 60.0) < 24.0:
                flags.append({"level": "warning", "title": "Restricted Knee ROM", "value": f"{feats['knee_angle_range']:.1f}°"})
            if feats.get("trunk_lateral_sway", 0.0) > 8.5:
                flags.append({"level": "warning", "title": "Lateral Trunk Sway", "value": f"±{feats['trunk_lateral_sway']:.1f}°"})

            prob_norm_raw = 50.0
            prob_abn_raw = 50.0
            if self.model_bundle and "model" in self.model_bundle and "scaler" in self.model_bundle:
                model = self.model_bundle["model"]
                scaler = self.model_bundle["scaler"]
                cols = self.model_bundle.get("feature_columns", FEATURE_COLUMNS)

                vec = np.array([[feats.get(c, 0.0) for c in cols]], dtype=np.float32)
                try:
                    scaled = scaler.transform(vec)
                    probs = model.predict_proba(scaled)[0]
                    self.prob_history.append(probs)
                    avg_prob = np.mean(list(self.prob_history), axis=0)
                    prob_norm_raw = float(avg_prob[0]) * 100
                    prob_abn_raw = float(avg_prob[1]) * 100
                except (ValueError, KeyError, IndexError, RuntimeError):
                    pass

            n_danger = sum(1 for f in flags if f.get("level") == "danger")
            n_total = len(flags)

            if n_danger >= 1 or n_total >= 3:
                prediction = "ABNORMAL"
                prob_abn = round(max(prob_abn_raw, 80.0 + min(n_danger * 5.0 + n_total * 2.0, 16.0)), 1)
                prob_norm = round(100.0 - prob_abn, 1)
                confidence = prob_abn
            else:
                pred_idx = 0 if prob_norm_raw >= prob_abn_raw else 1
                prediction = "NORMAL" if pred_idx == 0 else "ABNORMAL"
                confidence = round(prob_norm_raw if pred_idx == 0 else prob_abn_raw, 1)
                prob_norm = round(prob_norm_raw, 1)
                prob_abn = round(prob_abn_raw, 1)

        return {
            "status": "tracking",
            "detected": True,
            "frame_count": self.frame_count,
            "buffer_len": len(self.buffer),
            "buffer_count": len(self.buffer),
            "buffer_fill_pct": round((len(self.buffer) / self.buffer_size) * 100, 1),
            "prediction": prediction,
            "confidence": confidence,
            "prob_normal": prob_norm,
            "prob_abnormal": prob_abn,
            "joint_angles": {
                "left_knee": round(l_knee_angle, 1),
                "right_knee": round(r_knee_angle, 1),
                "trunk_lean": round(instant_lean, 1),
            },
            "angles": {
                "left_knee": round(l_knee_angle, 1),
                "right_knee": round(r_knee_angle, 1),
                "trunk_lean": round(instant_lean, 1),
            },
            "keypoints_2d": keypoints_2d,
            "anomaly_flags": flags,
            "cadence_spm": round(float(metrics_dict.get("cadence_spm", 98.0)), 1),
            "symmetry_index": round(float(metrics_dict.get("symmetry_index", 5.0)), 1),
            "stride_time_cv": round(float(metrics_dict.get("stride_time_cv", 4.0)), 1),
        }
