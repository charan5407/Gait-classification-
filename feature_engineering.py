"""
Feature engineering helpers for gait analysis.
"""

from __future__ import annotations

import numpy as np

# MediaPipe landmark indices for lower body.
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

LOWER_BODY_INDICES = [LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE]


def _safe_norm(v: np.ndarray) -> float:
    value = float(np.linalg.norm(v))
    return value if value > 1e-6 else 1e-6


def _angle_3pt(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Returns angle ABC in radians.
    """
    ba = a - b
    bc = c - b
    cos_val = np.dot(ba, bc) / (_safe_norm(ba) * _safe_norm(bc))
    cos_val = np.clip(cos_val, -1.0, 1.0)
    return float(np.arccos(cos_val))


def normalize_lower_body(points: np.ndarray) -> np.ndarray:
    """
    Normalize lower body points by pelvis center and torso scale.
    points shape: (6, 3) ordered as LOWER_BODY_INDICES.
    """
    p = points.astype(np.float32).copy()
    pelvis = (p[0] + p[1]) * 0.5
    p -= pelvis

    hip_width = _safe_norm(p[0] - p[1])
    leg_scale = 0.5 * (_safe_norm(p[0] - p[2]) + _safe_norm(p[1] - p[3]))
    scale = max(hip_width, leg_scale, 1e-3)
    p /= scale
    return p


def build_frame_features(points_norm: np.ndarray, prev_points_norm: np.ndarray | None = None) -> np.ndarray:
    """
    Build a compact per-frame engineered feature vector from normalized points.
    Includes:
      - Raw xyz coordinates (18 dims)
      - Joint angles (4 dims)
      - Distances (4 dims)
      - Step length proxy (1 dim)
      - Velocities vs previous frame (6 dims)
    Total dims: 33
    """
    lh, rh, lk, rk, la, ra = points_norm

    left_knee_angle = _angle_3pt(lh, lk, la)
    right_knee_angle = _angle_3pt(rh, rk, ra)
    left_hip_angle = _angle_3pt(lk, lh, rh)
    right_hip_angle = _angle_3pt(rk, rh, lh)

    hip_dist = _safe_norm(lh - rh)
    knee_dist = _safe_norm(lk - rk)
    ankle_dist = _safe_norm(la - ra)
    torso_tilt = abs(float((lh[1] + rh[1]) * 0.5))

    step_length = abs(float(la[0] - ra[0]))

    if prev_points_norm is None:
        velocity_feats = np.zeros(6, dtype=np.float32)
    else:
        delta = points_norm - prev_points_norm
        velocity_feats = np.array(
            [
                _safe_norm(delta[0]),
                _safe_norm(delta[1]),
                _safe_norm(delta[2]),
                _safe_norm(delta[3]),
                _safe_norm(delta[4]),
                _safe_norm(delta[5]),
            ],
            dtype=np.float32,
        )

    features = np.concatenate(
        [
            points_norm.flatten().astype(np.float32),
            np.array(
                [
                    left_knee_angle,
                    right_knee_angle,
                    left_hip_angle,
                    right_hip_angle,
                    hip_dist,
                    knee_dist,
                    ankle_dist,
                    torso_tilt,
                    step_length,
                ],
                dtype=np.float32,
            ),
            velocity_feats,
        ]
    )
    return features.astype(np.float32)

