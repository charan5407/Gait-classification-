"""Inference script for Gait Analysis.

Classifies any input video as NORMAL or ABNORMAL using Dual-Architecture Fusion
(MediaPipe + GBDT Ensemble AND Deep Spatio-Temporal Transformer + Keypoint R-CNN),
with gait subtype prediction, side-specific laterality, and normal-vs-patient justification.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from pipeline.config import DEEP_MODEL_PATH, MODEL_BUNDLE_PATH
from pipeline.deep_temporal_model import DeepGaitTemporalNet, predict_sequence_windowed
from pipeline.feature_extractor import extract_windowed_biomechanical_features
from pipeline.pose_extractor import (
    extract_video_pose_sequence,
    get_pose_estimator,
    normalize_sequence_upright,
)
from pipeline.cv_visual_model import analyze_video_cv_visual
from pipeline.secondary_vision_model import analyze_with_keypoint_rcnn
from pipeline.subtype_classifier import build_clinical_explanation, classify_abnormal_gait


def predict_gait_video(
    video_path: str | Path,
    model_bundle_path: str | Path | None = None,
    use_rcnn: bool = True,
) -> dict:
    """Predict Normal vs Abnormal and Gait Subtype for an input walking video."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    bundle_path = Path(model_bundle_path) if model_bundle_path else MODEL_BUNDLE_PATH
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Trained model bundle not found at {bundle_path}. "
            "Run training pipeline first (pipeline/train_classifier.py)."
        )

    from pipeline.train_classifier import ClinicalEnsembleClassifier

    sys.modules.setdefault("__main__", sys.modules[__name__])
    setattr(sys.modules["__main__"], "ClinicalEnsembleClassifier", ClinicalEnsembleClassifier)

    loaded_b = joblib.load(bundle_path)
    bundle = loaded_b if isinstance(loaded_b, dict) else {}
    model = bundle.get("model")
    scaler = bundle.get("scaler")
    feature_cols = bundle.get("feature_columns", [])

    landmarker, mode = get_pose_estimator()
    seq, fps, _ = extract_video_pose_sequence(video_path, landmarker, mode)
    if hasattr(landmarker, "close"):
        import contextlib
        with contextlib.suppress(Exception):
            landmarker.close()

    if seq.shape[0] < 10:
        return {
            "status": "error",
            "message": f"Insufficient detected human pose frames ({seq.shape[0]} frames). Ensure subject is clearly visible.",
        }

    seq_aligned, snapped_deg = normalize_sequence_upright(seq)
    feats, window_feats_list, temporal_meta = extract_windowed_biomechanical_features(seq_aligned, fps)
    total_dur_s = float(seq.shape[0] / max(float(fps), 1.0))
    feature_vector = np.array([[feats.get(c, 0.0) for c in feature_cols]], dtype=np.float32)

    if model is None or scaler is None:
        raise RuntimeError("Model or scaler not found in bundle.")
    scaled_feats = scaler.transform(feature_vector)
    prob_tab = model.predict_proba(scaled_feats)[0]

    if len(window_feats_list) > 1:
        win_vecs = np.array([[wf.get(c, 0.0) for c in feature_cols] for wf in window_feats_list], dtype=np.float32)
        prob_tab_win = np.mean(model.predict_proba(scaler.transform(win_vecs)), axis=0)
        prob_tab = 0.55 * prob_tab + 0.45 * prob_tab_win
        prob_tab = prob_tab / max(float(np.sum(prob_tab)), 1e-8)

    deep_subtype_probs = None
    prob_deep = prob_tab
    if DEEP_MODEL_PATH.exists():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = DeepGaitTemporalNet().to(device)
        net.load_state_dict(torch.load(DEEP_MODEL_PATH, map_location=device, weights_only=True))
        net.eval()
        active_bounds = (
            int(temporal_meta.get("active_start_frame", 0)),
            int(temporal_meta.get("active_end_frame", seq.shape[0])),
        )
        _, _, prob_deep, deep_subtype_probs, _ = predict_sequence_windowed(
            net, seq, fps=fps, device=device, active_bounds=active_bounds
        )

    rcnn_info = analyze_with_keypoint_rcnn(video_path, feats, snapped_deg=snapped_deg) if use_rcnn else {"available": False}
    cv_info = analyze_video_cv_visual(video_path, snapped_deg=snapped_deg, duration_s=total_dur_s) if use_rcnn else {"available": False}
    if rcnn_info.get("available"):
        p_rcnn = np.array([rcnn_info["prob_normal"] / 100.0, rcnn_info["prob_abnormal"] / 100.0])
        prob_arch2 = 0.78 * prob_deep + 0.22 * p_rcnn
    else:
        prob_arch2 = prob_deep

    if cv_info.get("available"):
        p_cv = np.array([cv_info["prob_normal"] / 100.0, cv_info["prob_abnormal"] / 100.0])
        prob = 0.46 * prob_tab + 0.44 * prob_arch2 + 0.10 * p_cv
    else:
        prob = 0.50 * prob_tab + 0.50 * prob_arch2
    pred_int = int(np.argmax(prob))
    pred_label = "normal" if pred_int == 0 else "abnormal"
    confidence = float(prob[pred_int])

    # Clinical anomaly flags calibrated for upright-aligned features
    anomaly_flags = []
    if feats.get("stride_time_cv", 0.0) > 30.0:
        anomaly_flags.append(f"Irregular Stride Timing ({feats['stride_time_cv']:.1f}% CV - ataxic/variable rhythm)")
    if feats.get("symmetry_index", 0.0) > 16.0:
        anomaly_flags.append(f"Left-Right Leg Asymmetry ({feats['symmetry_index']:.1f}% Symmetry Index)")
    if feats.get("trunk_forward_lean", 0.0) > 18.0:
        anomaly_flags.append(f"Stooped Forward Trunk Lean ({feats['trunk_forward_lean']:.1f}°)")
    if feats.get("trunk_lateral_sway", 0.0) > 8.5:
        anomaly_flags.append(f"Elevated Lateral Trunk Sway (±{feats['trunk_lateral_sway']:.1f}°)")
    if feats.get("arm_swing_mean", 1.0) < 0.35:
        anomaly_flags.append(f"Reduced Bilateral Arm Swing ({feats['arm_swing_mean']:.2f} norm - hypokinesia)")
    if feats.get("foot_clearance_mean", 1.0) < 0.22:
        anomaly_flags.append(f"Low Foot Ground Clearance ({feats['foot_clearance_mean']:.2f} norm - shuffling/drag)")
    if feats.get("knee_angle_range", 60.0) < 24.0:
        anomaly_flags.append(f"Restricted Knee Flexion Range ({feats['knee_angle_range']:.1f}°)")
    if feats.get("cadence_spm", 110.0) < 85.0 or feats.get("cadence_spm", 110.0) > 155.0:
        anomaly_flags.append(f"Abnormal Walking Cadence ({feats['cadence_spm']:.1f} steps/min)")

    defect_info = (
        classify_abnormal_gait(feats, deep_subtype_probs=deep_subtype_probs, rcnn_info=rcnn_info, cv_info=cv_info)
        if pred_label == "abnormal"
        else {"defect_key": "normal", "defect_name": "Healthy Normal", "defect_title": "Healthy Physiological Gait", "top_subtypes": []}
    )
    explanation = build_clinical_explanation(feats, defect_info, is_abnormal=(pred_label == "abnormal"), rcnn_info=rcnn_info)

    return {
        "status": "ok",
        "video_path": str(video_path),
        "prediction": pred_label.upper(),
        "confidence": confidence,
        "prob_normal": float(prob[0]),
        "prob_abnormal": float(prob[1]),
        "defect_info": defect_info,
        "rcnn_verification": rcnn_info,
        "cv_verification": cv_info,
        "laterality_analysis": explanation["laterality_analysis"],
        "normal_vs_patient_diff": explanation["normal_vs_patient_diff"],
        "abnormality_justification": explanation["abnormality_justification"],
        "features": feats,
        "temporal_coverage": temporal_meta,
        "anomaly_flags": anomaly_flags,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict Normal vs Abnormal walking pattern from video.")
    parser.add_argument("--video", required=True, help="Path to input walking video (.mp4, .avi, .mov)")
    parser.add_argument("--bundle", default=None, help="Path to trained model bundle (.joblib)")
    args = parser.parse_args()

    print(f"\nAnalyzing video: {args.video} ...")
    result = predict_gait_video(args.video, args.bundle)

    if result["status"] != "ok":
        print(f"Error: {result['message']}")
        sys.exit(1)

    print("\n" + "=" * 55)
    print(f"  GAIT ANALYSIS RESULT: {result['prediction']}")
    print(f"  Confidence: {result['confidence']*100:.2f}%")
    if result["prediction"] == "ABNORMAL":
        print(f"  Gait Type:  {result['defect_info']['defect_title']}")
        print(f"  Affected:   {result['laterality_analysis']['affected_side']}")
    print("=" * 55)
    print(f"\nJustification: {result['abnormality_justification']['summary']}")


if __name__ == "__main__":
    main()
