"""
Inference utilities for trained gait classification model.
"""

from __future__ import annotations

import argparse
from typing import Dict, Tuple

import cv2
import numpy as np
from tensorflow.keras.models import load_model

from feature_engineering import LOWER_BODY_INDICES, build_frame_features, normalize_lower_body
from preprocessing import (
    PreprocessConfig,
    extract_sequence_windows_from_video,
    get_mediapipe_pose_module,
    load_label_encoder,
)


def predict_video(
    video_path: str,
    model_path: str = "gait_lstm_model.h5",
    label_encoder_path: str = "label_encoder.pkl",
    sequence_length: int = 40,
    frame_skip: int = 2,
    use_legs_only: bool = True,
    window_stride: int = 6,
) -> Dict[str, object]:
    config = PreprocessConfig(
        sequence_length=sequence_length,
        frame_skip=frame_skip,
        use_legs_only=use_legs_only,
    )

    windows = extract_sequence_windows_from_video(
        video_path=video_path,
        sequence_length=config.sequence_length,
        frame_skip=config.frame_skip,
        min_valid_frames=config.min_valid_frames,
        window_stride=window_stride,
    )
    if windows is None:
        raise ValueError("No valid pose sequence extracted from video.")

    model = load_model(model_path)
    encoder = load_label_encoder(label_encoder_path)

    probs_windows = model.predict(windows, verbose=0)
    avg_probs = probs_windows.mean(axis=0)

    voted_idx = np.argmax(probs_windows, axis=1)
    counts = np.bincount(voted_idx, minlength=probs_windows.shape[1])
    majority_idx = int(np.argmax(counts))
    best_idx = majority_idx if counts[majority_idx] > 0 else int(np.argmax(avg_probs))

    pred_class = str(encoder.inverse_transform([best_idx])[0])
    confidence = float(avg_probs[best_idx])
    per_class = {str(cls): float(avg_probs[i]) for i, cls in enumerate(encoder.classes_)}
    return {
        "predicted_class": pred_class,
        "confidence": confidence,
        "per_class_probabilities": per_class,
        "num_windows": int(windows.shape[0]),
    }


def _overlay_prediction(frame: np.ndarray, pred_text: str, conf: float) -> np.ndarray:
    out = frame.copy()
    text = f"{pred_text} ({conf:.2%})"
    cv2.rectangle(out, (10, 10), (420, 55), (0, 0, 0), -1)
    cv2.putText(out, text, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def realtime_webcam_prediction(
    model_path: str = "gait_lstm_model.h5",
    label_encoder_path: str = "label_encoder.pkl",
    sequence_length: int = 40,
    frame_skip: int = 2,
) -> None:
    model = load_model(model_path)
    encoder = load_label_encoder(label_encoder_path)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    buffer = []
    prob_history = []
    frame_id = 0

    mp_pose = get_mediapipe_pose_module()
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            display = frame
            if frame_id % max(1, frame_skip) == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose.process(rgb)
                if res.pose_landmarks:
                    lm = res.pose_landmarks.landmark
                    pts = np.array([[lm[i].x, lm[i].y, lm[i].z] for i in LOWER_BODY_INDICES], dtype=np.float32)
                    prev = buffer[-1][:18].reshape(6, 3) if buffer else None
                    pts_norm = normalize_lower_body(pts)
                    vec = build_frame_features(pts_norm, prev)
                    buffer.append(vec)
                    if len(buffer) > sequence_length:
                        buffer.pop(0)

            if len(buffer) >= sequence_length:
                x = np.expand_dims(np.array(buffer[-sequence_length:], dtype=np.float32), axis=0)
                probs = model.predict(x, verbose=0)[0]
                prob_history.append(probs)
                if len(prob_history) > 5:
                    prob_history.pop(0)
                stable_probs = np.mean(np.array(prob_history, dtype=np.float32), axis=0)
                idx = int(np.argmax(stable_probs))
                pred = str(encoder.inverse_transform([idx])[0])
                conf = float(stable_probs[idx])
                display = _overlay_prediction(display, pred, conf)

            cv2.imshow("Gait Classification - Webcam", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            frame_id += 1

    cap.release()
    cv2.destroyAllWindows()


def colab_upload_and_predict(
    model_path: str = "gait_lstm_model.h5",
    label_encoder_path: str = "label_encoder.pkl",
    sequence_length: int = 40,
    frame_skip: int = 2,
) -> Tuple[str, float]:
    try:
        from google.colab import files  # type: ignore
    except ImportError as exc:
        raise RuntimeError("colab_upload_and_predict can only run inside Google Colab.") from exc

    uploaded = files.upload()
    if not uploaded:
        raise ValueError("No file uploaded.")

    video_path = next(iter(uploaded.keys()))
    result = predict_video(
        video_path=video_path,
        model_path=model_path,
        label_encoder_path=label_encoder_path,
        sequence_length=sequence_length,
        frame_skip=frame_skip,
    )
    print(f"Predicted Class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.4f}")
    return result["predicted_class"], result["confidence"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run gait classification inference on a video.")
    parser.add_argument("--video_path", type=str, required=True, help="Path to input .mp4 video")
    parser.add_argument("--model_path", type=str, default="gait_lstm_model.h5", help="Trained model path")
    parser.add_argument("--label_encoder_path", type=str, default="label_encoder.pkl", help="Label encoder path")
    parser.add_argument("--sequence_length", type=int, default=40, help="Sequence length expected by model")
    parser.add_argument("--frame_skip", type=int, default=2, help="Process every Nth frame")
    parser.add_argument(
        "--use_legs_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use lower-body features.",
    )
    parser.add_argument("--window_stride", type=int, default=6, help="Sliding window stride")
    args = parser.parse_args()

    result = predict_video(
        video_path=args.video_path,
        model_path=args.model_path,
        label_encoder_path=args.label_encoder_path,
        sequence_length=args.sequence_length,
        frame_skip=args.frame_skip,
        use_legs_only=args.use_legs_only,
        window_stride=args.window_stride,
    )
    print(f"Predicted Class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print("Per-Class Probabilities:")
    for cls_name, prob in result["per_class_probabilities"].items():
        print(f"  {cls_name}: {prob:.4f}")


if __name__ == "__main__":
    main()
