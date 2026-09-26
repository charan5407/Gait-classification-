"""
FastAPI backend for gait classification web app.

Run:
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Dict, Optional

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from tensorflow.keras.models import load_model

# Allow importing existing project modules from repo root.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from preprocessing import (  # noqa: E402
    PreprocessConfig,
    extract_legacy_sequence_from_video,
    extract_sequence_windows_from_video,
    get_mediapipe_pose_module,
    load_label_encoder,
)

MODEL_PATH = ROOT_DIR / "gait_lstm_model.h5"
LABEL_ENCODER_PATH = ROOT_DIR / "label_encoder.pkl"
UPLOADS_DIR = ROOT_DIR / "backend" / "uploads"
OUTPUTS_DIR = ROOT_DIR / "backend" / "outputs"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

app = FastAPI(title="AI Gait Analysis API", version="1.0.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_encoder = None
_load_error: Optional[str] = None


def _resolve_artifact_path(default_path: Path, env_var: str, alternates: list[Path]) -> Path:
    """
    Resolve artifact path with precedence:
    1) explicit env var
    2) default path
    3) alternate candidate paths
    """
    env_value = os.getenv(env_var)
    if env_value:
        env_path = Path(env_value).expanduser()
        if not env_path.is_absolute():
            env_path = ROOT_DIR / env_path
        return env_path

    if default_path.exists():
        return default_path

    for candidate in alternates:
        if candidate.exists():
            return candidate
    return default_path


def _missing_artifact_message(model_path: Path, encoder_path: Path) -> str:
    model_candidates = sorted(ROOT_DIR.glob("**/gait_lstm_model.*"))
    encoder_candidates = sorted(ROOT_DIR.glob("**/label_encoder.*"))
    model_seen = ", ".join(str(p.relative_to(ROOT_DIR)) for p in model_candidates[:5]) or "none"
    encoder_seen = ", ".join(str(p.relative_to(ROOT_DIR)) for p in encoder_candidates[:5]) or "none"

    return (
        "Model artifacts missing.\n"
        f"Expected model path: {model_path}\n"
        f"Expected label encoder path: {encoder_path}\n"
        "Set env vars `GAIT_MODEL_PATH` and `GAIT_LABEL_ENCODER_PATH` to override paths.\n"
        f"Detected model-like files: {model_seen}\n"
        f"Detected encoder-like files: {encoder_seen}\n"
        "Please train first to generate `gait_lstm_model.h5` and `label_encoder.pkl`."
    )


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float
    all_probabilities: Dict[str, float]
    skeleton_video_url: Optional[str] = None
    video_url: Optional[str] = None
    low_confidence: bool = False
    warning: Optional[str] = None


def _load_artifacts() -> None:
    global _model, _encoder, _load_error
    try:
        model_path = _resolve_artifact_path(
            MODEL_PATH,
            "GAIT_MODEL_PATH",
            [ROOT_DIR / "backend" / "gait_lstm_model.h5", ROOT_DIR / "gait_lstm_model.keras"],
        )
        encoder_path = _resolve_artifact_path(
            LABEL_ENCODER_PATH,
            "GAIT_LABEL_ENCODER_PATH",
            [ROOT_DIR / "backend" / "label_encoder.pkl"],
        )

        if not model_path.exists() or not encoder_path.exists():
            raise FileNotFoundError(_missing_artifact_message(model_path, encoder_path))

        _model = load_model(str(model_path))
        _encoder = load_label_encoder(str(encoder_path))
        _load_error = None
    except Exception as exc:  # pragma: no cover
        _load_error = str(exc)
        _model = None
        _encoder = None


def _validate_video_file(file: UploadFile) -> None:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid file type. Upload a video file.")


def _generate_skeleton_video(input_video: Path, output_video: Path) -> None:
    """
    Optional utility to visualize pose landmarks over original frames.
    """
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        return

    try:
        import mediapipe as mp

        drawing = mp.solutions.drawing_utils
        pose_mod = get_mediapipe_pose_module()
    except Exception:
        cap.release()
        writer.release()
        return
    with pose_mod.Pose(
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
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            if res.pose_landmarks:
                drawing.draw_landmarks(
                    frame,
                    res.pose_landmarks,
                    pose_mod.POSE_CONNECTIONS,
                    landmark_drawing_spec=drawing.DrawingSpec(color=(80, 255, 120), thickness=2, circle_radius=2),
                    connection_drawing_spec=drawing.DrawingSpec(color=(255, 120, 80), thickness=2),
                )
            writer.write(frame)

    cap.release()
    writer.release()


@app.on_event("startup")
def startup_event() -> None:
    _load_artifacts()


@app.get("/health")
def health() -> Dict[str, str]:
    if _load_error:
        return {"status": "error", "message": _load_error}
    return {"status": "ok"}


@app.post("/reload-model")
def reload_model() -> Dict[str, str]:
    _load_artifacts()
    if _load_error:
        raise HTTPException(status_code=500, detail=f"Model reload failed: {_load_error}")
    return {"status": "ok", "message": "Model artifacts reloaded successfully."}


@app.post("/predict", response_model=PredictionResponse)
async def predict(video: UploadFile = File(...), include_skeleton: bool = True) -> PredictionResponse:
    # Re-attempt artifact loading on demand so users can train
    # while backend is already running without needing a restart.
    if _model is None or _encoder is None:
        _load_artifacts()

    if _load_error:
        raise HTTPException(status_code=500, detail=f"Model initialization failed: {_load_error}")
    if _model is None or _encoder is None:
        raise HTTPException(status_code=500, detail="Model artifacts are not loaded.")

    _validate_video_file(video)

    ext = Path(video.filename or "input.mp4").suffix.lower() or ".mp4"
    token = uuid.uuid4().hex
    input_path = UPLOADS_DIR / f"{token}{ext}"
    skeleton_path = OUTPUTS_DIR / f"{token}_skeleton.mp4"

    with input_path.open("wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    import numpy as np
    config = PreprocessConfig(sequence_length=40, frame_skip=2, use_legs_only=True)
    expected_features = int(_model.input_shape[-1])

    if expected_features == 33:
        windows = extract_sequence_windows_from_video(
            video_path=str(input_path),
            sequence_length=config.sequence_length,
            frame_skip=config.frame_skip,
            min_valid_frames=config.min_valid_frames,
            window_stride=6,
        )
        if windows is None:
            raise HTTPException(status_code=422, detail="Could not extract enough valid pose frames from video.")
        probs_windows = _model.predict(windows, verbose=0)
        probs = probs_windows.mean(axis=0)
        window_votes = np.argmax(probs_windows, axis=1)
        vote_counts = np.bincount(window_votes, minlength=probs_windows.shape[1])
        best_idx = int(np.argmax(vote_counts))
    elif expected_features == 99:
        sequence = extract_legacy_sequence_from_video(
            video_path=str(input_path),
            sequence_length=30,
            frame_skip=2,
            min_valid_frames=8,
        )
        if sequence is None:
            raise HTTPException(status_code=422, detail="Could not extract enough valid pose frames from video.")
        probs = _model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
        best_idx = int(np.argmax(probs))
    else:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Unsupported model input feature size: {expected_features}. "
                "Expected 33 (new pipeline) or 99 (legacy pipeline)."
            ),
        )

    prediction = str(_encoder.inverse_transform([best_idx])[0])
    confidence = float(probs[best_idx])
    all_probabilities = {str(cls): float(probs[i]) for i, cls in enumerate(_encoder.classes_)}
    low_confidence = confidence < 0.60
    warning = "Low confidence prediction — try another video." if low_confidence else None

    skeleton_video_url = None
    if include_skeleton:
        try:
            _generate_skeleton_video(input_path, skeleton_path)
            if skeleton_path.exists():
                skeleton_video_url = f"/outputs/{skeleton_path.name}"
        except Exception:
            skeleton_video_url = None

    return PredictionResponse(
        prediction=prediction,
        confidence=confidence,
        all_probabilities=all_probabilities,
        skeleton_video_url=skeleton_video_url,
        video_url=skeleton_video_url,
        low_confidence=low_confidence,
        warning=warning,
    )
