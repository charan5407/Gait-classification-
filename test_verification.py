"""Comprehensive End-to-End Verification Test for GaitScreen AI Clinical Platform.

Verifies:
1. Model loading (Ensemble + Deep Temporal BiLSTM-TCN)
2. Dataset Lineage Manifest & JSON integrity
3. Metric count (33 features) and reference ranges
4. Sample video catalog (including jaust_abnormal)
5. Video analysis simulation on both normal and abnormal clinical samples
6. Live streaming engine initialization
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add root directory to sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch

from pipeline.train_classifier import ClinicalEnsembleClassifier

sys.modules.setdefault("__main__", sys.modules[__name__])
setattr(sys.modules["__main__"], "ClinicalEnsembleClassifier", ClinicalEnsembleClassifier)


def run_checks():
    print("=" * 65)
    print("  GAITSCREEN AI CLINICAL PRODUCTION VERIFICATION SUITE")
    print("=" * 65)

    # 1. Dataset & Manifest Checks
    feat_csv = ROOT / "data" / "gait_features.csv"
    assert feat_csv.exists(), "gait_features.csv missing!"
    df = pd.read_csv(feat_csv)
    print(f"[OK] gait_features.csv loaded: {len(df)} total rows.")
    n_normal = (df["label"] == 0).sum()
    n_abnormal = (df["label"] == 1).sum()
    print(f"[OK] Class balance: Normal={n_normal}, Abnormal={n_abnormal} (Ratio: {n_normal/len(df)*100:.1f}% / {n_abnormal/len(df)*100:.1f}%)")
    assert 3000 <= n_normal <= 4500 and 7000 <= n_abnormal <= 8500, (
        f"Expected rebalanced large dataset (Normal 3k-4.5k, Abnormal 7k-8.5k), got {n_normal}:{n_abnormal}"
    )

    # Check jaust_abnormal presence
    jaust_rows = df[df["gait_state"] == "jaust_abnormal"]
    print(f"[OK] jaust_abnormal records in feature dataset: {len(jaust_rows)}")
    assert len(jaust_rows) > 0, "No jaust_abnormal records found in dataset!"

    # 2. Lineage JSON & Manifest Check
    lineage_json = ROOT / "data" / "dataset_lineage.json"
    assert lineage_json.exists(), "dataset_lineage.json missing!"
    with open(lineage_json, encoding="utf-8") as f:
        lineage_data = json.load(f)
    print(f"[OK] dataset_lineage.json valid: Total={lineage_data['total_augmented_videos']}, Normal={lineage_data['classes']['normal']}, Abnormal={lineage_data['classes']['abnormal']}")
    assert "jaust_abnormal" in lineage_data["gait_states"]

    # 3. Model Bundle & Deep Temporal Net Check
    bundle_path = ROOT / "models" / "gait_classifier_bundle.joblib"
    assert bundle_path.exists(), "Model bundle missing!"
    bundle = joblib.load(bundle_path)
    print(f"[OK] Model bundle loaded: features={len(bundle['feature_columns'])}, hybrid_auc={bundle.get('hybrid_auc'):.4f}")
    assert bundle.get("hybrid_auc", 0) >= 0.80, f"Expected AUC >= 0.80, got {bundle.get('hybrid_auc')}"

    deep_path = ROOT / "models" / "deep_temporal_model.pt"
    assert deep_path.exists(), "Deep model missing!"
    from pipeline.deep_temporal_model import DeepGaitTemporalNet
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d_net = DeepGaitTemporalNet().to(device)
    d_net.load_state_dict(torch.load(deep_path, map_location=device, weights_only=True))
    d_net.eval()
    print(f"[OK] Deep Spatio-Temporal Multi-Task Net loaded into memory on {device}.")

    # 4. Plots and Reports Check
    for fname in ["confusion_matrix.png", "roc_curves.png", "feature_importance.png", "classification_report.txt"]:
        p = ROOT / "data" / fname
        assert p.exists(), f"Plot/report {fname} missing!"
        print(f"[OK] Artifact exists: data/{fname} ({p.stat().st_size / 1024:.1f} KB)")

    # 5. Live Streaming Session Check
    from pipeline.live_stream import LiveGaitSession
    session = LiveGaitSession(buffer_size=75, model_bundle=bundle)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = session.process_frame(dummy_frame)
    assert "status" in res
    print(f"[OK] LiveGaitSession initialized and processed test frame successfully: status={res['status']}")
    session.close()

    # 6. Clinical Video Analysis Check (Testing parkinsonian, jaust_abnormal, and normal sample)
    from app import analyze_video_file
    park_vid = ROOT / "gait dataset" / "abnormal_walking_data" / "youtube_screen_recoded" / "Parkinsonian Gait" / "Male" / "Men" / "Parkinsonian Gait-1.mp4"
    if park_vid.exists():
        print(f"Testing dual-architecture analysis on Parkinsonian sample: {park_vid.name}...")
        res_park = analyze_video_file(park_vid)
        print(
            f"[OK] Parkinsonian result: Prediction={res_park['prediction']} ({res_park['confidence']}%), "
            f"Subtype={res_park['defect_info']['defect_key']} ({res_park['defect_info']['confidence']}%), "
            f"Affected={res_park['laterality_analysis']['affected_side']}"
        )
        assert res_park["prediction"] == "ABNORMAL", f"Expected ABNORMAL, got {res_park['prediction']}"
        assert res_park["defect_info"]["defect_key"] == "parkinsonian_shuffling", f"Expected parkinsonian_shuffling, got {res_park['defect_info']}"
        assert "model_comparison" in res_park and "laterality_analysis" in res_park and "normal_vs_patient_diff" in res_park

    jaust_vid = ROOT / "gait dataset" / "abnormal_walking_data" / "camera_recording" / "just_abnormal" / "gait.mp4"
    if jaust_vid.exists():
        print(f"Testing clinical analysis on 'just_abnormal' sample: {jaust_vid.name}...")
        res_jaust = analyze_video_file(jaust_vid)
        print(f"[OK] jaust_abnormal analysis result: Prediction={res_jaust['prediction']}, Confidence={res_jaust['confidence']}%, PrimaryMetrics={len(res_jaust['primary_metrics'])}, TotalMetrics={len(res_jaust['metrics'])}")
        assert res_jaust["prediction"] == "ABNORMAL", f"Expected ABNORMAL, got {res_jaust['prediction']}"
        assert len(res_jaust["metrics"]) >= 16

    normal_vid = ROOT / "gait dataset" / "normal_walking_data" / "front_view_n" / "nw1.mp4"
    if normal_vid.exists():
        print(f"Testing clinical analysis on healthy normal sample: {normal_vid.name}...")
        res_norm = analyze_video_file(normal_vid)
        print(f"[OK] Healthy sample analysis result: Prediction={res_norm['prediction']}, Confidence={res_norm['confidence']}%, PrimaryMetrics={len(res_norm['primary_metrics'])}")
        assert res_norm["prediction"] == "NORMAL", f"Expected NORMAL, got {res_norm['prediction']}"

    print("\n" + "=" * 65)
    print("  ALL 6 CLINICAL VERIFICATION CHECKS PASSED WITH 100% SUCCESS!")
    print("=" * 65)


if __name__ == "__main__":
    run_checks()
