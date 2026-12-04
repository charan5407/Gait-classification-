"""Master Execution Script for GaitScreen AI Clinical Platform.

Executes:
1. Video Augmentation & Lineage Tracking (1,320 balanced videos, including jaust_abnormal)
2. MediaPipe 3D Pose Extraction (Hierarchical caching)
3. Biomechanical & Kinematic Feature Engineering (33 clinical biometric features)
4. Multi-Model Classifier Training, Stratified Group 5-Fold Cross-Validation & Evaluation
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))


def main():
    parser = argparse.ArgumentParser(description="End-to-End GaitScreen AI Clinical Pipeline")
    parser.add_argument(
        "--stage",
        choices=["all", "augment", "pose", "features", "train"],
        default="all",
        help="Pipeline stage to run (default: all)",
    )
    parser.add_argument("--workers", type=int, default=8, help="Number of CPU workers for video generation")
    parser.add_argument("--target_normal", type=int, default=660, help="Target normal videos")
    parser.add_argument("--target_abnormal", type=int, default=660, help="Target abnormal videos")
    args = parser.parse_args()

    start_time = time.time()
    print("=" * 70)
    print("    GAITSCREEN AI: CLINICAL PRODUCTION PIPELINE EXECUTION       ")
    print("=" * 70)

    if args.stage in ["all", "augment"]:
        print("\n>>> STAGE 1: Incremental Augmentation & Provenance Lineage Tracking...")
        from pipeline.video_augmenter import run_incremental_augmentation_sync
        run_incremental_augmentation_sync(
            num_workers=args.workers,
            target_normal=args.target_normal,
            target_abnormal=args.target_abnormal,
        )

    if args.stage in ["all", "pose"]:
        print("\n>>> STAGE 2: Extracting MediaPipe 3D Pose Sequences...")
        from pipeline.pose_extractor import run_pose_extraction_all
        run_pose_extraction_all()

    if args.stage in ["all", "features"]:
        print("\n>>> STAGE 3: Extracting 33 Kinematic & Biomechanical Clinical Features...")
        from pipeline.feature_extractor import build_feature_dataset
        build_feature_dataset()

    if args.stage in ["all", "train"]:
        print("\n>>> STAGE 4: Training Multi-Model Ensemble + Deep Temporal BiLSTM-TCN...")
        from pipeline.train_classifier import run_full_training
        run_full_training()

    elapsed = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"Pipeline executed successfully in {elapsed/60:.2f} minutes!")
    print("Generated Production Artifacts:")
    print("  - Lineage manifest:       data/augmented_lineage_manifest.csv")
    print("  - Video manifest:         data/augmented_video_manifest.csv")
    print("  - Lineage JSON:           data/dataset_lineage.json")
    print("  - Pose extraction map:    data/pose_extraction_manifest.csv")
    print("  - 33 Clinical features:   data/gait_features.csv")
    print("  - Confusion matrix:       data/confusion_matrix.png")
    print("  - ROC curves:             data/roc_curves.png")
    print("  - Feature importance:     data/feature_importance.png")
    print("  - Clinical benchmark:     data/classification_report.txt")
    print("  - Model Bundle:           models/gait_classifier_bundle.joblib")
    print("  - Deep Temporal Model:    models/deep_temporal_model.pt")
    print("=" * 70)


if __name__ == "__main__":
    main()
