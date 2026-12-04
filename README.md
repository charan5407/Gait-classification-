# GaitScreen AI — Tri-Modal Clinical Gait Analysis & Pathology Screening Platform

[![Status](https://img.shields.io/badge/Status-Production%20Ready-emerald.svg)]()
[![Hybrid ROC-AUC](https://img.shields.io/badge/Group%20CV%20ROC--AUC-0.8727-blue.svg)]()
[![Dataset Size](https://img.shields.io/badge/Dataset-10%2C910%20Sequences-indigo.svg)]()
[![Biometric Markers](https://img.shields.io/badge/Biometric%20Markers-70%20Side--Aware%20Features-cyan.svg)]()
[![Modalities](https://img.shields.io/badge/Architecture-Tri--Modal%20CV%20%2B%20Transformer-violet.svg)]()

---

## Executive Summary

**GaitScreen AI** is an end-to-end clinical biomechanics, computer vision, and deep learning platform for automated human walking assessment. Built on **10,910** multi-view gait sequences across **15 clinical gait states**, it screens patient walking videos or live camera feeds to classify **Healthy Normal** vs **Gait Pathology**, pinpoint specific clinical syndromes (including the **Core 6 neurological/musculoskeletal gait types**) or declare **Unspecified Open-Set Abnormalities**, grade deviations in a **3-tier severity system (Green / Yellow / Red)**, and generate side-specific clinical justifications and printable PDF diagnostic reports.

---

## Key Capabilities & System Architecture

### 1. Tri-Modal Computer Vision & Deep Learning Fusion
GaitScreen AI fuses three complementary architectures rather than relying on a single pose detector:
1. **Modality 1 — MediaPipe 3D Pose Full + GBDT Meta-Ensemble (`pipeline/pose_extractor.py`, `pipeline/train_classifier.py`)**:
   - Extracts **33 3D skeletal landmarks**, auto-aligns rotated/sideways recordings upright (`normalize_sequence_upright`), and computes **70** upright-aligned, side-aware biomechanical features (`pipeline/feature_extractor.py`).
   - Ensembles **CatBoost**, **LightGBM**, **XGBoost**, and **Tuned Random Forest** (`0.8489` Group CV ROC-AUC).
2. **Modality 2 — Deep Spatio-Temporal Transformer + Keypoint R-CNN (`pipeline/deep_temporal_model.py`, `pipeline/secondary_vision_model.py`)**:
   - Multi-task **1D-TCN + BiLSTM + Transformer** network processing 198-D joint coordinate & velocity sequences (`0.8630` Group CV ROC-AUC) to predict both binary pathology and 9 clinical subtypes.
   - Cross-verified on keyframes via torchvision **Keypoint R-CNN (`ResNet50-FPN`)** measuring independent bilateral knee/trunk kinematics and pose agreement.
3. **Modality 3 — Direct Pixel Computer Vision (`pipeline/cv_visual_model.py`)**:
   - Independent pixel-level analysis using **Dense Farneback Optical Flow**, adaptive **Gait Energy Image (GEI)** silhouettes, and **ImageNet ResNet-18** embeddings (PCA + CatBoost + Logistic Regression), producing an Optical Flow + GEI visual map preview (`composite_preview_b64`).

### 2. Sliding-Window 4-Second Inference & Long-Video Stabilization
- Trained primarily on ~4-second stride windows (median `3.37s`), longer uploaded videos (`> 5.2s`) automatically trigger **active-walking trimming** (`detect_active_walking_bounds`) and **overlapping 4-second sliding-window fusion** across all 3 modalities (`extract_windowed_biomechanical_features`, `predict_sequence_windowed`, `analyze_video_cv_visual`).
- Short clips (`< 3` detected alternating steps) surface a clinical reliability notice (`temporal_coverage`) so clinicians know when variability metrics reflect partial gait cycles.

### 3. Open-Set Subtype Classification & 3-Tier Clinical Grading
- **Specific & Open-Set Verdict (`pipeline/subtype_classifier.py`)**:
  - Classifies specific trained syndromes with multi-type similarity bars, or flags **Abnormal Gait Detected (Unspecified Type / `jaust_abnormal`)** when an abnormal walk does not strongly match cataloged syndromes.
- **3-Tier Metric Severity (`classify_metric_severity` in `pipeline/config.py`)**:
  - **Green (`Normal`)**: Within physiological reference bounds.
  - **Yellow (`Mild Variance`)**: Slight deviation (`<= 30%` of physiological span).
  - **Red (`High Difference`)**: Clinically significant pathology deviation (`> 30%` of span).
- **Side-Specific Laterality Report**: Left leg vs Right leg vs Upper-body swing/posture telemetry with captured deviations vs healthy walking.

### 4. Interactive 3D & Computer Vision Web Dashboard (`static/index.html`)
- **Holographic Dark-Navy UI**: Animated neural particle/wave backdrop (`#bg-particle-canvas`), frosted high-contrast clinical cards, and an interactive **Three.js 3D translucent walking hologram** with live floating cadence/symmetry telemetry.
- **Step 1 — Ingestion & Demonstration Library**: Single drag-and-drop video upload bay paired with filterable clinical demo cards featuring holographic gait silhouette thumbnails.
- **Step 2 — Dual Comparative Video Theater**:
  - **Left Viewport**: Raw patient video with **0.5x slow-motion**, scrub bar, and live **`Raw Video` / `CV Vision Overlay`** switcher rendering bounding corner reticles, L/R neon skeleton bones, and 14-frame ankle trajectory comet trails.
  - **Right Viewport**: Upright-normalized **3D MediaPipe Kinematic Skeleton Canvas** with **Bones / Angles / COM / 3D Orbit Yaw** toggles, concentric ground rings, and 12-frame ankle trails.
- **Step 3 & 4 — Verdict, Analytics & Exports**: Tri-Modal fusion cards (with Arch 3 Optical Flow + GEI map), **Chart.js** Bilateral Symmetry Radar & live synchronized **Joint-Angle Flexion Waveform** (`Left Knee°`, `Right Knee°`, `Trunk Lean°`), **CSV export**, and print-ready **PDF Clinical Report**.
- **Live Camera Stream, Lineage & Benchmarks**: WebSocket `/ws/live-gait` (`75`-frame sliding window), searchable dataset provenance tracker (`/api/lineage`), and 5-fold Group CV benchmark viewer (`/api/model-info`).

---

## Dataset Details & Class Distribution

The training corpus (`data/dataset_lineage.json` & `data/gait_features.csv`) combines **2,921** raw videos (**2,831** GAVD clips + **90** local/camera recordings) expanded via kinematic/video augmentation (`10,600` MP4 augmentations + `5,111` keypoint augmentations) into **10,910 active sequences** weighted **67.9% Abnormal / 32.1% Normal** (`70/30` pathology focus):

| Gait State (`gait_state`) | Clinical Category | Sequence Count | Role |
| :--- | :--- | :---: | :--- |
| `normal_front_view` | Healthy Gait (Front Coronal) | 1,750 | Healthy Baseline |
| `normal_side_view` | Healthy Gait (Side Sagittal) | 1,750 | Healthy Baseline |
| `ataxic_gait` | Cerebellar Ataxic Gait | 1,000 | Core 6 Pathology |
| `diplegic_gait` | Cerebral Diplegic / Scissoring Gait | 1,000 | Core 6 Pathology |
| `hemiplegic_gait` | Hemiplegic Circumduction Gait | 1,000 | Core 6 Pathology |
| `myopathic_waddling` | Myopathic Waddling Gait | 1,000 | Core 6 Pathology |
| `neuropathic_steppage` | Neuropathic Steppage Gait | 1,000 | Core 6 Pathology |
| `parkinsonian_shuffling` | Parkinsonian Shuffling Gait | 1,000 | Core 6 Pathology |
| `jaust_abnormal` | Unspecified Abnormal Pattern | 650 | Open-Set Abnormal |
| `drag_front` / `drag_side` | Foot Drag Pathology | 280 (140 + 140) | Secondary Pathology |
| `right_limp_front` / `right_limp_side` | Right Antalgic Limp | 280 (140 + 140) | Secondary Pathology |
| `left_limp_front` / `left_limp_side` | Left Antalgic Limp | 200 (100 + 100) | Secondary Pathology |
| **Total** | **15 Cataloged Gait States** | **10,910** | **3,500 Normal / 7,410 Abnormal** |

---

## Validation Benchmarks (5-Fold Stratified Group CV, Zero Subject Leakage)

Evaluated across `10,657` unseen-patient split samples (`Normal: 3,293`, `Abnormal: 7,364`) from [data/classification_report.txt](data/classification_report.txt):

| Model / Ensemble | Accuracy | Precision | Pathology Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 78.19% | 79.24% | 92.91% | 0.854 | 0.8375 |
| LightGBM | 79.87% | 80.95% | 92.61% | 0.863 | 0.8384 |
| CatBoost | 79.61% | 80.41% | 93.00% | 0.861 | 0.8401 |
| XGBoost | 79.71% | 80.86% | 92.49% | 0.862 | 0.8465 |
| GBDT Meta-Ensemble | 79.72% | 80.67% | 92.86% | 0.862 | 0.8489 |
| Deep Spatio-Temporal Transformer | 80.24% | 83.91% | 89.00% | 0.861 | 0.8630 |
| **Clinical Hybrid Meta-Learner** | **82.19%** | **83.59%** | **92.80%** | **0.877** | **0.8727** |

---

## Directory Structure

```text
gait_3v/
├── app.py                           # FastAPI server (REST, H.264 staging, CV overlays, WebSocket)
├── run_all.py                       # Master training & preparation pipeline CLI
├── test_verification.py             # End-to-end clinical production verification suite
├── start_ui.bat / start_ui.ps1      # One-click Windows server + browser launchers
├── pipeline/
│   ├── config.py                    # Paths, 15 gait states, 70 feature names, 3-tier severity grader
│   ├── ingest_gavd.py               # Automated GAVD YouTube downloader & subject-cropped slicer
│   ├── video_augmenter.py           # Incremental augmentation sync & provenance tracker
│   ├── rebalance_and_expand.py      # Dataset expansion & Core-6 balancing
│   ├── gait_cgan.py                 # Conditional GAN kinematic feature synthesizer
│   ├── pose_extractor.py            # MediaPipe PoseLandmarker 3D extractor & upright alignment
│   ├── feature_extractor.py         # 70 biomechanical features & 4s sliding-window extractor
│   ├── deep_temporal_model.py       # PyTorch TCN+BiLSTM+Transformer + windowed inference
│   ├── secondary_vision_model.py    # Keypoint R-CNN (ResNet50-FPN) frame-by-frame verifier
│   ├── cv_visual_model.py           # Farneback Optical Flow + GEI + ResNet-18 classifier & heatmap
│   ├── subtype_classifier.py        # Multi-type & open-set abnormal subtype classifier
│   ├── train_classifier.py          # Group 5-Fold CV ensemble training & report generation
│   ├── predict.py                   # Standalone CLI inference runner
│   └── live_stream.py               # Real-time WebSocket sliding-window session handler
├── static/index.html                # Single-page 3D holographic clinical dashboard
└── data/                            # Benchmark plots (ROC, Confusion Matrix, Feature Importance, Report)
```

---

## Quick Start & API Reference

### Launching Locally
```bash
# Run web UI (FastAPI + Uvicorn on http://localhost:8000)
python app.py
# Or on Windows: double-click start_ui.bat

# Run end-to-end verification suite
python test_verification.py

# Run full pipeline from raw videos
python run_all.py --stage all   # Stages: augment | pose | features | train
```

### REST & WebSocket Endpoints
| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the single-page clinical dashboard (`static/index.html`) |
| `/api/stage-video` | `POST` | Stages an uploaded clip and transcodes to web-compatible H.264 |
| `/api/sample-videos` | `GET` | Returns the preloaded clinical demonstration sample catalog |
| `/api/raw-sample/{sample_id}` | `GET` | Streams raw/H.264 sample video for comparative playback |
| `/api/analyze-sample` | `POST` | Executes Tri-Modal + sliding-window inference on a clinical sample |
| `/api/analyze-video` | `POST` | Analyzes an uploaded patient video (`MP4/MOV/WebM/AVI`) |
| `/api/media/{filename}` | `GET` | Serves rendered Computer Vision skeleton overlay videos (`overlay_*.mp4`) |
| `/api/lineage` | `GET` | Returns provenance summary & sequence counts (`dataset_lineage.json`) |
| `/api/sync-dataset` | `POST` | Triggers incremental auto-sync on new videos in `gait dataset/` |
| `/api/plots/{plot_name}` | `GET` | Serves validation artifacts (`roc_curves.png`, `confusion_matrix.png`, etc.) |
| `/api/model-info` | `GET` | Returns Group CV metrics, feature list, and classification report text |
| `/ws/live-gait` | `WebSocket` | Real-time webcam/phone frame streaming & 75-frame gait screening |

---

## Primary Reference (GAVD Dataset)

Ranjan, R., Ahmedt-Aristizabal, D., Ali Armin, M., & Kim, J. (2025). *Computer Vision for Clinical Gait Analysis: A Gait Abnormality Video Dataset*. IEEE Access, 13, 45321–45339. DOI: [10.1109/ACCESS.2025.3545787](https://doi.org/10.1109/ACCESS.2025.3545787)

---

## Clinical Disclaimer
*GaitScreen AI is designed for research, educational, and clinical screening assistance. It does not replace comprehensive medical evaluations by certified neurologists, physical therapists, or orthopedic specialists.*
