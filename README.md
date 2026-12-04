# GaitScreen AI Clinical Platform
### Medical-Grade Biomechanical Gait Analysis, Telemetry & Classification Suite

[![Status](https://img.shields.io/badge/Status-Production%20Ready-emerald.svg)]()
[![Model ROC-AUC](https://img.shields.io/badge/Validation%20ROC--AUC-0.9551-blue.svg)]()
[![Dataset Balance](https://img.shields.io/badge/Dataset%20Balance-50%3A50%20(1%2C320%20Videos)-indigo.svg)]()
[![Features](https://img.shields.io/badge/Biometric%20Markers-33%20Clinical%20Features-purple.svg)]()
[![Live Streaming](https://img.shields.io/badge/Live%20Streaming-WebSocket%20%2F%20WebRTC-cyan.svg)]()

---

## Executive Summary

**GaitScreen AI** is an end-to-end clinical computer vision and machine learning platform designed to screen, analyze, and classify human walking patterns into **Healthy Normal** and **Gait Pathology / Abnormal** states.

Built for clinical evaluators, biomechanists, and healthcare practitioners, the system bridges raw patient video feeds (from smartphone recordings, clinical cameras, or live webcams) with medical-grade biomechanical telemetry, 3D skeletal tracking, and an ensemble of gradient-boosted decision trees paired with a deep temporal sequence network.

---

## Architecture & System Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           GAITSCREEN AI PIPELINE                            │
└─────────────────────────────────────────────────────────────────────────────┘
                                       │
     ┌─────────────────────────────────┴─────────────────────────────────┐
     ▼                                                                   ▼
[ Module 1: Provenance & Augmentation ]               [ Module 2: 33 Clinical Markers & Models ]
• Incremental Auto-Sync Scanner                       • Frequency (FFT, Harmonic Ratio, Entropy)
• 1,320 Videos (660 Normal, 660 Abnormal)             • Kinematic Derivatives (Velocity & Jerk)
• 15 Gait Sub-States (incl. jaust_abnormal)           • Phase-Space (Poincaré SD1/SD2, Pelvic Obliquity)
• Hierarchical storage & Lineage JSON                 • CatBoost + LightGBM + XGBoost + RF + BiLSTM-TCN
• Exact 50:50 class balance                           • Stratified Group 5-Fold CV (AUC = 0.9551)
     │                                                                   │
     └─────────────────────────────────┬─────────────────────────────────┘
                                       │
     ┌─────────────────────────────────┴─────────────────────────────────┐
     ▼                                                                   ▼
[ Module 3: Real-Time Live Streaming ]                [ Module 4: Evaluator Presentation Flow ]
• WebSocket /ws/live-gait                             • Step 1: Wide Input Strip & Sample Carousel
• WebRTC / HTML5 MediaDevices (Webcam / Phone)        • Step 2: Dual Comparative Theater (Slow-Mo 0.5x)
• 75-frame (~3s) Rolling Circular Buffer              • Step 3: Glowing Verdict & Clinical Anomaly Flags
• Real-time Joint Angles HUD & Rolling Confidence     • Step 4: 16+ Telemetry Cards & Radar Chart
• Sub-50ms latency per frame                          • Step 5: Searchable Dataset Lineage Explorer
```

---

## 1. Module Architecture & Specifications

### Module 1: Incremental Augmentation & Provenance Lineage Tracker
- **Incremental Auto-Sync**: The scanner monitors `gait dataset` across `normal_walking_data` and `abnormal_walking_data`. When new videos are introduced (e.g. into `just_abnormal/`), the system dynamically augments **only the new videos** to maintain exact 50:50 balance across classes.
- **Hierarchical Storage**: Augmented videos are organized cleanly by class and specific gait sub-type:
  `augmented_videos/<class>/<gait_substate>/<original_video_id>_aug<idx>.mp4`
- **15 Clinical Gait States Tracked**:
  1. `normal_front_view` (Healthy Coronal)
  2. `normal_side_view` (Healthy Sagittal)
  3. `jaust_abnormal` (*Newly integrated*, e.g. unclassified pathological gait)
  4. `drag_front` (Foot drag anterior)
  5. `drag_side` (Foot drag lateral)
  6. `left_limp_front` (Left antalgic anterior)
  7. `left_limp_side` (Left antalgic lateral)
  8. `right_limp_front` (Right antalgic anterior)
  9. `right_limp_side` (Right antalgic lateral)
  10. `ataxic_gait` (Cerebellar ataxia)
  11. `diplegic_gait` (Cerebral diplegia / scissoring)
  12. `hemiplegic_gait` (Hemiparetic circumduction)
  13. `myopathic_waddling` (Gluteus medius weakness / Trendelenburg)
  14. `neuropathic_steppage` (Peroneal nerve palsy / high steppage)
  15. `parkinsonian_shuffling` (Basal ganglia deficit / shuffling)
- **Provenance Manifests**: Full lineage tracking in `data/dataset_lineage.json` and `data/augmented_lineage_manifest.csv`.

---

### Module 2: Accuracy Optimization & Clinical Biometrics
- **33 Clinical Biometric Features**:
  1. **Spatiotemporal Dynamics**: Cadence (steps/min), stride length, step width, stride time mean, stride time variability (`stride_time_cv`), stance-to-swing ratio.
  2. **Joint Range of Motion (ROM)**: Hip angle range, knee angle range, ankle angle range, arm swing amplitude.
  3. **Kinematic Derivatives & Jerk**: Knee angular velocity ($d\theta/dt$), knee angular acceleration/jerk ($d^2\theta/dt^2$), ankle angular velocity, ankle angular acceleration/jerk.
  4. **Phase-Space & Dynamic Stability**: Pelvic obliquity tilt mean & standard deviation (Trendelenburg indicator), foot strike angle, terminal stance push-off angle, Poincaré plot dispersion ($SD_1$, $SD_2$, and $SD_1/SD_2$ ratio).
  5. **Frequency & Rhythm Domain (FFT & Harmonics)**: Dominant gait frequency peak (Hz), spectral energy ratio, harmonic ratio (locomotor smoothness), spectral entropy.
  6. **Bilateral Asymmetry**: Bilateral symmetry index (SI $\%$), limb phase lag.
- **Deep Sequential Model (`DeepGaitTemporalNet`)**:
  - 1D-Temporal Convolutional Network (TCN) capturing inter-joint co-movement over 5-frame receptive fields.
  - Bidirectional LSTM capturing long-range stride phase transitions.
  - Self-attention pooling weighting salient gait phases (heel strikes, push-offs, spastic hitches).
- **Hybrid Meta-Learner**: Blends tabular gradient boosters (**CatBoost**, **LightGBM**, **XGBoost**, **Tuned Random Forest**) with the deep sequence model.
- **Validation Results (Stratified Group 5-Fold CV by patient ID)**:
  - **ROC-AUC**: **0.9551** (Individual folds up to **0.9794**)
  - **Precision**: **93.33%**
  - **Generalization Accuracy**: Up to **94.03%** on unseen patient test splits
  - **Zero Data Leakage**: Augmented clips from the same raw video never appear in both train and validation splits.

---

### Module 3: Real-Time Live Streaming (WebRTC & WebSockets)
- **Live Camera Stream**: Uses HTML5 `navigator.mediaDevices.getUserMedia` to access any connected desktop webcam or mobile smartphone camera.
- **WebSocket Protocol (`/ws/live-gait`)**:
  - Full-duplex client-to-server video streaming at 24–30 FPS.
  - MediaPipe Pose extraction on incoming frames.
  - Real-time canvas skeletal overlay with color-coded joint connections.
  - Instant joint angle telemetry HUD (left knee, right knee, forward trunk lean).
  - 75-frame (~3s) circular buffer computing rolling biomechanical metrics and streaming continuous live diagnosis (`NORMAL` vs `ABNORMAL`) with an animated confidence gauge.

---

### Module 4: Industry-Grade Dashboard UI (Evaluator Flow)
The web user interface (`static/index.html`) is structured in a 5-step clinical evaluation sequence:
1. **Step 1: Input & Preloaded Sample Strip**:
   - Wide dropzone for drag-and-drop patient MP4 videos.
   - Live Camera streaming toggle.
   - 12 preloaded clinical demo tiles with thumbnail badges (Healthy Normal, Antalgic Limps, Foot Drag, Parkinsonian, Ataxic, Diplegic, and newly added **Just Abnormal**).
2. **Step 2: Dual Comparative Video Theater**:
   - **Left Player**: Raw patient walking video with play, pause, 0.5x slow-motion, and interactive scrub bar.
   - **Right Player**: MediaPipe 3D Skeleton tracking with live joint angles and tracking HUD.
3. **Step 3: Clinical Diagnostic Verdict Banner**:
   - High-visibility glowing diagnosis badge (`HEALTHY NORMAL` vs `GAIT PATHOLOGY`).
   - Animated confidence percentage bar.
   - Real-time diagnostic anomaly flags (e.g. *Severe Bilateral Asymmetry*, *Excessive Forward Lean*, *Spastic Knee Jerk*, *Ataxic Timing Irregularity*).
4. **Step 4: Biomechanical Telemetry & Interactive Charts**:
   - 16+ clinical metric telemetry cards with physiological reference intervals, units, and deviation indicators.
   - Interactive Radar chart comparing the patient's gait profile against a healthy baseline across 6 biomechanical axes.
5. **Step 5: Lineage & Dataset Explorer**:
   - Searchable table of all 1,320 augmented dataset items with original parent ID, root class, gait state, applied transformations, and keypoint paths.
   - One-click "Sync New Videos" button triggering backend incremental augmentation.

---

## 2. Directory Structure

```
gait_3v/
├── app.py                           # FastAPI backend server with REST & WebSocket APIs
├── run_all.py                       # Master execution pipeline (Stages 1-4)
├── start_ui.bat                     # Windows batch launcher (opens browser + server)
├── start_ui.ps1                     # PowerShell launcher script
├── test_verification.py             # End-to-end verification test suite
├── pipeline/
│   ├── config.py                    # Global configuration, 33 feature definitions, states & ranges
│   ├── video_augmenter.py           # Incremental augmentation engine & lineage tracker
│   ├── pose_extractor.py            # MediaPipe 3D pose extraction with hierarchical caching
│   ├── feature_extractor.py         # 33 Clinical biometric features extraction
│   ├── deep_temporal_model.py       # PyTorch 1D-TCN + BiLSTM + Attention sequence network
│   ├── train_classifier.py          # Multi-model ensemble, Group CV, evaluation & report generation
│   └── live_stream.py               # Real-time WebSocket live camera streaming engine
├── data/
│   ├── gait_features.csv            # Extracted 33-feature dataset (1,320 rows)
│   ├── dataset_lineage.json         # Master lineage JSON tracking all 1,320 videos
│   ├── augmented_lineage_manifest.csv # CSV lineage manifest
│   ├── augmented_video_manifest.csv # Video paths & class mappings
│   ├── pose_extraction_manifest.csv # Pose extraction cache map
│   ├── confusion_matrix.png         # High-resolution Group 5-Fold confusion matrix
│   ├── roc_curves.png               # ROC-AUC validation curves
│   ├── feature_importance.png       # Top 20 clinical biometric feature ranking
│   └── classification_report.txt    # Detailed benchmark report
├── models/
│   ├── gait_classifier_bundle.joblib# Trained ensemble model bundle (CatBoost, LightGBM, XGBoost, RF)
│   └── deep_temporal_model.pt       # Trained Deep Temporal BiLSTM-TCN PyTorch weights
├── static/
│   └── index.html                   # Industry-grade single-page clinical dashboard UI
└── gait dataset/                    # Raw original video dataset
    ├── normal_walking_data/
    └── abnormal_walking_data/
        └── camera_recording/
            └── just_abnormal/       # Newly supported gait sub-type folder
```

---

## 3. Quick Start & Execution Guide

### 1. Launching the Web Application
Double-click `start_ui.bat` or run in terminal:
```bash
python app.py
```
Then navigate your browser to: **`http://localhost:8000`**

### 2. Running End-to-End Verification Test
To verify the entire production stack (lineage, models, 33 features, real video analysis, and live streaming session):
```bash
python test_verification.py
```

### 3. Running the Master Pipeline
To execute the complete 4-stage pipeline from scratch:
```bash
python run_all.py --stage all
```
Or run individual stages:
```bash
python run_all.py --stage augment   # Incremental augmentation & lineage sync
python run_all.py --stage pose      # MediaPipe pose extraction
python run_all.py --stage features  # 33 Feature extraction
python run_all.py --stage train     # Multi-model & Deep BiLSTM-TCN training
```

---

## 4. REST & WebSocket API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the single-page clinical dashboard UI |
| `/api/sample-videos` | `GET` | Returns catalog of 12 preloaded clinical demo videos |
| `/api/raw-sample/{id}`| `GET` | Streams raw MP4 video for the comparative left player |
| `/api/analyze-sample` | `POST` | Analyzes a selected preloaded sample (returns 33 features & verdict) |
| `/api/analyze-video`  | `POST` | Upload and analyze an evaluator's custom MP4 patient video |
| `/api/lineage`        | `GET` | Returns dataset statistics, sub-state breakdown, and video lineage |
| `/api/sync-dataset`   | `POST` | Triggers incremental scanner to detect, augment & balance new videos |
| `/api/model-info`     | `GET` | Returns model benchmark metrics, Group CV scores, and report text |
| `/api/plots/{name}`   | `GET` | Serves evaluation plots (`confusion_matrix.png`, `roc_curves.png`, etc.) |
| `/ws/live-gait`       | `WebSocket` | Real-time live camera streaming and sliding-window gait inference |

---

## 5. Clinical Metric Reference Table

| Metric | Physiological Normal Range | Unit | Diagnostic Significance |
| :--- | :---: | :---: | :--- |
| `cadence_spm` | 95.0 – 128.0 | steps/min | Detects bradykinesia, festination, or antalgic hesitation |
| `stride_length` | 0.85 – 1.45 | norm | Reduced in parkinsonian shuffling and paretic drop-foot |
| `step_width` | 0.08 – 0.22 | norm | Widened in cerebellar ataxic and sensory ataxia gaits |
| `stride_time_mean` | 0.90 – 1.25 | s | Temporal stride duration |
| `stride_time_cv` | 0.8 – 6.5 | % | Gait variability; values >6.5% flag ataxic irregularity |
| `symmetry_index` | 0.0 – 12.0 | % | Bilateral limb asymmetry; >12.0% indicates unilateral limp |
| `hip_angle_range` | 28.0 – 48.0 | deg | Restricted in spastic diplegia or stiff hip joints |
| `knee_angle_range` | 45.0 – 68.0 | deg | Restricted in stiff-knee or circumduction gaits |
| `ankle_angle_range`| 18.0 – 38.0 | deg | Reduced in foot drop, neuropathic steppage, or contracture |
| `knee_jerk_mean` | 80.0 – 400.0 | deg/s² | Flags spastic catches and jerky knee extensions |
| `ankle_jerk_mean` | 100.0 – 450.0 | deg/s² | Detects sudden foot slapping and compensatory drops |
| `trunk_lean_mean` | 25.0 – 48.0 | deg | Flags stooped posture (Parkinson's or cerebral palsy) |
| `pelvic_obliquity_std`| 0.5 – 4.0 | deg | Pelvic sway; elevated in Trendelenburg / waddling gaits |
| `harmonic_ratio` | 2.0 – 4.5 | ratio | Locomotor rhythmicity & smoothness (FFT harmonics) |
| `spectral_entropy`| 1.0 – 2.8 | bits | Signal complexity; chaotic walking elevates entropy |
| `dominant_frequency`| 0.8 – 2.2 | Hz | Primary stride frequency |
| `poincare_sd1_sd2` | 0.35 – 0.85 | ratio | Stride interval dispersion in phase-space |

---

## 6. System Requirements
- **OS**: Windows 10/11, Linux, or macOS
- **Python**: 3.10 – 3.12
- **Core Libraries**: PyTorch, OpenCV, MediaPipe, LightGBM, CatBoost, XGBoost, Scikit-Learn, SciPy, FastAPI, Uvicorn, Chart.js.
- **Hardware**: Standard multi-core CPU (no dedicated GPU required; deep sequence model is optimized for fast sub-second CPU inference).

---

## License & Medical Disclaimer
*GaitScreen AI is designed for research, educational, and clinical screening assistance. It does not replace comprehensive medical evaluations by certified neurologists, physical therapists, or orthopedic specialists.*
