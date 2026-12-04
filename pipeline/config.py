"""Configuration, Paths, and Biomechanical Constants for GaitScreen AI Clinical Platform."""

from pathlib import Path

# Base Paths
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "gait dataset"
AUGMENTED_DIR = ROOT_DIR / "augmented_videos"
KEYPOINTS_DIR = AUGMENTED_DIR / "keypoints"
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
TEMP_DIR = ROOT_DIR / "temp_uploads"
STATIC_DIR = ROOT_DIR / "static"

# Ensure all primary working directories exist
for d in [DATA_DIR, MODELS_DIR, TEMP_DIR, STATIC_DIR, KEYPOINTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Key Model & Manifest Paths
POSE_MODEL_FULL_PATH = MODELS_DIR / "pose_landmarker_full.task"
POSE_MODEL_LITE_PATH = MODELS_DIR / "pose_landmarker_lite.task"
POSE_MODEL_PATH = POSE_MODEL_FULL_PATH if POSE_MODEL_FULL_PATH.exists() else POSE_MODEL_LITE_PATH
MODEL_BUNDLE_PATH = MODELS_DIR / "gait_classifier_bundle.joblib"
DEEP_MODEL_PATH = MODELS_DIR / "deep_temporal_model.pt"

MANIFEST_CSV_PATH = DATA_DIR / "augmented_video_manifest.csv"
LINEAGE_MANIFEST_CSV = DATA_DIR / "augmented_lineage_manifest.csv"
LINEAGE_JSON_PATH = DATA_DIR / "dataset_lineage.json"
POSE_MANIFEST_CSV = DATA_DIR / "pose_extraction_manifest.csv"
FEATURE_CSV_PATH = DATA_DIR / "gait_features.csv"

# Video extensions
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Primary Classification Classes (70% abnormal / 30% normal training focus)
CLASS_NORMAL = "normal"
CLASS_ABNORMAL = "abnormal"
CLASSES = [CLASS_NORMAL, CLASS_ABNORMAL]
CLASS_TO_INT = {CLASS_NORMAL: 0, CLASS_ABNORMAL: 1}
INT_TO_CLASS = {0: CLASS_NORMAL, 1: CLASS_ABNORMAL}
ABNORMAL_TRAINING_FOCUS_WEIGHT = 0.70
NORMAL_TRAINING_FOCUS_WEIGHT = 0.30

# Clinical Gait Sub-Type States
STATE_NORMAL_FRONT = "normal_front_view"
STATE_NORMAL_SIDE = "normal_side_view"

STATE_JUST_ABNORMAL = "jaust_abnormal"
STATE_DRAG_FRONT = "drag_front"
STATE_DRAG_SIDE = "drag_side"
STATE_LEFT_LIMP_FRONT = "left_limp_front"
STATE_LEFT_LIMP_SIDE = "left_limp_side"
STATE_RIGHT_LIMP_FRONT = "right_limp_front"
STATE_RIGHT_LIMP_SIDE = "right_limp_side"
STATE_ATAXIC = "ataxic_gait"
STATE_DIPLEGIC = "diplegic_gait"
STATE_HEMIPLEGIC = "hemiplegic_gait"
STATE_MYOPATHIC = "myopathic_waddling"
STATE_NEUROPATHIC = "neuropathic_steppage"
STATE_PARKINSONIAN = "parkinsonian_shuffling"

ALL_GAIT_STATES = [
    STATE_NORMAL_FRONT,
    STATE_NORMAL_SIDE,
    STATE_JUST_ABNORMAL,
    STATE_DRAG_FRONT,
    STATE_DRAG_SIDE,
    STATE_LEFT_LIMP_FRONT,
    STATE_LEFT_LIMP_SIDE,
    STATE_RIGHT_LIMP_FRONT,
    STATE_RIGHT_LIMP_SIDE,
    STATE_ATAXIC,
    STATE_DIPLEGIC,
    STATE_HEMIPLEGIC,
    STATE_MYOPATHIC,
    STATE_NEUROPATHIC,
    STATE_PARKINSONIAN,
]

# Specific trained abnormal syndromes (9 cataloged clinical subtypes)
SPECIFIC_SUBTYPE_KEYS = [
    "ataxic_gait",
    "diplegic_gait",
    "foot_drag",
    "hemiplegic_gait",
    "left_limp",
    "myopathic_waddling",
    "neuropathic_steppage",
    "parkinsonian_shuffling",
    "right_limp",
]

# Core 6 clinical pathological gait syndromes highlighted for focused training
CORE_SIX_GAIT_TYPES = [
    "ataxic_gait",
    "diplegic_gait",
    "hemiplegic_gait",
    "myopathic_waddling",
    "neuropathic_steppage",
    "parkinsonian_shuffling",
]

STATE_DISPLAY_NAMES = {
    STATE_NORMAL_FRONT: "Healthy Gait (Front Coronal)",
    STATE_NORMAL_SIDE: "Healthy Gait (Side Sagittal)",
    STATE_JUST_ABNORMAL: "Unspecified Abnormal Walking Pattern",
    STATE_DRAG_FRONT: "Foot Drag Pathology (Coronal)",
    STATE_DRAG_SIDE: "Foot Drag Pathology (Sagittal)",
    STATE_LEFT_LIMP_FRONT: "Left Antalgic Limp (Coronal)",
    STATE_LEFT_LIMP_SIDE: "Left Antalgic Limp (Sagittal)",
    STATE_RIGHT_LIMP_FRONT: "Right Antalgic Limp (Coronal)",
    STATE_RIGHT_LIMP_SIDE: "Right Antalgic Limp (Sagittal)",
    STATE_ATAXIC: "Cerebellar Ataxic Gait",
    STATE_DIPLEGIC: "Cerebral Diplegic / Scissoring Gait",
    STATE_HEMIPLEGIC: "Hemiplegic Circumduction Gait",
    STATE_MYOPATHIC: "Myopathic Waddling Gait",
    STATE_NEUROPATHIC: "Neuropathic Steppage Gait",
    STATE_PARKINSONIAN: "Parkinsonian Shuffling Gait",
}

# Comprehensive Clinical Biometric Feature Columns (Upright-aligned & Side-aware)
FEATURE_COLUMNS = [
    # 1. Spatiotemporal & Rhythm (6)
    "cadence_spm",
    "stride_length",
    "step_width",
    "stride_time_mean",
    "stride_time_cv",
    "stance_swing_ratio",
    # 2. Bilateral & Side-Specific Joint Range of Motion (12)
    "hip_angle_range",
    "left_hip_rom",
    "right_hip_rom",
    "hip_rom_diff",
    "knee_angle_range",
    "left_knee_rom",
    "right_knee_rom",
    "knee_rom_diff",
    "ankle_angle_range",
    "left_ankle_rom",
    "right_ankle_rom",
    "ankle_rom_diff",
    # 3. Trunk Posture & Pelvic Stability (6)
    "trunk_lean_mean",
    "trunk_lean_std",
    "trunk_forward_lean",
    "trunk_lateral_sway",
    "pelvic_obliquity_mean",
    "pelvic_obliquity_std",
    # 4. Kinematic Derivatives & Jerk (5)
    "knee_angular_velocity_max",
    "knee_jerk_mean",
    "ankle_angular_velocity_max",
    "ankle_jerk_mean",
    "hip_angular_velocity_max",
    # 5. Side-Specific Foot Clearance, Arm Swing & Gait Syndrome Markers (15)
    "foot_strike_angle",
    "push_off_angle",
    "left_foot_clearance",
    "right_foot_clearance",
    "foot_clearance_mean",
    "foot_clearance_diff",
    "left_arm_swing",
    "right_arm_swing",
    "arm_swing_mean",
    "arm_swing_asymmetry",
    "arm_swing_diff",
    "knee_scissoring_ratio",
    "high_knee_lift_index",
    "circumduction_lateral_arc",
    "shuffling_index",
    # 6. Phase-Space & Spectral Harmonics (7)
    "poincare_sd1",
    "poincare_sd2",
    "poincare_ratio",
    "dominant_freq_hz",
    "spectral_energy_ratio",
    "harmonic_ratio",
    "spectral_entropy",
    # 7. Bilateral Limb Speed & Asymmetry Telemetry (15)
    "symmetry_index",
    "step_length_asymmetry",
    "left_step_excursion",
    "right_step_excursion",
    "ankle_speed_mean",
    "ankle_speed_max",
    "left_ankle_speed",
    "right_ankle_speed",
    "ankle_speed_diff",
    "left_stance_ratio",
    "right_stance_ratio",
    "stance_ratio_diff",
    "vertical_com_range",
    "hip_rom_asym_pct",
    "knee_rom_asym_pct",
    "ankle_rom_asym_pct",
    "circumduction_asymmetry",
    "hemi_vs_waddling_ratio",
    "steppage_asymmetry",
]


def classify_metric_severity(val: float, rmin: float, rmax: float) -> str:
    """Classify a biomechanical marker into 3 tiers: 'normal' (green), 'mild' (yellow), 'severe' (red)."""
    if rmin <= val <= rmax:
        return "normal"
    dev = (rmin - val) if val < rmin else (val - rmax)
    span = max(abs(rmax - rmin), abs(rmax) * 0.4, 1e-4)
    if dev <= 0.30 * span:
        return "mild"
    return "severe"

# Focused Core Metrics Mainly Required for Prediction & Clinical Justification (10 Primary Markers)
PRIMARY_METRIC_KEYS = [
    "cadence_spm",
    "stride_length",
    "step_width",
    "stride_time_cv",
    "symmetry_index",
    "trunk_forward_lean",
    "trunk_lateral_sway",
    "knee_angle_range",
    "arm_swing_mean",
    "foot_clearance_mean",
]

# Clinical Reference Ranges for Normal Physiological Gait (calibrated from upright-aligned empirical healthy baseline)
METRIC_REFERENCE_RANGES = {
    "cadence_spm": {"min": 85.0, "max": 155.0, "unit": "steps/min", "label": "Walking Cadence", "primary": True},
    "stride_length": {"min": 0.32, "max": 1.00, "unit": "norm", "label": "Stride Excursion Length", "primary": True},
    "step_width": {"min": 0.12, "max": 0.45, "unit": "norm", "label": "Step Base Width", "primary": True},
    "stride_time_cv": {"min": 0.0, "max": 30.0, "unit": "%", "label": "Stride Rhythm Variability (CV)", "primary": True},
    "symmetry_index": {"min": 0.0, "max": 16.0, "unit": "%", "label": "Left-Right Leg Symmetry Index", "primary": True},
    "trunk_forward_lean": {"min": 0.0, "max": 18.0, "unit": "°", "label": "Trunk Forward Lean (Stoop)", "primary": True},
    "trunk_lateral_sway": {"min": 0.0, "max": 8.5, "unit": "°", "label": "Lateral Trunk Sway", "primary": True},
    "knee_angle_range": {"min": 24.0, "max": 85.0, "unit": "°", "label": "Knee Flexion Range (ROM)", "primary": True},
    "arm_swing_mean": {"min": 0.35, "max": 1.30, "unit": "norm", "label": "Arm Swing Amplitude", "primary": True},
    "foot_clearance_mean": {"min": 0.22, "max": 0.95, "unit": "norm", "label": "Foot Ground Clearance", "primary": True},
    # Secondary / Side-Specific & Technical Markers (available in detailed breakdown & CSV)
    "left_knee_rom": {"min": 24.0, "max": 85.0, "unit": "°", "label": "Left Knee ROM", "primary": False},
    "right_knee_rom": {"min": 24.0, "max": 85.0, "unit": "°", "label": "Right Knee ROM", "primary": False},
    "left_ankle_rom": {"min": 22.0, "max": 75.0, "unit": "°", "label": "Left Ankle ROM", "primary": False},
    "right_ankle_rom": {"min": 22.0, "max": 75.0, "unit": "°", "label": "Right Ankle ROM", "primary": False},
    "left_foot_clearance": {"min": 0.20, "max": 0.95, "unit": "norm", "label": "Left Foot Clearance", "primary": False},
    "right_foot_clearance": {"min": 0.20, "max": 0.95, "unit": "norm", "label": "Right Foot Clearance", "primary": False},
    "left_arm_swing": {"min": 0.32, "max": 1.30, "unit": "norm", "label": "Left Arm Swing", "primary": False},
    "right_arm_swing": {"min": 0.32, "max": 1.30, "unit": "norm", "label": "Right Arm Swing", "primary": False},
    "hip_angle_range": {"min": 14.0, "max": 85.0, "unit": "°", "label": "Hip Flexion Range", "primary": False},
    "ankle_angle_range": {"min": 22.0, "max": 75.0, "unit": "°", "label": "Ankle Excursion Range", "primary": False},
    "pelvic_obliquity_std": {"min": 0.0, "max": 18.0, "unit": "°", "label": "Pelvic Obliquity (Trendelenburg)", "primary": False},
    "arm_swing_asymmetry": {"min": 0.0, "max": 28.0, "unit": "%", "label": "Arm Swing Asymmetry", "primary": False},
    "knee_jerk_mean": {"min": 0.0, "max": 1800.0, "unit": "°/s²", "label": "Knee Jerk / Spasticity", "primary": False},
    "ankle_jerk_mean": {"min": 0.0, "max": 2000.0, "unit": "°/s²", "label": "Ankle Jerk / Foot Slap", "primary": False},
    "harmonic_ratio": {"min": 0.15, "max": 8.0, "unit": "ratio", "label": "Locomotor Smoothness HR", "primary": False},
    "stance_swing_ratio": {"min": 0.15, "max": 0.75, "unit": "ratio", "label": "Stance/Swing Ratio", "primary": False},
}
