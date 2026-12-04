"""Multi-Model Gait Defect Sub-Type Classifier & Clinical Explanation Engine.

Trains a Soft-Voting Ensemble (CatBoost + LightGBM + XGBoost + Tuned Random Forest)
on all 9 cataloged clinical abnormal gait syndromes with subject-group & rare-class balancing.

Features:
- Predicts specific trained gait types even at lower confidence on unseen videos
- Surfaces multi-type similarity scores when features overlap between 2+ gait syndromes
- Builds side-specific (Left vs Right leg & arm/trunk) movement analysis
- Compares captured patient kinematics directly against Healthy Normal walking style
- Generates evidence-based clinical justification for every detected abnormality
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from pipeline.config import (
    CORE_SIX_GAIT_TYPES,
    DATA_DIR,
    FEATURE_COLUMNS,
    METRIC_REFERENCE_RANGES,
    MODELS_DIR,
    SPECIFIC_SUBTYPE_KEYS,
    classify_metric_severity,
)

SUBTYPE_MODEL_PATH = MODELS_DIR / "gait_subtype_classifier.joblib"

SUBTYPE_DESCRIPTIONS = {
    "foot_drag": {
        "title": "Foot Drag Pathology",
        "description": "Distal lower-extremity weakness or peroneal deficit causing reduced foot ground clearance and toe dragging during swing.",
        "pathophysiology": "Impaired ankle dorsiflexion during swing phase (peroneal nerve palsy, L5 radiculopathy, or distal weakness) prevents clean toe clearance, producing ground drag or compensatory hip hiking.",
        "kinematic_hallmarks": "Reduced foot clearance on the affected limb, restricted ankle dorsiflexion ROM, elevated ankle deceleration jerk, and asymmetric swing velocity.",
        "clinical_assessment": "Consistent with unilateral peripheral neuropathy, common fibular nerve compression, or distal motor deficit.",
        "rehabilitation_guidance": "Ankle-Foot Orthosis (AFO) evaluation, functional electrical stimulation (FES) of tibialis anterior, and dorsiflexor strengthening.",
    },
    "left_limp": {
        "title": "Left Antalgic Limp",
        "description": "Unilateral antalgic gait characterized by shortened stance phase, load avoidance, and altered swing kinematics on the left leg.",
        "pathophysiology": "Protective load-avoidance mechanism due to pain or instability in the left hip, knee, or foot, shortening left-limb stance and transferring weight rapidly to the right leg.",
        "kinematic_hallmarks": "Asymmetric Left vs Right stance duration and swing velocity, elevated Bilateral Symmetry Index (>14%), and compensatory trunk sway.",
        "clinical_assessment": "Commonly linked to left-sided joint osteoarthritis, acute sprain, meniscal injury, or plantar/ankle pain.",
        "rehabilitation_guidance": "Targeted offloading, contralateral assistive cane evaluation, closed-chain balance retraining, and left hip/knee stabilization.",
    },
    "right_limp": {
        "title": "Right Antalgic Limp",
        "description": "Unilateral antalgic gait with abrupt load release and altered swing/stance kinematics on the right lower limb.",
        "pathophysiology": "Antalgic adaptation minimizing painful weight-bearing stress on the right leg by truncating right stance time and accelerating contralateral swing.",
        "kinematic_hallmarks": "Right-sided stance/swing asymmetry, elevated Bilateral Symmetry Index (>14%), and asymmetric right knee/ankle excursion.",
        "clinical_assessment": "Consistent with right-sided articular inflammation, cartilage wear, stress injury, or tendinopathy.",
        "rehabilitation_guidance": "Biomechanical gait retraining, aquatic unloading therapy, and progressive right lower-limb strength conditioning.",
    },
    "parkinsonian_shuffling": {
        "title": "Parkinsonian Shuffling Pattern",
        "description": "Shortened shuffling strides, reduced bilateral arm swing (hypokinesia), reduced foot clearance, and stooped forward trunk posture.",
        "pathophysiology": "Basal ganglia dopaminergic dysfunction producing extrapyramidal bradykinesia, axial rigidity, impaired automaticity, and diminished pendulum arm swing.",
        "kinematic_hallmarks": "Shortened stride excursion, diminished bilateral arm swing amplitude, low foot ground clearance (shuffling), forward trunk stoop, and rapid/festinating cadence.",
        "clinical_assessment": "Characteristic of Idiopathic Parkinson's Disease or parkinsonian gait syndromes.",
        "rehabilitation_guidance": "Rhythmic auditory/visual cueing to lengthen steps, high-amplitude movement therapy (LSVT BIG), and axial posture extension drills.",
    },
    "ataxic_gait": {
        "title": "Cerebellar Ataxic Pattern",
        "description": "Wide-based, unsteady stepping with irregular stride timing dispersion, lateral trunk sway, and balance instability.",
        "pathophysiology": "Cerebellar or spinocerebellar proprioceptive dysfunction causing dysmetria, impaired inter-joint timing, and erratic center-of-mass trajectories.",
        "kinematic_hallmarks": "Elevated Stride Rhythm Variability (CV >12%), wide step base, increased lateral trunk sway instability, and elevated Poincaré SD1/SD2 dispersion.",
        "clinical_assessment": "Indicative of cerebellar pathology, demyelinating cerebellar lesions, or sensory ataxia.",
        "rehabilitation_guidance": "Dynamic balance stabilization, core proprioceptive training, dual-task locomotor practice, and assistive stability aids.",
    },
    "diplegic_gait": {
        "title": "Cerebral Diplegic / Scissoring Pattern",
        "description": "Bilateral lower-limb stiffness/spasticity with restricted knee excursion, narrow/scissoring knee clearance, and equinus tendencies.",
        "pathophysiology": "Bilateral corticospinal upper motor neuron spasticity causing adductor hypertonia (scissoring) and hamstring/gastrocnemius stiffness.",
        "kinematic_hallmarks": "Bilateral restricted knee flexion ROM, low medial knee separation (scissoring ratio), elevated knee angular jerk, and shortened stride length.",
        "clinical_assessment": "Observed in spastic diplegic cerebral palsy or bilateral pyramidal tract involvement.",
        "rehabilitation_guidance": "Spasticity management, targeted stretching, functional electrical stimulation, and bilateral gait symmetry conditioning.",
    },
    "hemiplegic_gait": {
        "title": "Hemiplegic Circumduction Pattern",
        "description": "Unilateral spastic limb stiffness causing lateral semicircular leg circumduction swing and asymmetric upper-limb arm swing.",
        "pathophysiology": "Unilateral upper motor neuron lesion (e.g. stroke) producing lower-limb extensor synergy and upper-limb flexor posturing on the affected side.",
        "kinematic_hallmarks": "Marked Left-Right leg and arm swing asymmetry, elevated lateral ankle circumduction arc during swing, and asymmetric knee flexion ROM.",
        "clinical_assessment": "Classic pattern following unilateral hemispheric stroke or focal motor cortex injury.",
        "rehabilitation_guidance": "Task-specific gait training, constraint-induced movement therapy, peroneal FES, and weight-shift symmetry drills.",
    },
    "myopathic_waddling": {
        "title": "Myopathic Waddling Pattern",
        "description": "Proximal pelvic girdle weakness causing contralateral pelvic drop (Trendelenburg sign) and exaggerated side-to-side trunk waddling.",
        "pathophysiology": "Bilateral gluteus medius/minimus weakness impairs pelvic stabilization during single-limb stance, forcing compensatory lateral trunk oscillation.",
        "kinematic_hallmarks": "Elevated pelvic obliquity sway, pronounced lateral trunk oscillation, wide stance base, and rhythmic waddling.",
        "clinical_assessment": "Typical in proximal myopathies, muscular dystrophies, or bilateral hip abductor weakness.",
        "rehabilitation_guidance": "Proximal hip abductor conditioning, pelvic stabilization exercises, and low-impact aquatic gait therapy.",
    },
    "neuropathic_steppage": {
        "title": "Neuropathic Steppage Pattern",
        "description": "Exaggerated high knee/hip lift during swing phase to clear a dropped foot, followed by abrupt distal foot contact.",
        "pathophysiology": "Distal dorsiflexor paralysis forces compensatory excessive hip and knee flexion ('marching' lift) to prevent toe catch during swing.",
        "kinematic_hallmarks": "Elevated high-knee lift index, large hip/knee flexion excursion, and high ankle impact jerk upon ground slap.",
        "clinical_assessment": "Associated with peripheral motor neuropathy, Charcot-Marie-Tooth disease, or bilateral peroneal palsy.",
        "rehabilitation_guidance": "Dynamic carbon-fiber AFO fitting, fall prevention, and sensorimotor distal rehabilitation.",
    },
    "just_abnormal": {
        "title": "Mixed / Atypical Gait Abnormality",
        "description": "Significant biomechanical deviation detected across stride, posture, or limb symmetry.",
        "pathophysiology": "Multi-factorial kinematic disturbance exhibiting deviations across rhythm, symmetry, or postural control.",
        "kinematic_hallmarks": "Combined deviations in stride variability, bilateral symmetry, joint ROM, or trunk stability.",
        "clinical_assessment": "Multifactorial or composite gait impairment.",
        "rehabilitation_guidance": "Multidisciplinary physical therapy assessment and targeted balance/gait conditioning.",
    },
}


class SubtypeEnsembleClassifier:
    """Soft-voting multi-class ensemble for specific gait syndrome classification."""

    def __init__(self, models: list[Any], weights: list[float]):
        self.models = models
        self.weights = np.array(weights, dtype=np.float32)
        self.weights /= np.sum(self.weights)
        self.classes_: np.ndarray = np.array(SPECIFIC_SUBTYPE_KEYS)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        blended = None
        for m, w in zip(self.models, self.weights):
            p = m.predict_proba(X)
            blended = p * w if blended is None else blended + p * w
        assert blended is not None
        return blended / np.maximum(np.sum(blended, axis=1, keepdims=True), 1e-8)


SubtypeEnsembleClassifier.__module__ = "pipeline.subtype_classifier"


def map_gait_state_to_subtype(state: str) -> str:
    s = state.lower()
    if "drag" in s:
        return "foot_drag"
    if "left_limp" in s:
        return "left_limp"
    if "right_limp" in s:
        return "right_limp"
    if "jaust" in s or "just" in s:
        return "just_abnormal"
    if "parkinsonian" in s:
        return "parkinsonian_shuffling"
    if "ataxic" in s:
        return "ataxic_gait"
    if "diplegic" in s:
        return "diplegic_gait"
    if "hemiplegic" in s:
        return "hemiplegic_gait"
    if "myopathic" in s:
        return "myopathic_waddling"
    if "neuropathic" in s:
        return "neuropathic_steppage"
    return "just_abnormal"


def _derive_group(orig_id: str) -> str:
    s = str(orig_id)
    if s.startswith("gavd_") and "__" in s:
        return s.split("__", 1)[0]
    return s


def train_subtype_classifier() -> dict[str, Any]:
    """Train multi-model subtype ensemble on all 9 specific trained abnormal syndromes."""
    csv_path = DATA_DIR / "gait_features.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Feature CSV not found at {csv_path}")

    df = pd.read_csv(csv_path)
    if "valid_frame_ratio" in df.columns:
        df = df[df["valid_frame_ratio"].fillna(1.0) >= 0.45]
    if "duration_s" in df.columns:
        df = df[df["duration_s"].fillna(2.0) >= 1.0]

    # Compute healthy normal baseline statistics for clinical comparison
    norm_df = df[df["label"] == 0]
    cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    normal_baseline = {}
    if len(norm_df) > 0:
        for c in cols:
            normal_baseline[c] = {
                "mean": float(norm_df[c].mean()),
                "std": float(norm_df[c].std() or 1e-4),
                "p10": float(norm_df[c].quantile(0.10)),
                "p90": float(norm_df[c].quantile(0.90)),
            }

    # Train specifically on the 9 cataloged clinical syndromes (prevent jaust_abnormal from drowning them)
    abn = df[df["label"] == 1].copy()
    abn["subtype"] = [map_gait_state_to_subtype(str(s)) for s in abn["gait_state"]]
    spec = abn[abn["subtype"].isin(SPECIFIC_SUBTYPE_KEYS)].copy().reset_index(drop=True)

    X = np.asarray(spec[cols], dtype=np.float32)
    y_str = np.asarray(spec["subtype"])
    classes = sorted(list(np.unique(y_str)))
    cls_to_int = {c: i for i, c in enumerate(classes)}
    y_int = np.array([cls_to_int[s] for s in y_str], dtype=int)

    # Subject-group + rare-class balanced sample weights
    groups = np.array([_derive_group(g) for g in spec["original_video_id"].values])
    _, inv_grp, grp_counts = np.unique(groups, return_inverse=True, return_counts=True)
    grp_w = 1.0 / np.sqrt(grp_counts[inv_grp]).astype(np.float32)

    cls_counts = np.bincount(y_int, minlength=len(classes)).astype(np.float32)
    cls_w = (1.0 / np.power(np.maximum(cls_counts, 1.0), 0.72))[y_int]
    core_boost = np.array(
        [1.45 if s in CORE_SIX_GAIT_TYPES else 0.75 for s in y_str],
        dtype=np.float32,
    )
    sample_w = grp_w * cls_w * core_boost
    sample_w /= float(np.mean(sample_w))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(
        n_estimators=450,
        max_depth=16,
        min_samples_split=2,
        random_state=42,
        n_jobs=4,
    )
    xgb = XGBClassifier(
        n_estimators=450,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=4,
    )
    lgb = LGBMClassifier(
        n_estimators=450,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        verbose=-1,
        n_jobs=4,
    )
    cat = CatBoostClassifier(
        iterations=450,
        depth=6,
        learning_rate=0.05,
        random_seed=42,
        thread_count=4,
        verbose=0,
    )

    print(f"Training Multi-Model Subtype Ensemble on {len(spec)} syndrome records ({len(classes)} trained gait types)...")
    rf.fit(X_scaled, y_int, sample_weight=sample_w)
    xgb.fit(X_scaled, y_int, sample_weight=sample_w)
    lgb.fit(X_scaled, y_int, sample_weight=sample_w)
    cat.fit(X_scaled, y_int, sample_weight=sample_w)

    ensemble = SubtypeEnsembleClassifier(
        models=[rf, xgb, lgb, cat],
        weights=[0.20, 0.25, 0.25, 0.30],
    )
    ensemble.classes_ = np.array(classes)

    # Open-Set Specificity Gate: distinguish 9 Specific Trained Syndromes (1) vs Unspecified/General Abnormal (0 = just_abnormal)
    gen_abn = abn[abn["subtype"] == "just_abnormal"].copy()
    specificity_bundle = None
    if len(gen_abn) >= 30:
        spec_y_bin = np.concatenate([np.ones(len(spec), dtype=int), np.zeros(len(gen_abn), dtype=int)])
        spec_df_all = pd.concat([spec, gen_abn], ignore_index=True)
        X_spec_gate = np.asarray(spec_df_all[cols], dtype=np.float32)
        gate_scaler = StandardScaler()
        X_spec_scaled = gate_scaler.fit_transform(X_spec_gate)
        gate_groups = np.array([_derive_group(g) for g in spec_df_all["original_video_id"].values])
        _, inv_gg, gg_cnts = np.unique(gate_groups, return_inverse=True, return_counts=True)
        gg_w = 1.0 / np.sqrt(gg_cnts[inv_gg]).astype(np.float32)
        n_pos = max(float(np.sum(gg_w[spec_y_bin == 1])), 1.0)
        n_neg = max(float(np.sum(gg_w[spec_y_bin == 0])), 1.0)
        # Equal 50/50 mass so neither specific nor general dominates blindly
        gg_w[spec_y_bin == 1] *= 0.50 / n_pos
        gg_w[spec_y_bin == 0] *= 0.50 / n_neg
        gg_w /= float(np.mean(gg_w))

        gate_cat = CatBoostClassifier(iterations=320, depth=6, learning_rate=0.05, random_seed=42, thread_count=4, verbose=0)
        gate_rf = RandomForestClassifier(n_estimators=300, max_depth=14, random_state=42, n_jobs=4)
        gate_cat.fit(X_spec_scaled, spec_y_bin, sample_weight=gg_w)
        gate_rf.fit(X_spec_scaled, spec_y_bin, sample_weight=gg_w)
        specificity_bundle = {"scaler": gate_scaler, "cat": gate_cat, "rf": gate_rf}
        print(f"Trained Open-Set Specificity Gate ({len(spec)} Specific Syndromes vs {len(gen_abn)} General Abnormal).")

    bundle = {
        "model": ensemble,
        "scaler": scaler,
        "feature_columns": cols,
        "classes": classes,
        "normal_baseline": normal_baseline,
        "specificity_gate": specificity_bundle,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, SUBTYPE_MODEL_PATH)
    print(f"Saved Multi-Model Subtype Ensemble to {SUBTYPE_MODEL_PATH} ({len(classes)} trained gait syndromes)")
    return bundle


_SUBTYPE_BUNDLE: dict[str, Any] | None = None


def get_subtype_bundle(force_reload: bool = False) -> dict[str, Any]:
    global _SUBTYPE_BUNDLE
    if _SUBTYPE_BUNDLE is not None and not force_reload:
        return _SUBTYPE_BUNDLE

    if not SUBTYPE_MODEL_PATH.exists():
        _SUBTYPE_BUNDLE = train_subtype_classifier()
    else:
        loaded = joblib.load(SUBTYPE_MODEL_PATH)
        if isinstance(loaded, dict) and loaded.get("classes") and "just_abnormal" not in loaded["classes"]:
            _SUBTYPE_BUNDLE = loaded
        else:
            _SUBTYPE_BUNDLE = train_subtype_classifier()
    return _SUBTYPE_BUNDLE or {}


def _apply_kinematic_calibration(
    combined_dict: dict[str, float],
    feats: dict[str, float],
    rcnn_info: dict[str, Any] | None = None,
) -> tuple[dict[str, float], set[str]]:
    """Refine multi-modal subtype probabilities using verified unilateral/bilateral biomechanics.

    Returns (calibrated_dict, strong_matched_keys).
    """
    cal = {k: max(float(v), 0.5) for k, v in combined_dict.items()}

    knee_asym = float(feats.get("knee_rom_asym_pct", 0.0))
    knee_diff_abs = abs(float(feats.get("left_knee_rom", 0.0)) - float(feats.get("right_knee_rom", 0.0)))
    ank_asym = float(feats.get("ankle_rom_asym_pct", 0.0))
    arm_asym = float(feats.get("arm_swing_asymmetry", 0.0))
    circ_asym = float(feats.get("circumduction_asymmetry", 0.0))
    sym_idx = float(feats.get("symmetry_index", 0.0))

    arm_mean = float(feats.get("arm_swing_mean", 0.5))
    shuf = float(feats.get("shuffling_index", 0.0))
    fwd_lean = float(feats.get("trunk_forward_lean", 0.0))
    stride_len = float(feats.get("stride_length", 0.5))
    stride_cv = float(feats.get("stride_time_cv", 10.0))
    step_w = float(feats.get("step_width", 0.25))
    lat_sway = float(feats.get("trunk_lateral_sway", 3.0))
    pelv_std = float(feats.get("pelvic_obliquity_std", 5.0))
    scissor = float(feats.get("knee_scissoring_ratio", 1.0))
    high_lift = float(feats.get("high_knee_lift_index", 0.5))
    foot_clr = float(feats.get("foot_clearance_mean", 0.35))

    rcnn_l = (rcnn_info or {}).get("left_knee_rom")
    rcnn_r = (rcnn_info or {}).get("right_knee_rom")
    rcnn_diff = abs(float(rcnn_l) - float(rcnn_r)) if (rcnn_l is not None and rcnn_r is not None) else 0.0

    strong_matched_keys: set[str] = set()

    # 1. Unilateral Spastic / Hemiplegic Circumduction Signature
    uni_score = 0.0
    has_mp_knee_uni = knee_asym >= 42.0 or knee_diff_abs >= 18.0
    has_distal_or_arm_uni = ank_asym >= 28.0 or arm_asym >= 22.0 or circ_asym >= 24.0 or sym_idx >= 18.0
    if has_mp_knee_uni and has_distal_or_arm_uni:
        uni_score += 2.0
    if (knee_asym >= 50.0 or knee_diff_abs >= 22.0) and rcnn_diff >= 16.0:
        uni_score += 1.2
    if ank_asym >= 35.0:
        uni_score += 0.6
    if arm_asym >= 32.0:
        uni_score += 0.6

    if uni_score >= 2.2 and shuf < 0.06 and "hemiplegic_gait" in cal:
        strong_matched_keys.add("hemiplegic_gait")
        boost = 2.0 + 1.8 * (uni_score - 2.0)
        cal["hemiplegic_gait"] = max(cal["hemiplegic_gait"] * boost, 28.0 * boost)
        if knee_asym >= 48.0 and foot_clr > 0.45:
            if "parkinsonian_shuffling" in cal:
                cal["parkinsonian_shuffling"] *= 0.20
            if "myopathic_waddling" in cal:
                cal["myopathic_waddling"] *= 0.45

    # 2. Parkinsonian Hypokinetic Shuffling Triad
    if "parkinsonian_shuffling" in cal:
        if arm_mean <= 0.35 and stride_len <= 0.42 and (fwd_lean >= 14.0 or shuf >= 0.08):
            strong_matched_keys.add("parkinsonian_shuffling")
            cal["parkinsonian_shuffling"] *= 1.55
        elif shuf < 0.04 and arm_mean > 0.55 and knee_asym >= 45.0:
            cal["parkinsonian_shuffling"] *= 0.22

    # 3. Myopathic Bilateral Waddling (requires symmetric limbs + pelvic drop/sway)
    if "myopathic_waddling" in cal and pelv_std >= 11.0 and lat_sway >= 4.0 and knee_asym < 38.0 and ank_asym < 32.0:
        strong_matched_keys.add("myopathic_waddling")
        cal["myopathic_waddling"] *= 1.35

    # 4. Cerebellar Ataxic Irregularity + Wide Stance
    if "ataxic_gait" in cal and stride_cv >= 30.0 and (step_w >= 0.28 or lat_sway >= 5.5):
        strong_matched_keys.add("ataxic_gait")
        cal["ataxic_gait"] *= 1.40

    # 5. Diplegic Scissoring
    if "diplegic_gait" in cal and scissor <= 0.65 and knee_asym < 38.0:
        strong_matched_keys.add("diplegic_gait")
        cal["diplegic_gait"] *= 1.35

    # 6. Neuropathic High-Knee Steppage
    if "neuropathic_steppage" in cal and high_lift >= 0.72 and knee_asym < 50.0:
        strong_matched_keys.add("neuropathic_steppage")
        cal["neuropathic_steppage"] *= 1.35

    return cal, strong_matched_keys


def classify_abnormal_gait(
    feats: dict[str, float],
    deep_subtype_probs: dict[str, float] | None = None,
    rcnn_info: dict[str, Any] | None = None,
    cv_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify abnormal gait via 3 modalities + open-set non-cataloged detection.

    - If kinematics & multi-modal models match a trained syndrome, returns that syndrome + confidence.
    - If abnormality is clear but does NOT match any single trained type conclusively
      (out-of-catalog pattern like general abnormal), declares 'just_abnormal' while surfacing
      closest matching trained patterns.
    """
    bundle = get_subtype_bundle()
    clf = bundle["model"]
    scaler = bundle["scaler"]
    cols = bundle["feature_columns"]
    classes: list[str] = list(bundle["classes"])

    vec = np.array([[feats.get(c, 0.0) for c in cols]], dtype=np.float32)
    scaled = scaler.transform(vec)
    probs_tab = clf.predict_proba(scaled)[0]
    tab_dict = {cls_name: float(p) * 100.0 for cls_name, p in zip(classes, probs_tab)}

    # Open-Set Specificity probability (Specific Syndrome vs General Unspecified Abnormal)
    p_general_abn = 0.25
    gate = bundle.get("specificity_gate")
    if gate is not None:
        xg = gate["scaler"].transform(vec)
        p_spec = 0.60 * float(gate["cat"].predict_proba(xg)[0, 1]) + 0.40 * float(gate["rf"].predict_proba(xg)[0, 1])
        p_general_abn = 1.0 - p_spec

    # Combine Modality 1 (GBDT) + Modality 2 (Deep Transformer) + Modality 3 (CV Optical Flow/ResNet-18)
    cv_probs_raw = (cv_info or {}).get("cv_subtype_probs") if (cv_info or {}).get("available") else None
    cv_just_pct = float(cv_probs_raw.get("just_abnormal", 0.0)) if cv_probs_raw else 0.0

    combined_dict: dict[str, float] = {}
    for cls_name in classes:
        p1 = tab_dict.get(cls_name, 0.0)
        p2 = float(deep_subtype_probs.get(cls_name, p1)) if deep_subtype_probs else p1
        if cv_probs_raw:
            # Extract specific CV probabilities (renormalized or weighted)
            p3 = float(cv_probs_raw.get(cls_name, p1 * 0.5))
            combined_dict[cls_name] = 0.52 * p1 + 0.28 * p2 + 0.20 * p3
        elif deep_subtype_probs:
            combined_dict[cls_name] = 0.62 * p1 + 0.38 * p2
        else:
            combined_dict[cls_name] = p1

    combined_dict, strong_matched_keys = _apply_kinematic_calibration(combined_dict, feats, rcnn_info=rcnn_info)

    # Renormalize to 100%
    tot = sum(combined_dict.values()) or 1.0
    prob_dict = {k: round((v / tot) * 100.0, 1) for k, v in combined_dict.items()}
    sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)

    top_cls, top_pct = sorted_probs[0]
    second_cls, second_pct = sorted_probs[1] if len(sorted_probs) > 1 else ("", 0.0)

    tab_top = max(tab_dict.items(), key=lambda x: x[1])
    deep_top = max(deep_subtype_probs.items(), key=lambda x: x[1]) if deep_subtype_probs else tab_top
    cv_overall_top = (cv_info or {}).get("top_subtype_key", "") if (cv_info or {}).get("available") else ""
    cv_spec_items = [(k, v) for k, v in (cv_probs_raw or {}).items() if k != "just_abnormal"]
    cv_top = max(cv_spec_items, key=lambda x: x[1]) if cv_spec_items else tab_top

    modal_agreement = (tab_top[0] == deep_top[0]) or (cv_overall_top != "just_abnormal" and cv_probs_raw is not None and tab_top[0] == cv_top[0])
    strong_single_arch = max(tab_top[1], float(deep_top[1]), float(cv_top[1]) if cv_overall_top != "just_abnormal" else 0.0) >= 62.0
    top_kinematic_corroborated = top_cls in strong_matched_keys

    # Open-Set Decision: declare Unspecified ('just_abnormal') when all 3 modalities disagree or CV visual + gate identify non-cataloged abnormality
    cv_flags_general = cv_overall_top == "just_abnormal" and (1.0 - p_general_abn) < 0.60 and not modal_agreement
    is_non_specific = bool(
        not top_kinematic_corroborated
        and (
            cv_flags_general
            or (not modal_agreement and not strong_single_arch and top_pct < 48.0 and (p_general_abn >= 0.45 or cv_just_pct >= 18.0))
        )
    )

    similar_subtypes = [
        {
            "key": k,
            "title": SUBTYPE_DESCRIPTIONS.get(k, {}).get("title", k),
            "confidence": pct,
        }
        for k, pct in sorted_probs[:4]
        if pct >= 8.0 or k == top_cls
    ]

    if is_non_specific:
        meta = SUBTYPE_DESCRIPTIONS["just_abnormal"]
        defect_key = "just_abnormal"
        defect_name = "Unspecified Pathological Gait"
        conf_tier = "Confirmed Abnormality • Unspecified Type"
        sec_title = SUBTYPE_DESCRIPTIONS.get(top_cls, {}).get("title", top_cls)
        defect_title = f"Confirmed Abnormality — Unspecified Pattern (Closest Trained Similarity: {sec_title} {top_pct:.1f}%)"
        reported_conf = round(max(p_general_abn * 100.0, top_pct), 1)
        is_specific = False
    else:
        meta = SUBTYPE_DESCRIPTIONS.get(top_cls, SUBTYPE_DESCRIPTIONS["just_abnormal"])
        defect_key = top_cls
        defect_name = meta["title"]
        is_specific = True
        reported_conf = round(top_pct, 1)

        if top_pct >= 55.0:
            conf_tier = "High Confidence Match"
        elif top_pct >= 32.0:
            conf_tier = "Moderate Confidence Match"
        else:
            conf_tier = "Suggestive Match (Low Confidence)"

        has_dual_similarity = bool(second_cls and second_pct >= 14.0 and (top_pct - second_pct) <= 22.0)
        if has_dual_similarity:
            sec_title = SUBTYPE_DESCRIPTIONS.get(second_cls, {}).get("title", second_cls)
            defect_title = f"{meta['title']} ({top_pct:.1f}%) — Shared features with {sec_title} ({second_pct:.1f}%)"
        else:
            defect_title = f"{meta['title']} ({top_pct:.1f}%)"

    has_dual_similarity = bool(not is_non_specific and second_cls and second_pct >= 14.0 and (top_pct - second_pct) <= 22.0)

    return {
        "defect_key": defect_key,
        "defect_name": defect_name,
        "defect_title": defect_title,
        "defect_description": meta["description"],
        "pathophysiology": meta.get("pathophysiology", ""),
        "kinematic_hallmarks": meta.get("kinematic_hallmarks", ""),
        "clinical_assessment": meta.get("clinical_assessment", ""),
        "rehabilitation_guidance": meta.get("rehabilitation_guidance", ""),
        "is_specific": is_specific,
        "confidence": reported_conf,
        "confidence_tier": conf_tier,
        "has_dual_similarity": has_dual_similarity,
        "similar_subtypes": similar_subtypes,
        "subtype_probabilities": prob_dict,
        "top_subtypes": sorted_probs[:4],
        "specificity_score_pct": round((1.0 - p_general_abn) * 100.0, 1),
        "arch1_subtype": {
            "key": tab_top[0],
            "title": SUBTYPE_DESCRIPTIONS.get(tab_top[0], {}).get("title", tab_top[0]),
            "confidence": round(tab_top[1], 1),
        },
        "arch2_subtype": {
            "key": deep_top[0],
            "title": SUBTYPE_DESCRIPTIONS.get(deep_top[0], {}).get("title", deep_top[0]),
            "confidence": round(float(deep_top[1]), 1),
        },
        "arch3_subtype": {
            "key": (cv_info or {}).get("top_subtype_key", top_cls),
            "title": SUBTYPE_DESCRIPTIONS.get((cv_info or {}).get("top_subtype_key", top_cls), {}).get("title", "Mixed Visual Pattern"),
            "confidence": round(float((cv_info or {}).get("top_subtype_conf", 0.0)), 1),
        },
    }


def build_clinical_explanation(
    feats: dict[str, float],
    defect_info: dict[str, Any],
    is_abnormal: bool,
    rcnn_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate side-specific movement breakdown, normal-vs-patient differences, and justification."""
    l_knee = feats.get("left_knee_rom", feats.get("knee_angle_range", 0.0))
    r_knee = feats.get("right_knee_rom", feats.get("knee_angle_range", 0.0))
    l_ank = feats.get("left_ankle_rom", feats.get("ankle_angle_range", 0.0))
    r_ank = feats.get("right_ankle_rom", feats.get("ankle_angle_range", 0.0))
    l_clr = feats.get("left_foot_clearance", feats.get("foot_clearance_mean", 0.0))
    r_clr = feats.get("right_foot_clearance", feats.get("foot_clearance_mean", 0.0))
    l_spd = feats.get("left_ankle_speed", feats.get("ankle_speed_mean", 0.0))
    r_spd = feats.get("right_ankle_speed", feats.get("ankle_speed_mean", 0.0))
    l_stn = feats.get("left_stance_ratio", 0.5)
    r_stn = feats.get("right_stance_ratio", 0.5)
    l_arm = feats.get("left_arm_swing", feats.get("arm_swing_mean", 0.0))
    r_arm = feats.get("right_arm_swing", feats.get("arm_swing_mean", 0.0))

    sym_idx = feats.get("symmetry_index", 0.0)
    arm_asym = feats.get("arm_swing_asymmetry", 0.0)
    arm_mean = feats.get("arm_swing_mean", 0.5 * (l_arm + r_arm))
    fwd_lean = feats.get("trunk_forward_lean", feats.get("trunk_lean_mean", 0.0))
    lat_sway = feats.get("trunk_lateral_sway", feats.get("trunk_lean_std", 0.0))
    pelv_std = feats.get("pelvic_obliquity_std", 0.0)

    # Determine affected side and movement mechanics
    defect_key = defect_info.get("defect_key", "normal")
    left_deficit_score = 0.0
    right_deficit_score = 0.0

    if l_knee + 8.0 < r_knee:
        left_deficit_score += 1.0
    elif r_knee + 8.0 < l_knee:
        right_deficit_score += 1.0

    if l_clr * 1.15 < r_clr:
        left_deficit_score += 1.0
    elif r_clr * 1.15 < l_clr:
        right_deficit_score += 1.0

    if l_spd * 1.12 < r_spd:
        left_deficit_score += 1.0
    elif r_spd * 1.12 < l_spd:
        right_deficit_score += 1.0

    if l_stn + 0.06 < r_stn:
        left_deficit_score += 0.8  # Antalgic shortened stance on left
    elif r_stn + 0.06 < l_stn:
        right_deficit_score += 0.8

    if defect_key == "left_limp":
        affected_side = "Left Lower Limb (Left Leg Antalgic Involvement)"
    elif defect_key == "right_limp":
        affected_side = "Right Lower Limb (Right Leg Antalgic Involvement)"
    elif not is_abnormal:
        affected_side = "Balanced / Symmetrical Bilateral Pattern"
    elif sym_idx > 16.0 or abs(left_deficit_score - right_deficit_score) >= 1.2:
        if left_deficit_score > right_deficit_score:
            affected_side = "Left Lower Limb Dominant (with Compensatory Right Adjustment)"
        elif right_deficit_score > left_deficit_score:
            affected_side = "Right Lower Limb Dominant (with Compensatory Left Adjustment)"
        else:
            affected_side = "Asymmetric Unilateral Limb Involvement"
    else:
        affected_side = "Bilateral Involvement (Both Left & Right Legs)"

    # Movement descriptions for left leg, right leg, and upper body/trunk
    left_notes = []
    right_notes = []
    if l_knee < 24.0:
        left_notes.append(f"restricted knee flexion ({l_knee:.1f}° vs normal ≥24°)")
    if r_knee < 24.0:
        right_notes.append(f"restricted knee flexion ({r_knee:.1f}° vs normal ≥24°)")
    if l_clr < 0.20:
        left_notes.append(f"low foot clearance ({l_clr:.2f} norm — shuffling/drag risk)")
    if r_clr < 0.20:
        right_notes.append(f"low foot clearance ({r_clr:.2f} norm — shuffling/drag risk)")
    if l_ank < 22.0:
        left_notes.append(f"limited ankle excursion ({l_ank:.1f}°)")
    if r_ank < 22.0:
        right_notes.append(f"limited ankle excursion ({r_ank:.1f}°)")
    if l_stn + 0.06 < r_stn:
        left_notes.append(f"shortened load-bearing stance ({l_stn*100:.0f}% vs right {r_stn*100:.0f}%)")
    if r_stn + 0.06 < l_stn:
        right_notes.append(f"shortened load-bearing stance ({r_stn*100:.0f}% vs left {l_stn*100:.0f}%)")

    left_leg_desc = (
        "; ".join(left_notes).capitalize()
        if left_notes
        else f"Knee ROM {l_knee:.1f}°, Ankle ROM {l_ank:.1f}°, Foot clearance {l_clr:.2f} norm"
    )
    right_leg_desc = (
        "; ".join(right_notes).capitalize()
        if right_notes
        else f"Knee ROM {r_knee:.1f}°, Ankle ROM {r_ank:.1f}°, Foot clearance {r_clr:.2f} norm"
    )

    arm_notes = []
    if arm_mean < 0.35:
        arm_notes.append(f"bilaterally reduced arm swing (L: {l_arm:.2f}, R: {r_arm:.2f} vs normal ≥0.35)")
    elif arm_asym > 28.0:
        weaker_arm = "Left arm" if l_arm < r_arm else "Right arm"
        arm_notes.append(f"asymmetric arm swing — {weaker_arm} reduced (L: {l_arm:.2f}, R: {r_arm:.2f}, {arm_asym:.1f}% asym)")
    else:
        arm_notes.append(f"arm swing L: {l_arm:.2f}, R: {r_arm:.2f} norm")

    if fwd_lean > 18.0:
        arm_notes.append(f"stooped forward trunk lean ({fwd_lean:.1f}° vs normal <18°)")
    if lat_sway > 8.5:
        arm_notes.append(f"elevated lateral trunk sway (±{lat_sway:.1f}°)")
    if pelv_std > 18.0:
        arm_notes.append(f"pelvic obliquity drop (±{pelv_std:.1f}°)")

    laterality_analysis = {
        "affected_side": affected_side,
        "left_leg": {
            "knee_rom": round(l_knee, 1),
            "ankle_rom": round(l_ank, 1),
            "foot_clearance": round(l_clr, 3),
            "swing_speed": round(l_spd, 2),
            "stance_pct": round(l_stn * 100.0, 1),
            "summary": left_leg_desc,
        },
        "right_leg": {
            "knee_rom": round(r_knee, 1),
            "ankle_rom": round(r_ank, 1),
            "foot_clearance": round(r_clr, 3),
            "swing_speed": round(r_spd, 2),
            "stance_pct": round(r_stn * 100.0, 1),
            "summary": right_leg_desc,
        },
        "upper_body": {
            "left_arm_swing": round(l_arm, 3),
            "right_arm_swing": round(r_arm, 3),
            "arm_swing_asymmetry": round(arm_asym, 1),
            "trunk_forward_lean": round(fwd_lean, 1),
            "trunk_lateral_sway": round(lat_sway, 1),
            "pelvic_obliquity_std": round(pelv_std, 1),
            "summary": "; ".join(arm_notes).capitalize(),
        },
    }

    # Compare patient's actual metrics against Healthy Normal Walking Style
    diff_checks = [
        (
            "stride_length",
            "Stride Length",
            "Shortened shuffling strides compared to normal walking",
            "Over-extended stride excursion compared to normal walking",
        ),
        (
            "arm_swing_mean",
            "Arm Swing Movement",
            "Diminished arm swing amplitude (hypokinesia) unlike normal reciprocal arm swing",
            "Exaggerated arm swing compensation",
        ),
        (
            "trunk_forward_lean",
            "Trunk Forward Posture",
            "Hyper-extended posture",
            "Forward stooped trunk inclination compared to upright normal gait",
        ),
        (
            "foot_clearance_mean",
            "Foot Ground Clearance",
            "Reduced foot lift / ground-skimming shuffling compared to normal swing clearance",
            "Exaggerated high-stepping foot lift compared to normal gait",
        ),
        (
            "symmetry_index",
            "Left-Right Leg Symmetry",
            "Within symmetrical bounds",
            "Uneven Left vs Right leg swing speed (normal walking is symmetrical <16%)",
        ),
        (
            "cadence_spm",
            "Step Cadence",
            "Slower step cadence than normal brisk walking",
            "Rapid / festinating step cadence compared to normal walking pace",
        ),
        (
            "stride_time_cv",
            "Step Timing Regularity",
            "Steady rhythm",
            "Irregular step-to-step timing dispersion unlike steady normal rhythm",
        ),
        (
            "knee_angle_range",
            "Knee Flexion Excursion",
            "Stiff / restricted knee bending during walking compared to normal 24–85°",
            "Hyper-flexed knee excursion",
        ),
        (
            "trunk_lateral_sway",
            "Lateral Trunk Stability",
            "Stable",
            "Excessive side-to-side trunk swaying compared to stable normal walking",
        ),
        (
            "step_width",
            "Step Base Width",
            "Narrow / scissoring base compared to normal stance width",
            "Wide-based unsteady stance compared to normal walking",
        ),
    ]

    normal_vs_patient_diff = []
    for key, label, low_msg, high_msg in diff_checks:
        ref = METRIC_REFERENCE_RANGES.get(key)
        if not ref:
            continue
        val = float(feats.get(key, 0.0))
        rmin, rmax, unit = float(ref["min"]), float(ref["max"]), str(ref["unit"])
        severity = classify_metric_severity(val, rmin, rmax)
        if val < rmin:
            normal_vs_patient_diff.append({
                "key": key,
                "label": label,
                "patient_value": f"{val:.2f} {unit}" if abs(val) < 2 else f"{val:.1f} {unit}",
                "normal_range": f"{rmin}–{rmax} {unit}",
                "direction": "below_normal",
                "severity": severity,
                "difference_text": low_msg,
            })
        elif val > rmax:
            normal_vs_patient_diff.append({
                "key": key,
                "label": label,
                "patient_value": f"{val:.2f} {unit}" if abs(val) < 2 else f"{val:.1f} {unit}",
                "normal_range": f"{rmin}–{rmax} {unit}",
                "direction": "above_normal",
                "severity": severity,
                "difference_text": high_msg,
            })

    # Justification summary explaining why abnormality / gait type was declared
    if is_abnormal:
        key_evidences = [f"{d['label']}: {d['difference_text']} ({d['patient_value']} vs normal {d['normal_range']})" for d in normal_vs_patient_diff[:4]]
        if not key_evidences:
            key_evidences.append(
                f"Spatio-temporal and joint trajectory kinematics matched {defect_info.get('defect_name', 'abnormal gait')} "
                f"(L/R Knee ROM: {l_knee:.1f}°/{r_knee:.1f}°, Stride length: {feats.get('stride_length', 0):.3f}, Arm swing: {arm_mean:.2f})."
            )
        if rcnn_info and rcnn_info.get("available"):
            key_evidences.append(
                f"Secondary Keypoint R-CNN (ResNet50-FPN) cross-check confirmed {rcnn_info['pose_agreement_pct']}% skeletal agreement "
                f"(L/R Knee ROM {rcnn_info['left_knee_rom']}°/{rcnn_info['right_knee_rom']}°, Trunk lean {rcnn_info['trunk_lean_mean']}°)."
            )

        summary_text = (
            f"Classified as {defect_info.get('defect_title', 'Pathological Gait')} affecting {affected_side}. "
            + " ".join(key_evidences)
        )
    else:
        summary_text = (
            f"Healthy physiological walking confirmed across {affected_side}. "
            f"Left & Right legs show balanced flexion (L: {l_knee:.1f}°, R: {r_knee:.1f}°), "
            f"symmetrical swing (SI: {sym_idx:.1f}%), steady cadence ({feats.get('cadence_spm', 0):.0f} spm), "
            f"and upright trunk control ({fwd_lean:.1f}°)."
        )

    return {
        "laterality_analysis": laterality_analysis,
        "normal_vs_patient_diff": normal_vs_patient_diff,
        "abnormality_justification": {
            "summary": summary_text,
            "evidence_points": key_evidences if is_abnormal else [summary_text],
        },
    }
