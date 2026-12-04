"""Train, Tune, and Evaluate Multi-Model Clinical Gait Classifiers.

Dual-Architecture Pipeline with 70% Abnormal / 30% Normal Training Focus:
- Architecture 1 (MediaPipe Biomechanical + Gradient-Boosted Ensemble):
  CatBoost, LightGBM, XGBoost, Tuned Random Forest on 64 upright-aligned side-aware markers
- Architecture 2 (Deep Spatio-Temporal Multi-Task Network):
  1D-TCN + BiLSTM + Transformer Self-Attention predicting both Binary Abnormality & 9 Gait Subtypes

Validation:
- Stratified Group 5-Fold Cross-Validation (by patient subject original_video_id)
- Zero data leakage between train and test splits
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from pipeline.config import (
    ABNORMAL_TRAINING_FOCUS_WEIGHT,
    DATA_DIR,
    DEEP_MODEL_PATH,
    FEATURE_COLUMNS,
    FEATURE_CSV_PATH,
    INT_TO_CLASS,
    KEYPOINTS_DIR,
    MODEL_BUNDLE_PATH,
    NORMAL_TRAINING_FOCUS_WEIGHT,
)
from pipeline.deep_temporal_model import (
    SUBTYPE_TO_IDX,
    prepare_sequence_features,
    train_deep_temporal_model,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def map_state_to_subtype_idx(state: str) -> int:
    """Map raw gait_state string to specific trained subtype index (or -1 if normal/just_abnormal)."""
    s = str(state).lower()
    if "drag" in s:
        return SUBTYPE_TO_IDX["foot_drag"]
    if "left_limp" in s:
        return SUBTYPE_TO_IDX["left_limp"]
    if "right_limp" in s:
        return SUBTYPE_TO_IDX["right_limp"]
    if "parkinsonian" in s:
        return SUBTYPE_TO_IDX["parkinsonian_shuffling"]
    if "ataxic" in s:
        return SUBTYPE_TO_IDX["ataxic_gait"]
    if "diplegic" in s:
        return SUBTYPE_TO_IDX["diplegic_gait"]
    if "hemiplegic" in s:
        return SUBTYPE_TO_IDX["hemiplegic_gait"]
    if "myopathic" in s:
        return SUBTYPE_TO_IDX["myopathic_waddling"]
    if "neuropathic" in s:
        return SUBTYPE_TO_IDX["neuropathic_steppage"]
    return -1


def load_gait_dataset() -> pd.DataFrame:
    """Load extracted side-aware feature dataset with keypoint file mapping."""
    if not FEATURE_CSV_PATH.exists():
        raise FileNotFoundError(f"Feature dataset not found at {FEATURE_CSV_PATH}")

    df = pd.read_csv(FEATURE_CSV_PATH)
    print(f"Loaded {len(df)} total video feature records from {FEATURE_CSV_PATH}.")

    kpt_map: dict[str, str] = {}
    for p in KEYPOINTS_DIR.rglob("*.npy"):
        kpt_map[p.stem] = str(p.resolve())

    df["keypoint_file"] = df["video_id"].map(lambda vid: kpt_map.get(str(vid), ""))

    cols_to_check = [c for c in FEATURE_COLUMNS if c in df.columns]
    df = df.dropna(subset=cols_to_check).reset_index(drop=True)
    if "valid_frame_ratio" in df.columns:
        before = len(df)
        df = df[df["valid_frame_ratio"].fillna(1.0) >= 0.45].reset_index(drop=True)
        if len(df) < before:
            print(f"Filtered out {before - len(df)} low-visibility pose records (valid_frame_ratio < 0.45).")
    if "duration_s" in df.columns:
        before = len(df)
        df = df[df["duration_s"].fillna(2.0) >= 1.0].reset_index(drop=True)
        if len(df) < before:
            print(f"Filtered out {before - len(df)} short clips (duration_s < 1.0s).")
    print(f"Valid feature records: {len(df)} (Normal: {(df['label'] == 0).sum()}, Abnormal: {(df['label'] == 1).sum()})")
    return df


def derive_subject_group(orig_id: str) -> str:
    """Group GAVD clips by YouTube video ID so same-subject sequences never leak across CV folds."""
    s = str(orig_id)
    if s.startswith("gavd_") and "__" in s:
        return s.split("__", 1)[0]
    return s


def compute_focused_sample_weights(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Compute sample weights combining 70% Abnormal / 30% Normal focus and subject-group balance."""
    _, inv_idx, grp_counts = np.unique(groups, return_inverse=True, return_counts=True)
    grp_w = 1.0 / np.sqrt(grp_counts[inv_idx]).astype(np.float32)

    # Enforce 70% total training weight on Abnormal (y==1) and 30% on Normal (y==0)
    w = grp_w.copy()
    sum_norm = float(np.sum(w[y == 0])) or 1.0
    sum_abn = float(np.sum(w[y == 1])) or 1.0
    w[y == 0] *= NORMAL_TRAINING_FOCUS_WEIGHT / sum_norm
    w[y == 1] *= ABNORMAL_TRAINING_FOCUS_WEIGHT / sum_abn
    w /= float(np.mean(w))
    return w


class ClinicalEnsembleClassifier:
    """Soft-Voting Multi-Model Meta-Classifier combining CatBoost, LightGBM, XGBoost, and RF."""

    def __init__(
        self,
        rf: RandomForestClassifier,
        xgb: XGBClassifier,
        lgb: LGBMClassifier,
        cat: CatBoostClassifier,
        weights: list[float] | None = None,
    ):
        self.rf = rf
        self.xgb = xgb
        self.lgb = lgb
        self.cat = cat
        self.weights = np.array(weights if weights else [0.15, 0.25, 0.30, 0.30], dtype=np.float32)
        self.weights /= np.sum(self.weights)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> ClinicalEnsembleClassifier:
        self.rf.fit(X, y, sample_weight=sample_weight)
        self.xgb.fit(X, y, sample_weight=sample_weight)
        self.lgb.fit(X, y, sample_weight=sample_weight)
        self.cat.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_rf = self.rf.predict_proba(X)
        p_xgb = self.xgb.predict_proba(X)
        p_lgb = self.lgb.predict_proba(X)
        p_cat = self.cat.predict_proba(X)

        w = self.weights
        blended = w[0] * p_rf + w[1] * p_xgb + w[2] * p_lgb + w[3] * p_cat
        return blended / np.sum(blended, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


ClinicalEnsembleClassifier.__module__ = "pipeline.train_classifier"


def build_candidate_models() -> dict[str, Any]:
    """Create tuned gradient boosters and tree ensemble models."""
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=16,
        min_samples_split=3,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=4,
    )

    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=4,
    )

    lgb = LGBMClassifier(
        n_estimators=400,
        max_depth=7,
        num_leaves=63,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        verbose=-1,
        n_jobs=4,
    )

    cat = CatBoostClassifier(
        iterations=400,
        depth=7,
        learning_rate=0.05,
        random_seed=42,
        thread_count=4,
        verbose=0,
    )

    ensemble = ClinicalEnsembleClassifier(
        rf=rf,
        xgb=xgb,
        lgb=lgb,
        cat=cat,
        weights=[0.15, 0.25, 0.30, 0.30],
    )

    return {
        "Random Forest": rf,
        "XGBoost": xgb,
        "LightGBM": lgb,
        "CatBoost": cat,
        "Meta-Ensemble": ensemble,
    }


def evaluate_models_cross_validation(
    df: pd.DataFrame,
    n_splits: int = 5,
) -> tuple[dict[str, dict[str, float]], ClinicalEnsembleClassifier, StandardScaler, list[str]]:
    """Perform Stratified Group 5-Fold cross-validation grouped by patient subject."""
    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[feature_cols].values
    y = df["label"].values.astype(int)
    sub_indices = np.array([map_state_to_subtype_idx(s) for s in df["gait_state"].values], dtype=int)
    groups = np.array([derive_subject_group(g) for g in df["original_video_id"].values])
    kpt_files = df["keypoint_file"].values

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=101)
    models = build_candidate_models()

    all_names = list(models.keys()) + ["Deep Spatio-Temporal Transformer", "Clinical Hybrid Meta-Learner"]
    results: dict[str, dict[str, list[float]]] = {
        name: {"acc": [], "prec": [], "rec": [], "f1": [], "auc": []} for name in all_names
    }

    tprs = []
    base_fpr = np.linspace(0, 1, 101)
    hybrid_y_true = []
    hybrid_y_pred = []
    hybrid_y_prob = []

    print("\n=======================================================")
    print(f"  Starting {n_splits}-Fold Stratified Group Cross-Validation")
    print(f"  Grouped by patient subject ({len(np.unique(np.asarray(groups)))} unique subject groups)")
    print(f"  Total samples: {len(X)} across {len(feature_cols)} side-aware features")
    print("  Training Focus: 70% Abnormal Pathology / 30% Normal Baseline")
    print("=======================================================")

    print("Pre-loading upright kinematic tensors into memory once...", flush=True)
    cached_tensors: list[torch.Tensor] = []
    for kp_p in kpt_files:
        if kp_p and Path(kp_p).exists():
            try:
                seq_arr = np.load(kp_p)
                cached_tensors.append(torch.from_numpy(prepare_sequence_features(seq_arr, 45)))
            except (OSError, ValueError):
                cached_tensors.append(torch.zeros((45, 198), dtype=torch.float32))
        else:
            cached_tensors.append(torch.zeros((45, 198), dtype=torch.float32))
    print(f"Cached {len(cached_tensors)} sequence tensors in RAM.", flush=True)

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups=groups), 1):
        print(f"\n[Fold {fold}/{n_splits}] Fitting Architecture 1 (Tabular Ensemble)...", flush=True)
        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        train_weights = compute_focused_sample_weights(y_train, groups[train_idx])

        # 1. Train Architecture 1 (Tabular Boosters) on this fold
        fold_models = build_candidate_models()
        tab_val_probs: dict[str, np.ndarray] = {}

        for name, clf in fold_models.items():
            if name == "Meta-Ensemble":
                # Blend already-fitted base models without re-fitting
                w_ens = clf.weights
                prob_mat = (
                    w_ens[0] * tab_val_probs["Random Forest"]
                    + w_ens[1] * tab_val_probs["XGBoost"]
                    + w_ens[2] * tab_val_probs["LightGBM"]
                    + w_ens[3] * tab_val_probs["CatBoost"]
                )
                prob_mat = prob_mat / np.sum(prob_mat, axis=1, keepdims=True)
                pred = np.argmax(prob_mat, axis=1)
            else:
                clf.fit(X_train_scaled, y_train, sample_weight=train_weights)
                pred = clf.predict(X_val_scaled)
                prob_mat = clf.predict_proba(X_val_scaled)

            prob = prob_mat[:, 1]
            tab_val_probs[name] = prob_mat

            acc = accuracy_score(y_val, pred)
            prec = precision_score(y_val, pred, zero_division=0)
            rec = recall_score(y_val, pred, zero_division=0)
            f1 = f1_score(y_val, pred, zero_division=0)
            try:
                fpr, tpr, _ = roc_curve(y_val, prob)
                fold_auc = auc(fpr, tpr)
            except (ValueError, RuntimeError):
                fold_auc = 0.5

            results[name]["acc"].append(float(acc))
            results[name]["prec"].append(float(prec))
            results[name]["rec"].append(float(rec))
            results[name]["f1"].append(float(f1))
            results[name]["auc"].append(float(fold_auc))

        print(f"[Fold {fold}/{n_splits}] Arch 1 Acc={results['Meta-Ensemble']['acc'][-1]*100:.1f}% | Training Architecture 2 (DeepNet)...", flush=True)

        # 2. Train Architecture 2 (Deep Spatio-Temporal Multi-Task Network) on this fold
        fold_train_tensors = [cached_tensors[i] for i in train_idx]
        fold_train_y = [int(y[i]) for i in train_idx]
        fold_train_sub = [int(sub_indices[i]) for i in train_idx]

        fold_val_tensors = [cached_tensors[i] for i in val_idx]
        fold_val_y = [int(y[i]) for i in val_idx]
        fold_val_sub = [int(sub_indices[i]) for i in val_idx]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        deep_bs = 128 if len(df) >= 3000 else 32
        fold_deep_model, _ = train_deep_temporal_model(
            train_labels=fold_train_y,
            val_labels=fold_val_y,
            train_subtypes=fold_train_sub,
            val_subtypes=fold_val_sub,
            train_tensors=fold_train_tensors,
            val_tensors=fold_val_tensors,
            epochs=8,
            batch_size=deep_bs,
            device=device,
        )

        # Batched validation inference
        fold_deep_model.eval()
        val_stack = torch.stack(fold_val_tensors, dim=0)
        deep_probs_chunks = []
        with torch.no_grad():
            for start in range(0, len(val_stack), 256):
                vx = val_stack[start : start + 256].to(device)
                logits = fold_deep_model(vx)
                deep_probs_chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
        deep_val_probs = np.vstack(deep_probs_chunks)

        deep_pred = np.argmax(deep_val_probs, axis=1)
        deep_p1 = deep_val_probs[:, 1]
        results["Deep Spatio-Temporal Transformer"]["acc"].append(float(accuracy_score(y_val, deep_pred)))
        results["Deep Spatio-Temporal Transformer"]["prec"].append(float(precision_score(y_val, deep_pred, zero_division=0)))
        results["Deep Spatio-Temporal Transformer"]["rec"].append(float(recall_score(y_val, deep_pred, zero_division=0)))
        results["Deep Spatio-Temporal Transformer"]["f1"].append(float(f1_score(y_val, deep_pred, zero_division=0)))
        try:
            d_fpr, d_tpr, _ = roc_curve(y_val, deep_p1)
            results["Deep Spatio-Temporal Transformer"]["auc"].append(float(auc(d_fpr, d_tpr)))
        except (ValueError, RuntimeError):
            results["Deep Spatio-Temporal Transformer"]["auc"].append(0.5)

        # 3. Hybrid Meta-Learner (Fuses Architecture 1 GBDT 50% + Architecture 2 Deep Temporal 50%)
        p_tab = tab_val_probs["Meta-Ensemble"]
        p_deep = deep_val_probs
        hybrid_prob_mat = 0.50 * p_tab + 0.50 * p_deep
        hybrid_pred_fold = np.argmax(hybrid_prob_mat, axis=1)
        hybrid_p1 = hybrid_prob_mat[:, 1]

        h_acc = accuracy_score(y_val, hybrid_pred_fold)
        h_prec = precision_score(y_val, hybrid_pred_fold, zero_division=0)
        h_rec = recall_score(y_val, hybrid_pred_fold, zero_division=0)
        h_f1 = f1_score(y_val, hybrid_pred_fold, zero_division=0)
        h_fpr, h_tpr = np.array([0.0, 1.0]), np.array([0.0, 1.0])
        try:
            h_fpr, h_tpr, _ = roc_curve(y_val, hybrid_p1)
            h_auc = auc(h_fpr, h_tpr)
        except (ValueError, RuntimeError):
            h_auc = 0.5

        results["Clinical Hybrid Meta-Learner"]["acc"].append(float(h_acc))
        results["Clinical Hybrid Meta-Learner"]["prec"].append(float(h_prec))
        results["Clinical Hybrid Meta-Learner"]["rec"].append(float(h_rec))
        results["Clinical Hybrid Meta-Learner"]["f1"].append(float(h_f1))
        results["Clinical Hybrid Meta-Learner"]["auc"].append(float(h_auc))

        hybrid_y_true.extend(y_val)
        hybrid_y_pred.extend(hybrid_pred_fold)
        hybrid_y_prob.extend(hybrid_p1)

        tpr_interp = np.interp(base_fpr, h_fpr, h_tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)

        print(
            f"Fold {fold}/{n_splits} | "
            f"Arch1 GBDT Acc: {results['Meta-Ensemble']['acc'][-1]*100:.1f}% | "
            f"Arch2 Deep Acc: {results['Deep Spatio-Temporal Transformer']['acc'][-1]*100:.1f}% | "
            f"Fused Acc: {h_acc*100:.2f}% | Rec(Abn): {h_rec*100:.1f}% | AUC: {h_auc:.4f}",
            flush=True,
        )

    summary: dict[str, dict[str, float]] = {}
    print("\n------------------------------------------------------------------------")
    print("Cross-Validation Benchmark Summary (Mean ± Std over 5 Folds):")
    print("------------------------------------------------------------------------")
    for name, m in results.items():
        summary[name] = {
            "Accuracy": float(np.mean(m["acc"])),
            "Accuracy_Std": float(np.std(m["acc"])),
            "Precision": float(np.mean(m["prec"])),
            "Recall": float(np.mean(m["rec"])),
            "F1_Score": float(np.mean(m["f1"])),
            "ROC_AUC": float(np.mean(m["auc"])),
        }
        print(
            f"{name:<32} | "
            f"Acc: {summary[name]['Accuracy']*100:.2f}±{summary[name]['Accuracy_Std']*100:.2f}% | "
            f"Prec: {summary[name]['Precision']*100:.2f}% | "
            f"Rec: {summary[name]['Recall']*100:.2f}% | "
            f"F1: {summary[name]['F1_Score']:.3f} | "
            f"AUC: {summary[name]['ROC_AUC']:.4f}"
        )

    # 1. Confusion Matrix Plot
    cm = confusion_matrix(hybrid_y_true, hybrid_y_pred)
    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)

    plt.figure(figsize=(7, 6), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Healthy Normal", "Gait Pathology"],
        yticklabels=["Healthy Normal", "Gait Pathology"],
        annot_kws={"size": 15, "weight": "bold"},
    )
    for i in range(2):
        for j in range(2):
            plt.text(
                j + 0.5,
                i + 0.72,
                f"({cm_norm[i, j]*100:.1f}%)",
                ha="center",
                va="center",
                color="#0f172a",
                fontsize=12,
                weight="semibold",
            )
    plt.title("Gait Screening Confusion Matrix (70/30 Abnormal-Focused 5-Fold CV)", fontsize=12, pad=12, weight="bold")
    plt.xlabel("Predicted Diagnostic Class", fontsize=11)
    plt.ylabel("Clinical Ground Truth", fontsize=11)
    plt.tight_layout()
    cm_path = DATA_DIR / "confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()

    # 2. ROC Curves Plot
    mean_tprs = np.mean(tprs, axis=0)
    mean_tprs[-1] = 1.0
    mean_auc = auc(base_fpr, mean_tprs)
    std_auc = np.std(results["Clinical Hybrid Meta-Learner"]["auc"])

    plt.figure(figsize=(7, 6), dpi=150)
    plt.plot(
        base_fpr,
        mean_tprs,
        color="#2563eb",
        lw=2.5,
        label=f"Dual-Arch Hybrid Meta-Learner (AUC = {mean_auc:.3f} ± {std_auc:.3f})",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", lw=1.5, color="#64748b", label="Chance Baseline (AUC = 0.500)")
    plt.fill_between(
        base_fpr,
        np.maximum(mean_tprs - np.std(tprs, axis=0), 0),
        np.minimum(mean_tprs + np.std(tprs, axis=0), 1),
        color="#3b82f6",
        alpha=0.2,
        label="± 1 std. dev.",
    )
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.title("Receiver Operating Characteristic (ROC) Validation Curve", fontsize=13, pad=12, weight="bold")
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    plt.legend(loc="lower right", frameon=True, fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    roc_path = DATA_DIR / "roc_curves.png"
    plt.savefig(roc_path)
    plt.close()

    # 3. Train Final Architecture 1 (Tabular Ensemble) on full dataset with 70/30 Abnormal focus
    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X)
    all_weights = compute_focused_sample_weights(y, groups)

    best_rf = RandomForestClassifier(n_estimators=400, max_depth=16, min_samples_split=3, random_state=42, n_jobs=4)
    best_xgb = XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", random_state=42, n_jobs=4)
    best_lgb = LGBMClassifier(n_estimators=400, max_depth=7, num_leaves=63, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, random_state=42, verbose=-1, n_jobs=4)
    best_cat = CatBoostClassifier(iterations=400, depth=7, learning_rate=0.05, random_seed=42, thread_count=4, verbose=0)

    final_ensemble = ClinicalEnsembleClassifier(
        rf=best_rf,
        xgb=best_xgb,
        lgb=best_lgb,
        cat=best_cat,
        weights=[0.15, 0.25, 0.30, 0.30],
    )
    final_ensemble.fit(X_all_scaled, y, sample_weight=all_weights)

    # 4. Feature Importance Plot
    cat_imp = np.asarray(best_cat.get_feature_importance(), dtype=float)
    cat_imp = cat_imp / (float(np.sum(cat_imp)) + 1e-8)
    rf_imp = np.asarray(best_rf.feature_importances_, dtype=float)
    blended_imp = 0.5 * (cat_imp + rf_imp)

    indices = np.argsort(blended_imp)[::-1][:20]
    top_features = [feature_cols[i] for i in indices]
    top_importances = [float(blended_imp[i]) for i in indices]

    plt.figure(figsize=(10, 7), dpi=150)
    sns.barplot(
        x=np.asarray(top_importances, dtype=float),
        y=top_features,
        hue=top_features,
        legend=False,
        palette="crest",
    )
    plt.title("Top 20 Side-Aware Clinical Biometric Feature Importance", fontsize=13, pad=12, weight="bold")
    plt.xlabel("Ensemble Importance Weight (CatBoost & Random Forest)", fontsize=11)
    plt.tight_layout()
    fi_path = DATA_DIR / "feature_importance.png"
    plt.savefig(fi_path)
    plt.close()

    # 5. Train Final Architecture 2 (Deep Spatio-Temporal Multi-Task Network) on full dataset
    print("\nTraining Final Deep Spatio-Temporal Multi-Task Network (70% Abnormal / 30% Normal + 9 Subtypes)...", flush=True)
    all_labels = [int(y[i]) for i in range(len(df))]
    all_subtypes = [int(sub_indices[i]) for i in range(len(df))]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    deep_bs = 128 if len(df) >= 3000 else 32
    final_deep_model, final_deep_score = train_deep_temporal_model(
        train_labels=all_labels,
        train_subtypes=all_subtypes,
        train_tensors=cached_tensors,
        epochs=12,
        batch_size=deep_bs,
        device=device,
    )
    torch.save(final_deep_model.state_dict(), DEEP_MODEL_PATH)
    print(f"Saved Deep Spatio-Temporal Multi-Task weights to {DEEP_MODEL_PATH} (Score: {final_deep_score*100:.2f}%)")

    # 6. Save Complete Model Bundle
    bundle = {
        "model": final_ensemble,
        "scaler": final_scaler,
        "feature_columns": feature_cols,
        "classes": INT_TO_CLASS,
        "metrics_summary": summary,
        "training_focus": {"abnormal": ABNORMAL_TRAINING_FOCUS_WEIGHT, "normal": NORMAL_TRAINING_FOCUS_WEIGHT},
        "deep_model_acc": float(final_deep_score),
        "hybrid_acc": float(summary["Clinical Hybrid Meta-Learner"]["Accuracy"]),
        "hybrid_auc": float(summary["Clinical Hybrid Meta-Learner"]["ROC_AUC"]),
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH)
    print(f"Saved trained classifier bundle to {MODEL_BUNDLE_PATH}")

    # 7. Save Comprehensive Clinical Text Report
    report_path = DATA_DIR / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("GAITSCREEN AI CLINICAL PRODUCTION BENCHMARK REPORT\n")
        f.write("=" * 75 + "\n\n")
        f.write(f"Total Evaluated Samples: {len(df)} (Normal: {(y==0).sum()}, Abnormal: {(y==1).sum()})\n")
        f.write("Training Weight Focus: 70.0% Abnormal Pathology / 30.0% Normal Baseline\n")
        f.write("Validation Architecture: Stratified Group 5-Fold CV (by patient subject, ZERO leakage)\n")
        f.write(f"Biometric Marker Count: {len(feature_cols)} upright-aligned side-aware features\n")
        f.write("Dual Architecture: MediaPipe GBDT Ensemble (CatBoost+LGBM+XGB+RF) + Deep Spatio-Temporal Transformer\n\n")
        f.write("MODEL BENCHMARK COMPARISON:\n")
        f.write("-" * 75 + "\n")
        for name, m in summary.items():
            f.write(f"Model: {name:<32}\n")
            f.write(f"  Accuracy:  {m['Accuracy']*100:.2f}% (±{m['Accuracy_Std']*100:.2f}%)\n")
            f.write(f"  Precision: {m['Precision']*100:.2f}%\n")
            f.write(f"  Recall:    {m['Recall']*100:.2f}%\n")
            f.write(f"  F1-Score:  {m['F1_Score']:.3f}\n")
            f.write(f"  ROC-AUC:   {m['ROC_AUC']:.4f}\n\n")

        f.write("DETAILED CLASSIFICATION METRICS (HYBRID META-LEARNER):\n")
        f.write("-" * 75 + "\n")
        rep = str(classification_report(hybrid_y_true, hybrid_y_pred, target_names=["Healthy Normal", "Gait Pathology"]))
        f.write(rep)

    print(f"Saved clinical benchmark report to {report_path}")
    return summary, final_ensemble, final_scaler, feature_cols


def run_full_training():
    """Main training execution entry point (Binary + Subtype Ensemble)."""
    df = load_gait_dataset()
    evaluate_models_cross_validation(df)
    from pipeline.subtype_classifier import train_subtype_classifier
    train_subtype_classifier()


run_training_pipeline = run_full_training


if __name__ == "__main__":
    from pipeline.train_classifier import run_full_training as _run_pkg_training

    _run_pkg_training()
