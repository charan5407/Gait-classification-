"""Modality 3: Direct Computer Vision Optical Flow, Gait Energy Image (GEI) & ResNet-18 Classifier.

Inspects raw walking video pixels (independent of pose landmark detectors) using:
1. Dense Farneback Optical Flow motion fields & left/right limb flow asymmetry
2. Adaptive foreground silhouettes & Gait Energy Image (GEI) posture/stride envelope
3. ImageNet-pretrained ResNet-18 deep visual features on a (GEI, Flow, Edge) motion composite
4. Multi-class CV Classifier trained across Normal, 9 Trained Gait Types, and Unspecified Abnormal (jaust_abnormal)
"""

from __future__ import annotations

import base64
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import torchvision
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from pipeline.config import (
    CORE_SIX_GAIT_TYPES,
    DATA_DIR,
    LINEAGE_MANIFEST_CSV,
    MODELS_DIR,
    RAW_DATA_DIR,
    SPECIFIC_SUBTYPE_KEYS,
    VIDEO_EXTS,
)

CV_MODEL_PATH = MODELS_DIR / "cv_visual_classifier.joblib"

CV_SUBTYPE_CLASSES = sorted([*SPECIFIC_SUBTYPE_KEYS, "just_abnormal"])

CV_SCALAR_FEATURE_NAMES = [
    "cv_flow_mean",
    "cv_flow_std",
    "cv_flow_cv",
    "cv_lower_flow",
    "cv_upper_flow",
    "cv_lower_upper_ratio",
    "cv_lr_flow_asym",
    "cv_gei_lr_asym",
    "cv_gei_lower_spread",
    "cv_gei_lateral_sway",
]

_RESNET_LOCK = threading.Lock()
_RESNET_MODEL: torch.nn.Module | None = None
_CV_BUNDLE: dict[str, Any] | None = None
CV_CACHE_NPZ = DATA_DIR / "cv_visual_features.npz"


def _rotate_frame(frame: np.ndarray, snapped_deg: int) -> np.ndarray:
    if snapped_deg == -90:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if snapped_deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if snapped_deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    return frame


def get_resnet18_backbone() -> torch.nn.Module:
    """Load singleton ImageNet-pretrained ResNet-18 feature extractor (cached weights)."""
    global _RESNET_MODEL
    if _RESNET_MODEL is not None:
        return _RESNET_MODEL

    with _RESNET_LOCK:
        if _RESNET_MODEL is not None:
            return _RESNET_MODEL
        cache_path = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "resnet18-f37072fd.pth"
        if cache_path.exists():
            net = torchvision.models.resnet18(weights=None)
            state = torch.load(cache_path, map_location="cpu", weights_only=True)
            net.load_state_dict(state)
        else:
            net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        # Replace classification head with Identity -> returns 512-D embedding cleanly
        net.fc = torch.nn.Identity()  # type: ignore[assignment]
        net.eval()
        _RESNET_MODEL = net
        return _RESNET_MODEL


def extract_optical_flow_gei_and_composite(
    video_path: str | Path,
    snapped_deg: int = 0,
    num_frames: int = 12,
    size: int = 160,
    start_frac: float = 0.0,
    end_frac: float = 1.0,
) -> tuple[dict[str, float], np.ndarray] | None:
    """Compute pixel-space Optical Flow, Silhouette GEI stats, and (224,224,3) composite image."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames_bgr: list[np.ndarray] = []
    if total_frames >= num_frames:
        f_lo = int(np.clip(round(start_frac * max(total_frames - 1, 1)), 0, max(total_frames - num_frames, 0)))
        f_hi = int(np.clip(round(end_frac * max(total_frames - 1, 1)), f_lo + num_frames - 1, total_frames - 1))
        idxs = np.linspace(f_lo, f_hi, num_frames, dtype=int)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, f = cap.read()
            if ret and f is not None:
                frames_bgr.append(f)
    else:
        while True:
            ret, f = cap.read()
            if not ret or f is None:
                break
            frames_bgr.append(f)
        if len(frames_bgr) > num_frames:
            idxs = np.linspace(0, len(frames_bgr) - 1, num_frames, dtype=int)
            frames_bgr = [frames_bgr[i] for i in idxs]
    cap.release()

    if len(frames_bgr) < 4:
        return None

    grays: list[np.ndarray] = []
    for f in frames_bgr:
        f_up = _rotate_frame(f, snapped_deg)
        resized = cv2.resize(f_up, (size, size), interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY))

    stack = np.asarray(grays, dtype=np.float32)  # (T, H, W)
    med_bg = np.median(stack, axis=0)

    silhouettes: list[np.ndarray] = []
    flow_mags: list[np.ndarray] = []
    per_frame_flow_means: list[float] = []
    centroids_x: list[float] = []

    half_w = size // 2

    for t in range(len(grays)):
        bg_diff = np.abs(stack[t] - med_bg)
        temp_diff = np.abs(stack[t] - stack[t - 1]) if t > 0 else bg_diff
        sil_raw = 0.65 * bg_diff + 0.35 * temp_diff
        thresh = max(float(np.percentile(sil_raw, 72)), 12.0)
        sil = np.clip((sil_raw - thresh) / max(float(np.max(sil_raw) - thresh), 1.0), 0.0, 1.0)
        silhouettes.append(sil)

        mass = float(np.sum(sil))
        if mass > 1e-2:
            xs = np.arange(size, dtype=np.float32)[None, :]
            cx = float(np.sum(sil * xs) / mass) / size
            centroids_x.append(cx)

        if t > 0:
            flow = cv2.calcOpticalFlowFarneback(
                grays[t - 1],
                grays[t],
                None,  # type: ignore[arg-type]
                pyr_scale=0.5,
                levels=2,
                winsize=11,
                iterations=2,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            mag = np.hypot(flow[..., 0], flow[..., 1])
            flow_mags.append(mag)
            per_frame_flow_means.append(float(np.mean(mag)))

    gei = np.mean(np.asarray(silhouettes, dtype=np.float32), axis=0)  # (size, size)
    mean_flow = np.mean(np.asarray(flow_mags, dtype=np.float32), axis=0) if flow_mags else np.zeros((size, size), dtype=np.float32)

    cv_flow_mean = float(np.mean(per_frame_flow_means)) if per_frame_flow_means else 0.0
    cv_flow_std = float(np.std(per_frame_flow_means)) if len(per_frame_flow_means) > 1 else 0.0
    cv_flow_cv = float(cv_flow_std / max(cv_flow_mean, 1e-4))

    cv_lower_flow = float(np.mean(mean_flow[int(size * 0.55) :, :]))
    cv_upper_flow = float(np.mean(mean_flow[: int(size * 0.45), :]))
    cv_lower_upper_ratio = float(cv_lower_flow / max(cv_upper_flow, 1e-4))

    l_flow = float(np.mean(mean_flow[:, :half_w]))
    r_flow = float(np.mean(mean_flow[:, half_w:]))
    cv_lr_flow_asym = float(abs(l_flow - r_flow) / max(0.5 * (l_flow + r_flow), 1e-4) * 100.0)

    l_gei = float(np.mean(gei[:, :half_w]))
    r_gei = float(np.mean(gei[:, half_w:]))
    cv_gei_lr_asym = float(abs(l_gei - r_gei) / max(0.5 * (l_gei + r_gei), 1e-4) * 100.0)

    lower_gei = gei[int(size * 0.55) :, :]
    col_energy = np.mean(lower_gei, axis=0)
    col_mass = float(np.sum(col_energy))
    if col_mass > 1e-4:
        col_coords = np.arange(size, dtype=np.float32) / size
        mu_x = float(np.sum(col_energy * col_coords) / col_mass)
        cv_gei_lower_spread = float(np.sqrt(np.sum(col_energy * ((col_coords - mu_x) ** 2)) / col_mass))
    else:
        cv_gei_lower_spread = 0.15

    cv_gei_lateral_sway = float(np.std(centroids_x)) if len(centroids_x) >= 3 else 0.02

    scalars = {
        "cv_flow_mean": round(cv_flow_mean, 4),
        "cv_flow_std": round(cv_flow_std, 4),
        "cv_flow_cv": round(float(np.clip(cv_flow_cv, 0.0, 4.0)), 4),
        "cv_lower_flow": round(cv_lower_flow, 4),
        "cv_upper_flow": round(cv_upper_flow, 4),
        "cv_lower_upper_ratio": round(float(np.clip(cv_lower_upper_ratio, 0.0, 8.0)), 4),
        "cv_lr_flow_asym": round(float(np.clip(cv_lr_flow_asym, 0.0, 150.0)), 2),
        "cv_gei_lr_asym": round(float(np.clip(cv_gei_lr_asym, 0.0, 150.0)), 2),
        "cv_gei_lower_spread": round(cv_gei_lower_spread, 4),
        "cv_gei_lateral_sway": round(cv_gei_lateral_sway, 4),
    }

    # Build 3-channel (224, 224, 3) visual composite: R=GEI silhouette, G=Flow Magnitude, B=Mid Sobel Edges
    mid_gray = grays[len(grays) // 2]
    sx = cv2.Sobel(mid_gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(mid_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(sx, sy)

    r_ch = np.clip(gei / max(float(np.max(gei)), 1e-4), 0.0, 1.0)
    g_ch = np.clip(mean_flow / max(float(np.percentile(mean_flow, 98)), 1e-4), 0.0, 1.0)
    b_ch = np.clip(edge / max(float(np.percentile(edge, 98)), 1e-4), 0.0, 1.0)
    comp = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.float32)
    comp_224 = cv2.resize(comp, (224, 224), interpolation=cv2.INTER_LINEAR)

    return scalars, comp_224


def _images_to_resnet_embeddings(composites: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
    """Run batched ImageNet-normalized forward pass through ResNet-18."""
    backbone = get_resnet18_backbone()
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    embs = []
    with torch.no_grad():
        for i in range(0, len(composites), batch_size):
            batch_np = np.stack(composites[i : i + batch_size], axis=0)  # (B, 224, 224, 3)
            x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float()
            x = (x - mean) / std
            feat = backbone(x).cpu().numpy()
            # L2 normalize visual embedding per sample
            norms = np.linalg.norm(feat, axis=1, keepdims=True)
            feat = feat / np.maximum(norms, 1e-6)
            embs.append(feat)
    return np.vstack(embs).astype(np.float32)


def _map_state_to_cv_class(state: str) -> str:
    s = str(state).lower()
    if "drag" in s:
        return "foot_drag"
    if "left_limp" in s:
        return "left_limp"
    if "right_limp" in s:
        return "right_limp"
    if "jaust" in s or "just" in s:
        return "just_abnormal"
    for c in CORE_SIX_GAIT_TYPES:
        if c.split("_")[0] in s:
            return c
    return "just_abnormal"


def train_cv_visual_classifier(
    max_per_core: int = 160,
    max_normal_per_view: int = 280,
    max_jaust: int = 260,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Train Modality 3 Computer Vision models directly on actual MP4 videos (Optical Flow + GEI + ResNet-18)."""
    if use_cache and CV_CACHE_NPZ.exists():
        print(f"Loading cached Optical Flow + GEI + ResNet-18 visual features from {CV_CACHE_NPZ}...")
        cached = np.load(CV_CACHE_NPZ, allow_pickle=False)
        scalar_arr = cached["scalar_arr"].astype(np.float32)
        embs = cached["embs"].astype(np.float32)
        labels_bin = cached["labels_bin"].tolist()
        labels_sub = cached["labels_sub"].tolist()
        groups = cached["groups"].tolist()
    else:
        if not LINEAGE_MANIFEST_CSV.exists():
            raise FileNotFoundError(f"Lineage manifest missing: {LINEAGE_MANIFEST_CSV}")

        manifest = pd.read_csv(LINEAGE_MANIFEST_CSV)
        resolved_rows = []
        root_aug = Path(os.path.join(DATA_DIR.parent, "augmented_videos"))
        for _, row in manifest.iterrows():
            p = Path(str(row["path"]))
            if not p.exists():
                alt = root_aug / str(row["root_class"]) / str(row["specific_gait_state"]) / f"{row['video_id']}.mp4"
                if alt.exists():
                    p = alt
                else:
                    continue
            resolved_rows.append({
                "video_id": str(row["video_id"]),
                "parent": str(row["parent_video_id"]),
                "root_class": str(row["root_class"]),
                "state": str(row["specific_gait_state"]),
                "path": p,
            })

        raw_videos = [p for p in RAW_DATA_DIR.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        print(f"Found {len(resolved_rows)} augmented MP4s and {len(raw_videos)} raw videos for Computer Vision sampling.")

        mdf = pd.DataFrame(resolved_rows)
        rng = np.random.default_rng(42)
        picked_parts: list[pd.DataFrame] = []

        for norm_st in ["normal_front_view", "normal_side_view"]:
            sub = mdf[mdf["state"] == norm_st]
            if len(sub) > max_normal_per_view:
                sub = sub.sample(n=max_normal_per_view, random_state=42)
            picked_parts.append(sub)

        for st in CORE_SIX_GAIT_TYPES:
            sub = mdf[mdf["state"] == st]
            if len(sub) > max_per_core:
                sub = sub.sample(n=max_per_core, random_state=42)
            picked_parts.append(sub)

        jaust = mdf[mdf["state"] == "jaust_abnormal"]
        if len(jaust) > max_jaust:
            jaust = jaust.sample(n=max_jaust, random_state=42)
        picked_parts.append(jaust)

        for aux_st in ["drag_front", "drag_side", "left_limp_front", "left_limp_side", "right_limp_front", "right_limp_side"]:
            sub = mdf[mdf["state"] == aux_st]
            if len(sub) > 30:
                sub = sub.sample(n=30, random_state=42)
            picked_parts.append(sub)

        train_manifest = pd.concat(picked_parts, ignore_index=True)
        train_manifest = train_manifest.iloc[rng.permutation(len(train_manifest))].reset_index(drop=True)
        print(f"Extracting Optical Flow + GEI + ResNet-18 visual features from {len(train_manifest)} videos...", flush=True)

        rows_list = [row for _, row in train_manifest.iterrows()]

        def _extract_one(row_s: pd.Series) -> tuple[list[float], np.ndarray, int, str, str] | None:
            out = extract_optical_flow_gei_and_composite(row_s["path"], snapped_deg=0, num_frames=12)
            if out is None:
                return None
            sc, comp = out
            is_norm = 0 if row_s["root_class"] == "normal" else 1
            sub_lbl = "normal" if is_norm == 0 else _map_state_to_cv_class(row_s["state"])
            par = str(row_s["parent"])
            if par.startswith("gavd_") and "__" in par:
                par = par.split("__", 1)[0]
            return ([sc[k] for k in CV_SCALAR_FEATURE_NAMES], comp, is_norm, sub_lbl, par)

        scalars_list: list[list[float]] = []
        composites: list[np.ndarray] = []
        labels_bin = []
        labels_sub = []
        groups = []

        with ThreadPoolExecutor(max_workers=4) as ex:
            for i, res in enumerate(ex.map(_extract_one, rows_list), start=1):
                if res is not None:
                    sc_vec, comp, is_n, s_lbl, par = res
                    scalars_list.append(sc_vec)
                    composites.append(comp)
                    labels_bin.append(is_n)
                    labels_sub.append(s_lbl)
                    groups.append(par)
                if i % 350 == 0:
                    print(f"  CV Visual Extraction: [{i}/{len(rows_list)}] processed...", flush=True)

        embs = _images_to_resnet_embeddings(composites, batch_size=32)
        scalar_arr = np.asarray(scalars_list, dtype=np.float32)
        np.savez_compressed(
            CV_CACHE_NPZ,
            scalar_arr=scalar_arr,
            embs=embs,
            labels_bin=np.asarray(labels_bin, dtype=int),
            labels_sub=np.asarray(labels_sub),
            groups=np.asarray(groups),
        )

    pca = PCA(n_components=min(48, embs.shape[1], embs.shape[0] - 1), random_state=42)
    emb_pca = pca.fit_transform(embs)
    X_full = np.hstack([scalar_arr, emb_pca]).astype(np.float32)

    y_bin = np.asarray(labels_bin, dtype=int)
    grp_arr = np.asarray(groups)

    # 5-fold subject-grouped CV check on binary visual model
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_p1 = np.zeros(len(y_bin), dtype=np.float32)
    for tr, va in sgkf.split(X_full, y_bin, grp_arr):
        sc_cv = StandardScaler()
        Xtr = sc_cv.fit_transform(X_full[tr])
        Xva = sc_cv.transform(X_full[va])
        cat_f = CatBoostClassifier(iterations=220, depth=5, learning_rate=0.05, auto_class_weights="Balanced", thread_count=4, random_seed=42, verbose=0)
        cat_f.fit(Xtr, y_bin[tr])
        oof_p1[va] = cat_f.predict_proba(Xva)[:, 1]
    cv_auc = float(roc_auc_score(y_bin, oof_p1))
    cv_acc = float(accuracy_score(y_bin, (oof_p1 >= 0.5).astype(int)))
    print(f"CV Visual Modality (ResNet-18 + Optical Flow + GEI) 5-Fold AUC={cv_auc:.4f}, Acc={cv_acc*100:.2f}%")

    # Final binary CV model (exact 50/50 balanced Normal vs Abnormal weights so pixel visual checks never skew Abnormal)
    scaler_bin = StandardScaler()
    X_scaled = scaler_bin.fit_transform(X_full)
    n0 = max(float(np.sum(y_bin == 0)), 1.0)
    n1 = max(float(np.sum(y_bin == 1)), 1.0)
    sw_bin = np.where(y_bin == 0, 0.50 / n0, 0.50 / n1)
    sw_bin /= float(np.mean(sw_bin))

    cat_bin = CatBoostClassifier(iterations=320, depth=6, learning_rate=0.05, thread_count=4, random_seed=42, verbose=0)
    cat_bin.fit(X_scaled, y_bin, sample_weight=sw_bin)
    lr_bin = LogisticRegression(C=0.4, max_iter=1000, random_state=42)
    lr_bin.fit(X_scaled, y_bin, sample_weight=sw_bin)

    # Final 10-class visual syndrome classifier (9 trained types + just_abnormal)
    abn_mask = y_bin == 1
    X_abn = X_full[abn_mask]
    y_abn_str = np.asarray([labels_sub[i] for i in range(len(y_bin)) if abn_mask[i]])
    scaler_sub = StandardScaler()
    X_abn_scaled = scaler_sub.fit_transform(X_abn)

    sub_classes = sorted(list(np.unique(y_abn_str)))
    sub_map = {c: i for i, c in enumerate(sub_classes)}
    y_abn_int = np.array([sub_map[s] for s in y_abn_str], dtype=int)
    cnts = np.bincount(y_abn_int, minlength=len(sub_classes)).astype(np.float32)
    sw_sub = (1.0 / np.power(np.maximum(cnts, 1.0), 0.65))[y_abn_int]
    sw_sub /= float(np.mean(sw_sub))

    cat_sub = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05, thread_count=4, random_seed=42, verbose=0)
    cat_sub.fit(X_abn_scaled, y_abn_str, sample_weight=sw_sub)
    lr_sub = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
    lr_sub.fit(X_abn_scaled, y_abn_str, sample_weight=sw_sub)

    bundle = {
        "pca": pca,
        "scaler_bin": scaler_bin,
        "cat_bin": cat_bin,
        "lr_bin": lr_bin,
        "scaler_sub": scaler_sub,
        "cat_sub": cat_sub,
        "lr_sub": lr_sub,
        "sub_classes": list(cat_sub.classes_),
        "cv_auc": cv_auc,
        "cv_acc": cv_acc,
        "n_samples": len(y_bin),
    }
    joblib.dump(bundle, CV_MODEL_PATH)
    print(f"Saved Computer Vision Visual Modality bundle to {CV_MODEL_PATH} ({len(y_bin)} videos, {len(sub_classes)} visual states).")
    return bundle


def get_cv_bundle() -> dict[str, Any] | None:
    global _CV_BUNDLE
    if _CV_BUNDLE is None and CV_MODEL_PATH.exists():
        _CV_BUNDLE = joblib.load(CV_MODEL_PATH)
    return _CV_BUNDLE


def analyze_video_cv_visual(
    video_path: Path | str,
    snapped_deg: int = 0,
    duration_s: float = 0.0,
) -> dict[str, Any]:
    """Run Modality 3 (Optical Flow + Silhouette GEI + ResNet-18) with multi-window aggregation for long clips."""
    bundle = get_cv_bundle()
    if bundle is None:
        return {"available": False, "architecture": "Optical Flow + GEI + ResNet-18", "reason": "Model not trained"}

    if duration_s > 5.5:
        w_frac = float(np.clip(4.0 / duration_s, 0.20, 0.55))
        spans = [
            (0.05, min(1.0, 0.05 + w_frac)),
            (max(0.0, 0.50 - 0.5 * w_frac), min(1.0, 0.50 + 0.5 * w_frac)),
            (max(0.0, 0.95 - w_frac), 0.95),
        ]
    else:
        spans = [(0.0, 1.0)]

    window_outs: list[tuple[dict[str, float], np.ndarray]] = []
    for sf, ef in spans:
        res_out = extract_optical_flow_gei_and_composite(
            video_path, snapped_deg=snapped_deg, num_frames=12, start_frac=sf, end_frac=ef
        )
        if res_out is not None:
            window_outs.append(res_out)

    if not window_outs:
        return {"available": False, "architecture": "Optical Flow + GEI + ResNet-18", "reason": "Insufficient frames"}

    comps = [o[1] for o in window_outs]
    scs = [o[0] for o in window_outs]
    emb_all = _images_to_resnet_embeddings(comps, batch_size=len(comps))
    sub_classes: list[str] = list(bundle["sub_classes"])

    p_bins = []
    p_subs = []
    for sc_w, emb_w in zip(scs, emb_all):
        emb_pca = bundle["pca"].transform(emb_w[None, :])
        scalar_vec = np.array([[sc_w[k] for k in CV_SCALAR_FEATURE_NAMES]], dtype=np.float32)
        x_full = np.hstack([scalar_vec, emb_pca]).astype(np.float32)

        x_bin_s = bundle["scaler_bin"].transform(x_full)
        pb = 0.68 * bundle["cat_bin"].predict_proba(x_bin_s)[0] + 0.32 * bundle["lr_bin"].predict_proba(x_bin_s)[0]
        pb = pb / max(float(np.sum(pb)), 1e-8)
        p_bins.append(pb)

        x_sub_s = bundle["scaler_sub"].transform(x_full)
        ps = 0.68 * bundle["cat_sub"].predict_proba(x_sub_s)[0] + 0.32 * bundle["lr_sub"].predict_proba(x_sub_s)[0]
        ps = ps / max(float(np.sum(ps)), 1e-8)
        p_subs.append(ps)

    p_bin = np.mean(np.asarray(p_bins, dtype=np.float64), axis=0)
    p_bin = p_bin / max(float(np.sum(p_bin)), 1e-8)
    p_sub = np.mean(np.asarray(p_subs, dtype=np.float64), axis=0)
    p_sub = p_sub / max(float(np.sum(p_sub)), 1e-8)

    sc = {k: round(float(np.mean([s[k] for s in scs])), 4) for k in scs[0]}
    comp = comps[len(comps) // 2]
    cv_subtype_probs = {cls: round(float(p) * 100.0, 2) for cls, p in zip(sub_classes, p_sub)}

    top_sub = max(cv_subtype_probs.items(), key=lambda kv: kv[1])

    # Render colorized Optical Flow + GEI + Edge composite preview for UI Analytics Dashboard
    flow_u8 = np.clip(comp[:, :, 1] * 255.0, 0, 255).astype(np.uint8)
    flow_heat = cv2.applyColorMap(flow_u8, cv2.COLORMAP_TURBO)
    gei_u8 = np.clip(comp[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
    edge_u8 = np.clip(comp[:, :, 2] * 255.0, 0, 255).astype(np.uint8)
    base_vis = np.full((224, 224, 3), (26, 12, 6), dtype=np.uint8)
    vis = cv2.addWeighted(base_vis, 0.42, flow_heat, 0.72, 0)
    vis[:, :, 0] = np.clip(vis[:, :, 0].astype(np.int32) + (gei_u8 * 0.42).astype(np.int32) + (edge_u8 * 0.35).astype(np.int32), 0, 255).astype(np.uint8)
    vis[:, :, 1] = np.clip(vis[:, :, 1].astype(np.int32) + (gei_u8 * 0.34).astype(np.int32) + (edge_u8 * 0.28).astype(np.int32), 0, 255).astype(np.uint8)
    vis_160 = cv2.resize(vis, (160, 160), interpolation=cv2.INTER_AREA)
    ok_enc, buf_png = cv2.imencode(".png", vis_160)
    composite_preview_b64 = (
        "data:image/png;base64," + base64.b64encode(buf_png.tobytes()).decode("ascii")
        if ok_enc
        else None
    )

    return {
        "available": True,
        "architecture": "Optical Flow + GEI + ResNet-18",
        "prob_normal": round(float(p_bin[0]) * 100.0, 1),
        "prob_abnormal": round(float(p_bin[1]) * 100.0, 1),
        "prediction": "ABNORMAL" if float(p_bin[1]) >= 0.5 else "NORMAL",
        "cv_subtype_probs": cv_subtype_probs,
        "top_subtype_key": top_sub[0],
        "top_subtype_conf": round(float(top_sub[1]), 1),
        "visual_metrics": sc,
        "composite_preview_b64": composite_preview_b64,
        "windows_analyzed": len(window_outs),
    }


if __name__ == "__main__":
    train_cv_visual_classifier()
