"""Biomechanical, Frequency, and Side-Specific Kinematic Feature Extraction.

Extracts upright-aligned, side-aware (Left vs Right) clinical biometric markers from
normalized 3D keypoint sequences (T, 33, 4):
1. Spatiotemporal & Rhythm (cadence, stride length, step width, stride time, CV, stance/swing)
2. Side-Specific Joint Ranges of Motion (Left/Right hip, knee, ankle ROM & diffs)
3. Trunk Posture & Pelvic Stability (sagittal forward lean, coronal lateral sway, pelvic obliquity)
4. Kinematic Derivatives & Jerk (knee/ankle/hip angular velocity and jerk)
5. Foot Clearance, Arm Swing & Syndrome Markers (shuffling, steppage lift, circumduction, scissoring)
6. Phase-Space & Spectral Harmonics (Poincaré SD1/SD2, FFT dominant freq, harmonic ratio, entropy)
"""

from __future__ import annotations

import csv
from typing import Any

import numpy as np

from pipeline.config import (
    FEATURE_COLUMNS,
    FEATURE_CSV_PATH,
    KEYPOINTS_DIR,
    LINEAGE_MANIFEST_CSV,
    POSE_MANIFEST_CSV,
)
from pipeline.pose_extractor import (
    LEFT_ANKLE,
    LEFT_FOOT,
    LEFT_HEEL,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_FOOT,
    RIGHT_HEEL,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    normalize_sequence_upright,
)


def compute_angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute interior 3D angle at joint b (degrees). Inputs are (T, 3)."""
    ba = a - b
    bc = c - b
    nba = np.linalg.norm(ba, axis=1)
    nbc = np.linalg.norm(bc, axis=1)
    denom = np.clip(nba * nbc, 1e-7, None)
    cos = np.clip(np.sum(ba * bc, axis=1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def compute_angle_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Compute interior 2D (XY) angle at joint b (degrees). Inputs are (T, >=2)."""
    ba = a[:, :2] - b[:, :2]
    bc = c[:, :2] - b[:, :2]
    nba = np.linalg.norm(ba, axis=1)
    nbc = np.linalg.norm(bc, axis=1)
    denom = np.clip(nba * nbc, 1e-7, None)
    cos = np.clip(np.sum(ba * bc, axis=1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _smooth_1d(sig: np.ndarray, win: int) -> np.ndarray:
    """Zero-phase moving-average smoothing."""
    if len(sig) < 5 or win <= 1:
        return sig
    win = min(win, len(sig) if len(sig) % 2 == 1 else len(sig) - 1)
    if win < 3:
        return sig
    kernel = np.ones(win, dtype=np.float64) / win
    padded = np.pad(sig, (win // 2, win // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(sig)]


def _robust_rom(angles: np.ndarray) -> float:
    """Compute robust range of motion (95th - 5th percentile) to suppress single-frame jitter."""
    if len(angles) < 4:
        return 0.0
    return float(np.nanpercentile(angles, 95) - np.nanpercentile(angles, 5))


def find_gait_peaks(signal: np.ndarray, min_dist: int, min_prom_frac: float = 0.25) -> np.ndarray:
    """Detect prominent gait cycle peaks with adaptive thresholding."""
    if len(signal) < 6:
        return np.array([], dtype=int)
    diff = np.diff(signal)
    peaks = np.where((diff[:-1] > 0) & (diff[1:] <= 0))[0] + 1
    if len(peaks) == 0:
        return peaks

    sig_std = float(np.nanstd(signal))
    thresh = float(np.nanmean(signal) + min_prom_frac * sig_std)
    peaks = peaks[signal[peaks] >= thresh]
    if len(peaks) == 0:
        return peaks

    kept = [int(peaks[0])]
    for p in peaks[1:]:
        if p - kept[-1] >= min_dist:
            kept.append(int(p))
        elif signal[p] > signal[kept[-1]]:
            kept[-1] = int(p)
    return np.asarray(kept, dtype=int)


def compute_spectral_features(signal_1d: np.ndarray, fps: float) -> tuple[float, float, float, float]:
    """Compute dominant frequency, spectral energy ratio, harmonic ratio, and entropy via FFT."""
    n = len(signal_1d)
    if n < 12 or float(np.nanstd(signal_1d)) < 1e-6:
        return 1.2, 0.72, 2.2, 0.65

    sig_detrend = signal_1d - np.mean(signal_1d)
    window = np.hanning(n)
    sig_win = sig_detrend * window

    fft_vals = np.abs(np.fft.rfft(sig_win))
    freqs = np.fft.rfftfreq(n, d=1.0 / fps)

    walk_mask = (freqs >= 0.45) & (freqs <= 3.5)
    if np.any(walk_mask) and np.max(fft_vals[walk_mask]) > 1e-6:
        walk_freqs = freqs[walk_mask]
        walk_fft = fft_vals[walk_mask]
        dom_freq = float(walk_freqs[np.argmax(walk_fft)])
    else:
        dom_freq = 1.1

    total_power = float(np.sum(fft_vals**2) + 1e-8)
    walk_power = float(np.sum(fft_vals[walk_mask] ** 2) if np.any(walk_mask) else total_power * 0.7)
    spectral_energy_ratio = float(np.clip(walk_power / total_power, 0.1, 1.0))

    harmonic_ratio = 2.2
    if dom_freq > 0.35:
        harmonics = [dom_freq * k for k in range(1, 7)]
        even_power = 0.0
        odd_power = 0.0
        for idx, h in enumerate(harmonics, start=1):
            if h <= freqs[-1]:
                h_idx = int(np.argmin(np.abs(freqs - h)))
                val = float(fft_vals[h_idx] ** 2)
                if idx % 2 == 0:
                    even_power += val
                else:
                    odd_power += val
        if odd_power > 1e-6:
            harmonic_ratio = float(np.clip(even_power / odd_power, 0.2, 12.0))

    norm_psd = (fft_vals**2) / total_power
    norm_psd = norm_psd[norm_psd > 1e-12]
    spectral_entropy = float(-np.sum(norm_psd * np.log2(norm_psd)) / max(np.log2(len(fft_vals) + 1e-5), 1e-5))

    return (
        round(dom_freq, 2),
        round(spectral_energy_ratio, 3),
        round(harmonic_ratio, 2),
        round(float(np.clip(spectral_entropy, 0.0, 1.0)), 3),
    )


def compute_poincare_descriptors(intervals: list[float] | np.ndarray) -> tuple[float, float, float]:
    """Compute Poincaré plot descriptors: SD1 (short-term), SD2 (long-term), and SD1/SD2 ratio."""
    if len(intervals) < 3:
        return 0.04, 0.08, 0.50

    pts = np.asarray(intervals, dtype=np.float64)
    x = pts[:-1]
    y = pts[1:]
    diff = x - y
    sd1 = float(np.sqrt(0.5 * np.var(diff)))
    sd2 = float(np.sqrt(np.clip(2.0 * np.var(pts) - 0.5 * np.var(diff), 1e-6, None)))
    ratio = float(sd1 / max(sd2, 1e-4))
    return round(sd1, 4), round(sd2, 4), round(float(np.clip(ratio, 0.05, 3.0)), 3)


def _interpolate_invalid_frames(seq: np.ndarray) -> tuple[np.ndarray, float]:
    """Filter/interpolate undetected zero frames so dropouts don't cause fake angle spikes."""
    t = seq.shape[0]
    vis = seq[:, :, 3] if seq.shape[2] >= 4 else np.ones((t, 33), dtype=np.float32)
    frame_vis = np.nanmean(vis, axis=1)
    valid_mask = frame_vis > 0.15
    valid_ratio = float(np.mean(valid_mask))

    if not np.any(valid_mask) or np.sum(valid_mask) < 4:
        return seq, valid_ratio

    out = seq.copy()
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < t:
        all_idx = np.arange(t)
        for j in range(33):
            for c in range(3):
                out[:, j, c] = np.interp(all_idx, valid_idx, seq[valid_idx, j, c])
    return out, valid_ratio


def extract_biomechanical_features(seq: np.ndarray, fps: float = 24.0) -> dict[str, float]:
    """Compute upright-aligned, side-specific clinical gait metrics from (T, 33, 4) keypoints."""
    t = seq.shape[0]
    fps = max(float(fps), 1.0)
    duration_s = t / fps

    default_feats = {col: 0.0 for col in FEATURE_COLUMNS}
    default_feats["duration_s"] = round(duration_s, 2)
    default_feats["valid_frame_ratio"] = 0.0

    if t < 10:
        return default_feats

    # 1. Interpolate invalid frames & snap-rotate sideways screen recordings upright
    seq_clean, valid_ratio = _interpolate_invalid_frames(seq)
    seq_aligned, _ = normalize_sequence_upright(seq_clean)

    # Extract 3D joint coordinate trajectories (T, 3)
    l_sh = seq_aligned[:, LEFT_SHOULDER, :3]
    r_sh = seq_aligned[:, RIGHT_SHOULDER, :3]
    l_hip = seq_aligned[:, LEFT_HIP, :3]
    r_hip = seq_aligned[:, RIGHT_HIP, :3]
    l_knee = seq_aligned[:, LEFT_KNEE, :3]
    r_knee = seq_aligned[:, RIGHT_KNEE, :3]
    l_ank = seq_aligned[:, LEFT_ANKLE, :3]
    r_ank = seq_aligned[:, RIGHT_ANKLE, :3]
    l_heel = seq_aligned[:, LEFT_HEEL, :3]
    r_heel = seq_aligned[:, RIGHT_HEEL, :3]
    l_foot = seq_aligned[:, LEFT_FOOT, :3]
    r_foot = seq_aligned[:, RIGHT_FOOT, :3]
    l_wrist = seq_aligned[:, LEFT_WRIST, :3]
    r_wrist = seq_aligned[:, RIGHT_WRIST, :3]

    mid_hip = (l_hip + r_hip) / 2.0
    mid_sh = (l_sh + r_sh) / 2.0

    # ---------------- 1. Side-Specific Joint Angles & Ranges (2D XY damped Z to curb depth noise) ----------------
    # Blend 2D planar angle (robust to MediaPipe Z depth distortion) with 3D angle
    l_hip_ang = 0.65 * compute_angle_2d(l_sh, l_hip, l_knee) + 0.35 * compute_angle_3d(l_sh, l_hip, l_knee)
    r_hip_ang = 0.65 * compute_angle_2d(r_sh, r_hip, r_knee) + 0.35 * compute_angle_3d(r_sh, r_hip, r_knee)
    left_hip_rom = _robust_rom(l_hip_ang)
    right_hip_rom = _robust_rom(r_hip_ang)
    hip_range = 0.5 * (left_hip_rom + right_hip_rom)
    hip_rom_diff = left_hip_rom - right_hip_rom

    l_knee_ang = 0.65 * compute_angle_2d(l_hip, l_knee, l_ank) + 0.35 * compute_angle_3d(l_hip, l_knee, l_ank)
    r_knee_ang = 0.65 * compute_angle_2d(r_hip, r_knee, r_ank) + 0.35 * compute_angle_3d(r_hip, r_knee, r_ank)
    left_knee_rom = _robust_rom(l_knee_ang)
    right_knee_rom = _robust_rom(r_knee_ang)
    knee_range = 0.5 * (left_knee_rom + right_knee_rom)
    knee_rom_diff = left_knee_rom - right_knee_rom

    l_ank_ang = 0.65 * compute_angle_2d(l_knee, l_ank, l_foot) + 0.35 * compute_angle_3d(l_knee, l_ank, l_foot)
    r_ank_ang = 0.65 * compute_angle_2d(r_knee, r_ank, r_foot) + 0.35 * compute_angle_3d(r_knee, r_ank, r_foot)
    left_ankle_rom = _robust_rom(l_ank_ang)
    right_ankle_rom = _robust_rom(r_ank_ang)
    ankle_range = 0.5 * (left_ankle_rom + right_ankle_rom)
    ankle_rom_diff = left_ankle_rom - right_ankle_rom

    # ---------------- 2. Trunk Posture (Forward Lean vs Lateral Sway) ----------------
    torso_vec = mid_sh - mid_hip
    # Coronal/2D XY torso tilt from vertical (0, -1): captures lateral sway in front view OR sagittal stoop in side view
    lean_xy = np.degrees(np.arctan2(torso_vec[:, 0], np.clip(-torso_vec[:, 1], 1e-4, None)))
    lean_xy_abs = np.abs(lean_xy)
    # Z-damped forward pitch (0.30*Z prevents MediaPipe front-view Z bias from inflating lean to 50 deg)
    lean_sagittal = np.degrees(
        np.arctan2(
            np.sqrt(torso_vec[:, 0] ** 2 + (0.30 * torso_vec[:, 2]) ** 2),
            np.clip(-torso_vec[:, 1], 1e-4, None),
        )
    )
    trunk_forward_lean = float(np.nanmean(lean_sagittal))
    trunk_lateral_sway = float(np.nanstd(lean_xy))
    trunk_lean_mean = float(np.nanmean(lean_xy_abs))
    trunk_lean_std = float(np.nanstd(lean_sagittal))

    # ---------------- 3. Kinematic Derivatives (Velocity & Jerk) ----------------
    dt = 1.0 / fps
    smooth_win = max(3, round(0.10 * fps))
    if smooth_win % 2 == 0:
        smooth_win += 1

    l_knee_sm = _smooth_1d(l_knee_ang, smooth_win)
    r_knee_sm = _smooth_1d(r_knee_ang, smooth_win)
    knee_ang_mean = 0.5 * (l_knee_sm + r_knee_sm)
    knee_vel = np.abs(np.diff(knee_ang_mean)) / dt
    knee_jerk = np.abs(np.diff(knee_vel)) / dt if len(knee_vel) > 1 else np.array([0.0])
    knee_angular_velocity_max = float(np.nanpercentile(knee_vel, 95)) if len(knee_vel) > 0 else 0.0
    knee_jerk_mean = float(np.nanmean(knee_jerk)) if len(knee_jerk) > 0 else 0.0

    l_ank_sm = _smooth_1d(l_ank_ang, smooth_win)
    r_ank_sm = _smooth_1d(r_ank_ang, smooth_win)
    ank_ang_mean = 0.5 * (l_ank_sm + r_ank_sm)
    ank_vel = np.abs(np.diff(ank_ang_mean)) / dt
    ank_jerk = np.abs(np.diff(ank_vel)) / dt if len(ank_vel) > 1 else np.array([0.0])
    ankle_angular_velocity_max = float(np.nanpercentile(ank_vel, 95)) if len(ank_vel) > 0 else 0.0
    ankle_jerk_mean = float(np.nanmean(ank_jerk)) if len(ank_jerk) > 0 else 0.0

    hip_ang_mean = _smooth_1d(0.5 * (l_hip_ang + r_hip_ang), smooth_win)
    hip_vel = np.abs(np.diff(hip_ang_mean)) / dt
    hip_angular_velocity_max = float(np.nanpercentile(hip_vel, 95)) if len(hip_vel) > 0 else 0.0

    # Side-specific linear ankle speeds (XY plane dominant for stability)
    l_ank_speed_arr = np.linalg.norm(np.diff(l_ank[:, :2], axis=0), axis=1) * fps
    r_ank_speed_arr = np.linalg.norm(np.diff(r_ank[:, :2], axis=0), axis=1) * fps
    left_ankle_speed = float(np.nanmean(l_ank_speed_arr)) if len(l_ank_speed_arr) > 0 else 0.5
    right_ankle_speed = float(np.nanmean(r_ank_speed_arr)) if len(r_ank_speed_arr) > 0 else 0.5
    ankle_speed_diff = left_ankle_speed - right_ankle_speed
    speed_combined = 0.5 * (l_ank_speed_arr + r_ank_speed_arr)
    ankle_speed_mean = float(np.nanmean(speed_combined)) if len(speed_combined) > 0 else 0.5
    ankle_speed_max = float(np.nanpercentile(speed_combined, 95)) if len(speed_combined) > 0 else 1.0

    # ---------------- 4. Phase-Space & Dynamic Posture ----------------
    hip_vec = r_hip - l_hip
    hip_transverse = np.hypot(hip_vec[:, 0], 0.5 * hip_vec[:, 2])
    pelvic_obliquity = np.degrees(np.arctan2(hip_vec[:, 1], np.clip(hip_transverse, 0.12, None)))
    pelvic_obliquity_mean = float(np.nanmean(np.abs(pelvic_obliquity)))
    pelvic_obliquity_std = float(np.nanstd(pelvic_obliquity))

    l_foot_vec = l_foot - l_heel
    r_foot_vec = r_foot - r_heel
    foot_vec_mean = 0.5 * (l_foot_vec + r_foot_vec)
    foot_pitch = np.degrees(np.arctan2(-foot_vec_mean[:, 1], np.clip(np.abs(foot_vec_mean[:, 0]), 1e-4, None)))
    foot_strike_angle = float(np.nanpercentile(foot_pitch, 85)) if len(foot_pitch) > 0 else 18.0
    push_off_angle = float(np.nanpercentile(foot_pitch, 15)) if len(foot_pitch) > 0 else -15.0

    # ---------------- 5. Robust Alternating Step Detection, Cadence & Stride Intervals ----------------
    sep_x = _smooth_1d(l_ank[:, 0] - r_ank[:, 0], smooth_win)
    sep_y = _smooth_1d(l_ank[:, 1] - r_ank[:, 1], smooth_win)
    knee_diff_sig = _smooth_1d((l_knee_ang - r_knee_ang) / 45.0, smooth_win)

    # Pick the highest-SNR alternating gait signal across views (side vs front)
    candidates = [sep_x, sep_y, knee_diff_sig]
    stds = [float(np.nanstd(c)) for c in candidates]
    gait_osc = candidates[int(np.argmax(stds))]

    min_step_dist = max(int(0.32 * fps), 4)
    pos_peaks = find_gait_peaks(gait_osc, min_step_dist, min_prom_frac=0.20)
    neg_peaks = find_gait_peaks(-gait_osc, min_step_dist, min_prom_frac=0.20)

    all_events = np.sort(np.concatenate([pos_peaks, neg_peaks]))
    # Enforce minimum refractory period between consecutive alternating steps
    filtered_events: list[int] = []
    for ev in all_events:
        if not filtered_events or (ev - filtered_events[-1]) >= min_step_dist:
            filtered_events.append(int(ev))

    step_intervals = np.diff(filtered_events) / fps if len(filtered_events) >= 2 else np.array([], dtype=float)
    if len(step_intervals) >= 2:
        med_step_t = float(np.median(step_intervals))
        cadence_spm = float(60.0 / max(med_step_t, 0.25))
        stride_time_mean = float(2.0 * np.mean(step_intervals))
        stride_time_cv = float((np.std(step_intervals) / max(np.mean(step_intervals), 1e-4)) * 100.0)
    elif len(filtered_events) >= 2 and duration_s > 0.5:
        cadence_spm = float((len(filtered_events) / duration_s) * 60.0)
        stride_time_mean = float(2.0 * float(step_intervals[0]))
        stride_time_cv = 6.0
    else:
        cadence_spm = 96.0
        stride_time_mean = 1.15
        stride_time_cv = 6.5

    # Stride-to-stride intervals for Poincaré plot
    stride_intervals = []
    if len(pos_peaks) >= 2:
        stride_intervals.extend(np.diff(pos_peaks) / fps)
    if len(neg_peaks) >= 2:
        stride_intervals.extend(np.diff(neg_peaks) / fps)
    if not stride_intervals and len(step_intervals) >= 3:
        stride_intervals = list(step_intervals * 2.0)

    poincare_sd1, poincare_sd2, poincare_ratio = compute_poincare_descriptors(stride_intervals)

    # ---------------- 6. Side-Specific Foot Clearance, Stride Excursion, Arm Swing & Syndrome Markers ----------------
    # Vertical foot clearance relative to stance floor baseline (90th - 10th percentile of ankle Y)
    left_foot_clearance = float(np.nanpercentile(l_ank[:, 1], 90) - np.nanpercentile(l_ank[:, 1], 10))
    right_foot_clearance = float(np.nanpercentile(r_ank[:, 1], 90) - np.nanpercentile(r_ank[:, 1], 10))
    foot_clearance_mean = 0.5 * (left_foot_clearance + right_foot_clearance)
    foot_clearance_diff = left_foot_clearance - right_foot_clearance

    # Step excursion per leg relative to mid-hip along primary walking plane
    l_exc_x = float(np.nanpercentile(l_ank[:, 0], 90) - np.nanpercentile(l_ank[:, 0], 10))
    r_exc_x = float(np.nanpercentile(r_ank[:, 0], 90) - np.nanpercentile(r_ank[:, 0], 10))
    l_exc_z = float(np.nanpercentile(l_ank[:, 2], 90) - np.nanpercentile(l_ank[:, 2], 10))
    r_exc_z = float(np.nanpercentile(r_ank[:, 2], 90) - np.nanpercentile(r_ank[:, 2], 10))
    use_x = (l_exc_x + r_exc_x) >= 0.7 * (l_exc_z + r_exc_z)
    left_step_excursion = l_exc_x if use_x else max(l_exc_x, 0.5 * l_exc_z)
    right_step_excursion = r_exc_x if use_x else max(r_exc_x, 0.5 * r_exc_z)
    stride_length = 0.5 * (left_step_excursion + right_step_excursion)

    step_len_mean = max(0.5 * (left_step_excursion + right_step_excursion), 1e-4)
    step_length_asymmetry = float((abs(left_step_excursion - right_step_excursion) / step_len_mean) * 100.0)

    # Step width (mean coronal ankle separation)
    step_width = float(np.nanmean(np.abs(l_ank[:, 0] - r_ank[:, 0])))

    # Arm swing amplitude (2D XY wrist excursion normalized by torso) -> crucial for Parkinsonian hypokinesia!
    left_arm_swing = float(
        np.linalg.norm([
            np.nanpercentile(l_wrist[:, 0], 92) - np.nanpercentile(l_wrist[:, 0], 8),
            np.nanpercentile(l_wrist[:, 1], 92) - np.nanpercentile(l_wrist[:, 1], 8),
        ])
    )
    right_arm_swing = float(
        np.linalg.norm([
            np.nanpercentile(r_wrist[:, 0], 92) - np.nanpercentile(r_wrist[:, 0], 8),
            np.nanpercentile(r_wrist[:, 1], 92) - np.nanpercentile(r_wrist[:, 1], 8),
        ])
    )
    arm_swing_mean = 0.5 * (left_arm_swing + right_arm_swing)
    arm_swing_diff = left_arm_swing - right_arm_swing
    arm_swing_asymmetry = float((abs(left_arm_swing - right_arm_swing) / max(arm_swing_mean, 1e-4)) * 100.0)

    # Syndrome-specific biomechanical indices:
    # A) Knee scissoring ratio (Diplegic): minimum medial knee gap / hip width
    hip_w = float(np.nanmedian(np.abs(l_hip[:, 0] - r_hip[:, 0])))
    knee_gap_p10 = float(np.nanpercentile(np.abs(l_knee[:, 0] - r_knee[:, 0]), 10))
    knee_scissoring_ratio = float(np.clip(knee_gap_p10 / max(hip_w, 0.08), 0.0, 3.0))

    # B) High knee lift index (Neuropathic steppage): highest knee elevation relative to mid-hip
    # Remember +Y is down, so smaller knee[:, 1] means higher lifted knee!
    l_knee_lift = float(np.nanpercentile(-l_knee[:, 1], 95))
    r_knee_lift = float(np.nanpercentile(-r_knee[:, 1], 95))
    high_knee_lift_index = max(l_knee_lift, r_knee_lift)
    steppage_asymmetry = float(
        (abs(l_knee_lift - r_knee_lift) / max(0.5 * (abs(l_knee_lift) + abs(r_knee_lift)), 1e-4)) * 100.0
    )

    # C) Circumduction lateral swing arc (Hemiplegic): max outward lateral ankle excursion & L/R asymmetry
    l_lat_arc = float(np.nanpercentile(np.abs(l_ank[:, 0] - l_hip[:, 0]), 95))
    r_lat_arc = float(np.nanpercentile(np.abs(r_ank[:, 0] - r_hip[:, 0]), 95))
    circumduction_lateral_arc = max(l_lat_arc, r_lat_arc)
    circumduction_asymmetry = float(
        (abs(l_lat_arc - r_lat_arc) / max(0.5 * (l_lat_arc + r_lat_arc), 1e-4)) * 100.0
    )

    # Unilateral joint ROM asymmetry ratios (% difference between L and R) & Hemiplegic-vs-Waddling discriminant
    hip_rom_asym_pct = float((abs(left_hip_rom - right_hip_rom) / max(hip_range, 1.0)) * 100.0)
    knee_rom_asym_pct = float((abs(left_knee_rom - right_knee_rom) / max(knee_range, 1.0)) * 100.0)
    ankle_rom_asym_pct = float((abs(left_ankle_rom - right_ankle_rom) / max(ankle_range, 1.0)) * 100.0)
    hemi_vs_waddling_ratio = float(
        (knee_rom_asym_pct + arm_swing_asymmetry + circumduction_asymmetry)
        / (pelvic_obliquity_std + trunk_lateral_sway + 4.0)
    )

    # D) Shuffling index (Parkinsonian): high cadence combined with short stride and low clearance
    shuffling_index = float(
        np.clip(
            (cadence_spm / 100.0) / (max(stride_length, 0.05) * max(foot_clearance_mean, 0.04) * 100.0),
            0.0,
            25.0,
        )
    )

    # ---------------- 7. Frequency & Spectral Harmonics (on dynamic gait oscillation, NOT zeroed mid_hip!) ----------------
    ank_vert_osc = 0.5 * (l_ank[:, 1] + r_ank[:, 1])
    vertical_com_range = float(np.nanpercentile(ank_vert_osc, 95) - np.nanpercentile(ank_vert_osc, 5))
    dom_freq, spectral_energy_ratio, harmonic_ratio, spectral_entropy = compute_spectral_features(gait_osc, fps)

    # ---------------- 8. Bilateral Asymmetry & Stance Telemetry ----------------
    mean_speed = max(0.5 * (left_ankle_speed + right_ankle_speed), 1e-4)
    symmetry_index = float((abs(left_ankle_speed - right_ankle_speed) / mean_speed) * 100.0)

    l_thresh = 0.35 * max(left_ankle_speed, 1e-3)
    r_thresh = 0.35 * max(right_ankle_speed, 1e-3)
    left_stance_ratio = float(np.mean(l_ank_speed_arr < l_thresh)) if len(l_ank_speed_arr) > 0 else 0.6
    right_stance_ratio = float(np.mean(r_ank_speed_arr < r_thresh)) if len(r_ank_speed_arr) > 0 else 0.6
    stance_ratio_diff = left_stance_ratio - right_stance_ratio

    stance_thresh = 0.30 * max(ankle_speed_mean, 1e-3)
    stance_frames = int(np.sum((l_ank_speed_arr < stance_thresh) | (r_ank_speed_arr < stance_thresh))) if len(l_ank_speed_arr) > 0 else int(0.6 * t)
    stance_swing_ratio = float(stance_frames / max(t - stance_frames, 1))

    return {
        # 1. Spatiotemporal & Rhythm (6)
        "cadence_spm": round(float(np.clip(cadence_spm, 40.0, 175.0)), 2),
        "stride_length": round(float(stride_length), 4),
        "step_width": round(float(step_width), 4),
        "stride_time_mean": round(float(stride_time_mean), 3),
        "stride_time_cv": round(float(np.clip(stride_time_cv, 0.0, 100.0)), 2),
        "stance_swing_ratio": round(float(np.clip(stance_swing_ratio, 0.1, 5.0)), 2),
        # 2. Bilateral & Side-Specific Joint ROM (12)
        "hip_angle_range": round(float(hip_range), 2),
        "left_hip_rom": round(float(left_hip_rom), 2),
        "right_hip_rom": round(float(right_hip_rom), 2),
        "hip_rom_diff": round(float(hip_rom_diff), 2),
        "knee_angle_range": round(float(knee_range), 2),
        "left_knee_rom": round(float(left_knee_rom), 2),
        "right_knee_rom": round(float(right_knee_rom), 2),
        "knee_rom_diff": round(float(knee_rom_diff), 2),
        "ankle_angle_range": round(float(ankle_range), 2),
        "left_ankle_rom": round(float(left_ankle_rom), 2),
        "right_ankle_rom": round(float(right_ankle_rom), 2),
        "ankle_rom_diff": round(float(ankle_rom_diff), 2),
        # 3. Trunk Posture & Pelvic Stability (6)
        "trunk_lean_mean": round(float(trunk_lean_mean), 2),
        "trunk_lean_std": round(float(trunk_lean_std), 2),
        "trunk_forward_lean": round(float(trunk_forward_lean), 2),
        "trunk_lateral_sway": round(float(trunk_lateral_sway), 2),
        "pelvic_obliquity_mean": round(float(pelvic_obliquity_mean), 2),
        "pelvic_obliquity_std": round(float(pelvic_obliquity_std), 2),
        # 4. Kinematic Derivatives & Jerk (5)
        "knee_angular_velocity_max": round(float(knee_angular_velocity_max), 2),
        "knee_jerk_mean": round(float(knee_jerk_mean), 2),
        "ankle_angular_velocity_max": round(float(ankle_angular_velocity_max), 2),
        "ankle_jerk_mean": round(float(ankle_jerk_mean), 2),
        "hip_angular_velocity_max": round(float(hip_angular_velocity_max), 2),
        # 5. Side-Specific Foot Clearance, Arm Swing & Syndrome Markers (15)
        "foot_strike_angle": round(float(foot_strike_angle), 2),
        "push_off_angle": round(float(push_off_angle), 2),
        "left_foot_clearance": round(float(left_foot_clearance), 4),
        "right_foot_clearance": round(float(right_foot_clearance), 4),
        "foot_clearance_mean": round(float(foot_clearance_mean), 4),
        "foot_clearance_diff": round(float(foot_clearance_diff), 4),
        "left_arm_swing": round(float(left_arm_swing), 4),
        "right_arm_swing": round(float(right_arm_swing), 4),
        "arm_swing_mean": round(float(arm_swing_mean), 4),
        "arm_swing_asymmetry": round(float(np.clip(arm_swing_asymmetry, 0.0, 100.0)), 2),
        "arm_swing_diff": round(float(arm_swing_diff), 4),
        "knee_scissoring_ratio": round(float(knee_scissoring_ratio), 3),
        "high_knee_lift_index": round(float(high_knee_lift_index), 3),
        "circumduction_lateral_arc": round(float(circumduction_lateral_arc), 3),
        "shuffling_index": round(float(shuffling_index), 3),
        # 6. Phase-Space & Spectral Harmonics (7)
        "poincare_sd1": round(float(poincare_sd1), 4),
        "poincare_sd2": round(float(poincare_sd2), 4),
        "poincare_ratio": round(float(poincare_ratio), 3),
        "dominant_freq_hz": round(float(dom_freq), 2),
        "spectral_energy_ratio": round(float(spectral_energy_ratio), 3),
        "harmonic_ratio": round(float(harmonic_ratio), 2),
        "spectral_entropy": round(float(spectral_entropy), 3),
        # 7. Bilateral Limb Speed & Asymmetry Telemetry (19)
        "symmetry_index": round(float(np.clip(symmetry_index, 0.0, 100.0)), 2),
        "step_length_asymmetry": round(float(np.clip(step_length_asymmetry, 0.0, 100.0)), 2),
        "left_step_excursion": round(float(left_step_excursion), 4),
        "right_step_excursion": round(float(right_step_excursion), 4),
        "ankle_speed_mean": round(float(ankle_speed_mean), 3),
        "ankle_speed_max": round(float(ankle_speed_max), 3),
        "left_ankle_speed": round(float(left_ankle_speed), 3),
        "right_ankle_speed": round(float(right_ankle_speed), 3),
        "ankle_speed_diff": round(float(ankle_speed_diff), 3),
        "left_stance_ratio": round(float(left_stance_ratio), 3),
        "right_stance_ratio": round(float(right_stance_ratio), 3),
        "stance_ratio_diff": round(float(stance_ratio_diff), 3),
        "vertical_com_range": round(float(vertical_com_range), 4),
        "hip_rom_asym_pct": round(float(np.clip(hip_rom_asym_pct, 0.0, 150.0)), 2),
        "knee_rom_asym_pct": round(float(np.clip(knee_rom_asym_pct, 0.0, 150.0)), 2),
        "ankle_rom_asym_pct": round(float(np.clip(ankle_rom_asym_pct, 0.0, 150.0)), 2),
        "circumduction_asymmetry": round(float(np.clip(circumduction_asymmetry, 0.0, 150.0)), 2),
        "hemi_vs_waddling_ratio": round(float(np.clip(hemi_vs_waddling_ratio, 0.0, 30.0)), 3),
        "steppage_asymmetry": round(float(np.clip(steppage_asymmetry, 0.0, 150.0)), 2),
        # Metadata
        "duration_s": round(duration_s, 2),
        "valid_frame_ratio": round(float(valid_ratio), 3),
    }


def detect_active_walking_bounds(seq: np.ndarray, fps: float = 30.0) -> tuple[int, int]:
    """Identify start and end frame indices containing active walking motion.

    Trims static standing/waiting pauses at the start/end of longer videos (>5s)
    so standing intervals do not dilute kinematic speeds, clearance, or ROM.
    """
    t = seq.shape[0]
    fps = max(float(fps), 1.0)
    if t <= int(5.0 * fps) or t < 20:
        return 0, t

    seq_clean, _ = _interpolate_invalid_frames(seq)
    seq_up, _ = normalize_sequence_upright(seq_clean)
    l_ank = seq_up[:, LEFT_ANKLE, :2]
    r_ank = seq_up[:, RIGHT_ANKLE, :2]
    motion = np.linalg.norm(np.diff(l_ank, axis=0), axis=1) + np.linalg.norm(np.diff(r_ank, axis=0), axis=1)
    win = max(5, round(0.5 * fps))
    if win % 2 == 0:
        win += 1
    smooth_m = _smooth_1d(motion, win)
    active_thresh = max(float(np.nanpercentile(smooth_m, 65)) * 0.28, 0.004)
    active_idx = np.where(smooth_m >= active_thresh)[0]
    min_keep = min(t, max(20, int(3.0 * fps)))
    if len(active_idx) < min_keep:
        return 0, t

    pad = max(3, round(0.35 * fps))
    s_idx = max(0, int(active_idx[0]) - pad)
    e_idx = min(t, int(active_idx[-1]) + 1 + pad)
    if (e_idx - s_idx) < min_keep:
        return 0, t
    return s_idx, e_idx


def count_detected_steps(seq: np.ndarray, fps: float = 30.0) -> int:
    """Count alternating left-right step events in a normalized pose sequence."""
    if seq.shape[0] < 10:
        return 0
    fps = max(float(fps), 1.0)
    seq_clean, _ = _interpolate_invalid_frames(seq)
    seq_up, _ = normalize_sequence_upright(seq_clean)
    l_ank = seq_up[:, LEFT_ANKLE, :3]
    r_ank = seq_up[:, RIGHT_ANKLE, :3]
    l_hip = seq_up[:, LEFT_HIP, :3]
    r_hip = seq_up[:, RIGHT_HIP, :3]
    l_knee = seq_up[:, LEFT_KNEE, :3]
    r_knee = seq_up[:, RIGHT_KNEE, :3]
    l_knee_ang = 0.65 * compute_angle_2d(l_hip, l_knee, l_ank) + 0.35 * compute_angle_3d(l_hip, l_knee, l_ank)
    r_knee_ang = 0.65 * compute_angle_2d(r_hip, r_knee, r_ank) + 0.35 * compute_angle_3d(r_hip, r_knee, r_ank)
    smooth_win = max(3, round(0.10 * fps))
    if smooth_win % 2 == 0:
        smooth_win += 1
    sep_x = _smooth_1d(l_ank[:, 0] - r_ank[:, 0], smooth_win)
    sep_y = _smooth_1d(l_ank[:, 1] - r_ank[:, 1], smooth_win)
    knee_diff_sig = _smooth_1d((l_knee_ang - r_knee_ang) / 45.0, smooth_win)
    candidates = [sep_x, sep_y, knee_diff_sig]
    gait_osc = candidates[int(np.argmax([float(np.nanstd(c)) for c in candidates]))]
    min_step_dist = max(int(0.32 * fps), 4)
    pos_peaks = find_gait_peaks(gait_osc, min_step_dist, min_prom_frac=0.20)
    neg_peaks = find_gait_peaks(-gait_osc, min_step_dist, min_prom_frac=0.20)
    all_events = np.sort(np.concatenate([pos_peaks, neg_peaks]))
    filtered: list[int] = []
    for ev in all_events:
        if not filtered or (ev - filtered[-1]) >= min_step_dist:
            filtered.append(int(ev))
    return len(filtered)


def extract_windowed_biomechanical_features(
    seq: np.ndarray,
    fps: float = 24.0,
    window_sec: float = 4.0,
    stride_sec: float = 2.0,
) -> tuple[dict[str, float], list[dict[str, float]], dict[str, Any]]:
    """Run active-walking trimming + overlapping 4s window stabilization for long videos.

    Short clips (<= 5.2s) run a single exact pass aligned with training distribution while
    reporting detected step count and short-clip completeness telemetry.
    Longer clips (> 5.2s) trim static standing pauses and aggregate across up to 6
    overlapping 4-second walking windows so resolution and velocity scales stay consistent.
    """
    t = seq.shape[0]
    fps = max(float(fps), 1.0)
    total_dur = t / fps
    s_idx, e_idx = detect_active_walking_bounds(seq, fps)
    active_seq = seq[s_idx:e_idx]
    active_dur = active_seq.shape[0] / fps
    steps_detected = count_detected_steps(active_seq, fps)

    feats_active = extract_biomechanical_features(active_seq, fps)
    win_frames = max(16, int(round(window_sec * fps)))
    step_frames = max(8, int(round(stride_sec * fps)))

    if active_seq.shape[0] <= int((window_sec + 1.2) * fps) or active_seq.shape[0] <= win_frames + 8:
        reliability = "short_clip" if steps_detected < 3 or active_dur < 2.2 else "optimal"
        note = (
            f"Short sequence ({active_dur:.1f}s, {steps_detected} steps) — single-window evaluation; asymmetry & CV may reflect partial stride cycles."
            if reliability == "short_clip"
            else f"Standard gait window ({active_dur:.1f}s, {steps_detected} steps) aligned with 4s clinical reference distribution."
        )
        return feats_active, [feats_active], {
            "total_duration_s": round(total_dur, 2),
            "active_duration_s": round(active_dur, 2),
            "active_start_frame": int(s_idx),
            "active_end_frame": int(e_idx),
            "windows_analyzed": 1,
            "windowing_applied": False,
            "detected_steps": int(steps_detected),
            "reliability": reliability,
            "note": note,
        }

    # Build up to 6 evenly spaced overlapping 4-second windows across active walking
    starts = list(range(0, max(1, active_seq.shape[0] - win_frames + 1), step_frames))
    if starts[-1] != active_seq.shape[0] - win_frames:
        starts.append(active_seq.shape[0] - win_frames)
    if len(starts) > 6:
        pick = np.linspace(0, len(starts) - 1, 6, dtype=int)
        starts = [starts[int(p)] for p in pick]

    win_feats: list[dict[str, float]] = []
    for ws in starts:
        seg = active_seq[ws : ws + win_frames]
        wf = extract_biomechanical_features(seg, fps)
        win_feats.append(wf)

    # Stabilize short-timescale metrics via 55% full-active + 45% window-median blend
    # Keep multi-cycle rhythm variability (stride_time_cv, poincare_*) from full active segment
    multi_cycle_keep = {
        "stride_time_cv",
        "poincare_sd1",
        "poincare_sd2",
        "poincare_ratio",
        "dominant_freq_hz",
        "spectral_energy_ratio",
        "harmonic_ratio",
        "spectral_entropy",
        "duration_s",
        "valid_frame_ratio",
    }
    blended = dict(feats_active)
    for k in FEATURE_COLUMNS:
        if k in multi_cycle_keep:
            continue
        vals = [float(wf.get(k, feats_active.get(k, 0.0))) for wf in win_feats]
        med_v = float(np.median(vals))
        blended[k] = round(0.55 * float(feats_active.get(k, 0.0)) + 0.45 * med_v, 4)

    trimmed_s = max(0.0, total_dur - active_dur)
    trim_msg = f" (trimmed {trimmed_s:.1f}s static edges)" if trimmed_s >= 0.8 else ""
    note = (
        f"Multi-window clinical evaluation across {len(win_feats)} overlapping 4s active walking windows "
        f"({active_dur:.1f}s active, {steps_detected} steps){trim_msg}."
    )
    return blended, win_feats, {
        "total_duration_s": round(total_dur, 2),
        "active_duration_s": round(active_dur, 2),
        "active_start_frame": int(s_idx),
        "active_end_frame": int(e_idx),
        "windows_analyzed": len(win_feats),
        "windowing_applied": True,
        "detected_steps": int(steps_detected),
        "reliability": "multi_window",
        "note": note,
    }


def build_feature_dataset() -> list[dict[str, Any]]:
    """Build and save full upright-aligned, side-aware feature dataset for all keypoint files."""
    fps_map: dict[str, float] = {}
    orig_map: dict[str, str] = {}
    state_map: dict[str, str] = {}

    if LINEAGE_MANIFEST_CSV.exists():
        with open(LINEAGE_MANIFEST_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                vid = row["video_id"]
                fps_map[vid] = float(row.get("fps") or 24.0)
                orig_map[vid] = row.get("parent_video_id", vid.split("_aug")[0])
                state_map[vid] = row.get("specific_gait_state", "normal")
    elif POSE_MANIFEST_CSV.exists():
        with open(POSE_MANIFEST_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                vid = row["video_id"]
                fps_map[vid] = float(row.get("fps") or 24.0)
                orig_map[vid] = row.get("original_video_id", vid.split("_aug")[0])
                state_map[vid] = row.get("gait_state", "normal")

    npy_files = sorted(KEYPOINTS_DIR.rglob("*.npy"))
    print(f"Extracting {len(FEATURE_COLUMNS)} upright-aligned side-aware features from {len(npy_files)} keypoint sequences...")

    rows = []
    for i, npy_path in enumerate(npy_files, start=1):
        vid = npy_path.stem
        cls = "normal" if "normal" in npy_path.parts else "abnormal"
        orig_id = orig_map.get(vid, vid.split("_kaug")[0].split("_aug")[0])
        state = state_map.get(vid, npy_path.parent.name)
        fps = fps_map.get(vid, 24.0)

        try:
            seq = np.load(npy_path)
            feats = extract_biomechanical_features(seq, fps)
            rec = {
                "video_id": vid,
                "original_video_id": orig_id,
                "class": cls,
                "gait_state": state,
                "label": 0 if cls == "normal" else 1,
                **feats,
            }
            rows.append(rec)
        except (OSError, ValueError, KeyError, IndexError, RuntimeError) as e:
            print(f"  Warning: failed to extract features for {npy_path}: {e}")

        if i % 1000 == 0 or i == len(npy_files):
            print(f"  Feature extraction progress: [{i}/{len(npy_files)}] completed...", flush=True)

    if rows:
        fieldnames = [
            "video_id",
            "original_video_id",
            "class",
            "gait_state",
            "label",
            *FEATURE_COLUMNS,
            "duration_s",
            "valid_frame_ratio",
        ]
        with open(FEATURE_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved updated {len(FEATURE_COLUMNS)}-feature dataset to {FEATURE_CSV_PATH} ({len(rows)} samples)")

    return rows


if __name__ == "__main__":
    build_feature_dataset()
