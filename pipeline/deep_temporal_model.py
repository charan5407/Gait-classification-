"""Deep Spatio-Temporal Multi-Task Architecture for Gait Analysis (TCN + BiLSTM + Transformer).

Processes upright-aligned 3D pose landmark positions & temporal velocities (T, 198)
to jointly predict:
1. Binary Abnormality (Normal vs Abnormal) with 70% Abnormal / 30% Normal training focus
2. Multi-Class Gait Syndrome Subtypes (9 clinical gait syndromes)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pipeline.config import (
    ABNORMAL_TRAINING_FOCUS_WEIGHT,
    CORE_SIX_GAIT_TYPES,
    NORMAL_TRAINING_FOCUS_WEIGHT,
    SPECIFIC_SUBTYPE_KEYS,
)
from pipeline.pose_extractor import normalize_sequence_upright

SUBTYPE_TO_IDX = {k: i for i, k in enumerate(SPECIFIC_SUBTYPE_KEYS)}
IDX_TO_SUBTYPE = {i: k for i, k in enumerate(SPECIFIC_SUBTYPE_KEYS)}


def prepare_sequence_features(seq: np.ndarray, target_len: int = 45) -> np.ndarray:
    """Align sequence upright, resample to fixed temporal window, and append joint velocities."""
    if seq.ndim != 3 or seq.shape[0] < 5:
        return np.zeros((target_len, 198), dtype=np.float32)

    # Interpolate undetected frames if visibility channel is present
    if seq.shape[2] >= 4:
        vis = np.nanmean(seq[:, :, 3], axis=1)
        valid = vis > 0.15
        if np.any(valid) and np.sum(valid) < seq.shape[0]:
            v_idx = np.where(valid)[0]
            all_idx = np.arange(seq.shape[0])
            seq = seq.copy()
            for j in range(33):
                for c in range(3):
                    seq[:, j, c] = np.interp(all_idx, v_idx, seq[v_idx, j, c])

    seq_aligned, _ = normalize_sequence_upright(seq)
    xyz = seq_aligned[:, :, :3].reshape(seq_aligned.shape[0], -1).astype(np.float32)
    t_orig = xyz.shape[0]
    if t_orig == target_len:
        pos = xyz
    else:
        indices = np.linspace(0, t_orig - 1, target_len)
        base_idx = np.floor(indices).astype(int)
        next_idx = np.clip(base_idx + 1, 0, t_orig - 1)
        weight = (indices - base_idx)[:, np.newaxis]
        pos = ((1.0 - weight) * xyz[base_idx] + weight * xyz[next_idx]).astype(np.float32)

    # First-order temporal kinematic velocity channel
    vel = np.zeros_like(pos)
    vel[1:] = pos[1:] - pos[:-1]
    vel[0] = vel[1] if target_len > 1 else 0.0
    return np.concatenate([pos, vel * 5.0], axis=1).astype(np.float32)


class GaitSequenceDataset(Dataset):
    """Dataset for variable-length 3D landmark sequences resampled with kinematic velocities."""

    def __init__(
        self,
        keypoint_paths: Sequence[str | Path] | None = None,
        labels: Sequence[int] = (),
        subtype_labels: Sequence[int] | None = None,
        target_seq_len: int = 45,
        preloaded_tensors: Sequence[torch.Tensor] | None = None,
    ):
        self.samples: list[torch.Tensor] = []
        self.labels: list[int] = []
        self.subtype_labels: list[int] = []
        self.target_len = target_seq_len

        sub_iter = subtype_labels if subtype_labels is not None else [-1] * len(labels)
        if preloaded_tensors is not None:
            for t, y, st in zip(preloaded_tensors, labels, sub_iter):
                self.samples.append(t)
                self.labels.append(int(y))
                self.subtype_labels.append(int(st))
        elif keypoint_paths is not None:
            for p, y, st in zip(keypoint_paths, labels, sub_iter):
                p = Path(p)
                if p.exists():
                    self.samples.append(self._load_resampled_tensor(p))
                    self.labels.append(int(y))
                    self.subtype_labels.append(int(st))

    def _load_resampled_tensor(self, path: Path) -> torch.Tensor:
        try:
            seq = np.load(path)
        except (OSError, ValueError):
            return torch.zeros((self.target_len, 198), dtype=torch.float32)
        feat = prepare_sequence_features(seq, self.target_len)
        return torch.from_numpy(feat)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.samples[idx],
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.tensor(self.subtype_labels[idx], dtype=torch.long),
        )


class TemporalSelfAttention(nn.Module):
    """Temporal attention pooling over sequence length."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.attn(x)
        weights = F.softmax(scores, dim=1)
        return torch.sum(x * weights, dim=1)


class DeepGaitTemporalNet(nn.Module):
    """Multi-Task 1D-TCN + BiLSTM + Transformer Self-Attention Network."""

    def __init__(
        self,
        in_features: int = 198,  # 33 landmarks * 3 pos + 33 * 3 vel
        tcn_channels: int = 64,
        lstm_hidden: int = 48,
        lstm_layers: int = 1,
        num_classes: int = 2,
        num_subtypes: int = len(SPECIFIC_SUBTYPE_KEYS),
        dropout: float = 0.25,
    ):
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.Conv1d(in_features, tcn_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(tcn_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(tcn_channels, tcn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(tcn_channels),
            nn.GELU(),
        )

        self.lstm = nn.LSTM(
            input_size=tcn_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # Transformer self-attention layer across gait phases
        enc_layer = nn.TransformerEncoderLayer(
            d_model=lstm_hidden * 2,
            nhead=4,
            dim_feedforward=lstm_hidden * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=1)

        self.attention = TemporalSelfAttention(lstm_hidden * 2)

        # Head 1: Binary Normal vs Abnormal
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

        # Head 2: Multi-Class Gait Syndrome Subtype
        self.subtype_head = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_subtypes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        feat_conv = self.conv_block(x_t)
        feat_lstm_in = feat_conv.transpose(1, 2)
        lstm_out, _ = self.lstm(feat_lstm_in)
        trans_out = self.transformer(lstm_out)
        return self.attention(trans_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.forward_features(x)
        return self.classifier(pooled)

    def forward_multitask(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.forward_features(x)
        return self.classifier(pooled), self.subtype_head(pooled)


def train_deep_temporal_model(
    train_paths: Sequence[str | Path] | None = None,
    train_labels: Sequence[int] = (),
    val_paths: Sequence[str | Path] | None = None,
    val_labels: Sequence[int] | None = None,
    train_subtypes: Sequence[int] | None = None,
    val_subtypes: Sequence[int] | None = None,
    train_tensors: Sequence[torch.Tensor] | None = None,
    val_tensors: Sequence[torch.Tensor] | None = None,
    epochs: int = 16,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    device: str | None = None,
) -> tuple[DeepGaitTemporalNet, float]:
    """Train multi-task DeepGaitTemporalNet with 70% Abnormal / 30% Normal focus."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds = GaitSequenceDataset(
        keypoint_paths=train_paths,
        labels=train_labels,
        subtype_labels=train_subtypes,
        preloaded_tensors=train_tensors,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds) > batch_size)

    val_loader = None
    if (val_tensors is not None or val_paths) and val_labels is not None:
        val_ds = GaitSequenceDataset(
            keypoint_paths=val_paths,
            labels=val_labels,
            subtype_labels=val_subtypes,
            preloaded_tensors=val_tensors,
        )
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = DeepGaitTemporalNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)

    # Effective 70% Abnormal / 30% Normal gradient focus (normalized by class counts to prevent double-weighting)
    y_arr = np.asarray(train_labels, dtype=int)
    n0 = max(float(np.sum(y_arr == 0)), 1.0)
    n1 = max(float(np.sum(y_arr == 1)), 1.0)
    w0 = NORMAL_TRAINING_FOCUS_WEIGHT / n0
    w1 = ABNORMAL_TRAINING_FOCUS_WEIGHT / n1
    mean_w = 0.5 * (w0 + w1)
    bin_weights = torch.tensor([w0 / mean_w, w1 / mean_w], dtype=torch.float32, device=device)
    criterion_bin = nn.CrossEntropyLoss(weight=bin_weights)

    # Balanced subtype weights for abnormal classes (ignore_index=-1 for normal/unspecified)
    if train_subtypes is not None:
        sub_arr = np.array([s for s in train_subtypes if s >= 0])
        counts = np.bincount(sub_arr, minlength=len(SPECIFIC_SUBTYPE_KEYS)).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        sub_w = 1.0 / np.sqrt(counts)
        core_mult = np.array(
            [1.35 if k in CORE_SIX_GAIT_TYPES else 0.75 for k in SPECIFIC_SUBTYPE_KEYS],
            dtype=np.float32,
        )
        sub_w = sub_w * core_mult
        sub_w = sub_w / np.mean(sub_w)
        sub_weights_t = torch.tensor(sub_w, dtype=torch.float32, device=device)
    else:
        sub_weights_t = None
    criterion_sub = nn.CrossEntropyLoss(weight=sub_weights_t, ignore_index=-1)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    best_weights = None

    model.train()
    for ep in range(1, epochs + 1):
        correct = 0
        total = 0

        for batch_x, batch_y, batch_sub in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_sub = batch_sub.to(device)

            optimizer.zero_grad()
            logits_bin, logits_sub = model.forward_multitask(batch_x)
            loss_bin = criterion_bin(logits_bin, batch_y)
            if torch.any(batch_sub >= 0):
                loss_sub = criterion_sub(logits_sub, batch_sub)
                loss = 0.65 * loss_bin + 0.35 * loss_sub
            else:
                loss = loss_bin

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            preds = torch.argmax(logits_bin, dim=1)
            correct += (preds == batch_y).sum().item()
            total += len(batch_y)

        scheduler.step()
        train_acc = correct / max(total, 1)

        val_score = train_acc
        if val_loader:
            model.eval()
            val_tp = 0
            val_tn = 0
            val_p = 0
            val_n = 0
            with torch.no_grad():
                for vx, vy, _ in val_loader:
                    vx, vy = vx.to(device), vy.to(device)
                    v_logits = model(vx)
                    v_preds = torch.argmax(v_logits, dim=1)
                    val_tp += ((v_preds == 1) & (vy == 1)).sum().item()
                    val_tn += ((v_preds == 0) & (vy == 0)).sum().item()
                    val_p += (vy == 1).sum().item()
                    val_n += (vy == 0).sum().item()
            rec_abn = val_tp / max(val_p, 1)
            rec_norm = val_tn / max(val_n, 1)
            # 70% abnormal recall + 30% normal specificity objective
            val_score = 0.70 * rec_abn + 0.30 * rec_norm
            model.train()

        if val_score >= best_score:
            best_score = val_score
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if ep % 3 == 0 or ep == epochs:
            print(f"    [DeepNet Epoch {ep:2d}/{epochs}] train_acc={train_acc*100:.1f}% val_score={val_score*100:.1f}%", flush=True)

    if best_weights:
        model.load_state_dict(best_weights)

    return model, float(best_score)


def predict_sequence_multitask(
    model: DeepGaitTemporalNet,
    seq: np.ndarray,
    target_len: int = 45,
    device: str = "cpu",
) -> tuple[str, float, np.ndarray, dict[str, float]]:
    """Multi-task inference returning binary verdict, probabilities, and 9 subtype probabilities."""
    model.eval()
    if seq.ndim != 3 or seq.shape[0] < 5:
        uniform = {k: round(100.0 / len(SPECIFIC_SUBTYPE_KEYS), 1) for k in SPECIFIC_SUBTYPE_KEYS}
        return "NORMAL", 0.5, np.array([0.5, 0.5]), uniform

    feat = prepare_sequence_features(seq, target_len)
    tensor_in = torch.from_numpy(feat).float().unsqueeze(0).to(device)
    with torch.no_grad():
        logits_bin, logits_sub = model.forward_multitask(tensor_in)
        probs = F.softmax(logits_bin, dim=1).cpu().numpy()[0]
        sub_probs = F.softmax(logits_sub, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_label = "NORMAL" if pred_idx == 0 else "ABNORMAL"
    sub_dict = {IDX_TO_SUBTYPE[i]: round(float(p) * 100.0, 2) for i, p in enumerate(sub_probs)}
    return pred_label, float(probs[pred_idx]), probs, sub_dict


def predict_sequence_windowed(
    model: DeepGaitTemporalNet,
    seq: np.ndarray,
    fps: float = 30.0,
    target_len: int = 45,
    window_sec: float = 4.0,
    stride_sec: float = 2.0,
    device: str = "cpu",
    active_bounds: tuple[int, int] | None = None,
) -> tuple[str, float, np.ndarray, dict[str, float], int]:
    """Sliding-window 4s inference for DeepGaitTemporalNet to preserve 45-frame resolution on long videos."""
    if active_bounds is not None:
        s_idx, e_idx = active_bounds
        sub_seq = seq[s_idx:e_idx]
    else:
        sub_seq = seq

    fps = max(float(fps), 1.0)
    win_frames = max(16, int(round(window_sec * fps)))
    step_frames = max(8, int(round(stride_sec * fps)))

    if sub_seq.shape[0] <= int((window_sec + 1.2) * fps) or sub_seq.shape[0] <= win_frames + 8:
        lbl, conf, probs, sub_d = predict_sequence_multitask(model, sub_seq, target_len=target_len, device=device)
        return lbl, conf, probs, sub_d, 1

    starts = list(range(0, max(1, sub_seq.shape[0] - win_frames + 1), step_frames))
    if starts[-1] != sub_seq.shape[0] - win_frames:
        starts.append(sub_seq.shape[0] - win_frames)
    if len(starts) > 6:
        pick = np.linspace(0, len(starts) - 1, 6, dtype=int)
        starts = [starts[int(p)] for p in pick]

    bin_list = []
    sub_list = []
    weights = []
    for ws in starts:
        w_seq = sub_seq[ws : ws + win_frames]
        _, _, w_prob, w_sub = predict_sequence_multitask(model, w_seq, target_len=target_len, device=device)
        w_conf = float(np.max(w_prob))
        bin_list.append(w_prob)
        sub_list.append([w_sub.get(k, 0.0) for k in SPECIFIC_SUBTYPE_KEYS])
        weights.append(0.45 + 0.55 * w_conf)

    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = w_arr / max(float(np.sum(w_arr)), 1e-8)

    fused_bin = np.sum(np.asarray(bin_list, dtype=np.float64) * w_arr[:, None], axis=0)
    fused_bin = fused_bin / max(float(np.sum(fused_bin)), 1e-8)

    fused_sub_arr = np.sum(np.asarray(sub_list, dtype=np.float64) * w_arr[:, None], axis=0)
    sub_sum = float(np.sum(fused_sub_arr))
    if sub_sum > 1e-6:
        fused_sub_arr = (fused_sub_arr / sub_sum) * 100.0
    sub_dict = {k: round(float(v), 2) for k, v in zip(SPECIFIC_SUBTYPE_KEYS, fused_sub_arr)}

    pred_idx = int(np.argmax(fused_bin))
    pred_label = "NORMAL" if pred_idx == 0 else "ABNORMAL"
    return pred_label, float(fused_bin[pred_idx]), fused_bin.astype(np.float32), sub_dict, len(starts)


def predict_sequence_probability(
    model: DeepGaitTemporalNet,
    seq: np.ndarray,
    target_len: int = 45,
    device: str = "cpu",
) -> tuple[str, float, np.ndarray]:
    """Inference on a single normalized landmark sequence (T, 33, 4)."""
    pred_label, conf, probs, _ = predict_sequence_multitask(model, seq, target_len=target_len, device=device)
    return pred_label, conf, probs
