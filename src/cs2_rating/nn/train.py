"""Training loop for CS2WinProbNet with calibration metrics and checkpoint saving."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from ..config import DEFAULT_MODEL_PATH
from .dataset import STATE_FEATURE_NAMES, RoundSequenceSample
from .model import CS2WinProbNet


class _RoundSeqDataset(Dataset):
    def __init__(self, samples: list[RoundSequenceSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        return torch.from_numpy(s.features), torch.tensor(s.ct_win, dtype=torch.float32)


def _collate_padded(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(x.shape[0] for x, _ in batch)
    feat_dim = batch[0][0].shape[1]
    bsz = len(batch)

    padded_x = torch.zeros((bsz, max_len, feat_dim), dtype=torch.float32)
    mask = torch.zeros((bsz, max_len), dtype=torch.float32)
    labels = torch.zeros((bsz,), dtype=torch.float32)

    for i, (x, y) in enumerate(batch):
        t = x.shape[0]
        padded_x[i, :t] = x
        mask[i, :t] = 1.0
        labels[i] = y

    return padded_x, mask, labels


def train_wpa_model(
    samples: list[RoundSequenceSample],
    output_path: str | Path = DEFAULT_MODEL_PATH,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    val_split: float = 0.2,
    seed: int = 42,
    device: str = "auto",
    hidden_dim: int = 96,
    num_layers: int = 2,
    dropout: float = 0.15,
    weight_decay: float = 1e-4,
) -> dict[str, Any]:
    """Train CS2WinProbNet on extracted round sequences with match-level split and save best calibrated checkpoint."""
    if len(samples) < 5:
        raise ValueError(f"Need at least 5 round sequences to train WPA model, got {len(samples)}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    unique_matches = sorted({s.match_id for s in samples})
    if len(unique_matches) >= 5:
        shuffled_matches = list(unique_matches)
        rng.shuffle(shuffled_matches)
        n_val_matches = max(1, int(round(len(shuffled_matches) * val_split)))
        n_val_matches = min(n_val_matches, len(shuffled_matches) - 1)
        val_matches = set(shuffled_matches[:n_val_matches])
        val_idx = np.array([i for i, s in enumerate(samples) if s.match_id in val_matches], dtype=np.int64)
        train_idx = np.array([i for i, s in enumerate(samples) if s.match_id not in val_matches], dtype=np.int64)
        split_mode = "match_grouped"
    else:
        indices = np.arange(len(samples))
        rng.shuffle(indices)
        n_val = max(1, int(len(samples) * val_split))
        val_idx = indices[:n_val]
        train_idx = indices[n_val:] if n_val < len(samples) else indices
        split_mode = "round_random"

    train_ds = _RoundSeqDataset([samples[int(i)] for i in train_idx])
    val_ds = _RoundSeqDataset([samples[int(i)] for i in val_idx])

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, collate_fn=_collate_padded)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False, collate_fn=_collate_padded)

    if device == "auto":
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved_device = torch.device(device)
    model = CS2WinProbNet(
        input_dim=len(STATE_FEATURE_NAMES),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_val_loss = float("inf")
    best_state = None
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for x, mask, y in train_loader:
            x, mask, y = x.to(resolved_device), mask.to(resolved_device), y.to(resolved_device)
            optimizer.zero_grad()
            logits = model(x)  # (B, T)
            target = y.unsqueeze(1).expand_as(logits)
            loss_mat = bce(logits, target) * mask
            loss = loss_mat.sum() / mask.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))

        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_mask_sum = 0.0
        val_preds: list[float] = []
        val_targets: list[float] = []
        with torch.no_grad():
            for x, mask, y in val_loader:
                x, mask, y = x.to(resolved_device), mask.to(resolved_device), y.to(resolved_device)
                logits = model(x)
                target = y.unsqueeze(1).expand_as(logits)
                loss_mat = bce(logits, target) * mask
                val_loss_sum += float(loss_mat.sum().item())
                val_mask_sum += float(mask.sum().item())

                probs = torch.sigmoid(logits)
                valid_probs = probs[mask > 0.5].cpu().numpy()
                valid_targs = target[mask > 0.5].cpu().numpy()
                val_preds.extend(valid_probs.tolist())
                val_targets.extend(valid_targs.tolist())

        mean_train = float(np.mean(train_losses)) if train_losses else 0.0
        mean_val = (val_loss_sum / val_mask_sum) if val_mask_sum > 0.0 else mean_train
        brier = float(brier_score_loss(val_targets, val_preds)) if val_targets else 0.25
        try:
            auc = float(roc_auc_score(val_targets, val_preds)) if len(set(val_targets)) > 1 else 0.5
        except ValueError:
            auc = 0.5

        row_m = {"epoch": epoch, "train_loss": mean_train, "val_loss": mean_val, "brier": brier, "auc": auc}
        history.append(row_m)
        if mean_val <= best_val_loss:
            best_val_loss = mean_val
            best_metrics = dict(row_m)
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if best_state is None:
        best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if not best_metrics and history:
        best_metrics = dict(history[-1])

    checkpoint = {
        "model_state_dict": best_state,
        "input_dim": len(STATE_FEATURE_NAMES),
        "feature_names": STATE_FEATURE_NAMES,
        "hidden_dim": model.hidden_dim,
        "num_layers": model.num_layers,
        "metrics": best_metrics,
        "num_rounds": len(samples),
        "num_matches": len(unique_matches),
        "split_mode": split_mode,
    }
    torch.save(checkpoint, output_path)

    return {
        "checkpoint_path": str(output_path),
        "device": str(resolved_device),
        "split_mode": split_mode,
        "num_matches": len(unique_matches),
        "num_train_rounds": len(train_ds),
        "num_val_rounds": len(val_ds),
        "best_epoch": int(best_metrics.get("epoch", 0)),
        "best_val_loss": round(best_val_loss, 4),
        "final_brier": round(float(best_metrics.get("brier", 0.25)), 4),
        "final_auc": round(float(best_metrics.get("auc", 0.5)), 4),
        "history": history,
    }
