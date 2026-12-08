"""PyTorch causal temporal GRU + Residual MLP for CS2 Round Win-Probability estimation."""

from __future__ import annotations

import torch
import torch.nn as nn

from .dataset import STATE_FEATURE_NAMES


class CS2WinProbNet(nn.Module):
    """Causal sequence neural network predicting P(CT wins round | state_{<=t})."""

    def __init__(
        self,
        input_dim: int = len(STATE_FEATURE_NAMES),
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (B, T, F)
        Returns:
            logits of shape (B, T)
        """
        proj = self.in_proj(x)
        seq_out, _ = self.gru(proj)
        combined = torch.cat([proj, seq_out], dim=-1)
        logits = self.head(combined).squeeze(-1)
        return logits

    @torch.no_grad()
    def predict_sequence(self, features: torch.Tensor) -> torch.Tensor:
        """Predict per-step CT win probabilities for a single (T, F) sequence."""
        self.eval()
        if features.ndim == 2:
            features = features.unsqueeze(0)
        logits = self.forward(features)
        return torch.sigmoid(logits).squeeze(0)
