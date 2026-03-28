"""LSTM and simple graph (GNN-style) models for daily inflow / storage proxies."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


class InflowLSTM(nn.Module):
    """Sequence model over daily weather + static site attributes."""

    def __init__(
        self,
        n_dynamic: int,
        n_static: int,
        hidden: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            n_dynamic + n_static,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x_dyn: Tensor, x_static: Tensor) -> Tensor:
        """
        ``x_dyn`` — (batch, seq, n_dynamic); ``x_static`` — (batch, n_static), broadcast.
        Returns (batch, 1) target for the last day in the window (train head on last).
        """
        b, seq, _ = x_dyn.shape
        stat = x_static.unsqueeze(1).expand(-1, seq, -1)
        x = torch.cat([x_dyn, stat], dim=-1)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


class GraphPropagate(nn.Module):
    """
    One-hop normalized adjacency mixing (spectral-free GNN layer).

    ``adj`` is row-normalized (optional); if None, identity (no mixing).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(dim, dim)

    def forward(self, x: Tensor, adj: Tensor | None) -> Tensor:
        # x: (nodes, dim)
        if adj is None:
            return torch.relu(self.lin(x))
        y = adj @ x
        return torch.relu(self.lin(y))


class PlantGNN(nn.Module):
    """Two GNN layers + MLP for node regression (daily natural inflow proxy)."""

    def __init__(self, n_feat: int, hidden: int = 32):
        super().__init__()
        self.proj = nn.Linear(n_feat, hidden)
        self.g1 = GraphPropagate(hidden)
        self.g2 = GraphPropagate(hidden)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: Tensor, adj: Tensor | None) -> Tensor:
        h = self.proj(x)
        h = self.g1(h, adj)
        h = self.g2(h, adj)
        return self.head(h)


def build_main_basin_adjacency(main_basin_ids: np.ndarray) -> np.ndarray:
    """
    Symmetric adjacency: connect plants sharing the same ``MAIN_BAS`` (Hybas).

    Returns row-normalized adjacency (numpy), shape (N, N).
    """
    n = len(main_basin_ids)
    mb = main_basin_ids.astype(np.int64)
    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            if mb[i] > 0 and mb[i] == mb[j]:
                adj[i, j] = 1.0
                adj[j, i] = 1.0
    np.fill_diagonal(adj, 1.0)
    row_sum = adj.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return adj / row_sum


def train_lstm_demo(
    X_dyn: np.ndarray,
    X_static: np.ndarray,
    y: np.ndarray,
    epochs: int = 40,
    lr: float = 1e-2,
) -> InflowLSTM:
    """Minimal training loop (CPU); ``y`` shape (batch,) last-day target."""
    torch.manual_seed(0)
    n_dyn = X_dyn.shape[-1]
    n_stat = X_static.shape[-1]
    model = InflowLSTM(n_dyn, n_stat)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    xd = torch.tensor(X_dyn, dtype=torch.float32)
    xs = torch.tensor(X_static, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(xd, xs)
        loss = loss_fn(pred, yt)
        loss.backward()
        opt.step()
    return model
