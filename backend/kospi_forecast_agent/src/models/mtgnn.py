"""그래프 신경망(MTGNN 방식의 축소판).

변수 하나가 노드 하나입니다. 노드 임베딩으로 인접 행렬을 학습하고(그래프 학습층),
시간 방향 팽창 합성곱과 그래프 합성곱(mix-hop)을 번갈아 쌓습니다.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.models.deep import TorchForecaster


class _MTGNN(nn.Module):
    def __init__(self, n_feat: int, horizon: int, n_q: int, channels: int = 16, emb: int = 8, layers: int = 2,
                 alpha: float = 3.0) -> None:
        super().__init__()
        self.h, self.q, self.alpha = horizon, n_q, alpha
        self.e1, self.e2 = nn.Parameter(torch.randn(n_feat, emb) * 0.3), nn.Parameter(torch.randn(n_feat, emb) * 0.3)
        self.l1, self.l2 = nn.Linear(emb, emb), nn.Linear(emb, emb)
        self.start = nn.Conv2d(1, channels, (1, 1))
        self.tconv = nn.ModuleList([nn.Conv2d(channels, channels, (1, 3), dilation=(1, 2 ** i), padding=(0, 2 ** i))
                                    for i in range(layers)])
        self.gconv = nn.ModuleList([nn.Linear(channels * 3, channels) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.BatchNorm2d(channels) for _ in range(layers)])
        self.end = nn.Sequential(nn.Linear(channels * 2, 32), nn.ReLU(), nn.Linear(32, horizon * n_q))

    def adjacency(self) -> torch.Tensor:
        """학습된 인접 행렬. 행 = 받는 노드, 열 = 주는 노드 (행 합 1, 자기 자신 포함)."""
        m1, m2 = torch.tanh(self.alpha * self.l1(self.e1)), torch.tanh(self.alpha * self.l2(self.e2))
        a = torch.relu(torch.tanh(self.alpha * (m1 @ m2.T - m2 @ m1.T))) + torch.eye(len(self.e1), device=self.e1.device)
        return a / a.sum(dim=1, keepdim=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L, F)
        a = self.adjacency()
        h = self.start(x.transpose(1, 2).unsqueeze(1))  # (B, C, F, L)
        for tconv, gconv, norm in zip(self.tconv, self.gconv, self.norm):
            res = h
            h = torch.relu(tconv(h))
            h1 = torch.einsum("nm,bcml->bcnl", a, h)
            h2 = torch.einsum("nm,bcml->bcnl", a, h1)
            h = gconv(torch.cat([h, h1, h2], dim=1).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            h = norm(h + res)
        target = h[:, :, 0, :]  # 타겟 노드 (B, C, L)
        z = torch.cat([target[:, :, -1], target.mean(dim=-1)], dim=1)
        return self.end(z).view(-1, self.h, self.q)


class MTGNNForecaster(TorchForecaster):
    family, name = "gnn", "MTGNN"

    def build(self, n_feat: int) -> nn.Module:
        return _MTGNN(n_feat, self.horizon, len(self.quantiles))

    def _perturb(self, x: torch.Tensor, j: int, gen: torch.Generator) -> torch.Tensor:
        """노드 제거(ablation): 변수 j 의 입력을 평균(표준화 뒤 0)으로 바꿉니다."""
        out = x.clone()
        out[:, :, j] = 0.0
        return out

    @torch.no_grad()
    def learned_adjacency(self) -> np.ndarray:
        """학습된 인접 행렬 (행 = 받는 변수, 열 = 주는 변수)."""
        return self.model_.adjacency().cpu().numpy()
