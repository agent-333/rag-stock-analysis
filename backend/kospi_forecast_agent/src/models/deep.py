"""딥러닝 시계열 모델(iTransformer 방식)과 torch 공통 학습 코드.

iTransformer: 변수 하나의 입력 기간 전체를 토큰 하나로 만들고, 변수들 사이에 어텐션을 겁니다.
출력은 D+1~D+H 누적 로그수익률의 분위수이며 분위수 손실(pinball)로 학습합니다.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
from torch import nn

from src.data.splitter import make_samples
from src.models.base import BaseForecaster

log = logging.getLogger("kospi_agent")
torch.set_num_threads(4)


def pick_device() -> torch.device:
    """GPU(CUDA)가 있으면 쓰고, 없으면 CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pinball_loss(pred: torch.Tensor, y: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """pred (B, H, Q), y (B, H), q (Q,)."""
    e = y.unsqueeze(-1) - pred
    return torch.maximum(q * e, (q - 1) * e).mean()


class _ITransformer(nn.Module):
    def __init__(self, lookback: int, n_feat: int, horizon: int, n_q: int, d: int = 32, heads: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.h, self.q = horizon, n_q
        self.embed = nn.Linear(lookback, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, horizon * n_q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L, F)
        z = self.encoder(self.embed(x.transpose(1, 2)))  # 변수 토큰 (B, F, d)
        return self.head(z[:, 0]).view(-1, self.h, self.q)  # 타겟 변수(0번) 토큰으로 예측


class TorchForecaster(BaseForecaster):
    """torch 모델 공통: 표준화(학습 구간만), 학습, 분위수 정렬, 순열 중요도."""

    def build(self, n_feat: int) -> nn.Module:
        raise NotImplementedError

    def _scale(self, windows: np.ndarray) -> torch.Tensor:
        return torch.as_tensor((windows - self.mu_) / self.sd_, dtype=torch.float32)

    def _train(self, x: torch.Tensor, y: torch.Tensor, device: torch.device, batch: int) -> nn.Module:
        torch.manual_seed(self.seed)
        model = self.build(x.shape[-1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
        q = torch.as_tensor(self.quantiles, dtype=torch.float32, device=device)
        x, y = x.to(device), y.to(device)
        gen = torch.Generator().manual_seed(self.seed)
        model.train()
        for _ in range(int(self.kwargs.get("epochs", 10))):
            perm = torch.randperm(len(x), generator=gen)
            for i in range(0, len(x), batch):
                idx = perm[i:i + batch].to(device)
                opt.zero_grad()
                loss = pinball_loss(model(x[idx]), y[idx], q)
                loss.backward()
                opt.step()
        return model.eval()

    def fit(self, hist: np.ndarray) -> "TorchForecaster":
        x, y = make_samples(hist, self.lookback, self.horizon, max_samples=self.max_samples)
        used = hist[-(len(x) + self.lookback + self.horizon - 1):]  # 학습 표본이 덮는 행만으로 평균·표준편차
        self.mu_, self.sd_ = used.mean(axis=0), used.std(axis=0) + 1e-12
        self.ysd_ = y.std(axis=0) + 1e-12
        xt, yt = self._scale(x), torch.as_tensor(y / self.ysd_, dtype=torch.float32)
        device, batch = pick_device(), int(self.kwargs.get("batch_size", 64))
        while True:
            try:
                self.model_ = self._train(xt, yt, device, batch)
                break
            except RuntimeError as exc:  # GPU 메모리 부족: 배치를 줄이고, 그래도 안 되면 CPU 로
                if "out of memory" not in str(exc).lower() or device.type == "cpu":
                    raise
                torch.cuda.empty_cache()
                if batch > 8:
                    batch //= 2
                    log.warning("GPU 메모리 부족 -> 배치 크기 %d 로 줄입니다.", batch)
                else:
                    device = torch.device("cpu")
                    log.warning("GPU 메모리 부족 -> CPU 로 전환합니다.")
        self.device_ = device
        self.eval_x_, self.eval_y_ = xt[-256:], yt[-256:]
        return self

    @torch.no_grad()
    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model_(x.to(self.device_)).cpu()

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        out = self._forward(self._scale(windows)).numpy() * self.ysd_[None, :, None]
        return self.monotone(out)

    def _loss_by_horizon(self, x: torch.Tensor) -> np.ndarray:
        q = torch.as_tensor(self.quantiles, dtype=torch.float32)
        e = self.eval_y_.unsqueeze(-1) - self._forward(x)
        return torch.maximum(q * e, (q - 1) * e).mean(dim=(0, 2)).numpy()  # (H,)

    def _perturb(self, x: torch.Tensor, j: int, gen: torch.Generator) -> torch.Tensor:
        """변수 j 를 표본 사이에서 섞습니다(순열 중요도)."""
        out = x.clone()
        out[:, :, j] = x[torch.randperm(len(x), generator=gen), :, j]
        return out

    def get_feature_importance(self) -> dict:
        """변수 하나를 망가뜨렸을 때 예측 기간별 분위수 손실이 늘어난 양."""
        base = self._loss_by_horizon(self.eval_x_)
        gen = torch.Generator().manual_seed(self.seed)
        inc = np.stack([np.mean([self._loss_by_horizon(self._perturb(self.eval_x_, j, gen)) for _ in range(3)], axis=0) - base
                        for j in range(len(self.feature_names))], axis=1)  # (H, F)
        return self._importance(inc)


class ITransformerForecaster(TorchForecaster):
    family, name = "deep", "iTransformer"

    def build(self, n_feat: int) -> nn.Module:
        return _ITransformer(self.lookback, n_feat, self.horizon, len(self.quantiles))
