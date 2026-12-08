from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn

STEPS = 8
WIDTH = 64
EPOCHS = 20
BATCH = 256
LEARNING_RATE = 2e-3
CLIP = 8.0
DEVICE = torch.device(os.environ.get("SCS_TORCH_DEVICE", "cpu"))


class _Lstm(nn.Module):
    def __init__(self, features: int, width: int = WIDTH) -> None:
        super().__init__()
        self.body = nn.LSTM(features, width, batch_first=True)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(self.body(x)[0][:, -1]).squeeze(-1)
        return out


class _Transformer(nn.Module):
    def __init__(self, features: int, steps: int, width: int = WIDTH) -> None:
        super().__init__()
        self.embed = nn.Linear(features, width)
        self.place = nn.Parameter(torch.zeros(1, steps, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=0.1, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        hidden = self.body(self.embed(x) + self.place, src_key_padding_mask=missing)
        out: torch.Tensor = self.head(hidden[:, -1]).squeeze(-1)
        return out


class SequenceDetector:

    def __init__(self, kind: str, benign: np.ndarray, benign_devices: Sequence[str], attacks: np.ndarray,
                 attack_devices: Sequence[str], seed: int, *, after_lie: np.ndarray | None = None,
                 after_lie_devices: Sequence[str] = (), steps: int = STEPS, target_fpr: float = 0.05,
                 epochs: int = EPOCHS, width: int = WIDTH) -> None:
        if kind not in ("lstm", "transformer"):
            raise ValueError("kind must be 'lstm' or 'transformer'")
        self.name, self.kind, self.steps, self.epochs, self.width = kind, kind, steps, epochs, width
        parts = [benign, attacks] if after_lie is None else [benign, attacks, after_lie]
        windows = self._windows(np.vstack(parts))
        rows = np.log1p(np.maximum(windows[:, -1], 0.0))
        self.mean, self.scale = rows.mean(axis=0), rows.std(axis=0)
        self.scale[self.scale < 1e-6] = 1.0
        x, missing = self._tensors(windows)
        y = torch.zeros(len(windows))
        y[len(benign): len(benign) + len(attacks)] = 1.0
        groups = np.asarray([*benign_devices, *attack_devices, *after_lie_devices])
        held_out = np.zeros(len(y))
        for fold, (fit, rest) in enumerate(GroupKFold(3).split(windows, groups=groups)):
            network = self._train(x[fit], missing[fit], y[fit], seed * 10 + fold)
            held_out[rest] = self._score(network, x[rest], missing[rest])
        self.network = self._train(x, missing, y, seed * 10 + 9)
        self.reference = held_out[: len(benign)]
        self.threshold = float(np.quantile(self.reference, 1.0 - target_fpr))

    def _windows(self, flat: np.ndarray) -> np.ndarray:
        return flat.reshape(len(flat), self.steps, -1).astype(np.float32)

    def _tensors(self, windows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        missing = np.isnan(windows[:, :, 0])
        rows = (np.log1p(np.maximum(np.nan_to_num(windows), 0.0)) - self.mean) / self.scale
        rows = np.where(missing[:, :, None], 0.0, np.clip(rows, -CLIP, CLIP))
        present = (~missing)[:, :, None]
        return torch.from_numpy(np.concatenate([rows, present], axis=2).astype(np.float32)), torch.from_numpy(missing)

    def _train(self, x: torch.Tensor, missing: torch.Tensor, y: torch.Tensor, seed: int) -> nn.Module:
        torch.manual_seed(seed)
        network: nn.Module = (_Lstm(x.shape[2], self.width) if self.kind == "lstm"
                              else _Transformer(x.shape[2], self.steps, self.width)).to(DEVICE)
        optimiser = torch.optim.AdamW(network.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
        batches = (len(x) + BATCH - 1) // BATCH
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, LEARNING_RATE, total_steps=self.epochs * batches)
        loss = nn.BCEWithLogitsLoss(pos_weight=((y == 0).sum() / (y == 1).sum()).to(DEVICE))
        network.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(x))
            for start in range(0, len(x), BATCH):
                part = order[start: start + BATCH]
                optimiser.zero_grad()
                loss(network(x[part].to(DEVICE), missing[part].to(DEVICE)), y[part].to(DEVICE)).backward()
                nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimiser.step()
                schedule.step()
        return network.eval()

    @staticmethod
    def _score(network: nn.Module, x: torch.Tensor, missing: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            parts = [network(x[i: i + 4096].to(DEVICE), missing[i: i + 4096].to(DEVICE)).cpu()
                     for i in range(0, len(x), 4096)]
        scores: np.ndarray = torch.sigmoid(torch.cat(parts)).double().numpy()
        return scores

    def parameters(self) -> int:
        return sum(p.numel() for p in self.network.parameters())

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = self._score(self.network, *self._tensors(self._windows(features)))
        return scores > self.threshold, scores
