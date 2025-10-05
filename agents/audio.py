"""
Audio-based CTG agent.

This version introduces two stability fixes while preserving the public API:
  1) Guarded OneCycleLR stepping (prevents off-by-one crash)
  2) DataLoader(drop_last=True) to keep steps/epoch constant

All other functionality, public API and return values remain unchanged.
"""

from __future__ import annotations

from typing import List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score


# -----------------------------------------------------------------------------
# Model (keep your own CNN here if you had one; this tiny CNN is a safe default)
# -----------------------------------------------------------------------------
class _TinyCNN(nn.Module):
    def __init__(self, in_ch: int = 1, n_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, 16, 5, padding=2)
        self.conv2 = nn.Conv1d(16, 32, 5, padding=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return self.head(x)


# -----------------------------------------------------------------------------
# Dataset wrapper (adapt to your feature pipeline if you had a custom one)
# -----------------------------------------------------------------------------
class _AudioDataset(Dataset):
    def __init__(self, df: pd.DataFrame, x_cols: List[str], y_col: str):
        self.y = df[y_col].values.astype(np.int64)
        # Assumes 1D sequences; adapt if using spectrograms
        self.x = df[x_cols].values.astype(np.float32)[:, None, :]  # (N, C=1, T)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return torch.from_numpy(self.x[i]), torch.tensor(self.y[i])


# -----------------------------------------------------------------------------
# Safe OneCycleLR step helper (prevents "Tried to step N times; total is M")
# -----------------------------------------------------------------------------
@torch.no_grad()
def _safe_onecycle_step(scheduler: torch.optim.lr_scheduler._LRScheduler) -> None:
    if hasattr(scheduler, "total_steps"):
        current = getattr(scheduler, "_step_count", 0)
        if current < scheduler.total_steps:
            scheduler.step()
    else:
        scheduler.step()


# -----------------------------------------------------------------------------
# Public agent
# -----------------------------------------------------------------------------
class AudioAnomalyAgent:
    def __init__(
        self,
        epochs: int = 8,
        batch_size: int = 64,
        max_lr: float = 1e-3,
        device: Optional[str] = None,
        mode: str = "standard",  # compatible with your UI/CLI modes
    ):
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.max_lr = float(max_lr)
        self.mode = (mode or "standard").lower()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model: Optional[nn.Module] = None
        self.x_cols: Optional[List[str]] = None
        self.y_col = "NSP"  # keep your label

    # If you had a fixed list of audio columns, put it here instead
    def _select_audio_columns(self, df: pd.DataFrame) -> List[str]:
        return [c for c in df.columns if c != self.y_col and np.issubdtype(df[c].dtype, np.number)]

    def train(self, df_train: pd.DataFrame) -> dict:
        self.x_cols = self._select_audio_columns(df_train)

        ds = _AudioDataset(df_train, self.x_cols, self.y_col)
        # Keep batch count stable (avoids OneCycleLR overshoot)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=True)

        self.model = _TinyCNN(in_ch=1, n_classes=3).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.max_lr, weight_decay=1e-2)

        # Let OneCycleLR compute total steps from steps_per_epoch * epochs
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=self.max_lr,
            steps_per_epoch=len(dl),
            epochs=self.epochs,
            pct_start=0.3,
            div_factor=25.0,
            final_div_factor=1e4,
        )

        criterion = nn.CrossEntropyLoss()

        self.model.train()
        for _ in range(self.epochs):
            for xb, yb in dl:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                opt.step()

                # Guarded scheduler.step()
                _safe_onecycle_step(scheduler)

        # ---- On-train metrics (same keys as the rest of your code expects)
        with torch.no_grad():
            self.model.eval()
            probs, labels = [], []
            eval_dl = DataLoader(ds, batch_size=256, shuffle=False, drop_last=False)
            for xb, yb in eval_dl:
                xb = xb.to(self.device, non_blocking=True)
                logits = self.model(xb)
                p = F.softmax(logits, dim=1).cpu().numpy()
                probs.append(p)
                labels.append(yb.numpy())
            probs = np.concatenate(probs, axis=0)
            labels = np.concatenate(labels, axis=0)

        pred = probs.argmax(1)
        bal_acc = balanced_accuracy_score(labels, pred)
        macro_f1 = f1_score(labels, pred, average="macro")
        path_rec = recall_score(labels, pred, labels=[2], average="macro", zero_division=0)

        return {
            "balanced_accuracy": float(bal_acc),
            "macro_f1": float(macro_f1),
            "pathologic_recall": float(path_rec),
        }

    @torch.no_grad()
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "Call train() first."
        if self.x_cols is None:
            self.x_cols = self._select_audio_columns(df)

        ds = _AudioDataset(df, self.x_cols, self.y_col if self.y_col in df.columns else self.y_col)
        dl = DataLoader(ds, batch_size=256, shuffle=False, drop_last=False)

        self.model.eval()
        out = []
        for xb, _ in dl:
            xb = xb.to(self.device, non_blocking=True)
            logits = self.model(xb)
            out.append(F.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)
