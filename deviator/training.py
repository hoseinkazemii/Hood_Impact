"""Training and evaluation loops, the same for every model and dataset.

``Trainer`` minimizes the MSE of the normalized response with AdamW and cosine annealing,
keeping the best-validation and the latest checkpoint (with optimizer, scheduler and random
states, so a run can be resumed). ``Evaluator`` scores a loader in the response's own units.
"""
from __future__ import annotations

import os
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

BEST_CHECKPOINT = "best_model.pt"
LAST_CHECKPOINT = "last_model.pt"


@dataclass
class TrainingConfig:
    """Output directory, device and optimization settings of one run."""

    output_dir: str
    device: torch.device = field(default_factory=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    seed: int = 42
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    num_epochs: int = 100

    def __post_init__(self):
        self.device = torch.device(self.device)
        for key in ("num_epochs", "batch_size"):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be a positive integer; got {value!r}")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable; use --device cpu")
        os.makedirs(self.output_dir, exist_ok=True)

    def describe(self) -> dict:
        return {"num_epochs": self.num_epochs, "batch_size": self.batch_size, "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay, "seed": self.seed, "device": str(self.device),
                "optimizer": "AdamW", "loss": "normalized_response_mse", "scheduler": "CosineAnnealingLR",
                "batch_sampling": "shuffle", "gradient_clip_norm": 1.0}


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def forward_batch(model, batch, device):
    """(prediction, target) of one collated batch, both normalized."""
    extra = {"displacement": batch["displacement"].to(device)} if "displacement" in batch else {}
    prediction = model(batch["mesh"].to(device), batch["mesh_batch"].to(device), batch["load"].to(device),
                       batch["time"].to(device), batch["time_batch"].to(device), batch_size=batch["batch_size"],
                       **extra)
    return prediction, batch["response"].to(device)


class Trainer:
    """AdamW + cosine annealing on the normalized response MSE; best and last checkpoints."""

    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, config: TrainingConfig,
                 scalers, log=None):
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.scalers = scalers
        self.log = log  # called with each epoch's values (W&B run.log), or None
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                           weight_decay=config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.num_epochs, eta_min=config.learning_rate * 0.01)
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float("inf")

    def train_epoch(self) -> float:
        self.model.train()
        total_loss, num_batches = 0.0, 0
        for batch in self.train_loader:
            self.optimizer.zero_grad()
            prediction, target = forward_batch(self.model, batch, self.config.device)
            loss = self.criterion(prediction, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        return total_loss / max(num_batches, 1)

    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """Validation loss (normalized MSE over every validation point: each batch weighted by its points, so
        a short last batch does not overweight its runs) and MAE in the response's units."""
        self.model.eval()
        total_loss, total_mae, total_points = 0.0, 0.0, 0
        for batch in self.val_loader:
            prediction, target = forward_batch(self.model, batch, self.config.device)
            points = len(target)
            total_loss += self.criterion(prediction, target).item() * points
            prediction = self.scalers.inverse_transform_response(prediction.cpu().numpy())
            target = self.scalers.inverse_transform_response(target.cpu().numpy())
            total_mae += np.sum(np.abs(prediction - target))
            total_points += points
        return total_loss / max(total_points, 1), total_mae / max(total_points, 1)

    def train(self) -> Dict:
        """Train up to config.num_epochs, continuing after any completed (resumed) epochs."""
        output_dir = self.config.output_dir
        # An EpochSampler draws each epoch's runs from (seed, epoch) alone, so resumed epochs match.
        sampler = getattr(self.train_loader, "sampler", None)
        for epoch in range(len(self.train_losses), self.config.num_epochs):
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            train_loss = self.train_epoch()
            val_loss, val_mae = self.validate()
            self.scheduler.step()
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            lr = self.optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch + 1:3d}/{self.config.num_epochs} | train loss {train_loss:.6f} | "
                  f"val loss {val_loss:.6f} | val MAE {val_mae:.4f} | lr {lr:.2e}", flush=True)
            if self.log is not None:
                self.log({"epoch": epoch + 1, "train/loss": train_loss, "val/loss": val_loss, "val/mae": val_mae,
                          "lr": lr})
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(os.path.join(output_dir, BEST_CHECKPOINT))
            self.save_checkpoint(os.path.join(output_dir, LAST_CHECKPOINT))
        return {"train_losses": self.train_losses, "val_losses": self.val_losses,
                "best_val_loss": self.best_val_loss,
                "best_epoch": int(np.argmin(self.val_losses)) + 1 if self.val_losses else None}

    def checkpoint_state(self):
        numpy_state = np.random.get_state()
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
            "completed_epochs": len(self.train_losses),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy_rng_state": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            "python_rng_state": random.getstate(),
        }

    def save_checkpoint(self, filepath: str):
        # Replace only after a complete write, so a job killed while saving keeps the previous epoch.
        temporary = str(filepath) + ".tmp"
        try:
            torch.save(self.checkpoint_state(), temporary)
            os.replace(temporary, filepath)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def load_checkpoint(self, filepath: str):
        """Restore a checkpoint of this run's configuration (model, optimizer, scheduler, random states)."""
        checkpoint = torch.load(filepath, map_location="cpu", weights_only=True)
        completed = len(checkpoint["train_losses"])
        if len(checkpoint["val_losses"]) != completed or checkpoint["completed_epochs"] != completed:
            raise ValueError("Checkpoint epoch count and loss histories disagree")
        if checkpoint["scheduler_state_dict"]["T_max"] != self.config.num_epochs:
            raise ValueError("Resume must retain the original total epochs and cosine schedule")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.train_losses = checkpoint["train_losses"]
        self.val_losses = checkpoint["val_losses"]
        self.best_val_loss = checkpoint["best_val_loss"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint["cuda_rng_states"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        numpy_state = checkpoint["numpy_rng_state"]
        np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
        random.setstate(checkpoint["python_rng_state"])
        return checkpoint


def resume_checkpoint(path) -> Path:
    """The checkpoint a run continues from: a checkpoint file as given; for a run directory its
    latest checkpoint, or the best one when that is newer (a job stopped between the two writes)."""
    source = Path(path).expanduser().resolve()
    if not source.is_dir():
        return source
    latest, best = source / LAST_CHECKPOINT, source / BEST_CHECKPOINT
    if latest.is_file() and best.is_file():
        epochs = {path: len(torch.load(path, map_location="cpu", weights_only=True)["train_losses"])
                  for path in (latest, best)}
        return best if epochs[best] > epochs[latest] else latest
    return latest if latest.is_file() else best


def start_resumed_run(checkpoint_path, num_epochs: int, output_dir) -> int:
    """Check a resume checkpoint against the epoch target and seed the new run with it.

    The new run's best and latest checkpoints start as the source's, so a run stopped after its
    last epoch (during the final evaluation) only evaluates. Returns the completed epochs.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    completed = len(checkpoint["train_losses"])
    if not 0 < completed <= num_epochs:
        raise ValueError(f"The checkpoint has {completed} completed epochs; the run's target is {num_epochs}")
    if checkpoint["scheduler_state_dict"]["T_max"] != num_epochs:
        raise ValueError("The checkpoint's scheduler does not match the saved total epoch target")
    best_path = checkpoint_path.parent / BEST_CHECKPOINT
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    count = len(best["val_losses"])
    if (not 0 < count <= completed or best["val_losses"] != checkpoint["val_losses"][:count]
            or best["best_val_loss"] != checkpoint["best_val_loss"]):
        raise ValueError("The source's best checkpoint does not belong to the resume checkpoint's run")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # The new run's best model starts as the source's, even if no later epoch improves on it.
    shutil.copy2(best_path, output_dir / BEST_CHECKPOINT)
    shutil.copy2(checkpoint_path, output_dir / LAST_CHECKPOINT)
    return completed


class Evaluator:
    """Predictions of a trained model over a loader, in the response's units."""

    def __init__(self, model: nn.Module, config: TrainingConfig, scalers):
        self.model = model.to(config.device)
        self.config = config
        self.scalers = scalers

    @torch.no_grad()
    def evaluate(self, loader: DataLoader):
        """(metrics, predictions, targets): MSE/RMSE/MAE/R2 over all points; flat arrays in loader order."""
        self.model.eval()
        predictions, targets = [], []
        for batch in loader:
            prediction, target = forward_batch(self.model, batch, self.config.device)
            predictions.append(self.scalers.inverse_transform_response(prediction.cpu().numpy()))
            targets.append(self.scalers.inverse_transform_response(target.cpu().numpy()))
        predictions, targets = np.concatenate(predictions), np.concatenate(targets)
        mse = np.mean((predictions - targets) ** 2)
        r2 = 1.0 - np.sum((targets - predictions) ** 2) / np.sum((targets - np.mean(targets)) ** 2)
        metrics = {"mse": float(mse), "rmse": float(np.sqrt(mse)),
                   "mae": float(np.mean(np.abs(predictions - targets))), "r2": float(r2)}
        return metrics, predictions, targets
